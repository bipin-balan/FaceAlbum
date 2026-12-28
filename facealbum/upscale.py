"""AI upscaling with Real-ESRGAN's small general model (BSD-3, github.com/xinntao/Real-ESRGAN).

The authors publish PyTorch weights. To avoid needing PyTorch, the weights are read directly
and wrapped as an ONNX network that OpenCV runs. Works on the processor, fully offline.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import pickle
import struct
import threading
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

from . import imaging
from .engine import MODEL_DIR
from .library import LibraryError

NAME = "realesr-general-x4v3.pth"
URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/" + NAME
SHA256 = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"
SCALE = 4
TILE, PAD = 256, 16
MAX_OUTPUT = 100_000_000  # pixels, so a huge photo can't exhaust memory
_lock = threading.Lock()
_net = None


# ----------------------------------------------------------------- weights to a network

def _read_weights(data: bytes) -> dict[str, np.ndarray]:
    """Read a PyTorch file, allowing only plain float arrays: no code in it can run."""
    archive = zipfile.ZipFile(io.BytesIO(data))
    pkl = next(n for n in archive.namelist() if n.endswith("data.pkl"))
    folder = pkl[:-len("data.pkl")]

    def tensor(storage, offset, size, stride, *_):
        flat = np.frombuffer(archive.read(f"{folder}data/{storage}"), "<f4")
        dense = [int(np.prod(size[i + 1:])) for i in range(len(size))]
        if list(stride) != dense:
            raise ValueError("Unexpected layout in the model file")
        return flat[offset:offset + int(np.prod(size))].reshape(size)

    allowed = {("collections", "OrderedDict"): OrderedDict, ("torch", "FloatStorage"): "float",
               ("torch._utils", "_rebuild_tensor_v2"): tensor}

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"Not allowed in a model file: {module}.{name}")
            return allowed[module, name]

        def persistent_load(self, pid):
            if pid[0] != "storage" or pid[1] != "float":
                raise pickle.UnpicklingError("Unexpected data in the model file")
            return pid[2]

    content = Reader(io.BytesIO(archive.read(pkl))).load()
    return dict(content.get("params", content))


def _varint(n: int) -> bytes:
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def _field(number: int, value) -> bytes:
    """One protobuf field; ONNX files are protobuf messages."""
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    data = value.encode() if isinstance(value, str) else value
    return _varint(number << 3 | 2) + _varint(len(data)) + data


def _to_onnx(weights: dict[str, np.ndarray]) -> bytes:
    """The model is a plain chain of convolutions with PReLU between them."""
    layers = sorted({int(k.split(".")[1]) for k in weights})
    nodes, consts, current = b"", b"", "in"

    def const(name, array):
        dims = b"".join(_field(1, int(d)) for d in array.shape)
        return _field(5, dims + _field(2, 1) + _field(8, name) + _field(9, array.astype("<f4").tobytes()))

    def ints(name, values):
        return _field(5, _field(1, name) + b"".join(_field(8, v) for v in values) + _field(20, 7))

    for i in layers:
        w, out = weights[f"body.{i}.weight"], "out" if i == layers[-1] else f"x{i}"
        if w.ndim == 4:
            consts += const(f"w{i}", w) + const(f"b{i}", weights[f"body.{i}.bias"])
            inputs, op = (current, f"w{i}", f"b{i}"), "Conv"
            extra = ints("kernel_shape", w.shape[2:]) + ints("pads", (1, 1, 1, 1)) + ints("strides", (1, 1))
        else:
            consts += const(f"w{i}", w.reshape(-1, 1, 1))
            inputs, op, extra = (current, f"w{i}"), "PRelu", b""
        nodes += _field(1, b"".join(_field(1, n) for n in inputs) + _field(2, out)
                        + _field(3, f"n{i}") + _field(4, op) + extra)
        current = out

    def port(name, channels):
        side = TILE + 2 * PAD
        shape = b"".join(_field(1, _field(1, d)) for d in (1, channels, side, side))
        return _field(1, name) + _field(2, _field(1, _field(1, 1) + _field(2, shape)))

    graph = nodes + _field(2, "upscaler") + consts + _field(11, port("in", 3)) \
        + _field(12, port("out", 3 * SCALE * SCALE))
    return _field(1, 8) + _field(7, graph) + _field(8, _field(1, "") + _field(2, 13))


def _ort_providers(ort) -> list[str]:
    available = set(ort.get_available_providers())
    preferred = ["DmlExecutionProvider", "CPUExecutionProvider"]
    return [p for p in preferred if p in available] or list(available)


def _load():
    global _net
    if _net is None:
        import onnxruntime as ort
        path = MODEL_DIR / NAME
        if not path.exists():
            print(f"Downloading {NAME} (4.9 MB) ...", flush=True)
            with urllib.request.urlopen(URL, timeout=60) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != SHA256:
                raise RuntimeError(f"Checksum mismatch for {NAME}; download rejected.")
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        model = _to_onnx(_read_weights(path.read_bytes()))
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # DirectML requires sequential execution without memory pattern optimization.
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        _net = ort.InferenceSession(model, sess_options=opts, providers=_ort_providers(ort))
    return _net


# --------------------------------------------------------------------------- upscaling

def _times_four(rgb: np.ndarray) -> np.ndarray:
    """Upscale in overlapping tiles, so memory use stays small and no seams show."""
    net = _load()
    h, w = rgb.shape[:2]
    side = TILE + 2 * PAD
    tall, wide = math.ceil(h / TILE) * TILE, math.ceil(w / TILE) * TILE
    padded = np.pad(rgb, ((PAD, tall - h + PAD), (PAD, wide - w + PAD), (0, 0)), "edge")
    out = np.empty((h * SCALE, w * SCALE, 3), np.uint8)
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            tile = padded[y:y + side, x:x + side].astype(np.float32).transpose(2, 0, 1)[None] / 255
            with _lock:  # the network is shared between web requests
                detail = net.run(None, {"in": tile})[0][0]
            # Rearrange 48 channels into a 4x larger picture, added to the enlarged original.
            detail = detail.reshape(3, SCALE, SCALE, side, side).transpose(0, 3, 1, 4, 2)
            detail = detail.reshape(3, side * SCALE, side * SCALE)
            big = detail + tile[0].repeat(SCALE, 1).repeat(SCALE, 2)
            big = big[:, PAD * SCALE:-PAD * SCALE, PAD * SCALE:-PAD * SCALE]
            ch, cw = min(TILE, h - y) * SCALE, min(TILE, w - x) * SCALE
            out[y * SCALE:y * SCALE + ch, x * SCALE:x * SCALE + cw] = (
                big[:, :ch, :cw].transpose(1, 2, 0).clip(0, 1) * 255 + 0.5).astype(np.uint8)
    return out


def upscale(im: Image.Image, factor: float = 4, strength: int = 100) -> Image.Image:
    """Enlarge an RGB image up to 4x. Lower strength mixes in a plain resize, for a
    softer, more natural look."""
    size = (max(1, round(im.width * factor)), max(1, round(im.height * factor)))
    with _lock:
        _load()
    out = Image.fromarray(_times_four(np.asarray(im)))
    if out.size != size:
        out = out.resize(size, Image.Resampling.LANCZOS)
    if strength < 100:
        out = Image.blend(im.resize(size, Image.Resampling.LANCZOS), out, strength / 100)
    return out


def upscale_copies(photos, folder: Path, factor: int, strength: int,
                   progress=lambda done, total, msg: None) -> tuple[list[Path], list[str], list[str]]:
    """Save enlarged copies in a new folder. Returns files, unreadable paths and notes."""
    check(factor, strength)
    folder = imaging.unique_path(folder)
    files, bad, big = [], [], 0
    for k, p in enumerate(photos):
        path = Path(p["path"])
        progress(k, len(photos), path.name)
        try:
            with Image.open(path) as original:
                exif = original.getexif()  # keeps the date taken
                pixels = original.width * original.height
            if pixels * factor * factor > MAX_OUTPUT:
                big += 1
                continue
            im = imaging.load_image(path)
        except Exception:
            bad.append(str(path))
            continue
        exif[0x0112] = 1  # the copy is already upright
        imaging.mark_output(folder)
        out = imaging.unique_path(folder / f"{path.stem}_{factor}x.jpg")
        upscale(im, factor, strength).save(out, quality=94, subsampling=0, exif=exif)
        files.append(out)
    progress(len(photos), len(photos), "Finished")
    notes = [f"{big} photo(s) left out: already large enough that {factor}x would pass "
             f"{MAX_OUTPUT // 1_000_000} megapixels."] if big else []
    if not files:
        raise LibraryError(" ".join(["No photos were enlarged."] + notes))
    return files, bad, notes


def check(factor, strength):
    if factor not in (2, 3, 4):
        raise LibraryError("Enlarge by 2, 3 or 4 times.")
    if not 1 <= strength <= 100:
        raise LibraryError("Upscale strength must be from 1 to 100.")
