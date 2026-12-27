"""Image loading helpers shared by scanning, collages and the web interface."""
from __future__ import annotations

import io
import os
import re
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageCms, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF = True
except ImportError:
    HEIF = False

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
if HEIF:
    EXTENSIONS |= {".heic", ".heif"}

# Folders containing this file are FaceAlbum output and are never scanned.
OUTPUT_MARKER = ".facealbum-output"


# Formats that many browsers and Windows or Android apps can't show.
CONVERT = {".heic", ".heif", ".tif", ".tiff"}


def _to_srgb(im: Image.Image) -> Image.Image:
    """Phones often store wide-gamut colours, which look dull if treated as standard ones."""
    profile = im.info.pop("icc_profile", None)
    if not profile or im.mode != "RGB":
        return im
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        if "srgb" in ImageCms.getProfileDescription(source).lower():
            return im
        return ImageCms.profileToProfile(im, source, ImageCms.createProfile("sRGB"), outputMode="RGB")
    except (ImageCms.PyCMSError, OSError):
        return im  # damaged or unusual profile: use the colours as they are


def save_as_jpeg(src: str | Path, dest: Path) -> None:
    """A full-size JPG copy that keeps the date and other EXIF details, and the file time."""
    with Image.open(src) as original:
        exif = original.getexif()
    exif[0x0112] = 1  # load_image already turns it upright
    st = os.stat(src)
    load_image(src).save(dest, "JPEG", quality=95, subsampling=0, exif=exif)
    os.utime(dest, (st.st_atime, st.st_mtime))


def load_image(source: str | Path | bytes, max_side: int | None = None) -> Image.Image:
    """Open an image upright (EXIF rotation applied), as RGB, optionally shrunk."""
    with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as im:
        if max_side:
            im.draft("RGB", (max_side, max_side))  # fast JPEG downscale while decoding
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P", "PA"):
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, "white")
            im.paste(rgba, mask=rgba.getchannel("A"))
        else:
            im = im.convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return _to_srgb(im)


def _exif_date(raw):
    try:
        return datetime.strptime(str(raw).strip("\0 ")[:19], "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return None


def date_taken(data: bytes, name: str, mtime: float) -> tuple[str, str]:
    """ISO date-time and where it came from: 'exif', 'name', or 'file' (a weak guess).

    Uses the camera's date taken, else a name like IMG_20230715_..., else the date the
    file was last edited, which says little about when the photo was taken.
    """
    edited = None
    try:
        with Image.open(io.BytesIO(data)) as im:
            exif = im.getexif()
            taken = _exif_date(exif.get_ifd(0x8769).get(0x9003))
            edited = _exif_date(exif.get(0x0132))
        if taken:
            return taken, "exif"
    except Exception:
        pass  # missing or malformed EXIF is common; fall through
    m = re.search(r"(?<!\d)((?:19|20)\d\d)[-_.]?(\d\d)[-_.]?(\d\d)(?!\d)", name)
    if m:
        try:
            return datetime(*map(int, m.groups())).isoformat(), "name"
        except ValueError:
            pass
    return edited or datetime.fromtimestamp(mtime).replace(microsecond=0).isoformat(), "file"


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def mark_output(path: Path) -> None:
    ensure_output_dir(path)
    (path / OUTPUT_MARKER).touch()


_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
             *(f"lpt{i}" for i in range(1, 10))}


def safe_name(name: str, fallback: str = "untitled") -> str:
    """Turn any text into a legal Windows/macOS/Linux file name."""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")[:100].strip(" .")
    if not s:
        return fallback
    return f"_{s}" if s.split(".")[0].lower() in _RESERVED else s


def unique_path(path: Path) -> Path:
    """Return path, or 'name (2)' etc. if it exists, so nothing is ever overwritten."""
    candidate, n = path, 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem} ({n}){path.suffix}")
        n += 1
    return candidate
