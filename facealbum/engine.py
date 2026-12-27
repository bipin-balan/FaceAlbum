"""Face detection (YuNet) and recognition (SFace) with OpenCV. Runs fully offline."""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
_BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        _BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_recognition_sface_2021dec.onnx": (
        _BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}


def ensure_models(log=print) -> None:
    """Download the two model files once (39 MB), verifying their checksums."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in MODELS.items():
        path = MODEL_DIR / name
        if path.exists():
            continue
        log(f"Downloading {name} ...")
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(f"Checksum mismatch for {name}; download rejected.")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        os.replace(tmp, path)


class FaceEngine:
    """Not thread-safe: create one per worker thread."""

    def __init__(self, min_score: float = 0.8):
        import cv2
        self.cv2 = cv2
        ensure_models()
        det, rec = (str(MODEL_DIR / n) for n in MODELS)
        self.detector = cv2.FaceDetectorYN.create(det, "", (320, 320), min_score, 0.3, 500)
        self.recognizer = cv2.FaceRecognizerSF.create(rec, "")

    def faces(self, image, min_size: int = 24) -> list[dict]:
        """Faces in a PIL RGB image. Boxes are fractions (0-1) of the image size."""
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        h, w = bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, found = self.detector.detect(bgr)
        out = []
        for f in found if found is not None else []:
            x0, y0 = max(0.0, float(f[0])), max(0.0, float(f[1]))
            x1, y1 = min(float(w), float(f[0] + f[2])), min(float(h), float(f[1] + f[3]))
            if min(x1 - x0, y1 - y0) < min_size:
                continue
            vec = self.recognizer.feature(self.recognizer.alignCrop(bgr, f)).flatten()
            vec = vec.astype(np.float32)
            norm = float(np.linalg.norm(vec))
            if not np.isfinite(norm) or norm == 0:
                continue
            out.append({"box": (x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h),
                        # The subject's right eye (left side of an upright photo), then left.
                        "eyes": (float(f[4]) / w, float(f[5]) / h, float(f[6]) / w, float(f[7]) / h),
                        "score": float(f[-1]), "embedding": vec / norm})
        return out
