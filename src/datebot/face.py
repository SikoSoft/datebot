"""Find faces in stored photos and keep the raw MediaPipe landmarks.

Runs fully locally (CPU). The only download is the ~4 MB Face Landmarker model file, fetched once from Google's model
storage into `data/models/face/`; no photo or profile data is ever sent anywhere.

What is stored per face (see `db.faces`): the 478 3-D landmarks, the blendshape scores (smile, jaw open, brow down,
blink, ...), the detector's head-pose matrix and the pixel box. Nothing derived is stored here: `face_metrics.py`
turns landmarks into measurements, so those can change without re-detecting anything.
"""
from __future__ import annotations

import sqlite3
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from datebot import config, db

DETECTOR = "mediapipe-face-landmarker-v1"  # bump to rescan every photo
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MAX_FACES = 5  # per photo; group photos keep every face so the subject can be picked later
MAX_SIDE = 1600  # larger photos are downscaled for detection (landmarks are normalised, so nothing is lost)
N_LANDMARKS = 478


def model_path() -> Path:
    path = config.models_dir() / "face"
    path.mkdir(parents=True, exist_ok=True)
    return path / "face_landmarker.task"


def ensure_model() -> Path:
    path = model_path()
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)  # the model file only: no data of yours is sent
        tmp.rename(path)
    return path


def load_image(path: str) -> Image.Image:
    """RGB, upright (EXIF orientation applied), downscaled to MAX_SIDE."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


class Detector:
    def __init__(self) -> None:
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp_vision = vision
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=vision.RunningMode.IMAGE, num_faces=MAX_FACES,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, img: Image.Image) -> list[dict]:
        """Faces in the image, largest first: {bbox, landmarks (478, 3), blendshapes, transform}."""
        import mediapipe as mp

        w, h = img.size
        result = self._landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img)))
        faces = []
        for i, lms in enumerate(result.face_landmarks):
            pts = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
            blend = ({c.category_name: round(float(c.score), 4) for c in result.face_blendshapes[i]}
                     if result.face_blendshapes else {})
            matrix = (np.asarray(result.facial_transformation_matrixes[i]).reshape(-1).tolist()
                      if result.facial_transformation_matrixes else None)
            x0, y0 = pts[:, 0].min() * w, pts[:, 1].min() * h
            x1, y1 = pts[:, 0].max() * w, pts[:, 1].max() * h
            faces.append({"bbox": [float(x0), float(y0), float(x1), float(y1)], "landmarks": pts,
                          "blendshapes": blend, "transform": matrix})
        faces.sort(key=lambda f: -(f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
        return faces

    def close(self) -> None:
        self._landmarker.close()


def scan_pending(conn: sqlite3.Connection, detector: Detector | None = None, progress=None) -> int:
    """Scan every photo not yet scanned by the current detector. Returns the number of photos scanned.
    A photo that cannot be read is skipped (and retried next time)."""
    pending = db.photos_missing_face_scan(conn, DETECTOR)
    if not pending:
        return 0
    det = detector or Detector()
    done = 0
    try:
        for i, (photo_id, path) in enumerate(pending, 1):
            try:
                img = load_image(path)
            except (OSError, ValueError):
                continue
            db.save_face_scan(conn, photo_id, DETECTOR, img.size, det.detect(img))
            done += 1
            if i % 100 == 0:
                conn.commit()  # release the write lock regularly: the UI and capture write to the same db
                if progress:
                    progress(i, len(pending))
    finally:
        if detector is None:
            det.close()
    conn.commit()
    return done
