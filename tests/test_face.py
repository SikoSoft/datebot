import numpy as np
import pytest
from PIL import Image

from datebot import db, face


class FakeDetector:
    def __init__(self, faces_per_photo):
        self.faces_per_photo = faces_per_photo
        self.calls = 0

    def detect(self, img):
        self.calls += 1
        n = self.faces_per_photo
        return [{"bbox": [0, 0, 10, 10], "landmarks": np.random.rand(face.N_LANDMARKS, 3).astype("float32"),
                 "blendshapes": {"mouthSmileLeft": 0.5}, "transform": list(range(16))} for _ in range(n)]


def _profile(tmp_path, conn, n_photos=2):
    paths = []
    for i in range(n_photos):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (40, 30), "white").save(p)
        paths.append(str(p))
    return db.add_profile(conn, "manual", paths)


def test_scan_stores_landmarks_and_is_idempotent(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    _profile(tmp_path, conn)
    det = FakeDetector(2)
    assert face.scan_pending(conn, det) == 2
    assert face.scan_pending(conn, det) == 0  # already scanned by this detector version
    rows = db.faces_for_photos(conn)
    assert len(rows) == 4 and {r["idx"] for r in rows} == {0, 1}
    assert np.frombuffer(rows[0]["landmarks"], dtype=np.float32).shape == (face.N_LANDMARKS * 3,)
    assert rows[0]["img_w"] == 40 and rows[0]["img_h"] == 30


def test_photo_without_a_face_is_not_rescanned(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    _profile(tmp_path, conn, 1)
    det = FakeDetector(0)
    face.scan_pending(conn, det)
    face.scan_pending(conn, det)
    assert det.calls == 1
    assert db.face_status(conn, face.DETECTOR) == {"photos": 1, "scanned": 1, "with_face": 0, "pending": 0}


def test_new_detector_version_rescans(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    _profile(tmp_path, conn, 1)
    face.scan_pending(conn, FakeDetector(1))
    assert len(db.photos_missing_face_scan(conn, "other-detector")) == 1


def test_unreadable_photo_is_skipped_and_retried(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    db.add_profile(conn, "manual", [str(bad)])
    assert face.scan_pending(conn, FakeDetector(1)) == 0
    assert len(db.photos_missing_face_scan(conn, face.DETECTOR)) == 1


def test_crop_box_is_square_around_the_face_and_clamped():
    lm = np.zeros((face.N_LANDMARKS, 3), dtype=np.float32)
    lm[:, 0] = np.linspace(0.4, 0.6, face.N_LANDMARKS)  # 20% of the width
    lm[:, 1] = np.linspace(0.3, 0.7, face.N_LANDMARKS)  # 40% of the height: the longer side decides
    x0, y0, x1, y1 = face.crop_box(lm, 1000, 1000)
    assert abs((x1 - x0) - (y1 - y0)) <= 2
    assert (y1 - y0) == pytest.approx(400 * face.CROP_MARGIN, abs=3)
    edge = np.array([[0.0, 0.0, 0], [0.2, 0.2, 0]], dtype=np.float32)
    assert face.crop_box(edge, 100, 100)[:2] == (0, 0)
