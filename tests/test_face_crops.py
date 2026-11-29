import numpy as np
import pytest

from datebot import db, face_crops, face_traits


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("DATEBOT_HOME", str(tmp_path))
    c = db.connect(str(tmp_path / "t.db"))
    yield c
    c.close()


def add_face(conn, pid=None):
    pid = pid or db.add_profile(conn, "manual", ["a.jpg"])
    photo_id = conn.execute("SELECT id FROM photos WHERE profile_id=?", (pid,)).fetchone()[0]
    conn.execute("INSERT INTO faces (photo_id, idx, bbox, landmarks) VALUES (?, 0, '[0,0,1,1]', ?)",
                 (photo_id, np.zeros((478, 3), dtype=np.float32).tobytes()))
    conn.commit()
    return pid


def test_vectors_are_computed_once_then_cached_until_faces_change(conn, monkeypatch):
    calls = []

    def fake_profile_faces(c):
        calls.append(1)
        return {p: face_traits.ProfileFace(p, 1, 1.0, {}, {}, np.ones(4, dtype=np.float32))
                for (p,) in c.execute("SELECT DISTINCT profile_id FROM photos JOIN faces ON faces.photo_id = photos.id")}

    monkeypatch.setattr(face_traits, "profile_faces", fake_profile_faces)
    first = add_face(conn)
    assert set(face_crops.crop_vectors(conn)) == {first}
    assert set(face_crops.crop_vectors(conn)) == {first}
    assert len(calls) == 1  # second call came from the cache
    second = add_face(conn)  # a new face invalidates it
    assert set(face_crops.crop_vectors(conn)) == {first, second}
    assert len(calls) == 2


def test_fresh_and_age_force_a_recompute(conn, monkeypatch):
    calls = []
    monkeypatch.setattr(face_traits, "profile_faces", lambda c: calls.append(1) or {})
    add_face(conn)
    face_crops.crop_vectors(conn)
    face_crops.crop_vectors(conn)
    assert len(calls) == 1
    face_crops.crop_vectors(conn, fresh=True)
    assert len(calls) == 2
    monkeypatch.setattr(face_crops, "MAX_AGE_S", -1.0)  # everything is "too old"
    face_crops.crop_vectors(conn)
    assert len(calls) == 3


def test_profiles_without_a_crop_are_left_out(conn, monkeypatch):
    monkeypatch.setattr(face_traits, "profile_faces", lambda c: {
        1: face_traits.ProfileFace(1, 1, 1.0, {}, {}, None),
        2: face_traits.ProfileFace(2, 1, 1.0, {}, {}, np.ones(4, dtype=np.float32))})
    add_face(conn)
    assert set(face_crops.crop_vectors(conn)) == {2}


def test_empty_when_no_faces_have_been_scanned(conn):
    assert face_crops.crop_vectors(conn) == {}
