"""Per-profile face-crop vectors, for the face-crop blend in `model.py`.

`face_traits.profile_faces` analyses the landmarks of every stored face, which takes about a second, far too slow to
repeat for each profile the UI or the auto-swipe scores. So the result is cached per database file and recomputed when
faces are added, when the cache is a minute old (crop embeddings are filled in after the faces exist), or on demand
(`fresh=True`, which training and evaluation use so they never see stale crops).

The cache key reads only the id index: the face rows hold big landmark blobs, and this runs once per scored profile.
"""
from __future__ import annotations

import sqlite3
import threading
import time

import numpy as np

MAX_AGE_S = 60.0

_lock = threading.Lock()
_cache: dict = {"key": None, "vecs": {}, "at": 0.0, "conn": None}


def _key(conn: sqlite3.Connection) -> tuple:
    n, last = conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM faces").fetchone()
    path = next((r[2] for r in conn.execute("PRAGMA database_list") if r[1] == "main"), "")
    return (path or id(conn), n, last)


def crop_vectors(conn: sqlite3.Connection, fresh: bool = False) -> dict[int, np.ndarray]:
    """{profile id: unit-length weighted mean of its face-crop CLIP embeddings} for profiles with a usable face.

    Empty until faces have been scanned (`datebot faces`). The dict is shared by every caller: do not modify it.
    """
    key = _key(conn)
    with _lock:
        if not fresh and _cache["key"] == key and time.monotonic() - _cache["at"] < MAX_AGE_S:
            return _cache["vecs"]
        from datebot import face_traits

        vecs = {pid: f.crop for pid, f in face_traits.profile_faces(conn).items() if f.crop is not None}
        # An in-memory database has no path to key on, so keep its connection alive to stop `id()` being reused.
        _cache.update(key=key, vecs=vecs, at=time.monotonic(), conn=conn if not isinstance(key[0], str) else None)
        return vecs
