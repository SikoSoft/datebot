"""Per-profile face-crop vectors, for the face-crop blend in `model.py`.

`face_traits.profile_faces` analyses the landmarks of every stored face, which takes about a second, far too slow to
repeat for each profile the UI or the auto-swipe scores. So the result is cached per database file and recomputed
only when faces or their crop embeddings change.
"""
from __future__ import annotations

import sqlite3
import threading

import numpy as np

_lock = threading.Lock()
_cache: dict = {"key": None, "vecs": {}, "conn": None}


def _key(conn: sqlite3.Connection) -> tuple:
    """Changes whenever faces are added or their crops are (re-)embedded."""
    row = conn.execute(
        "SELECT COUNT(*), COUNT(crop_embedding), COALESCE(MAX(id), 0), "
        "COALESCE(MIN(crop_embed_model), ''), COALESCE(MAX(crop_embed_model), '') FROM faces").fetchone()
    path = next((r[2] for r in conn.execute("PRAGMA database_list") if r[1] == "main"), "")
    return (path or id(conn), *tuple(row))


def crop_vectors(conn: sqlite3.Connection) -> dict[int, np.ndarray]:
    """{profile id: unit-length weighted mean of its face-crop CLIP embeddings} for profiles with a usable face.

    Empty until faces have been scanned (`datebot faces`). The dict is shared by every caller: do not modify it.
    """
    key = _key(conn)
    with _lock:
        if _cache["key"] == key:
            return _cache["vecs"]
        from datebot import face_traits

        vecs = {pid: f.crop for pid, f in face_traits.profile_faces(conn).items() if f.crop is not None}
        # An in-memory database has no path to key on, so keep its connection alive to stop `id()` being reused.
        _cache.update(key=key, vecs=vecs, conn=conn if not isinstance(key[0], str) else None)
        return vecs
