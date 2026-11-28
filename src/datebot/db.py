from __future__ import annotations

import json
import sqlite3
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from datebot import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,              -- tinder | hinge | badoo | manual
    external_id TEXT,                  -- id within the source app, if known
    name TEXT,
    age INTEGER,
    bio TEXT,
    extra TEXT NOT NULL DEFAULT '{}',  -- JSON: prompts, distance, etc.
    text_embedding BLOB,               -- float32 vector of bio + prompts
    text_embed_model TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (source, external_id)
);

CREATE TABLE IF NOT EXISTS photos (
    id INTEGER PRIMARY KEY,
    profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    position INTEGER NOT NULL DEFAULT 0,
    embedding BLOB,                    -- float32 vector
    embed_model TEXT,
    embedded_at TEXT                   -- UTC time the embedding was stored (NULL for older ones)
);

CREATE TABLE IF NOT EXISTS ratings (
    id INTEGER PRIMARY KEY,
    profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    liked INTEGER NOT NULL,            -- 1 = would swipe right, 0 = pass
    origin TEXT NOT NULL DEFAULT 'manual',  -- manual (rated in the UI) | app (your own captured swipe) | auto (the bot's swipe; never a training label)
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Behaviour telemetry (see behavior.py). Separate from ratings: a profile never needs an interaction.
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    device TEXT NOT NULL DEFAULT '',   -- e.g. desktop-chrome | iphone-proxy
    started_at REAL NOT NULL,          -- epoch seconds
    ended_at REAL
);

CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    profile_id INTEGER REFERENCES profiles(id) ON DELETE SET NULL,
    external_id TEXT,                  -- id within the app, kept so an uncaptured profile can be linked later
    rating_id INTEGER REFERENCES ratings(id) ON DELETE SET NULL,
    source TEXT NOT NULL,
    origin TEXT NOT NULL,              -- app (you) | auto (the bot); only 'app' may ever be learned from
    liked INTEGER,
    decided_at REAL NOT NULL,          -- epoch seconds of the swipe
    signal TEXT NOT NULL,              -- timing (network timestamps only) | pointer (browser input events)
    raw BLOB NOT NULL,                 -- zlib JSON of the inputs the features are derived from
    features TEXT NOT NULL,            -- JSON derived from raw
    feature_version INTEGER NOT NULL
);

-- Face detection (see face.py). Landmarks are stored raw so every metric can be re-derived without re-detecting.
CREATE TABLE IF NOT EXISTS face_scans (
    photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    detector TEXT NOT NULL,            -- which detector/version scanned it (a new one rescans)
    n_faces INTEGER NOT NULL,          -- 0 = scanned, no face found (so it is not retried)
    img_w INTEGER, img_h INTEGER,      -- pixel size of the (EXIF-corrected, possibly downscaled) image that was scanned
    scanned_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,              -- 0 = the largest face in the photo
    bbox TEXT NOT NULL,                -- JSON [x0, y0, x1, y1] in pixels of the scanned image
    landmarks BLOB NOT NULL,           -- float32 (478, 3): x, y normalised to the image, z in x's scale
    blendshapes TEXT NOT NULL DEFAULT '{}',  -- JSON {name: score}: smile, jaw open, brow down, blink, ...
    transform TEXT,                    -- JSON 16 floats: the detector's head-pose matrix
    crop_embedding BLOB,               -- float32 CLIP vector of the face crop
    crop_embed_model TEXT,
    UNIQUE (photo_id, idx)
);

CREATE INDEX IF NOT EXISTS idx_photos_profile ON photos(profile_id);
CREATE INDEX IF NOT EXISTS idx_interactions_profile ON interactions(profile_id);
CREATE INDEX IF NOT EXISTS idx_interactions_session ON interactions(session_id);
CREATE INDEX IF NOT EXISTS idx_ratings_profile ON ratings(profile_id);

-- Your own verdict on whether a profile is a scam/fake, overriding the heuristic in fake.py (insights only).
CREATE TABLE IF NOT EXISTS fake_marks (
    profile_id INTEGER PRIMARY KEY REFERENCES profiles(id) ON DELETE CASCADE,
    is_fake INTEGER NOT NULL,          -- 1 = fake, 0 = definitely real
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


@dataclass
class Profile:
    id: int
    source: str
    external_id: str | None
    name: str | None
    age: int | None
    bio: str | None
    extra: dict


BUSY_TIMEOUT_S = 30  # wait for a competing writer instead of failing "database is locked" after 5s


def connect(path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or str(config.db_path()), timeout=BUSY_TIMEOUT_S)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")  # readers never block on a writer (UI polls while capture/retrain write)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    _migrate(conn)
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Bring databases created by older versions up to date."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(profiles)")}
    for col, ddl in (("text_embedding", "BLOB"), ("text_embed_model", "TEXT")):
        if col not in cols:
            conn.execute(f"ALTER TABLE profiles ADD COLUMN {col} {ddl}")
    if "embedded_at" not in {r["name"] for r in conn.execute("PRAGMA table_info(photos)")}:
        conn.execute("ALTER TABLE photos ADD COLUMN embedded_at TEXT")
    conn.commit()


def set_fake_mark(conn: sqlite3.Connection, profile_id: int, is_fake: bool | None) -> None:
    """Record your verdict (True = fake, False = real); None clears it so the heuristic decides again."""
    if is_fake is None:
        conn.execute("DELETE FROM fake_marks WHERE profile_id = ?", (profile_id,))
    else:
        conn.execute("INSERT INTO fake_marks (profile_id, is_fake) VALUES (?, ?) "
                     "ON CONFLICT(profile_id) DO UPDATE SET is_fake = excluded.is_fake, created_at = CURRENT_TIMESTAMP",
                     (profile_id, int(is_fake)))


def fake_marks(conn: sqlite3.Connection) -> dict[int, bool]:
    return {r["profile_id"]: bool(r["is_fake"]) for r in conn.execute("SELECT profile_id, is_fake FROM fake_marks")}


@contextmanager
def session(path: str | None = None) -> Iterator[sqlite3.Connection]:
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _profile(row: sqlite3.Row) -> Profile:
    return Profile(
        id=row["id"],
        source=row["source"],
        external_id=row["external_id"],
        name=row["name"],
        age=row["age"],
        bio=row["bio"],
        extra=json.loads(row["extra"]),
    )


def add_profile(
    conn: sqlite3.Connection,
    source: str,
    photo_paths: list[str],
    external_id: str | None = None,
    name: str | None = None,
    age: int | None = None,
    bio: str | None = None,
    extra: dict | None = None,
) -> int:
    """Insert a profile with its photos. Re-adding the same (source, external_id) returns the existing id."""
    if external_id is not None:
        row = conn.execute(
            "SELECT id FROM profiles WHERE source = ? AND external_id = ?", (source, external_id)
        ).fetchone()
        if row:
            return row["id"]
    cur = conn.execute(
        "INSERT INTO profiles (source, external_id, name, age, bio, extra) VALUES (?, ?, ?, ?, ?, ?)",
        (source, external_id, name, age, bio, json.dumps(extra or {})),
    )
    pid = cur.lastrowid
    conn.executemany(
        "INSERT INTO photos (profile_id, path, position) VALUES (?, ?, ?)",
        [(pid, p, i) for i, p in enumerate(photo_paths)],
    )
    return pid


def find_profile_id(conn: sqlite3.Connection, source: str, external_id: str) -> int | None:
    row = conn.execute(
        "SELECT id FROM profiles WHERE source = ? AND external_id = ?", (source, external_id)
    ).fetchone()
    return row["id"] if row else None


def get_profile(conn: sqlite3.Connection, profile_id: int) -> Profile | None:
    row = conn.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,)).fetchone()
    return _profile(row) if row else None


def photo_paths(conn: sqlite3.Connection, profile_id: int) -> list[str]:
    rows = conn.execute("SELECT path FROM photos WHERE profile_id = ? ORDER BY position", (profile_id,))
    return [r["path"] for r in rows]


def add_rating(conn: sqlite3.Connection, profile_id: int, liked: bool, origin: str = "manual") -> int:
    return conn.execute(
        "INSERT INTO ratings (profile_id, liked, origin) VALUES (?, ?, ?)", (profile_id, int(liked), origin)
    ).lastrowid


def start_session(conn: sqlite3.Connection, source: str, device: str, started_at: float) -> int:
    return conn.execute(
        "INSERT INTO sessions (source, device, started_at) VALUES (?, ?, ?)", (source, device, started_at)
    ).lastrowid


def end_session(conn: sqlite3.Connection, session_id: int, ended_at: float) -> None:
    conn.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (ended_at, session_id))


def add_interaction(
    conn: sqlite3.Connection, session_id: int, source: str, origin: str, decided_at: float, signal: str,
    raw: dict, features: dict, feature_version: int, profile_id: int | None = None,
    external_id: str | None = None, rating_id: int | None = None, liked: bool | None = None,
) -> int:
    return conn.execute(
        "INSERT INTO interactions (session_id, profile_id, external_id, rating_id, source, origin, liked, "
        "decided_at, signal, raw, features, feature_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, profile_id, external_id, rating_id, source, origin, None if liked is None else int(liked),
         decided_at, signal, zlib.compress(json.dumps(raw, separators=(",", ":")).encode()),
         json.dumps(features), feature_version),
    ).lastrowid


def interactions(conn: sqlite3.Connection, origin: str | None = "app") -> list[sqlite3.Row]:
    """Interaction rows (with decoded raw available via `raw_of`), oldest first. origin=None returns all origins."""
    if origin is None:
        return conn.execute("SELECT * FROM interactions ORDER BY decided_at, id").fetchall()
    return conn.execute("SELECT * FROM interactions WHERE origin = ? ORDER BY decided_at, id", (origin,)).fetchall()


def raw_of(row: sqlite3.Row) -> dict:
    return json.loads(zlib.decompress(row["raw"]))


def set_interaction_features(conn: sqlite3.Connection, interaction_id: int, features: dict, version: int) -> None:
    conn.execute(
        "UPDATE interactions SET features = ?, feature_version = ? WHERE id = ?",
        (json.dumps(features), version, interaction_id),
    )


def clear_interactions(conn: sqlite3.Connection) -> int:
    """Erase all behaviour telemetry (sessions and interactions). Profiles and ratings are untouched."""
    n = conn.execute("DELETE FROM interactions").rowcount
    conn.execute("DELETE FROM sessions")
    return n


HUMAN_ORIGINS = ("manual", "app")  # decisions a person made; the only ratings the model may learn from


def latest_ratings(conn: sqlite3.Connection) -> dict[int, bool]:
    """Your most recent human rating per profile (you may change your mind), oldest first.

    Auto-swipes are excluded on purpose: the model must learn from you, never from its own guesses.
    """
    rows = conn.execute(
        "SELECT profile_id, liked FROM ratings WHERE id IN ("
        "  SELECT MAX(id) FROM ratings WHERE origin IN ('manual', 'app') GROUP BY profile_id"
        ") ORDER BY id"
    )
    return {r["profile_id"]: bool(r["liked"]) for r in rows}


def auto_swiped_ids(conn: sqlite3.Connection) -> dict[int, bool]:
    """Profiles the bot has swiped on, with the direction of its latest swipe."""
    rows = conn.execute(
        "SELECT profile_id, liked FROM ratings WHERE id IN ("
        "  SELECT MAX(id) FROM ratings WHERE origin = 'auto' GROUP BY profile_id) ORDER BY id"
    )
    return {r["profile_id"]: bool(r["liked"]) for r in rows}


def auto_swipe_log(conn: sqlite3.Connection, limit: int = 100) -> list[sqlite3.Row]:
    """The bot's latest swipe per profile, newest first: (profile_id, liked, created_at)."""
    return conn.execute(
        "SELECT profile_id, liked, created_at FROM ratings WHERE id IN ("
        "  SELECT MAX(id) FROM ratings WHERE origin = 'auto' GROUP BY profile_id) ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()


def auto_swipes_today(conn: sqlite3.Connection) -> int:
    """How many swipes the bot has made since local midnight (for the daily cap)."""
    return conn.execute(
        "SELECT COUNT(*) FROM ratings WHERE origin = 'auto' "
        "AND date(created_at, 'localtime') = date('now', 'localtime')"
    ).fetchone()[0]


def unrated_profile_ids(conn: sqlite3.Connection) -> list[int]:
    rows = conn.execute(
        "SELECT id FROM profiles WHERE id NOT IN (SELECT profile_id FROM ratings) ORDER BY id"
    )
    return [r["id"] for r in rows]


def clear_ratings(conn: sqlite3.Connection) -> int:
    """Erase your ratings. The bot's swipes are kept: they record what was already sent to the app."""
    return conn.execute("DELETE FROM ratings WHERE origin IN ('manual', 'app')").rowcount


def set_embedding(conn: sqlite3.Connection, photo_id: int, vec: np.ndarray, model: str) -> None:
    conn.execute(
        "UPDATE photos SET embedding = ?, embed_model = ?, embedded_at = CURRENT_TIMESTAMP WHERE id = ?",
        (np.asarray(vec, dtype=np.float32).tobytes(), model, photo_id),
    )


def photos_missing_embeddings(conn: sqlite3.Connection, model: str) -> list[tuple[int, str]]:
    rows = conn.execute(
        "SELECT id, path FROM photos WHERE embedding IS NULL OR embed_model != ?", (model,)
    )
    return [(r["id"], r["path"]) for r in rows]


def embedding_status(conn: sqlite3.Connection, model: str) -> dict:
    """How current the stored photo embeddings are: newest embedding time (UTC, None if unknown), and what is missing."""
    last, embedded = conn.execute(
        "SELECT MAX(embedded_at), COUNT(*) FROM photos WHERE embedding IS NOT NULL AND embed_model = ?", (model,)
    ).fetchone()
    pending = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT profile_id) FROM photos WHERE embedding IS NULL OR embed_model != ?", (model,)
    ).fetchone()
    return {"last_at": last, "embedded_photos": embedded, "pending_photos": pending[0], "pending_profiles": pending[1]}


def count_unembedded_profiles(conn: sqlite3.Connection, model: str) -> int:
    """Profiles with at least one photo that has no embedding from `model` (they are invisible to train/eval/explain)."""
    return conn.execute(
        "SELECT COUNT(DISTINCT profile_id) FROM photos WHERE embedding IS NULL OR embed_model != ?", (model,)
    ).fetchone()[0]


def profile_embeddings(conn: sqlite3.Connection, profile_id: int, model: str) -> np.ndarray:
    """All photo embeddings for a profile as an (n_photos, dim) array."""
    rows = conn.execute(
        "SELECT embedding FROM photos WHERE profile_id = ? AND embed_model = ? AND embedding IS NOT NULL "
        "ORDER BY position",
        (profile_id, model),
    ).fetchall()
    if not rows:
        return np.empty((0, 0), dtype=np.float32)
    return np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])


def all_photo_embeddings(conn: sqlite3.Connection, model: str) -> tuple[list[int], list[str], np.ndarray]:
    """(profile id per photo, photo path per photo, (n_photos, dim) embeddings) for every embedded photo."""
    rows = conn.execute(
        "SELECT profile_id, path, embedding FROM photos WHERE embed_model = ? AND embedding IS NOT NULL "
        "ORDER BY profile_id, position",
        (model,),
    ).fetchall()
    if not rows:
        return [], [], np.empty((0, 0), dtype=np.float32)
    return (
        [r["profile_id"] for r in rows],
        [r["path"] for r in rows],
        np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]),
    )


def undo_last_rating(conn: sqlite3.Connection) -> int | None:
    """Remove your most recent rating made in the UI and return its profile id (None if there is none)."""
    row = conn.execute(
        "SELECT id, profile_id FROM ratings WHERE origin = 'manual' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if not row:
        return None
    conn.execute("DELETE FROM ratings WHERE id = ?", (row["id"],))
    return row["profile_id"]


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


# Keys of `extra` whose strings count as profile text (for embeddings and keyword filters).
TEXT_EXTRA_KEYS = ("prompts", "interests", "descriptors")


def profile_text_parts(profile: Profile) -> list[str]:
    """The bio, then each prompt answer / interest / descriptor from `extra`, as separate strings.

    Kept separate (not joined) so each is embedded on its own: CLIP truncates at 77 tokens, which a
    prompt-heavy profile (Hinge) would otherwise blow through."""
    parts = [profile.bio or ""] + [s for k in TEXT_EXTRA_KEYS for s in _strings(profile.extra.get(k))]
    return [p.strip() for p in parts if p.strip()]


def profile_text(profile: Profile) -> str:
    """All of the profile's text as one string ('' if none); used for keyword filters."""
    return " ".join(profile_text_parts(profile))


# Bump when the stored text vector's layout changes; it is part of the stored model key, so profiles
# embedded under an older layout are re-embedded from their stored text automatically.
TEXT_LAYOUT = "lines-v1"  # per-line CLIP embeddings pooled to [mean, max]


def _text_key(model: str) -> str:
    return f"{model}|{TEXT_LAYOUT}"


def set_text_embedding(conn: sqlite3.Connection, profile_id: int, vec: np.ndarray, model: str) -> None:
    conn.execute(
        "UPDATE profiles SET text_embedding = ?, text_embed_model = ? WHERE id = ?",
        (np.asarray(vec, dtype=np.float32).tobytes(), _text_key(model), profile_id),
    )


def profiles_missing_text_embeddings(conn: sqlite3.Connection, model: str) -> list[tuple[int, list[str]]]:
    """(profile_id, text parts) for profiles that have text but no up-to-date embedding from `model`."""
    out = []
    for r in conn.execute("SELECT * FROM profiles WHERE text_embedding IS NULL OR text_embed_model != ?", (_text_key(model),)):
        parts = profile_text_parts(_profile(r))
        if parts:
            out.append((r["id"], parts))
    return out


def text_embedding(conn: sqlite3.Connection, profile_id: int, model: str) -> np.ndarray | None:
    row = conn.execute(
        "SELECT text_embedding FROM profiles WHERE id = ? AND text_embed_model = ? AND text_embedding IS NOT NULL",
        (profile_id, _text_key(model)),
    ).fetchone()
    return None if row is None else np.frombuffer(row["text_embedding"], dtype=np.float32)


# --- faces ---------------------------------------------------------------------------------------------


def photos_missing_face_scan(conn: sqlite3.Connection, detector: str) -> list[tuple[int, str]]:
    rows = conn.execute(
        "SELECT p.id, p.path FROM photos p LEFT JOIN face_scans s ON s.photo_id = p.id "
        "WHERE s.photo_id IS NULL OR s.detector != ? ORDER BY p.id", (detector,))
    return [(r["id"], r["path"]) for r in rows]


def save_face_scan(conn: sqlite3.Connection, photo_id: int, detector: str, img_size: tuple[int, int], faces: list[dict]) -> None:
    """Replace what is stored for one photo. Each face: bbox, landmarks (478, 3), blendshapes, transform."""
    conn.execute("DELETE FROM faces WHERE photo_id = ?", (photo_id,))
    for i, f in enumerate(faces):
        conn.execute(
            "INSERT INTO faces (photo_id, idx, bbox, landmarks, blendshapes, transform) VALUES (?, ?, ?, ?, ?, ?)",
            (photo_id, i, json.dumps(f["bbox"]), np.asarray(f["landmarks"], dtype=np.float32).tobytes(),
             json.dumps(f.get("blendshapes", {})), json.dumps(f["transform"]) if f.get("transform") is not None else None))
    conn.execute(
        "INSERT INTO face_scans (photo_id, detector, n_faces, img_w, img_h) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(photo_id) DO UPDATE SET detector = excluded.detector, n_faces = excluded.n_faces, "
        "img_w = excluded.img_w, img_h = excluded.img_h, scanned_at = CURRENT_TIMESTAMP",
        (photo_id, detector, len(faces), img_size[0], img_size[1]))


def face_status(conn: sqlite3.Connection, detector: str) -> dict:
    scanned, with_face = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(n_faces > 0), 0) FROM face_scans WHERE detector = ?", (detector,)).fetchone()
    total = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
    return {"photos": total, "scanned": scanned, "with_face": with_face, "pending": total - scanned}


def faces_missing_crop_embeddings(conn: sqlite3.Connection, model: str) -> list[sqlite3.Row]:
    """Faces (with their photo path and scan size) that have no crop embedding from `model` yet."""
    return conn.execute(
        "SELECT f.id, f.bbox, f.landmarks, p.path, s.img_w, s.img_h FROM faces f "
        "JOIN photos p ON p.id = f.photo_id JOIN face_scans s ON s.photo_id = f.photo_id "
        "WHERE f.crop_embedding IS NULL OR f.crop_embed_model != ? ORDER BY f.id", (model,)).fetchall()


def set_face_crop_embedding(conn: sqlite3.Connection, face_id: int, vec: np.ndarray, model: str) -> None:
    conn.execute("UPDATE faces SET crop_embedding = ?, crop_embed_model = ? WHERE id = ?",
                 (np.asarray(vec, dtype=np.float32).tobytes(), model, face_id))


def faces_for_photos(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Every stored face with its profile, photo position and image size, oldest first."""
    return conn.execute(
        "SELECT f.id, f.photo_id, f.idx, f.bbox, f.landmarks, f.blendshapes, f.crop_embedding, f.crop_embed_model, "
        "p.profile_id, p.position, s.img_w, s.img_h FROM faces f JOIN photos p ON p.id = f.photo_id "
        "JOIN face_scans s ON s.photo_id = f.photo_id ORDER BY p.profile_id, p.position, f.idx").fetchall()
