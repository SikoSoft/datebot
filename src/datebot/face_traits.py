"""Per-profile face traits: measured geometry (face_metrics.py) plus CLIP "soft" traits on face crops.

For each profile the usable faces (largest face per photo, big enough, mostly frontal) are combined into one value per
measurement by a weighted median, where a face's weight is how frontal and neutral it is. Two kinds of trait come out:

* **measured**: jaw width, brow height, lip fullness, eye spacing, ... plus a *dimorphism composite* (a weighted sum of
  the z-scored measurements, signs taken from the sexual-dimorphism literature, see `face_metrics.FEMININITY_WEIGHTS`);
* **soft**: things geometry cannot see (rugged vs smooth, brow thickness, skin clarity, baby-faced, ...) as CLIP
  zero-shot axes on the face crop. Each axis is the difference between the similarity to a "high" and a "low" caption,
  standardised across all faces you have.

For the insights and ideal pages every trait is cut into five bands (quintiles across your profiles, e.g. very narrow /
narrow / average / wide / very wide) so it reads like the other visual attributes: the like rate per band is what tells
you which way your taste runs. Everything is a noisy estimate from casual photos; compare many profiles, not one.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Callable

import numpy as np

from datebot import attributes, config, db, face, face_metrics as fm

MIN_FACE_FRAC = 0.12  # a face narrower than this share of the image is too small to measure
MIN_TOTAL_WEIGHT = 0.4  # a profile needs this much summed face weight for a measurement to count
MIN_REFERENCE_FACES = 40
COMPOSITE_MIN_METRICS = 8
REFERENCE_FILE = "reference-v1.npy"
BAND_NAMES = 5

# --- soft traits: (key, title, low word, high word, caption for "high", caption for "low") ---------------------
SOFT_AXES = [
    ("soft_feminine", "Feminine vs rugged face (CLIP)", "rugged", "feminine",
     "a close-up portrait of a woman with delicate soft feminine facial features",
     "a close-up portrait of a woman with strong rugged masculine facial features"),
    ("soft_rough", "Rough vs smooth look (CLIP)", "rough", "smooth",
     "a close-up portrait of a woman with a smooth, soft, delicate face",
     "a close-up portrait of a woman with a rough, weathered, hard face"),
    ("soft_angular", "Angular vs rounded features (CLIP)", "angular", "rounded",
     "a close-up portrait of a woman with soft rounded facial features and full cheeks",
     "a close-up portrait of a woman with sharp angular facial features and sculpted cheekbones"),
    ("soft_brows", "Brow thickness (CLIP)", "thin", "thick",
     "a close-up portrait of a woman with thick bold dark eyebrows",
     "a close-up portrait of a woman with thin sparse light eyebrows"),
    ("soft_lips", "Lip fullness (CLIP)", "thin", "full",
     "a close-up portrait of a woman with full plump lips",
     "a close-up portrait of a woman with thin lips"),
    ("soft_eyes", "Eye size (CLIP)", "small", "big",
     "a close-up portrait of a woman with big wide round eyes",
     "a close-up portrait of a woman with small narrow eyes"),
    ("soft_babyface", "Baby-faced vs mature (CLIP)", "mature", "baby-faced",
     "a close-up portrait of a woman with a youthful baby face, round and innocent",
     "a close-up portrait of a mature woman with a defined, grown-up face"),
    ("soft_chin", "Chin and jawline (CLIP)", "soft", "strong",
     "a close-up portrait of a woman with a strong defined jawline and prominent chin",
     "a close-up portrait of a woman with a soft small receding chin"),
    ("soft_nose", "Nose size (CLIP)", "small", "large",
     "a close-up portrait of a woman with a large prominent nose",
     "a close-up portrait of a woman with a small cute button nose"),
    ("soft_skin", "Skin clarity (CLIP)", "blemished", "clear",
     "a close-up portrait of a woman with clear flawless smooth skin",
     "a close-up portrait of a woman with blemished, spotty, uneven skin"),
    ("soft_warmth", "Warm vs cold look (CLIP)", "cold", "warm",
     "a close-up portrait of a woman with a warm, friendly, kind face",
     "a close-up portrait of a woman with a cold, aloof, stern face"),
]
CLEAR_PROMPTS = ("a clear unobstructed close-up portrait of a face", "a face wearing dark sunglasses, a mask or covered by a hand")
SOFT_KEYS = [a[0] for a in SOFT_AXES]
LOGIT = 100.0


def _prompts() -> list[str]:
    seen: dict[str, None] = {}
    for _, _, _, _, hi, lo in SOFT_AXES:
        seen[hi] = seen[lo] = None
    seen.update(dict.fromkeys(CLEAR_PROMPTS))
    return list(seen)


def prompt_embeddings(embed_texts: Callable[[list[str]], np.ndarray], embed_id: str, cache_dir=None) -> dict[str, np.ndarray]:
    prompts = _prompts()
    key = hashlib.sha1("\n".join([embed_id, *prompts]).encode()).hexdigest()[:16]
    cache_dir = cache_dir or config.data_dir() / "cache"
    path = cache_dir / f"face-prompts-{key}.npy"
    if path.exists():
        vecs = np.load(path)
    else:
        vecs = embed_texts(prompts)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
    return dict(zip(prompts, vecs))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def soft_scores(crops: np.ndarray, pe: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """({axis: z-score per crop}, P(face is clearly visible) per crop). A higher z means more of the "high" word."""
    out = {}
    for key, _, _, _, hi, lo in SOFT_AXES:
        raw = LOGIT * crops @ (_unit(pe[hi]) - _unit(pe[lo]))
        out[key] = (raw - raw.mean()) / (raw.std() + 1e-9)
    clear, blocked = (_unit(pe[p]) for p in CLEAR_PROMPTS)
    logits = LOGIT * np.stack([crops @ clear, crops @ blocked], axis=1)
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return out, (e / e.sum(axis=1, keepdims=True))[:, 0]


# --- reference pose ---------------------------------------------------------------------------------------


def _usable_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    out = []
    for r in db.faces_for_photos(conn):
        if r["idx"] != 0:
            continue
        x0, _, x1, _ = json.loads(r["bbox"])
        if (x1 - x0) / r["img_w"] >= MIN_FACE_FRAC:
            out.append(r)
    return out


def _landmarks(r: sqlite3.Row) -> np.ndarray:
    return np.frombuffer(r["landmarks"], dtype=np.float32).reshape(-1, 3)


def reference(conn: sqlite3.Connection, rebuild: bool = False) -> np.ndarray | None:
    """The frontal reference shape, built once from your faces and then frozen on disk so measurements stay stable as
    you collect more profiles. None until there are enough faces."""
    path = config.models_dir() / "face" / REFERENCE_FILE
    if path.exists() and not rebuild:
        return np.load(path)
    rows = _usable_rows(conn)
    if len(rows) < MIN_REFERENCE_FACES:
        return None
    ref = fm.build_reference([fm.to_pixels(_landmarks(r), r["img_w"], r["img_h"]) for r in rows])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, ref)
    return ref


# --- profile aggregation ----------------------------------------------------------------------------------


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, cum[-1] / 2)])


@dataclass
class ProfileFace:
    profile_id: int
    n_faces: int  # faces that contributed
    quality: float  # summed pose weight: how much frontal evidence there is
    metrics: dict[str, float]
    soft: dict[str, float]
    crop: np.ndarray | None = None  # unit-length weighted mean of the face-crop CLIP embeddings


def profile_faces(conn: sqlite3.Connection, embed_texts: Callable | None = None) -> dict[int, ProfileFace]:
    """Combined face traits for every profile that has usable faces ({} until the reference exists)."""
    ref = reference(conn)
    if ref is None:
        return {}
    from datebot import embed

    rows = _usable_rows(conn)
    key = face.crop_model_key(embed.EMBED_ID)
    readings = [fm.analyse(_landmarks(r), json.loads(r["blendshapes"]), r["img_w"], r["img_h"], ref) for r in rows]
    have_crop = [i for i, r in enumerate(rows) if r["crop_embedding"] is not None and r["crop_embed_model"] == key]
    soft: dict[str, np.ndarray] = {k: np.full(len(rows), np.nan) for k in SOFT_KEYS}
    clear = np.ones(len(rows))
    if have_crop:
        if embed_texts is None:
            embed_texts = embed.embed_texts
        crops = np.stack([np.frombuffer(rows[i]["crop_embedding"], dtype=np.float32) for i in have_crop])
        z, p_clear = soft_scores(crops, prompt_embeddings(embed_texts, embed.EMBED_ID))
        for k in SOFT_KEYS:
            soft[k][have_crop] = z[k]
        clear[have_crop] = p_clear
    by_profile: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        by_profile.setdefault(r["profile_id"], []).append(i)
    result = {}
    for pid, idxs in by_profile.items():
        metrics = {}
        for m in fm.METRICS:
            w = np.array([readings[i].weight(m.key) * clear[i] for i in idxs])
            if w.sum() >= MIN_TOTAL_WEIGHT:
                metrics[m.key] = weighted_median(np.array([readings[i].metrics[m.key] for i in idxs]), w)
        if not metrics:
            continue
        w_pose = np.array([readings[i].pose_weight * clear[i] for i in idxs])
        soft_p = {}
        for k in SOFT_KEYS:
            vals = soft[k][idxs]
            ok = ~np.isnan(vals) & (w_pose > 0)
            if ok.any():
                soft_p[k] = float(np.average(vals[ok], weights=w_pose[ok]))
        crop_mean = None
        if have_crop:
            ok = [(i, w) for i, w in zip(idxs, w_pose) if w > 0 and rows[i]["crop_embedding"] is not None and rows[i]["crop_embed_model"] == key]
            if ok:
                vecs = np.stack([np.frombuffer(rows[i]["crop_embedding"], dtype=np.float32) for i, _ in ok])
                crop_mean = _unit(np.average(vecs, axis=0, weights=[w for _, w in ok])).astype(np.float32)
        result[pid] = ProfileFace(pid, int((w_pose > 0).sum()), float(w_pose.sum()), metrics, soft_p, crop_mean)
    return result


# --- composite, bands and labels --------------------------------------------------------------------------


def dimorphism(faces: dict[int, ProfileFace]) -> dict[int, float]:
    """Composite per profile: positive = more feminine-typical proportions *relative to the profiles you have seen*."""
    stats = {}
    for k in fm.FEMININITY_WEIGHTS:
        vals = np.array([f.metrics[k] for f in faces.values() if k in f.metrics])
        if len(vals) >= 10 and vals.std() > 0:
            stats[k] = (vals.mean(), vals.std())
    out = {}
    for pid, f in faces.items():
        parts = [(fm.FEMININITY_WEIGHTS[k], (f.metrics[k] - stats[k][0]) / stats[k][1]) for k in stats if k in f.metrics and fm.FEMININITY_WEIGHTS[k]]
        if len(parts) >= COMPOSITE_MIN_METRICS:
            out[pid] = sum(w * z for w, z in parts) / sum(abs(w) for w, _ in parts)
    return out


def band_names(low: str, high: str) -> list[str]:
    return [f"very {low}", low, "average", high, f"very {high}"]


def bands(values: dict[int, float], low: str, high: str) -> dict[int, str]:
    """Quintile band per profile across the profiles given."""
    if len(values) < 10:
        return {}
    names = band_names(low, high)
    arr = np.array(list(values.values()))
    cuts = np.quantile(arr, [0.1, 0.35, 0.65, 0.9])  # 10% / 25% / 30% / 25% / 10%: the extremes stay meaningful
    return {pid: names[int(np.searchsorted(cuts, v))] for pid, v in values.items()}


COMPOSITE_KEY = "face_dimorphism"
COMPOSITE_TITLE = "Face structure (measured composite)"
COMPOSITE_NOTE = ("Weighted sum of the measured proportions that differ between women's and men's faces (jaw, brow height, "
                  "eye size, lip fullness, nose width, ...), relative to the profiles you have seen. Not a judgement of attractiveness.")
NOTE = "Estimated from the face in casual photos: directional only. Smiles, angles and filters add noise."

GROUPS: list[attributes.Group] = (
    [attributes.Group(COMPOSITE_KEY, COMPOSITE_TITLE, "Face", {n: () for n in band_names("masculine", "feminine")}, note=COMPOSITE_NOTE)]
    + [attributes.Group(f"face_{m.key}", m.title, "Face", {n: () for n in band_names(m.low, m.high)},
                        note=(m.note + " " if m.note else "") + NOTE) for m in fm.METRICS]
    + [attributes.Group(k, title, "Face (CLIP)", {n: () for n in band_names(low, high)}, note=NOTE)
       for k, title, low, high, _, _ in SOFT_AXES]
)
GROUP_KEYS = {g.key for g in GROUPS}


def labels(conn: sqlite3.Connection, faces: dict[int, ProfileFace] | None = None) -> dict[int, dict[str, str | None]]:
    """{profile id: {trait key: band}} for the insights/ideal pages (profiles without a measurable face are absent)."""
    faces = profile_faces(conn) if faces is None else faces
    out: dict[int, dict[str, str | None]] = {pid: {} for pid in faces}
    comp = dimorphism(faces)
    for pid, band in bands(comp, "masculine", "feminine").items():
        out[pid][COMPOSITE_KEY] = band
    for m in fm.METRICS:
        for pid, band in bands({p: f.metrics[m.key] for p, f in faces.items() if m.key in f.metrics}, m.low, m.high).items():
            out[pid][f"face_{m.key}"] = band
    for k, _, low, high, _, _ in SOFT_AXES:
        for pid, band in bands({p: f.soft[k] for p, f in faces.items() if k in f.soft}, low, high).items():
            out[pid][k] = band
    return {pid: v for pid, v in out.items() if v}
