"""Face-only taste models, separate from the full-photo model in model.py.

The full-photo model sees the whole picture (body, clothes, background) and the face is a small part of that. These two
look at the face alone, so you can see how much of your taste is the face and which facial traits carry it:

* **embedding model**: logistic regression on the average CLIP embedding of the profile's face crops. Opaque but
  usually the strongest face signal: it can learn "that kind of face" without naming it.
* **trait model**: logistic regression on the named measurements (jaw width, brow height, lip fullness, ...), the
  dimorphism composite and the soft CLIP traits. Weaker, but each coefficient says which way a trait pulls, so it is
  what explains *why* a face does or does not work for you.

Same rules as everywhere: only your own ratings train anything (`db.latest_ratings`), profiles that trip a hard filter
are left out, and nothing here changes the full-photo model or any swiping.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

from datebot import config, db, face_metrics as fm, face_traits, filters as hard_filters, model

FACE_MODEL_VERSION = 1
MIN_PER_CLASS = model.MIN_PER_CLASS
TRAIT_NAMES = [m.key for m in fm.METRICS] + [face_traits.COMPOSITE_KEY] + face_traits.SOFT_KEYS
TITLES = {**{m.key: m.title for m in fm.METRICS}, face_traits.COMPOSITE_KEY: face_traits.COMPOSITE_TITLE,
          **{a[0]: a[1] for a in face_traits.SOFT_AXES}}
WORDS = {**{m.key: (m.low, m.high) for m in fm.METRICS}, face_traits.COMPOSITE_KEY: ("masculine", "feminine"),
         **{a[0]: (a[2], a[3]) for a in face_traits.SOFT_AXES}}


def make_embedding_clf() -> LogisticRegression:
    return LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000)


def make_trait_clf():
    return make_pipeline(SimpleImputer(strategy="mean", keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


def trait_vector(f: face_traits.ProfileFace, composite: float | None) -> np.ndarray:
    """One value per entry of TRAIT_NAMES (NaN where unmeasurable: the imputer fills in the average)."""
    vals = {**f.metrics, **f.soft}
    if composite is not None:
        vals[face_traits.COMPOSITE_KEY] = composite
    return np.array([vals.get(k, np.nan) for k in TRAIT_NAMES], dtype=np.float64)


def features(faces: dict[int, face_traits.ProfileFace]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """({profile: face-crop average}, {profile: trait vector}) for the profiles that have them."""
    comp = face_traits.dimorphism(faces)
    crops = {pid: f.crop for pid, f in faces.items() if f.crop is not None}
    traits = {pid: trait_vector(f, comp.get(pid)) for pid, f in faces.items()}
    return crops, traits


@dataclass
class FaceTrained:
    emb_clf: LogisticRegression
    trait_clf: object
    n_samples: int
    n_likes: int
    cv_auc: dict
    trained_at: str
    version: int = FACE_MODEL_VERSION

    def trait_effects(self) -> list[dict]:
        """Standardised coefficient per trait, biggest pull first. Positive = the 'high' word raises your like odds."""
        coef = self.trait_clf[-1].coef_[0]
        rows = [{"key": k, "title": TITLES[k], "low": WORDS[k][0], "high": WORDS[k][1], "coef": float(c)}
                for k, c in zip(TRAIT_NAMES, coef)]
        return sorted(rows, key=lambda r: -abs(r["coef"]))


def _path(name: str):
    return config.models_dir() / f"face-{name}.joblib"


def rated_face_data(conn: sqlite3.Connection, faces=None):
    """(ids, crop matrix, trait matrix, labels) for rated profiles (hard-filtered ones left out) with face features."""
    faces = face_traits.profile_faces(conn) if faces is None else faces
    crops, traits = features(faces)
    f = hard_filters.load()
    ids, C, T, y = [], [], [], []
    for pid, liked in db.latest_ratings(conn).items():
        if pid not in crops:
            continue
        if not f.is_empty() and hard_filters.check(db.get_profile(conn, pid), f) is not None:
            continue
        ids.append(pid); C.append(crops[pid]); T.append(traits[pid]); y.append(int(liked))
    return ids, np.array(C), np.array(T), np.array(y)


def _check(y: np.ndarray) -> None:
    likes = int(y.sum())
    if min(likes, len(y) - likes) < MIN_PER_CLASS:
        raise ValueError(f"Need at least {MIN_PER_CLASS} likes and {MIN_PER_CLASS} passes with a measurable face "
                         f"(have {likes} likes, {len(y) - likes} passes). Run: datebot faces")


def train(conn: sqlite3.Connection, name: str = "default") -> FaceTrained:
    _, C, T, y = rated_face_data(conn)
    _check(y)
    folds = min(5, int(y.sum()), len(y) - int(y.sum()))
    cv = {}
    if folds >= 2:
        skf = StratifiedKFold(folds, shuffle=True, random_state=0)
        cv = {"embedding": float(cross_val_score(make_embedding_clf(), C, y, cv=skf, scoring="roc_auc").mean()),
              "traits": float(cross_val_score(make_trait_clf(), T, y, cv=skf, scoring="roc_auc").mean())}
    trained = FaceTrained(make_embedding_clf().fit(C, y), make_trait_clf().fit(T, y), len(y), int(y.sum()), cv,
                          datetime.now(timezone.utc).isoformat())
    joblib.dump(trained, _path(name))
    return trained


def load(name: str = "default") -> FaceTrained | None:
    path = _path(name)
    if not path.exists():
        return None
    trained = joblib.load(path)
    return trained if getattr(trained, "version", 0) == FACE_MODEL_VERSION else None


def reset(name: str = "default") -> bool:
    path = _path(name)
    if path.exists():
        path.unlink()
        return True
    return False


def scores(trained: FaceTrained, faces: dict[int, face_traits.ProfileFace]) -> dict[int, dict[str, float]]:
    """{profile: {'embedding': 0-100, 'traits': 0-100}} (a key is missing when that input is missing)."""
    crops, traits = features(faces)
    out: dict[int, dict[str, float]] = {pid: {} for pid in faces}
    if crops:
        ids = list(crops)
        p = trained.emb_clf.predict_proba(np.array([crops[i] for i in ids]))[:, 1]
        for i, v in zip(ids, p):
            out[i]["embedding"] = float(v * 100)
    ids = list(traits)
    if ids:
        p = trained.trait_clf.predict_proba(np.array([traits[i] for i in ids]))[:, 1]
        for i, v in zip(ids, p):
            out[i]["traits"] = float(v * 100)
    return {k: v for k, v in out.items() if v}


def compare(conn: sqlite3.Connection, faces=None, repeats: int = 3) -> dict:
    """Cross-validated AUC of: the full-photo model, the face-crop model, the trait model, and photos + face combined,
    all on the same rated profiles (those with a measurable face), so the numbers are comparable."""
    from datebot import embed, evaluate

    ids, C, T, y = rated_face_data(conn, faces)
    _check(y)
    all_ids, X_all, y_all = model.training_data(conn, embed.EMBED_ID)
    row = {pid: i for i, pid in enumerate(all_ids)}
    keep = [k for k, pid in enumerate(ids) if pid in row]
    ids, C, T, y = [ids[k] for k in keep], C[keep], T[keep], y[keep]
    X = X_all[[row[p] for p in ids]]
    _check(y)
    photo = evaluate.oof_scores(X, y, repeats=repeats)
    emb = evaluate.oof_scores(C, y, repeats=repeats, clf=make_embedding_clf())
    tr = evaluate.oof_scores(T, y, repeats=repeats, clf=make_trait_clf())
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    both = 1 / (1 + np.exp(-(logit(photo) + logit(emb)) / 2))
    return {"n": len(y), "likes": int(y.sum()),
            "auc": {"full photos": evaluate.safe_auc(y, photo), "face crops": evaluate.safe_auc(y, emb),
                    "face traits": evaluate.safe_auc(y, tr), "photos + face crops (averaged)": evaluate.safe_auc(y, both)}}
