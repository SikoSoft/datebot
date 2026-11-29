from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedKFold, cross_val_score

from datebot import config, db, face_crops, filters as hard_filters

MIN_PER_CLASS = 3  # need at least this many likes and passes to train
FACE_MIN_PER_CLASS = 10  # the face-crop part is only trained (and blended in) with at least this many of each answer
FEATURE_VERSION = 4  # bump when featurize() changes; older saved models are ignored and must be retrained


def featurize(embeddings: np.ndarray, text_embedding: np.ndarray | None = None) -> np.ndarray:
    """Collapse a profile into one feature vector:
    [photo mean, photo max, lead photo, text mean, text max, has_text].

    Mean captures the overall look; max keeps standout photos from being averaged away; the lead
    (first) photo gets its own block so the model can learn how much the photo you see first matters
    versus the rest. `text_embedding` is the stored [mean, max] of the profile's text lines. The text
    blocks are zeros (with has_text = 0) when there is no text, so photo-only profiles still work.
    """
    if embeddings.size == 0:
        raise ValueError("profile has no embeddings")
    dim = embeddings.shape[1]
    if text_embedding is None:
        text, has_text = np.zeros(2 * dim, dtype=np.float32), 0.0
    else:
        text, has_text = np.asarray(text_embedding, dtype=np.float32), 1.0
        if text.shape != (2 * dim,):
            raise ValueError(f"text embedding has {text.shape} values, expected {2 * dim}")
    return np.concatenate([embeddings.mean(axis=0), embeddings.max(axis=0), embeddings[0], text, [has_text]]).astype(np.float32)


class PhotoAverageLR(ClassifierMixin, BaseEstimator):
    """Logistic regression on the L2-normalised mean photo embedding only.

    Measured with cross-validation: the extra blocks of `featurize` (best photo, lead photo, text) did not
    improve AUC (text alone is ~0.58), so the classifier ignores them. They stay in the feature vector so
    `datebot eval` can keep comparing photos with text, and so nothing stored is thrown away.
    """

    def __init__(self, C: float = 4.0):
        self.C = C

    def _photo_average(self, X: np.ndarray) -> np.ndarray:
        d = (X.shape[1] - 1) // 5  # featurize layout: 5 blocks of `d` plus the has_text flag
        return normalize(X[:, :d])

    def fit(self, X, y):
        self.lr_ = LogisticRegression(C=self.C, class_weight="balanced", max_iter=3000).fit(self._photo_average(X), y)
        self.classes_ = self.lr_.classes_
        return self

    def decision_function(self, X):
        return self.lr_.decision_function(self._photo_average(X))

    def predict_proba(self, X):
        return self.lr_.predict_proba(self._photo_average(X))

    def predict(self, X):
        return self.lr_.predict(self._photo_average(X))


def make_face_classifier() -> LogisticRegression:
    """Classifier on a profile's face-crop vector. It is blended with the photo model, never used on its own.

    Measured with `datebot face-eval`: photos + face crops averaged beat full photos by about +0.02 AUC on the
    profiles that have a measurable face (paired bootstrap 95% interval +0.008 to +0.033)."""
    return LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend_probability(p_photo, p_face):
    """Equal-weight average of the two models in log-odds. Works on numbers and on arrays."""
    return 1 / (1 + np.exp(-(_logit(p_photo) + _logit(p_face)) / 2))


@dataclass
class Trained:
    clf: PhotoAverageLR
    embed_model: str
    n_samples: int
    n_likes: int
    cv_accuracy: float | None
    trained_at: str
    feature_version: int = FEATURE_VERSION
    # Face-crop half of the blend; None when the model was trained before it existed or there were too few faces.
    face_clf: LogisticRegression | None = None
    face_n: int = 0  # rated profiles with a measurable face that it learned from


def _path(name: str) -> Path:
    return config.models_dir() / f"{name}.joblib"


def training_data(conn: sqlite3.Connection, embed_model: str) -> tuple[list[int], np.ndarray, np.ndarray]:
    """(profile ids, features, labels) for every rated profile that has embeddings, oldest rating first.

    Profiles that trip a hard deal-breaker are left out (not deleted): a pass caused by a rule says
    nothing about how attractive they are, so it must not teach the model your type."""
    ids, X, y = [], [], []
    f = hard_filters.load()
    for pid, liked in db.latest_ratings(conn).items():
        if not f.is_empty() and hard_filters.check(db.get_profile(conn, pid), f) is not None:
            continue
        emb = db.profile_embeddings(conn, pid, embed_model)
        if emb.size == 0:
            continue
        ids.append(pid)
        X.append(featurize(emb, db.text_embedding(conn, pid, embed_model)))
        y.append(int(liked))
    if not X:
        return [], np.empty((0, 0)), np.empty((0,), dtype=int)
    return ids, np.stack(X), np.array(y)


def training_set(conn: sqlite3.Connection, embed_model: str) -> tuple[np.ndarray, np.ndarray]:
    _, X, y = training_data(conn, embed_model)
    return X, y


def face_data(conn: sqlite3.Connection, ids: list[int], y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row positions, face-crop matrix, labels) for those of `ids` that have a measurable face.

    Rated profiles with no usable face are simply absent: they still train and are scored by the photo model."""
    crops = face_crops.crop_vectors(conn, fresh=True)
    rows = np.array([i for i, pid in enumerate(ids) if pid in crops], dtype=int)
    if len(rows) == 0:
        return rows, np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=int)
    return rows, np.stack([crops[ids[i]] for i in rows]), y[rows]


def enough_faces(y_face: np.ndarray) -> bool:
    likes = int(y_face.sum())
    return min(likes, len(y_face) - likes) >= FACE_MIN_PER_CLASS


def make_classifier() -> PhotoAverageLR:
    """The classifier used for training and for evaluation, so both measure the same thing."""
    return PhotoAverageLR()


def train(conn: sqlite3.Connection, embed_model: str, name: str = "default") -> Trained:
    ids, X, y = training_data(conn, embed_model)
    likes = int(y.sum())
    passes = len(y) - likes
    if min(likes, passes) < MIN_PER_CLASS:
        raise ValueError(
            f"Need at least {MIN_PER_CLASS} likes and {MIN_PER_CLASS} passes with embeddings "
            f"(have {likes} likes, {passes} passes)."
        )
    clf = make_classifier()
    cv = None
    folds = min(5, likes, passes)
    if folds >= 2:
        cv = float(cross_val_score(clf, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0)).mean())
    clf.fit(X, y)
    _, C, y_face = face_data(conn, ids, y)
    face_clf = make_face_classifier().fit(C, y_face) if enough_faces(y_face) else None
    trained = Trained(clf, embed_model, len(y), likes, cv, datetime.now(timezone.utc).isoformat(),
                      face_clf=face_clf, face_n=len(y_face) if face_clf is not None else 0)
    joblib.dump(trained, _path(name))
    return trained


def load(name: str = "default") -> Trained | None:
    path = _path(name)
    if not path.exists():
        return None
    trained = joblib.load(path)
    return trained if getattr(trained, "feature_version", 1) == FEATURE_VERSION else None  # stale: retrain


def reset(name: str = "default") -> bool:
    """Forget a trained model. Ratings are kept; retrain any time."""
    path = _path(name)
    if path.exists():
        path.unlink()
        return True
    return False


def list_models() -> list[str]:
    return sorted(p.stem for p in config.models_dir().glob("*.joblib"))


def ratings_behind(conn: sqlite3.Connection, trained: Trained | None) -> int | None:
    """How many profiles you have rated (or re-rated) since the model was trained; None when there is no model.

    Counts profiles whose latest human rating is newer than `trained_at`, whether or not the hard filters would
    keep them out of the next training run (the filtered ones are a small overcount, never a miss)."""
    if trained is None:
        return None
    since = datetime.fromisoformat(trained.trained_at).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    marks = ",".join("?" * len(db.HUMAN_ORIGINS))
    return conn.execute(
        f"SELECT COUNT(DISTINCT profile_id) FROM ratings WHERE origin IN ({marks}) AND created_at > ?",
        (*db.HUMAN_ORIGINS, since)).fetchone()[0]


def _uses_face(trained: Trained, face_crop: np.ndarray | None) -> bool:
    """The face half only counts for profiles with a measurable face, and only when the model has one
    (models saved before the blend existed have none, and score exactly as they always did)."""
    return face_crop is not None and getattr(trained, "face_clf", None) is not None


def score(trained: Trained, embeddings: np.ndarray, text_embedding: np.ndarray | None = None,
          face_crop: np.ndarray | None = None) -> float:
    """Score a profile 0-100 (probability you'd like them).

    Blends the photo model with the face-crop model when `face_crop` (the profile's face-crop vector) is given and
    the model has a face part; otherwise it is the photo model alone."""
    p = trained.clf.predict_proba(featurize(embeddings, text_embedding).reshape(1, -1))[0, 1]
    if _uses_face(trained, face_crop):
        p = blend_probability(p, trained.face_clf.predict_proba(np.asarray(face_crop).reshape(1, -1))[0, 1])
    return float(p * 100)


def score_profile(conn: sqlite3.Connection, trained: Trained, profile_id: int) -> float | None:
    emb = db.profile_embeddings(conn, profile_id, trained.embed_model)
    if emb.size == 0:
        return None
    face_crop = face_crops.crop_vectors(conn).get(profile_id) if getattr(trained, "face_clf", None) is not None else None
    return score(trained, emb, db.text_embedding(conn, profile_id, trained.embed_model), face_crop)


BLOCKS = ["photo average"]
FACE_BLOCK = "face crops"  # added to the explanation for profiles scored with the face part


def explain_blocks(trained: Trained, embeddings: np.ndarray, text_embedding: np.ndarray | None = None,
                   face_crop: np.ndarray | None = None) -> dict:
    """Why a profile got its score. Each model is linear in its input, and the blend averages their log-odds, so the
    score's log-odds are exactly the (averaged) intercepts plus one contribution per input."""
    x = trained.clf._photo_average(featurize(embeddings, text_embedding).reshape(1, -1))[0]
    w, intercept = trained.clf.lr_.coef_[0], float(trained.clf.lr_.intercept_[0])
    if not _uses_face(trained, face_crop):
        return {"intercept": intercept, "factors": [{"name": BLOCKS[0], "logit": float(w @ x)}]}
    f = trained.face_clf
    xf = np.asarray(face_crop, dtype=np.float64)
    return {"intercept": (intercept + float(f.intercept_[0])) / 2,
            "factors": [{"name": BLOCKS[0], "logit": float(w @ x) / 2},
                        {"name": FACE_BLOCK, "logit": float(f.coef_[0] @ xf) / 2}]}


def most_uncertain(
    conn: sqlite3.Connection, trained: Trained, limit: int = 10, candidates: list[int] | None = None
) -> list[tuple[int, float]]:
    """Profiles whose score is closest to 50, i.e. the most informative to rate next.

    `candidates` restricts the pool (e.g. to profiles passing the hard filters); default is all unrated.
    """
    scored = []
    for pid in db.unrated_profile_ids(conn) if candidates is None else candidates:
        s = score_profile(conn, trained, pid)
        if s is not None:
            scored.append((pid, s))
    scored.sort(key=lambda t: abs(t[1] - 50))
    return scored[:limit]
