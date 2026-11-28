import numpy as np
import pytest

from datebot import face_model as fmod, face_traits as ft


def _faces(n=80, seed=0):
    rng = np.random.default_rng(seed)
    faces, y = {}, {}
    for pid in range(n):
        liked = pid % 2
        crop = rng.normal(size=32)
        crop[0] += 2.0 * (liked - 0.5)  # one direction separates likes from passes
        crop /= np.linalg.norm(crop)
        metrics = {"jaw_width": 0.8 - 0.05 * (liked - 0.5) + rng.normal(0, 0.02), "eye_size": 0.2 + rng.normal(0, 0.02)}
        faces[pid] = ft.ProfileFace(pid, 3, 2.0, metrics, {"soft_rough": rng.normal()}, crop.astype(np.float32))
        y[pid] = liked
    return faces, y


def _fit(faces, y):
    ids = list(faces)
    crops, traits = fmod.features(faces)
    C, T, yy = np.array([crops[i] for i in ids]), np.array([traits[i] for i in ids]), np.array([y[i] for i in ids])
    return C, T, yy


def test_models_learn_the_planted_signal_and_explain_it():
    faces, y = _faces()
    C, T, yy = _fit(faces, y)
    trained = fmod.FaceTrained(fmod.make_embedding_clf().fit(C, yy), fmod.make_trait_clf().fit(T, yy), len(yy), int(yy.sum()), {}, "now")
    s = fmod.scores(trained, faces)
    liked = np.mean([s[p]["embedding"] for p in faces if y[p]])
    passed = np.mean([s[p]["embedding"] for p in faces if not y[p]])
    assert liked > passed + 20
    top = trained.trait_effects()[0]
    assert top["key"] == "jaw_width" and top["coef"] < 0  # narrower jaws were liked in the planted data


def test_trait_vector_has_nan_for_unmeasured_traits():
    f = ft.ProfileFace(1, 1, 1.0, {"jaw_width": 0.8}, {})
    v = fmod.trait_vector(f, None)
    assert v.shape == (len(fmod.TRAIT_NAMES),)
    assert v[fmod.TRAIT_NAMES.index("jaw_width")] == 0.8 and np.isnan(v[fmod.TRAIT_NAMES.index("eye_size")])


def test_training_needs_both_classes():
    with pytest.raises(ValueError, match="at least"):
        fmod._check(np.array([1, 1, 1, 1]))
