import numpy as np
import pytest

from datebot import face_metrics as fm, face_traits as ft


def test_weighted_median_follows_the_weights():
    assert ft.weighted_median(np.array([1.0, 2.0, 100.0]), np.array([1.0, 1.0, 1.0])) == 2.0
    assert ft.weighted_median(np.array([1.0, 2.0, 100.0]), np.array([0.1, 0.1, 5.0])) == 100.0


def test_bands_split_into_named_quintile_like_groups():
    values = {i: float(i) for i in range(100)}
    got = ft.bands(values, "narrow", "wide")
    assert got[0] == "very narrow" and got[99] == "very wide" and got[50] == "average"
    counts = {n: list(got.values()).count(n) for n in ft.band_names("narrow", "wide")}
    assert counts["very narrow"] == counts["very wide"] == 10 and counts["narrow"] == counts["wide"] == 25
    assert ft.bands({1: 1.0}, "a", "b") == {}  # too few profiles to cut


def _face(pid, **metrics):
    return ft.ProfileFace(pid, 3, 2.0, metrics, {})


def test_dimorphism_ranks_feminine_proportions_higher():
    rng = np.random.default_rng(1)
    faces = {}
    for pid in range(60):
        t = rng.normal()  # latent: higher = more feminine-typical
        faces[pid] = _face(pid, **{k: (np.sign(w) * 0.0 + w * t * 0.1 + rng.normal(0, 0.01)) for k, w in fm.FEMININITY_WEIGHTS.items() if w})
    comp = ft.dimorphism(faces)
    assert len(comp) == 60
    order = sorted(comp, key=comp.get)
    assert comp[order[-1]] > comp[order[0]]
    lab = ft.labels(None, faces)
    assert lab[order[-1]][ft.COMPOSITE_KEY] in ("feminine", "very feminine")
    assert lab[order[0]][ft.COMPOSITE_KEY] in ("masculine", "very masculine")


def test_dimorphism_needs_enough_measurements():
    faces = {i: _face(i, jaw_width=float(i)) for i in range(30)}
    assert ft.dimorphism(faces) == {}


def test_soft_axes_point_toward_the_high_caption():
    rng = np.random.default_rng(0)
    dim = 16
    pe = {p: rng.normal(size=dim) for p in ft._prompts()}
    hi, lo = ft.SOFT_AXES[0][4], ft.SOFT_AXES[0][5]
    crops = np.stack([pe[hi], pe[lo], rng.normal(size=dim)])
    crops = crops / np.linalg.norm(crops, axis=1, keepdims=True)
    z, clear = ft.soft_scores(crops, pe)
    assert z[ft.SOFT_AXES[0][0]][0] > z[ft.SOFT_AXES[0][0]][1]
    assert clear.shape == (3,) and ((0 <= clear) & (clear <= 1)).all()


def test_groups_cover_every_trait_with_ordered_bands():
    keys = {g.key for g in ft.GROUPS}
    assert ft.COMPOSITE_KEY in keys and "face_jaw_width" in keys and "soft_rough" in keys
    g = next(g for g in ft.GROUPS if g.key == "face_jaw_width")
    assert list(g.labels) == ["very narrow", "narrow", "average", "wide", "very wide"]
