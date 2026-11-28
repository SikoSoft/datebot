import math

import numpy as np
import pytest

from datebot import face_metrics as fm


def synthetic_face(scale=1.0, jaw=0.8):
    """A symmetric 478-point face where the measured landmarks sit at known positions (x right, y down)."""
    p = np.zeros((478, 3))
    def put(i, x, y):
        p[i] = [x * scale, y * scale, 0.0]
    put(fm.FACE_L, -1, 0); put(fm.FACE_R, 1, 0)
    put(fm.JAW_L, -jaw, 0.8); put(fm.JAW_R, jaw, 0.8)
    put(fm.JAW_UP_L, -0.9, 0.5); put(fm.JAW_UP_R, 0.9, 0.5)
    put(fm.CHIN, 0, 1.2); put(fm.CHIN_L, -0.15, 1.15); put(fm.CHIN_R, 0.15, 1.15)
    put(fm.TOP, 0, -1.0); put(fm.BROW_MID, 0, -0.35); put(fm.NASION, 0, -0.3)
    put(fm.NOSE_BASE, 0, 0.45); put(fm.NOSE_L, -0.15, 0.4); put(fm.NOSE_R, 0.15, 0.4)
    put(fm.LIP_TOP, 0, 0.6); put(fm.LIP_IN_TOP, 0, 0.66); put(fm.LIP_IN_BOT, 0, 0.68); put(fm.LIP_BOT, 0, 0.78)
    put(fm.MOUTH_L, -0.2, 0.67); put(fm.MOUTH_R, 0.2, 0.67)
    put(fm.IRIS_R, -0.45, -0.1); put(fm.IRIS_L, 0.45, -0.1)
    for e, sign in ((fm.EYE_R, -1), (fm.EYE_L, 1)):
        put(e["outer"], sign * 0.65, -0.12); put(e["inner"], sign * 0.25, -0.08)
        put(e["top"], sign * 0.45, -0.15); put(e["bottom"], sign * 0.45, -0.05)
    for idx_list, sign in ((fm.BROW_R_TOP, -1), (fm.BROW_L_TOP, 1)):
        for k, i in enumerate(idx_list):  # outer -> inner, peaking in the middle
            put(i, sign * (0.7 - 0.12 * k), -0.35 - 0.05 * (1 - abs(k - 2) / 2) - 0.0)
    put(fm.BROW_R_LOW, -0.46, -0.30); put(fm.BROW_L_LOW, 0.46, -0.30)
    for i in (6, 2, 0, 17):
        p[i, 0] = 0
    return p


def test_measurements_are_scale_free():
    a, b = fm.measure(synthetic_face(1.0)), fm.measure(synthetic_face(37.0))
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-9), k


def test_every_metric_is_measured():
    assert set(fm.measure(synthetic_face())) == {m.key for m in fm.METRICS}


def test_wider_jaw_measures_wider_and_squarer():
    narrow, wide = fm.measure(synthetic_face(jaw=0.6)), fm.measure(synthetic_face(jaw=0.95))
    assert wide["jaw_width"] > narrow["jaw_width"]
    assert wide["jaw_angle"] > narrow["jaw_angle"]


def test_symmetric_face_scores_perfect_symmetry():
    assert fm.measure(synthetic_face())["symmetry"] == pytest.approx(1.0)


def _rotate_y(points, degrees):
    a = math.radians(degrees)
    r = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    return points @ r


def _textured(seed=0):
    rng = np.random.default_rng(seed)
    face = synthetic_face()
    face[:, 2] = rng.normal(0, 0.3, len(face))  # give every landmark some depth so rotation is well determined
    face[:, :2] += rng.normal(0, 0.05, (len(face), 2))
    return face


def test_alignment_recovers_yaw_and_undoes_it():
    base = _textured()
    ref = fm.build_reference([base])
    turned = _rotate_y(base - base.mean(axis=0), 20)
    aligned, (yaw, pitch, roll) = fm.align(turned, ref)
    assert abs(abs(yaw) - 20) < 1.0 and abs(pitch) < 1.0 and abs(roll) < 1.0
    frontal, _ = fm.align(base, ref)
    assert np.abs(aligned - frontal).max() < 0.02


def test_pose_weight_falls_off_and_is_zero_when_profile():
    assert fm.pose_weight(0, 0) == 1.0
    assert 0 < fm.pose_weight(15, 5) < fm.pose_weight(5, 5)
    assert fm.pose_weight(45, 0) == 0.0
    assert fm.pose_weight(25, 0, fm.STRICT_YAW) == 0.0


def test_expression_factor_downweights_smiles_and_open_mouths():
    assert fm.expression_factor({}) == 1.0
    assert fm.expression_factor({"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}) < 0.5
    assert fm.expression_factor({"jawOpen": 0.6}) == 0.0


def test_reading_weight_only_penalises_expression_sensitive_metrics():
    reading = fm.FaceReading({}, 0, 0, 0, 1.0, 0.3)
    assert reading.weight("jaw_width") == 1.0
    assert reading.weight("lip_fullness") == pytest.approx(0.3)
