"""Face measurements from stored MediaPipe landmarks (pure geometry; nothing here touches photos or the db).

Every measurement is a *ratio* (or an angle), so photo size and distance cancel out. Before measuring, each face is
rotated into a common frontal pose by aligning it to a reference face shape (orthogonal Procrustes, rotation only), so
a 3/4 view or a tilted head does not masquerade as a wide jaw. A weight per face says how trustworthy it is (how
frontal, how neutral the expression): `face_traits.py` uses it to combine the photos of one profile.

These are estimates from casual photos (lens distortion, makeup, filters, expressions). Treat one profile's numbers as
approximate; they are meant for comparing many profiles, not for a precise measurement of one.

Landmark indices are the standard MediaPipe 478-point face mesh (checked against a plot of a real detection).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

METRICS_VERSION = 1  # bump when a measurement's definition changes (derived values are not stored, so this is informational)
MAX_YAW = 30.0  # degrees; beyond this the 3-D estimate is too poor and the face gets zero weight
MAX_PITCH = 30.0
STRICT_YAW = 18.0  # for measurements that visibly drift with head turn (measured on real photos)
POSE_SENSITIVE = {"eye_spacing", "eye_size", "nose_width", "mouth_width", "symmetry", "brow_length", "face_length"}

# Landmark indices
FACE_L, FACE_R = 234, 454  # cheekbone edge (bizygomatic width)
JAW_L, JAW_R = 172, 397  # lower jaw corner (gonion)
JAW_UP_L, JAW_UP_R = 58, 288  # upper jaw corner
CHIN, CHIN_L, CHIN_R = 152, 176, 400
TOP, BROW_MID, NASION = 10, 9, 168
NOSE_BASE, NOSE_L, NOSE_R = 2, 129, 358
LIP_TOP, LIP_IN_TOP, LIP_IN_BOT, LIP_BOT = 0, 13, 14, 17
MOUTH_L, MOUTH_R = 61, 291
IRIS_R, IRIS_L = 468, 473
EYE_R = {"outer": 33, "inner": 133, "top": 159, "bottom": 145}
EYE_L = {"outer": 263, "inner": 362, "top": 386, "bottom": 374}
BROW_R_TOP = [70, 63, 105, 66, 107]  # outer -> inner
BROW_L_TOP = [300, 293, 334, 296, 336]
BROW_R_LOW, BROW_L_LOW = 52, 282  # lower edge, centre of the brow
SYMMETRY_PAIRS = [(33, 263), (133, 362), (61, 291), (234, 454), (172, 397), (70, 300), (105, 334), (129, 358),
                  (159, 386), (145, 374), (58, 288), (176, 400)]
MIDLINE = [10, 9, 168, 6, 2, 0, 17, 152]


@dataclass(frozen=True)
class Metric:
    key: str
    title: str  # how it reads on the pages, e.g. "Jaw width"
    low: str  # word for a low value: "narrow"
    high: str  # word for a high value: "wide"
    group: str  # section on the pages
    expression: bool = False  # distorted by smiling / opening the mouth, so those photos count less
    note: str = ""


METRICS: list[Metric] = [
    Metric("fwhr", "Face width-to-height (fWHR)", "narrow", "wide", "Face shape",
           note="Cheekbone width / brow-to-upper-lip height: the classic masculinity-linked ratio."),
    Metric("face_length", "Face length", "short", "long", "Face shape", note="Top of the face mesh to chin, over cheekbone width."),
    Metric("jaw_width", "Jaw width", "narrow", "wide", "Jaw & chin", note="Lower jaw corners over cheekbone width: a wide jaw reads masculine."),
    Metric("jaw_upper_width", "Upper jaw width", "narrow", "wide", "Jaw & chin"),
    Metric("chin_width", "Chin width", "narrow", "wide", "Jaw & chin"),
    Metric("jaw_angle", "Jaw shape (angle at the chin)", "pointed (V)", "square", "Jaw & chin",
           note="The angle at the chin between the two jaw corners: small = pointed V-shape, large = square."),
    Metric("chin_height", "Chin height", "short", "long", "Jaw & chin", expression=True, note="Lower lip to chin tip over face length."),
    Metric("lower_face", "Lower face length", "short", "long", "Face shape", expression=True, note="Nose base to chin over face length."),
    Metric("midface", "Midface length", "short", "long", "Face shape", expression=True, note="Eye line to upper lip over face length."),
    Metric("forehead", "Forehead height", "low", "high", "Face shape", note="Top of the face mesh to brow line (the mesh stops short of the hairline)."),
    Metric("eye_spacing", "Eye spacing", "close-set", "wide-set", "Eyes", note="Distance between the pupils over cheekbone width."),
    Metric("eye_size", "Eye width", "small", "large", "Eyes", note="Eye length over cheekbone width."),
    Metric("eye_open", "Eye openness", "narrow", "wide open", "Eyes", expression=True, note="Eyelid gap over eye length (drops when smiling or squinting)."),
    Metric("canthal_tilt", "Canthal tilt", "downturned", "upturned", "Eyes", note="Angle of the line from inner to outer eye corner, degrees."),
    Metric("brow_height", "Brow height", "low", "high", "Brows", expression=True, note="Gap between brow and upper eyelid over face length."),
    Metric("brow_thickness", "Brow thickness (landmarks)", "thin", "thick", "Brows", note="Brow outline height over face length; see also the pixel-based brow darkness."),
    Metric("brow_length", "Brow length", "short", "long", "Brows"),
    Metric("brow_arch", "Brow arch", "flat", "arched", "Brows", note="How far the brow peaks above the straight line between its ends."),
    Metric("brow_slope", "Brow slope", "downward", "upward", "Brows", note="Angle from inner to outer end of the brow, degrees."),
    Metric("lip_upper", "Upper lip fullness", "thin", "full", "Lips", note="Upper lip thickness over face length (independent of how open the mouth is)."),
    Metric("lip_lower", "Lower lip fullness", "thin", "full", "Lips", note="Lower lip thickness over face length."),
    Metric("lip_fullness", "Lip fullness (vs mouth width)", "thin", "full", "Lips", expression=True, note="Both lips' thickness over mouth width."),
    Metric("lip_ratio", "Lip balance (lower / upper)", "top-heavy", "bottom-heavy", "Lips"),
    Metric("mouth_width", "Mouth width", "narrow", "wide", "Lips", expression=True, note="Mouth corner to corner over cheekbone width (smiling widens it)."),
    Metric("philtrum", "Philtrum length", "short", "long", "Lips", note="Nose base to upper lip over face length."),
    Metric("nose_width", "Nose width", "narrow", "wide", "Nose", note="Nostril wing to wing over cheekbone width."),
    Metric("nose_length", "Nose length", "short", "long", "Nose", note="Between the eyes to nose base over face length."),
    Metric("mouth_nose", "Mouth width vs nose width", "small mouth", "big mouth", "Nose", expression=True),
    Metric("symmetry", "Facial symmetry", "asymmetric", "symmetric", "Overall", note="Left-right mismatch of paired landmarks after straightening the head."),
]
BY_KEY = {m.key: m for m in METRICS}

# Which way each ratio points in the sexual-dimorphism literature (+1 = more feminine when higher, -1 = more masculine
# when higher). A composite score is the weighted sum of these z-scored measurements across your profiles.
FEMININITY_WEIGHTS: dict[str, float] = {
    "fwhr": -1.0, "jaw_width": -1.5, "jaw_upper_width": -0.5, "jaw_angle": -1.0, "chin_height": -0.5, "lower_face": -1.0,
    "eye_size": 1.0, "eye_open": 0.5, "brow_height": 1.0, "brow_thickness": -0.5, "brow_arch": 0.5,
    "lip_upper": 0.5, "lip_lower": 1.0, "lip_fullness": 1.0, "nose_width": -1.0, "mouth_nose": 0.0,
    "canthal_tilt": 0.5, "midface": 0.0,
}


def to_pixels(landmarks: np.ndarray, w: int, h: int) -> np.ndarray:
    """Normalised MediaPipe landmarks -> pixel units (z shares x's scale), so distances are not skewed by the aspect ratio."""
    return landmarks.astype(np.float64) * np.array([w, h, w])


def _normalise(points: np.ndarray) -> np.ndarray:
    centred = points - points.mean(axis=0)
    return centred / np.sqrt((centred ** 2).sum(axis=1).mean())


def _rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R minimising |a @ R - b| (Kabsch; never a reflection)."""
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def build_reference(faces: list[np.ndarray], rounds: int = 4) -> np.ndarray:
    """Mean face shape (unit size, centred) over pixel-space landmark sets: the frontal pose everything is aligned to.

    Seeded with the most frontal-looking face (nose in the middle of the cheekbones), then refined by generalised
    Procrustes so the result does not depend on that one face."""
    if not faces:
        raise ValueError("need at least one face to build a reference")

    def frontal(p):
        return abs(p[1, 0] - (p[FACE_L, 0] + p[FACE_R, 0]) / 2) / abs(p[FACE_R, 0] - p[FACE_L, 0])

    shapes = [_normalise(p) for p in faces]
    ref = min(zip(faces, shapes), key=lambda t: frontal(t[0]))[1]
    for _ in range(rounds):
        ref = _normalise(np.mean([s @ _rotation(s, ref) for s in shapes], axis=0))
    return ref


def euler_degrees(rot: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) of a face whose alignment to the reference is `rot` (face @ rot = frontal)."""
    m = rot.T  # the pose of the face relative to the frontal reference
    yaw = math.degrees(math.atan2(m[0, 2], m[2, 2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -m[1, 2]))))
    roll = math.degrees(math.atan2(m[1, 0], m[1, 1]))
    return yaw, pitch, roll


def align(pixels: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float]]:
    """The face rotated into the reference's frontal pose (unit size), and its original (yaw, pitch, roll)."""
    shape = _normalise(pixels)
    rot = _rotation(shape, ref)
    return shape @ rot, euler_degrees(rot)


def _d(p: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(p[a, :2] - p[b, :2]))


def _angle(p: np.ndarray, a: int, b: int) -> float:
    """Degrees the point b sits above a (image y points down, so up is negative y), measured along the x direction."""
    return math.degrees(math.atan2(p[a, 1] - p[b, 1], abs(p[b, 0] - p[a, 0])))


def _chord_arch(p: np.ndarray, idx: list[int]) -> float:
    a, b = p[idx[0], :2], p[idx[-1], :2]
    chord = b - a
    length = np.linalg.norm(chord)
    if length == 0:
        return 0.0
    normal = np.array([-chord[1], chord[0]]) / length
    return float(max(abs(np.dot(p[i, :2] - a, normal)) for i in idx[1:-1]) / length)


def measure(p: np.ndarray) -> dict[str, float]:
    """All measurements from an aligned (frontal, unit-size) landmark array."""
    fw, fh = _d(p, FACE_L, FACE_R), _d(p, TOP, CHIN)
    eyes = [EYE_R, EYE_L]
    eye_len = [_d(p, e["outer"], e["inner"]) for e in eyes]
    eye_mid_y = (p[IRIS_R, 1] + p[IRIS_L, 1]) / 2
    brow_chord = [_d(p, BROW_R_TOP[0], BROW_R_TOP[-1]), _d(p, BROW_L_TOP[0], BROW_L_TOP[-1])]
    mouth = _d(p, MOUTH_L, MOUTH_R)
    upper, lower = _d(p, LIP_TOP, LIP_IN_TOP), _d(p, LIP_IN_BOT, LIP_BOT)
    jaw = _d(p, JAW_L, JAW_R)
    to_l, to_r = p[JAW_L, :2] - p[CHIN, :2], p[JAW_R, :2] - p[CHIN, :2]
    cos = float(np.dot(to_l, to_r) / (np.linalg.norm(to_l) * np.linalg.norm(to_r) + 1e-12))
    mid_x = float(np.mean([p[i, 0] for i in MIDLINE]))
    asym = np.mean([abs((p[a, 0] + p[b, 0]) / 2 - mid_x) + abs(p[a, 1] - p[b, 1]) for a, b in SYMMETRY_PAIRS])
    return {
        "fwhr": fw / _d(p, BROW_MID, LIP_TOP),
        "face_length": fh / fw,
        "jaw_width": jaw / fw,
        "jaw_upper_width": _d(p, JAW_UP_L, JAW_UP_R) / fw,
        "chin_width": _d(p, CHIN_L, CHIN_R) / fw,
        "jaw_angle": math.degrees(math.acos(max(-1.0, min(1.0, cos)))),
        "chin_height": _d(p, LIP_BOT, CHIN) / fh,
        "lower_face": _d(p, NOSE_BASE, CHIN) / fh,
        "midface": abs(p[LIP_TOP, 1] - eye_mid_y) / fh,
        "forehead": _d(p, TOP, BROW_MID) / fh,
        "eye_spacing": _d(p, IRIS_R, IRIS_L) / fw,
        "eye_size": float(np.mean(eye_len)) / fw,
        "eye_open": float(np.mean([_d(p, e["top"], e["bottom"]) / l for e, l in zip(eyes, eye_len)])),
        "canthal_tilt": float(np.mean([_angle(p, e["inner"], e["outer"]) for e in eyes])),
        "brow_height": float(np.mean([_d(p, BROW_R_LOW, EYE_R["top"]), _d(p, BROW_L_LOW, EYE_L["top"])])) / fh,
        "brow_thickness": float(np.mean([_d(p, BROW_R_TOP[2], BROW_R_LOW), _d(p, BROW_L_TOP[2], BROW_L_LOW)])) / fh,
        "brow_length": float(np.mean(brow_chord)) / fw,
        "brow_arch": float(np.mean([_chord_arch(p, BROW_R_TOP), _chord_arch(p, BROW_L_TOP)])),
        "brow_slope": float(np.mean([_angle(p, BROW_R_TOP[-1], BROW_R_TOP[0]), _angle(p, BROW_L_TOP[-1], BROW_L_TOP[0])])),
        "lip_upper": upper / fh,
        "lip_lower": lower / fh,
        "lip_fullness": (upper + lower) / mouth,
        "lip_ratio": lower / max(upper, 1e-9),
        "mouth_width": mouth / fw,
        "philtrum": _d(p, NOSE_BASE, LIP_TOP) / fh,
        "nose_width": _d(p, NOSE_L, NOSE_R) / fw,
        "nose_length": _d(p, NASION, NOSE_BASE) / fh,
        "mouth_nose": mouth / _d(p, NOSE_L, NOSE_R),
        "symmetry": float(1.0 - asym / fw),
    }


def pose_weight(yaw: float, pitch: float, max_yaw: float = MAX_YAW) -> float:
    """1 for a frontal face, falling to 0 at `max_yaw` / MAX_PITCH."""
    if abs(yaw) >= max_yaw or abs(pitch) >= MAX_PITCH:
        return 0.0
    return ((1 - (yaw / max_yaw) ** 2) * (1 - (pitch / MAX_PITCH) ** 2)) ** 2


def expression_factor(blend: dict[str, float]) -> float:
    """1 for a neutral expression, lower for a broad smile, open mouth or closed eyes (they distort lips, eyes, brows)."""
    smile = (blend.get("mouthSmileLeft", 0) + blend.get("mouthSmileRight", 0)) / 2
    jaw = blend.get("jawOpen", 0)
    blink = (blend.get("eyeBlinkLeft", 0) + blend.get("eyeBlinkRight", 0)) / 2
    return float(max(0.0, (1 - 0.7 * min(1.0, smile * 1.5)) * (1 - min(1.0, jaw * 2)) * (1 - min(1.0, blink * 1.5))))


@dataclass
class FaceReading:
    metrics: dict[str, float]
    yaw: float
    pitch: float
    roll: float
    pose_weight: float
    expression_factor: float

    def weight(self, metric_key: str) -> float:
        """How much this face counts for one measurement."""
        w = pose_weight(self.yaw, self.pitch, STRICT_YAW) if metric_key in POSE_SENSITIVE else self.pose_weight
        return w * self.expression_factor if BY_KEY[metric_key].expression else w


def analyse(landmarks: np.ndarray, blendshapes: dict[str, float], img_w: int, img_h: int, ref: np.ndarray) -> FaceReading:
    aligned, (yaw, pitch, roll) = align(to_pixels(landmarks, img_w, img_h), ref)
    return FaceReading(measure(aligned), yaw, pitch, roll, pose_weight(yaw, pitch), expression_factor(blendshapes))
