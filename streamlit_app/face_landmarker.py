"""
face_landmarker.py — MediaPipe Face Landmarker wrapper.

Replaces the previous OpenCV/YuNet detector. The Landmarker gives us
everything the recognition pipeline needs in a single pass:

* **478 landmarks** per face — precise eye / nose / mouth corners, which
  give both the 5-point ArcFace alignment set and the Eye Aspect Ratio
  used by the occlusion heuristic.
* **Facial transformation matrix** — a 4×4 matrix that maps the canonical
  face model onto the detected face. Decomposing it gives the head pose
  (yaw / pitch / roll), which drives the off-angle gate (FR-02).
* **Face count** — the "exactly one face" rule of FR-02.

Why MediaPipe instead of YuNet
-------------------------------
YuNet returned a bounding box plus 5 points. That was enough to align a
face, but not enough to answer the two questions the spec asks for:
*"is the head within ±25° of frontal?"* and *"did the patient blink?"*.
Both need the 478-point mesh, and MediaPipe produces it at a comparable
cost (~25 ms per frame on CPU) using only the XNNPACK delegate — no
GPU, no cloud, fully offline (NFR-06).

Offline model
--------------
The ``face_landmarker.task`` bundle is vendored under ``models/``. It is
never downloaded at runtime — the spec requires the system to work with
no cloud access (NFR-06).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# ── Paths ──────────────────────────────────────────────────────────────────────

MODELS_DIR = Path(__file__).parent / "models"
LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"

# ── Landmark indices ──────────────────────────────────────────────────────────

# The five points the ArcFace reference template is built from. MediaPipe's
# canonical face mesh stores them in image-left → image-right order for a
# frontal face, which is exactly the order the ArcFace template expects
# (dst[0] is the eye at the smaller x of the 112×112 crop).
ARCFACE_LM_IDS = {
    "eye_left": 33,
    "eye_right": 263,
    "nose": 1,
    "mouth_left": 61,
    "mouth_right": 291,
}

# Six contour points per eye, used for the Eye Aspect Ratio. The two sets
# are the standard MediaPipe eye contours; each is ordered
# [outer, upper1, upper2, inner, lower2, lower1] so the EAR formula
#   (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
# measures vertical aperture against horizontal width.
LEFT_EYE_LM_IDS = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_LM_IDS = (33, 160, 158, 133, 153, 144)

# ── Detection tuning ──────────────────────────────────────────────────────────

# MediaPipe refuses to track a face it considers lost, which would make the
# "exactly one face" check flicker when the patient moves. Keep the
# thresholds low so the count is stable.
MIN_DETECTION_CONFIDENCE = 0.5
MIN_FACE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Upper bound on faces reported in one frame. Anything above 2 is already
# a RED state (FR-02), so there is no value in detecting more.
MAX_FACES = 5


# ── Data carriers ─────────────────────────────────────────────────────────────


@dataclass
class HeadPose:
    """Head orientation in degrees, derived from the transformation matrix."""

    yaw: float  # left / right turn
    pitch: float  # up / down tilt
    roll: float  # in-plane rotation

    @property
    def max_abs(self) -> float:
        """Largest absolute deviation from a frontal pose."""
        return max(abs(self.yaw), abs(self.pitch), abs(self.roll))

    def summary(self) -> str:
        return (
            f"yaw {self.yaw:+.0f}°, pitch {self.pitch:+.0f}°, "
            f"roll {self.roll:+.0f}°"
        )


@dataclass
class LandmarkFace:
    """One detected face, described by MediaPipe landmarks."""

    bbox: tuple[int, int, int, int]  # x, y, w, h in source pixels
    landmarks: np.ndarray  # (5, 2) float32 — ArcFace order
    score: float  # 0..1 detection confidence
    pose: HeadPose
    ear: float  # Eye Aspect Ratio, mean of both eyes


# ── Helpers ───────────────────────────────────────────────────────────────────


def _order_landmarks(raw: np.ndarray) -> np.ndarray:
    """
    Re-order the five raw landmarks into the ArcFace reference order.

    ArcFace order: ``[left_eye, right_eye, nose, left_mouth, right_mouth]``
    where "left" means *smaller x in the image*.

    The re-ordering is done by image position rather than by trusting a
    naming convention, so it stays correct for a mirrored camera feed and
    for a patient who turns their head.
    """
    eye_left, eye_right, nose, mouth_left, mouth_right = raw

    eyes = sorted([eye_left, eye_right], key=lambda p: p[0])
    mouths = sorted([mouth_left, mouth_right], key=lambda p: p[0])

    return np.array(
        [eyes[0], eyes[1], nose, mouths[0], mouths[1]],
        dtype=np.float32,
    )


def _bbox_from_landmarks(points: np.ndarray) -> tuple[int, int, int, int]:
    """Axis-aligned bounding box around a set of (x, y) points."""
    x_min = float(points[:, 0].min())
    x_max = float(points[:, 0].max())
    y_min = float(points[:, 1].min())
    y_max = float(points[:, 1].max())
    x = int(round(x_min))
    y = int(round(y_min))
    w = max(1, int(round(x_max - x_min)))
    h = max(1, int(round(y_max - y_min)))
    return x, y, w, h


def eye_aspect_ratio(points: np.ndarray) -> float:
    """
    Eye Aspect Ratio for one eye.

    ``points`` are the six contour points of a single eye, ordered
    ``[outer, upper1, upper2, inner, lower2, lower1]``.

    EAR = (|p2 − p6| + |p3 − p5|) / (2 · |p1 − p4|)

    A wide-open eye scores roughly 0.25–0.35; a closed eye drops below
    0.20, which is the threshold the occlusion heuristic treats as a
    covered eye.
    """
    p = points.astype(np.float64)
    vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    horizontal = 2.0 * np.linalg.norm(p[0] - p[3])
    if horizontal < 1e-6:
        return 0.0
    return float(vertical / horizontal)


def pose_from_matrix(matrix: np.ndarray) -> HeadPose:
    """
    Decompose MediaPipe's 4×4 facial transformation matrix into head pose.

    The matrix maps the canonical face model onto the camera frame, so its
    upper-left 3×3 block is a rotation. We extract the Euler angles with
    the ZYX (yaw-pitch-roll) convention and convert to degrees.

    The *absolute* values are what the off-angle gate uses; the sign only
    decides which way the on-screen hint tells the patient to turn.
    """
    m = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    r = m[:3, :3]

    # Project onto a proper rotation matrix (removes numerical drift and
    # any scale baked into the transform).
    u, _, vt = np.linalg.svd(r)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        rot = rot.copy()
        rot[:, 2] *= -1

    sy = math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = math.atan2(rot[1, 0], rot[0, 0])
    else:  # gimbal lock
        pitch = math.atan2(-rot[1, 2], rot[1, 1])
        yaw = math.atan2(-rot[2, 0], sy)
        roll = 0.0

    return HeadPose(
        yaw=math.degrees(yaw),
        pitch=math.degrees(pitch),
        roll=math.degrees(roll),
    )


# ── Detector ──────────────────────────────────────────────────────────────────


class LandmarkDetector:
    """
    MediaPipe Face Landmarker, singleton per process.

    Runs in ``VIDEO`` mode so MediaPipe can use temporal tracking, which
    keeps the face count stable across consecutive frames. The timestamp
    must increase monotonically — this class keeps its own counter so
    callers cannot accidentally violate that.
    """

    _instance: Optional["LandmarkDetector"] = None

    def __init__(self, model_path: str | Path = LANDMARKER_PATH) -> None:
        path = str(model_path)
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found at {path}. "
                f"Download face_landmarker.task into models/."
            )
        self.model_path = path

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=MAX_FACES,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_face_presence_confidence=MIN_FACE_PRESENCE_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    @classmethod
    def instance(cls) -> "LandmarkDetector":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def detect(self, frame_bgr: np.ndarray) -> list[LandmarkFace]:
        """
        Detect faces in a BGR frame.

        Returns one :class:`LandmarkFace` per detected face, largest first.
        """
        height, width = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])  # BGR → RGB

        self._timestamp_ms += 1
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._timestamp_ms)

        matrices = result.facial_transformation_matrixes or []
        faces: list[LandmarkFace] = []

        for index, face_landmarks in enumerate(result.face_landmarks):
            all_points = np.array(
                [[lm.x * width, lm.y * height, lm.z * width] for lm in face_landmarks],
                dtype=np.float32,
            )

            raw5 = np.array(
                [all_points[idx][:2] for idx in ARCFACE_LM_IDS.values()],
                dtype=np.float32,
            )
            ordered = _order_landmarks(raw5)

            pose = (
                pose_from_matrix(matrices[index])
                if index < len(matrices)
                else HeadPose(0.0, 0.0, 0.0)
            )

            ear = 0.5 * (
                eye_aspect_ratio(all_points[list(LEFT_EYE_LM_IDS)])
                + eye_aspect_ratio(all_points[list(RIGHT_EYE_LM_IDS)])
            )

            faces.append(
                LandmarkFace(
                    bbox=_bbox_from_landmarks(all_points[:, :2]),
                    landmarks=ordered,
                    score=1.0,
                    pose=pose,
                    ear=ear,
                )
            )

        # Largest face first — the patient is the one closest to the camera.
        faces.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
        return faces

    def detect_first(self, frame_bgr: np.ndarray) -> Optional[LandmarkFace]:
        """Convenience wrapper returning only the largest face."""
        faces = self.detect(frame_bgr)
        return faces[0] if faces else None