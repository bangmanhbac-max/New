"""
face_pipeline.py — face detection, 5-point alignment, and quality gating.

Shared by ``recognition.py`` (flow A) and ``capture.py`` (flow B).

Pipeline
--------
::

    webcam frame (BGR ndarray)
        │
        ├─ LandmarkDetector  MediaPipe Face Landmarker (VIDEO mode)
        │                      → 0..N faces, each with 478 landmarks,
        │                        a head pose and an Eye Aspect Ratio
        │
        ├─ align          arcface-style similarity transform driven by the
        │                 5 landmarks → 112×112 aligned crop
        │
        ├─ quality gate   exactly 1 face · sharpness · brightness · face
        │                 size · head pose within the max-yaw budget
        │
        └─ EdgeFace.embed aligned crop → 512-d L2-normalised vector

Why the detect+align stage matters
----------------------------------
EdgeFace (like every ArcFace-family model) is trained on *aligned face
crops*: a 112×112 image warped so the eyes, nose and mouth sit on fixed
reference points. Feeding it a naively resized full webcam frame yields an
embedding of "a room with a person in it", not of a face. Measured on a
reference photo, the cosine distance between an aligned-face embedding and
a whole-frame embedding is 0.557 — far above any usable match threshold,
so recognition could never succeed.

Landmark ordering
-----------------
The ArcFace reference template expects ``[left_eye, right_eye, nose,
left_mouth, right_mouth]`` (image-relative: "left" is the smaller x).
MediaPipe's canonical mesh indices happen to already be in that order for
a frontal face, but a patient who turns their head would break the
assumption, so :func:`face_landmarker._order_landmarks` re-orders by
image position rather than trusting the naming.

Detector swap: OpenCV/YuNet → MediaPipe Face Landmarker
-------------------------------------------------------
YuNet gave a bounding box and 5 points. That was enough to align a face
but not enough to answer two of the spec's questions:

* *"Is the head within ±25° of frontal?"* (FR-02, off-angle gate) — needs
  a full 3D face model, which MediaPipe supplies as a 4×4 facial
  transformation matrix.
* *"Is the eye region covered?"* (the occlusion heuristic) — needs the
  six-point eye contour, which is two of MediaPipe's 478 landmarks.

Swapping detectors therefore closes both gaps in one change, and removes
the last hand-rolled dependency on the OpenCV DNN module.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from edgeface import EdgeFace
from face_landmarker import HeadPose, LandmarkDetector
from face_occlusion import analyse_occlusion
from liveness_fas import crop_for_fas
from recognition_config import (
    DEFAULT_MAX_BRIGHTNESS,
    DEFAULT_MAX_FACE_PX,
    DEFAULT_MAX_YAW_DEG,
    DEFAULT_MIN_BRIGHTNESS,
    DEFAULT_MIN_FACE_PX,
    DEFAULT_MIN_SHARPNESS,
    get_config,
)

# ── ArcFace reference template (112×112) ──────────────────────────────────────

ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float32,
)

# ── Quality thresholds ────────────────────────────────────────────────────────
#
# These module-level names are *fallback defaults only*. The values the
# pipeline actually applies are read from ``recognition_config`` at the
# point of use, because an Admin may edit a threshold through
# ``PUT /api/config`` at any time and the change has to take effect
# without restarting the process (SPEC §5 RBAC — "Configure recognition
# threshold" is Admin-only, so the thresholds must really be editable).

# Variance of the Laplacian of the aligned crop. Below this the crop is
# motion-blurred or out of focus and the embedding is unreliable.
MIN_SHARPNESS = DEFAULT_MIN_SHARPNESS

# Mean pixel value of the aligned crop, 0..255. Outside this band the face
# is either under-exposed (too dark to embed) or blown out.
MIN_BRIGHTNESS = DEFAULT_MIN_BRIGHTNESS
MAX_BRIGHTNESS = DEFAULT_MAX_BRIGHTNESS

# Working range of the face bounding box, in source pixels. The patient has
# to be close enough for the face to carry enough detail, and not so close
# that the face fills the frame (SPEC NFR-05: 0.5–1.0 m from the webcam).
MIN_FACE_SIZE = DEFAULT_MIN_FACE_PX
MAX_FACE_SIZE = DEFAULT_MAX_FACE_PX

# Largest head rotation, in degrees, that still yields a usable embedding.
# The spec's configuration section lists "max yaw = ±25°"; the same budget
# is applied to pitch and roll so a patient looking straight down is told
# to look up.
MAX_POSE_DEG = DEFAULT_MAX_YAW_DEG

# Frames are downscaled to this width before detection. Keeping the
# detection cheap keeps the preview responsive while still resolving a
# face that is well over the 80 px minimum.
DETECT_MAX_WIDTH = 640


# ── Occlusion detection (FR-02) ──────────────────────────────────────────────
#
# FR-02 requires the quality gate to "reject blurry, dark, occluded,
# multi-face" frames. Blur, darkness and face count are covered by the
# checks below; occlusion was missing entirely, which let a patient
# present a hand, a mask, a scarf or a phone in front of the face and
# still have the (partially hidden) face embedded and matched.
#
# How the heuristic works
# ------------------------
# The aligned 112×112 crop is mapped through the ArcFace template, so
# the anatomical regions are at *fixed* positions in the crop:
#
#   * left eye  ≈ (38.3, 51.7)      * right eye ≈ (73.5, 51.5)
#   * nose      ≈ (56.0, 71.7)      * mouth     ≈ (41.5, 92.4) … (70.7, 92.2)
#
# The two regions that actually decide whether a face is usable are the
# eye band and the mouth band, so both are tested as axis-aligned
# rectangles derived from those reference points.
#
# The texture measure is the **median absolute value of the Laplacian**
# of the region — deliberately *not* the variance. A painted-on mask
# (a rectangle, a piece of tape, a phone edge) has very high variance
# because of its hard borders, so a variance-based detector is fooled by
# the very edges that give the occlusion away. The median is dominated
# by the *interior* of the region, which is flat when covered, so it
# survives those edges.
#
# A region is only called "covered" when BOTH hold:
#
#   1. its texture is at or below a small absolute floor — a covered
#      region carries essentially no high-frequency detail at all; and
#   2. its texture is far below the whole-crop texture level — a face
#      that is genuinely low-texture all over (very smooth skin, a soft
#      focus) must not be flagged just because it is uniformly flat.
#
# Degenerate input (empty array, wrong crop size, a completely flat
# frame) yields no occlusion verdict: there is no evidence of a mask,
# the frame is simply unusable, and the brightness / blur checks already
# report that.

# Absolute floor on the median-absolute-Laplacian of a region, in gray
# levels per pixel. A genuinely detailed region (eyelashes, iris, lip
# texture) sits clearly above this; a covered region sits at ~0.
OCCLUSION_MIN_REGION_TEXTURE = 1.0

# How far below the whole-crop texture level a region must be before it
# counts as covered. 0.3 means "at most 30 % of the crop's own texture".
OCCLUSION_TEXTURE_RATIO = 0.3

# If the whole crop carries less than this much texture the frame is
# flat/degenerate and no occlusion verdict is produced.
OCCLUSION_MIN_WHOLE_TEXTURE = 0.5

# How much an occluded frame is penalised in the 0..1 quality score.
# A separate weight so a good-but-occluded frame scores strictly lower
# than an otherwise identical unoccluded one.
OCCLUSION_SCORE_PENALTY = 0.15


def _region_band(
    a: np.ndarray, b: np.ndarray, pad_x: float, pad_y: float
) -> tuple[int, int, int, int]:
    """
    Axis-aligned crop rectangle (x0, y0, x1, y1) spanning two reference
    points, padded outwards. Coordinates are clipped to the 112×112 crop.
    """
    x0 = int(max(0, np.floor(min(a[0], b[0]) - pad_x)))
    x1 = int(min(111, np.ceil(max(a[0], b[0]) + pad_x)))
    y0 = int(max(0, np.floor(min(a[1], b[1]) - pad_y)))
    y1 = int(min(111, np.ceil(max(a[1], b[1]) + pad_y)))
    return x0, y0, x1, y1


# Eye band: spans both eye reference points, padded a little so the
# eyelids (not just the pupil centres) are inside the rectangle.
OCCLUSION_EYE_BAND = _region_band(ARCFACE_DST[0], ARCFACE_DST[1], 10.0, 10.0)

# Mouth band: spans both mouth corners, padded so the whole lower face
# (which a hand or a phone covers) is inside the rectangle.
OCCLUSION_MOUTH_BAND = _region_band(ARCFACE_DST[3], ARCFACE_DST[4], 12.0, 10.0)


def _median_abs_laplacian(gray: np.ndarray) -> float:
    """Median of |Laplacian| over the whole array — the texture measure."""
    if gray.size == 0:
        return 0.0
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(np.median(np.abs(lap)))


def _region_texture(gray: np.ndarray, band: tuple[int, int, int, int]) -> float:
    """Median absolute Laplacian inside one crop rectangle."""
    x0, y0, x1, y1 = band
    region = gray[y0 : y1 + 1, x0 : x1 + 1]
    if region.size == 0:
        return 0.0
    return _median_abs_laplacian(region)


def detect_occlusion(aligned_bgr: np.ndarray) -> Optional[str]:
    """
    Heuristic occlusion detector for an aligned 112×112 BGR crop.

    Returns ``None`` when the face looks unoccluded, or a human-readable
    issue string (always containing the lowercase substring ``"occlu"``)
    when a critical region of the face appears to be covered.

    The detector is deliberately conservative: it only fires when a
    region is both *absolutely* flat and *relatively* flat compared with
    the rest of the crop, so an ordinary sharp, well-exposed face is
    never flagged.
    """
    if aligned_bgr is None:
        return None

    crop = np.asarray(aligned_bgr)
    if crop.ndim != 3 or crop.shape[0] != 112 or crop.shape[1] != 112:
        # Not an ArcFace-aligned crop — there is no region grid to test.
        return None
    if crop.shape[2] == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    if gray.size == 0:
        return None

    whole_texture = _median_abs_laplacian(gray)
    if whole_texture < OCCLUSION_MIN_WHOLE_TEXTURE:
        # Degenerate / uniformly flat frame: no evidence of a mask. The
        # brightness and blur checks already report this frame as unusable.
        return None

    threshold = min(
        OCCLUSION_MIN_REGION_TEXTURE, whole_texture * OCCLUSION_TEXTURE_RATIO
    )

    eye_texture = _region_texture(gray, OCCLUSION_EYE_BAND)
    mouth_texture = _region_texture(gray, OCCLUSION_MOUTH_BAND)

    eyes_covered = eye_texture <= threshold
    mouth_covered = mouth_texture <= threshold

    if eyes_covered and mouth_covered:
        return (
            "face is occluded (eye region and mouth region appear covered)"
        )
    if eyes_covered:
        return "face is occluded (eye region appears covered)"
    if mouth_covered:
        return "face is occluded (mouth region appears covered)"
    return None


def is_occluded(aligned_bgr: np.ndarray) -> bool:
    """Convenience alias: ``True`` when :func:`detect_occlusion` fires."""
    return detect_occlusion(aligned_bgr) is not None


# ── Data carriers ─────────────────────────────────────────────────────────────


@dataclass
class FaceInfo:
    """One detected face."""

    bbox: tuple[int, int, int, int]  # x, y, w, h in source pixels
    landmarks: np.ndarray  # (5, 2) float32, ArcFace order
    score: float
    pose: HeadPose = field(default_factory=lambda: HeadPose(0.0, 0.0, 0.0))
    ear: float = 0.0

    @property
    def size(self) -> int:
        """Shortest side of the bounding box, in source pixels."""
        return min(self.bbox[2], self.bbox[3])


@dataclass
class QualityReport:
    """Outcome of the quality gate for a single frame."""

    ok: bool
    score: float  # 0..1, how usable the frame is
    issues: list[str] = field(default_factory=list)
    sharpness: float = 0.0
    brightness: float = 0.0
    pose: HeadPose = field(default_factory=lambda: HeadPose(0.0, 0.0, 0.0))
    # FR-02 — True when the occlusion heuristic found a covered region.
    occluded: bool = False

    def summary(self) -> str:
        if self.ok:
            return "OK"
        return "; ".join(self.issues)


@dataclass
class FrameAnalysis:
    """Everything the UI needs to know about one processed frame."""

    faces: list[FaceInfo]
    quality: QualityReport
    aligned: Optional[np.ndarray]  # 112×112 BGR crop, None when gate failed
    annotated: Optional[np.ndarray]  # frame with overlay drawn on it
    face_count: int
    inference_ms: float
    # FR-07 — the *unaligned* 2.7x bbox crop that the passive anti-spoofing
    # model consumes. None when no face is present. This is deliberately NOT
    # the same as `aligned`: the anti-spoofing signal (print moire, screen
    # subpixel structure) depends on the unwarped pixel texture, so the
    # ArcFace-aligned 112x112 crop is not a valid substitute.
    crop_fas: Optional[np.ndarray] = None


# ── Helpers ───────────────────────────────────────────────────────────────────


def estimate_similarity(landmarks: np.ndarray, image_size: int = 112) -> np.ndarray:
    """
    Least-squares similarity transform mapping the 5 landmarks onto the
    ArcFace reference template. Equivalent to skimage's SimilarityTransform
    that the reference implementation uses: rotation + uniform scale +
    translation, no shear.
    """
    ratio = float(image_size) / 112.0
    dst = ARCFACE_DST * ratio
    matrix, _ = cv2.estimateAffinePartial2D(
        landmarks.astype(np.float32), dst, method=cv2.LMEDS
    )
    if matrix is None:
        raise ValueError("could not estimate the alignment transform")
    return matrix


def align_face(frame_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Warp the face described by ``landmarks`` into a 112×112 BGR crop."""
    matrix = estimate_similarity(landmarks, 112)
    return cv2.warpAffine(
        frame_bgr, matrix, (112, 112), borderValue=0.0
    )


def assess_quality(aligned_bgr: np.ndarray, face: FaceInfo) -> QualityReport:
    """
    Run the quality gate on an aligned crop.

    The thresholds are read from :mod:`recognition_config` on every call,
    so an Admin's edit of the ``config`` table takes effect on the very
    next frame — no restart required.
    """
    cfg = get_config()
    min_sharpness = cfg.min_sharpness
    min_brightness = cfg.min_brightness
    max_brightness = cfg.max_brightness
    min_face_px = cfg.min_face_px
    max_face_px = cfg.max_face_px
    max_pose_deg = cfg.max_yaw_deg

    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    issues: list[str] = []
    if sharpness < min_sharpness:
        issues.append(
            f"image is blurry (sharpness {sharpness:.0f} < {min_sharpness:.0f})"
        )
    if brightness < min_brightness:
        issues.append(
            f"too dark (brightness {brightness:.0f} < {min_brightness:.0f})"
        )
    elif brightness > max_brightness:
        issues.append(
            f"over-exposed (brightness {brightness:.0f} > {max_brightness:.0f})"
        )
    if face.size < min_face_px:
        issues.append(
            f"move closer (face is {face.size}px, need {min_face_px:.0f}px)"
        )
    elif face.size > max_face_px:
        issues.append(
            f"move back (face is {face.size}px, maximum {max_face_px:.0f}px)"
        )

    pose = face.pose
    if abs(pose.yaw) > max_pose_deg:
        issues.append(
            f"look straight ahead (yaw {pose.yaw:+.0f}°, "
            f"limit ±{max_pose_deg:.0f}°)"
        )
    elif abs(pose.pitch) > max_pose_deg:
        issues.append(
            f"look straight ahead (pitch {pose.pitch:+.0f}°, "
            f"limit ±{max_pose_deg:.0f}°)"
        )
    elif abs(pose.roll) > max_pose_deg:
        issues.append(
            f"level your head (roll {pose.roll:+.0f}°, "
            f"limit ±{max_pose_deg:.0f}°)"
        )

    # ── Occlusion (FR-02) ─────────────────────────────────────────────────
    # SPEC FR-02 lists "occluded" among the things this gate has to
    # reject. MediaPipe carries no occlusion flag, so :mod:`face_occlusion`
    # works from the *shape* of the detected face: a hand, a mask or a
    # pair of sunglasses deforms the surface the mesh is fitted to, and the
    # five ArcFace keypoints stop having the proportions of a face.
    #
    # The heuristic is a proxy and can only ever say "this geometry does
    # not look like a human face", never "there is a hand here" — but a
    # false positive would break every single capture, so its thresholds
    # are set far beyond the range of natural facial variation.
    occlusion = analyse_occlusion(face.landmarks, face.bbox, face.ear)
    if occlusion.occluded:
        issues.append(occlusion.reason)

    # FR-02 — occlusion. Checked *after* the blur / brightness / size / pose
    # checks so the existing issue ordering is preserved; the occlusion
    # issue is appended last.
    occlusion_issue = detect_occlusion(aligned_bgr)
    occluded = occlusion_issue is not None
    if occlusion_issue:
        issues.append(occlusion_issue)

    # 0..1 score: sharpness and brightness each contribute, the face size
    # contributes proportionally inside the working band, and a frontal
    # head contributes fully. A face outside the band (too small or too
    # large) scores proportionally less.
    sharp_score = min(1.0, sharpness / max(min_sharpness * 2, 1.0))
    if brightness < min_brightness:
        bright_score = brightness / max(min_brightness, 1.0)
    elif brightness > max_brightness:
        bright_score = max(0.0, 1.0 - (brightness - max_brightness) / 30.0)
    else:
        bright_score = 1.0
    if face.size < min_face_px:
        size_score = face.size / max(min_face_px, 1.0)
    elif face.size > max_face_px:
        # Decay linearly over one "band width" past the maximum, so a
        # grossly oversized face scores close to zero.
        span = max(max_face_px - min_face_px, 1.0)
        size_score = max(0.0, 1.0 - (face.size - max_face_px) / span)
    else:
        size_score = 1.0
    pose_score = max(0.0, 1.0 - pose.max_abs / max(max_pose_deg, 1.0))

    score = round(
        0.3 * sharp_score
        + 0.25 * bright_score
        + 0.25 * size_score
        + 0.2 * pose_score
        - (OCCLUSION_SCORE_PENALTY if occluded else 0.0),
        3,
    )
    score = max(0.0, min(1.0, score))

    return QualityReport(
        ok=not issues,
        score=score,
        issues=issues,
        sharpness=sharpness,
        brightness=brightness,
        pose=pose,
        occluded=occluded,
    )


def draw_overlay(
    frame_bgr: np.ndarray, faces: list[FaceInfo], quality: QualityReport
) -> np.ndarray:
    """
    Draw ONLY the face bounding boxes onto a copy of the frame.

    The camera preview is deliberately clean: no landmark dots, no detector
    score, no quality banner, no pose readout, no "no face detected" text.
    Everything that used to be painted on the video is now reported *below*
    the camera in the Streamlit panels instead, where it is readable and
    does not obscure the subject.

    The box colour still carries one bit of signal — green when the quality
    gate passes, amber when it does not — so the operator can see at a
    glance whether the frame is usable.
    """
    out = frame_bgr.copy()

    for face in faces:
        x, y, w, h = face.bbox
        colour = (0, 200, 0) if quality.ok else (0, 165, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)

    return out


# ── Pipeline ──────────────────────────────────────────────────────────────────


class FacePipeline:
    """
    Detector + aligner + quality gate + embedder, singleton per process.

    Holding the ONNX session and the MediaPipe landmarker here means both
    are loaded once and reused, instead of being re-created on every rerun
    of the Streamlit script.
    """

    _instance: Optional["FacePipeline"] = None

    def __init__(self) -> None:
        self.detector = LandmarkDetector.instance()
        self.embedder = EdgeFace.instance()
        # Warm both graphs up so the first real frame is not slowed down by
        # lazy kernel initialisation.
        self.embedder.embed(Image.new("RGB", (112, 112), (128, 128, 128)))
        self.detector.detect(np.full((240, 320, 3), 128, dtype=np.uint8))

    @classmethod
    def instance(cls) -> "FacePipeline":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def analyze(self, frame_bgr: np.ndarray) -> FrameAnalysis:
        """
        Run the full pipeline on one frame.

        Returns a :class:`FrameAnalysis`. ``aligned`` is only set when
        exactly one face was found and the quality gate passed, so callers
        can treat a non-None ``aligned`` as "this frame is usable".

        Each stage is timed separately and reported to
        :mod:`perf_probe`, so the kiosk's performance panel can say which
        stage is slow rather than only how slow the whole frame is. The
        timing calls cost microseconds and never change the result.
        """
        started = time.perf_counter()

        detect_started = time.perf_counter()
        raw_faces = self.detector.detect(frame_bgr)
        detect_ms = (time.perf_counter() - detect_started) * 1000.0

        faces = [
            FaceInfo(
                bbox=f.bbox,
                landmarks=f.landmarks,
                score=f.score,
                pose=f.pose,
                ear=f.ear,
            )
            for f in raw_faces
        ]

        aligned: Optional[np.ndarray] = None
        quality: QualityReport

        align_started = time.perf_counter()
        if len(faces) != 1:
            issues = []
            if not faces:
                issues.append("no face detected")
            else:
                issues.append(
                    f"{len(faces)} faces detected — only one person may be "
                    f"in front of the camera"
                )
            quality = QualityReport(ok=False, score=0.0, issues=issues)
        else:
            face = faces[0]
            aligned = align_face(frame_bgr, face.landmarks)
            quality = assess_quality(aligned, face)
        align_ms = (time.perf_counter() - align_started) * 1000.0

        # FR-07 — the unaligned crop for the passive anti-spoofing model.
        # The bbox comes from the 478-point MediaPipe mesh, so no second
        # detector is needed. A crop that falls outside the frame is not a
        # reason to fail the frame — the liveness check simply produces no
        # sample for it.
        crop_started = time.perf_counter()
        crop_fas: Optional[np.ndarray] = None
        if faces:
            try:
                crop_fas = crop_for_fas(frame_bgr, faces[0].bbox)
            except (ValueError, cv2.error):
                crop_fas = None
        crop_ms = (time.perf_counter() - crop_started) * 1000.0

        overlay_started = time.perf_counter()
        annotated = draw_overlay(frame_bgr, faces, quality)
        overlay_ms = (time.perf_counter() - overlay_started) * 1000.0
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        # Report the stage timings to the performance panel. This import
        # is local so the module stays importable without a Streamlit
        # runtime, and the counters are a no-op outside a session.
        try:
            import perf_probe

            counters = perf_probe.get_counters()
            counters.record_substage("detect", detect_ms)
            counters.record_substage("align", align_ms)
            counters.record_substage("crop", crop_ms)
            counters.record_substage("overlay", overlay_ms)
        except Exception:  # noqa: BLE001 - instrumentation must never break the frame
            pass

        return FrameAnalysis(
            faces=faces,
            quality=quality,
            aligned=aligned,
            annotated=annotated,
            face_count=len(faces),
            inference_ms=elapsed_ms,
            crop_fas=crop_fas,
        )

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        """Embed an aligned 112×112 BGR crop into a 512-d vector."""
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        return self.embedder.embed(Image.fromarray(rgb))
