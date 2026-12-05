"""
face_occlusion.py — pragmatic occlusion heuristic for the FR-02 quality gate.

Why this module exists
----------------------
SPEC FR-02 requires the quality check to reject a blurry, dark, **occluded**
or multi-face frame. Blur, exposure and face count have direct
measurements (Laplacian variance, mean brightness, detection count).
Occlusion does not: MediaPipe's face mesh carries **no** "this pixel is
covered by a hand" flag, the detector does not expose per-landmark
visibility, and ``output_face_blendshapes`` is switched off in
:mod:`face_landmarker`. Nothing in the pipeline's input says "occluded".

So this module implements a *proxy*, and the docstring is deliberately
explicit about its limits: **every answer it gives is a guess about
geometry, not a detection of occlusion.** A face can be occluded and still
measure clean (see *Limitations*), and — worse for a clinical app — a
clean face must never be flagged, because a false positive breaks every
single capture.

The signals
-----------
The heuristic works on the **shape** of the detected face: an occluder
(a hand, a mask, a phone) physically deforms the surface MediaPipe fits
its mesh to, so the face stops having the proportions of a face. Every
measurement is a **ratio of two spans of the same face**, so the result is
invariant to the face's size in the frame, to its distance from the
camera and to its in-plane roll.

*Keypoint level* — the five ArcFace points the pipeline actually has
(``[left_eye, right_eye, nose, left_mouth, right_mouth]``):

1. **Eye span ÷ mouth span.** For a human face the two eye corners are
   roughly 1.2× further apart than the two mouth corners. A hand or a
   large pair of sunglasses over the eyes shrinks the *numerator*; a mask
   or a hand over the lower face shrinks the *denominator*. The two
   directions are treated **asymmetrically**, because they are not
   symmetric in nature: a wide-set-eye face is normal, a collapsed eye
   region is not, and a narrow mouth is normal, a collapsed lower face is
   not.
2. **Nose split** — where the nose tip sits between the eye line and the
   mouth line, as a fraction of that distance. A covered lower face pulls
   the mouth corners *up* towards the nose and a covered upper face pushes
   the nose *down*, so the split leaves its human range.
3. **Collapsed landmarks** — two of the five keypoints closer than
   :data:`DUPLICATE_EPS_FRACTION` of the face scale are the *same* point.
   A real face never has that; an occluder makes it happen. This is the
   most reliable of the three signals, and it is what catches the
   degenerate "the mouth corners landed on the nose tip" geometry.

Why ratios, and why bands instead of a single threshold
--------------------------------------------------------
A face mesh is not a rigid object: eye size, nose length and mouth width
vary enormously between people. A threshold on an *absolute* distance
would therefore reject real faces. Ratios of two spans of the same face
cancel both the size of the face and its position in the frame, and they
cancel the head width too, so they are stable across people.

Each ratio is compared against a **band** that is wide enough to hold
natural variation and a **margin** beyond which the score saturates.
Only a *gross* geometric distortion — the kind an occluder produces — can
push a ratio out of its band and far enough to reach the detection
threshold. That distance between "natural variation" and "detection" is
the main defence against the false positive that would break every real
capture.

The canonical values are *derived* from the ArcFace reference template
(:data:`CANONICAL_TEMPLATE`, a copy of ``face_pipeline.ARCFACE_DST``) by
the very same measurement function that measures a real face, so the
reference and the measurement can never drift apart.

Limitations (stated plainly)
----------------------------
* A mask that MediaPipe simply *fits the mesh onto* (the mesh conforms
  to the mask surface and the proportions stay canonical) is invisible to
  this heuristic. The mesh has no way of knowing there is fabric under
  its chin.
* Sunglasses do not necessarily collapse the eye corners either; the mesh
  is fitted to the frame. The eye-span signal catches sunglasses only
  when the frame is large enough to eat the eye landmarks.
* The pipeline reduces the 478-point mesh to the five ArcFace keypoints
  before the quality gate sees it, so the mesh-level signal is only
  available to a caller that hands over the full mesh explicitly.

Not admin-configurable (yet)
----------------------------
The thresholds are module-level constants. They are deliberately **not**
read from :mod:`recognition_config`, because adding a field to that
frozen configuration dataclass would mean editing a module owned by
another worker. When that module is next extended, the constants below
are the ones that should be promoted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

# ── Canonical frontal template ───────────────────────────────────────────────
#
# A copy of the ArcFace reference template (face_pipeline.ARCFACE_DST):
#
#   left eye   (38.2946, 51.6963)      right eye  (73.5318, 51.5014)
#   nose       (56.0252, 71.7366)
#   left mouth (41.5493, 92.3655)      right mouth(70.7299, 92.2041)
CANONICAL_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float64,
)

# Number of points in the keypoint set.
KEYPOINT_COUNT = 5

# A landmark array at least this long is treated as a full face mesh
# rather than as the five ArcFace keypoints.
MESH_MIN_POINTS = 64

# ── Human-plausibility bands ────────────────────────────────────────────────
#
# The bands below hold every human face the heuristic is expected to see.
# They are deliberately generous: the anthropometric spread of the
# corner-span ratio between individuals is roughly ±20 %, and the bands
# are wider than that on the side where a real face is common.

# Eye-corner span ÷ mouth-corner span.
#
# Lower edge: the eye region has been squashed (hand, large sunglasses).
# Upper edge: the lower face has been squashed (mask, hand over the chin).
#
# The upper edge is deliberately much looser than the lower one, because
# a narrow mouth is a normal human trait while a wide-set-eye face is
# rare but also not an occlusion.
EYE_MOUTH_RATIO_MIN = 0.78
EYE_MOUTH_RATIO_MAX = 2.15

# How far past a band edge a ratio has to go before its own score
# saturates at 1.0. The two margins are expressed in the same unit as
# their ratio.
EYE_MOUTH_MARGIN_LOW = 0.30
EYE_MOUTH_MARGIN_HIGH = 1.00

# Where the nose tip sits between the eye line and the mouth line.
#
# A human nose tip lands a little below the middle of that span; the
# canonical template measures 0.495.
NOSE_SPLIT_MIN = 0.28
NOSE_SPLIT_MAX = 0.74
NOSE_SPLIT_MARGIN_LOW = 0.15
NOSE_SPLIT_MARGIN_HIGH = 0.15

# ── Detection ────────────────────────────────────────────────────────────────

# Score (0..1) at which the face is reported as occluded. The score is
# the largest per-signal score, so 1.0 means "a signal is fully past its
# plausibility band".
OCCLUSION_THRESHOLD = 0.80

# Two keypoints closer than this fraction of the face scale are treated
# as the *same* point — the landmark collapse an occluder produces.
# The canonical template's closest pair (nose tip to mouth corner) is
# 40 % of the face scale, so 3 % leaves a very wide margin.
DUPLICATE_EPS_FRACTION = 0.03

# The score assigned to a detected landmark collapse. It is above the
# detection threshold on purpose: an exact duplicate of two facial
# keypoints is not something a human face does.
COLLAPSE_SCORE = 0.95

# ── Mesh-level signal ───────────────────────────────────────────────────────

# Radius, as a fraction of the mesh's largest inter-point distance, of
# the neighbourhood used to measure the local landmark density.
MESH_RADIUS_FRACTION = 0.05

# Density ratio (denser neighbourhood / median neighbourhood) at which
# the mesh-level score saturates. A real face mesh peaks around 3-5;
# a collapsed region is an order of magnitude denser.
MESH_DENSITY_FULL = 12.0

# Mesh share that saturates the concentration score, used as a second
# mesh-level signal.
MESH_CONCENTRATION_FULL = 0.20

# Grid cell size, as a fraction of the mesh's largest inter-point
# distance. Small enough to localise a collapsed region, large enough
# that a densely sampled face mesh does not pile up in one cell.
MESH_CELL_FRACTION = 0.02

# An Eye Aspect Ratio at or below this is a fully degenerate eye contour.
# It only *corroborates* an eye-region collapse, it can never trigger
# one: a blink collapses the EAR just as thoroughly as a hand over the
# eyes does.
EAR_DEGENERATE = 0.02


# ── Data carriers ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class OcclusionAnalysis:
    """Outcome of the occlusion heuristic for one detected face."""

    occluded: bool
    score: float  # 0..1, higher means "more likely occluded"
    reason: str  # the user-facing issue text (empty when not occluded)
    signals: dict[str, float] = field(default_factory=dict)
    mode: str = "keypoints"  # "keypoints" or "mesh"


# ── Helpers ──────────────────────────────────────────────────────────────────


def _as_points(landmarks: Any) -> np.ndarray:
    """
    Coerce a landmark array into an ``(N, 2)`` float64 point list.

    Non-finite rows (a MediaPipe landmark can carry NaN when the mesh is
    lost) are dropped rather than propagated into the ratios.
    """
    points = np.asarray(landmarks, dtype=np.float64)
    if points.ndim == 1 and points.size == 2:
        points = points.reshape(1, 2)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
        raise ValueError("landmarks must be an (N, 2) or (N, 3) array")

    points = points[:, :2]
    finite = np.isfinite(points).all(axis=1)
    return points[finite]


def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    """Full matrix of pairwise Euclidean distances between the points."""
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt((diff * diff).sum(axis=-1))


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two 2-D points."""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _sort_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Order two points by image x, so a mirrored feed does not matter."""
    return (a, b) if a[0] <= b[0] else (b, a)


def _band_score(
    value: float,
    low: float,
    high: float,
    margin_low: float,
    margin_high: float,
) -> float:
    """
    Score how far a value sits outside a plausibility band.

    Returns 0.0 inside the band and ramps linearly to 1.0 one margin
    outside the relevant edge.
    """
    if value < low:
        return min(1.0, (low - value) / max(margin_low, 1e-9))
    if value > high:
        return min(1.0, (value - high) / max(margin_high, 1e-9))
    return 0.0


def _measure_proportions(points: np.ndarray) -> dict[str, float]:
    """
    Measure the shape ratios of a five-point face.

    ``points`` are the ArcFace keypoints in the order
    ``[left_eye, right_eye, nose, left_mouth, right_mouth]`` (the order
    :mod:`face_landmarker` produces). Each horizontal pair is re-sorted by
    image position, so a mirrored camera feed does not change the result.
    """
    eye_l, eye_r = _sort_pair(points[0], points[1])
    mouth_l, mouth_r = _sort_pair(points[3], points[4])
    nose = points[2]

    eye_span = _distance(eye_l, eye_r)
    mouth_span = _distance(mouth_l, mouth_r)
    eye_mid = (eye_l + eye_r) * 0.5
    mouth_mid = (mouth_l + mouth_r) * 0.5
    eye_nose = _distance(eye_mid, nose)
    nose_mouth = _distance(nose, mouth_mid)

    distances = _pairwise_distances(points)
    scale = float(distances.max())
    if scale <= 1e-9:
        raise ValueError("degenerate landmark set")

    vertical = eye_nose + nose_mouth
    return {
        "eye_span": eye_span,
        "mouth_span": mouth_span,
        "eye_mouth_ratio": eye_span / max(mouth_span, 1e-6),
        "nose_split": (eye_nose / vertical) if vertical > 1e-9 else 0.5,
        "scale": scale,
    }


# The canonical proportions are measured with the very same function that
# measures a real face, so the reference and the measurement can never
# drift apart.
_CANONICAL = _measure_proportions(CANONICAL_TEMPLATE)

# Canonical eye-corner span ÷ mouth-corner span.
CANONICAL_EYE_MOUTH_RATIO = _CANONICAL["eye_mouth_ratio"]
# Canonical position of the nose tip between the eye and the mouth line.
CANONICAL_NOSE_SPLIT = _CANONICAL["nose_split"]


# ── Keypoint-level signal ────────────────────────────────────────────────────


def _analyse_keypoints(points: np.ndarray) -> OcclusionAnalysis:
    """Judge a five-point face from its proportions."""
    try:
        proportions = _measure_proportions(points)
    except ValueError:
        # Every keypoint sits on the same pixel: the mesh has collapsed.
        return OcclusionAnalysis(
            occluded=True,
            score=1.0,
            reason=(
                "face is partially occluded (mask, sunglasses or hand detected) "
                "- the face landmarks collapsed onto a single point"
            ),
            signals={"scale": 0.0},
            mode="keypoints",
        )

    scale = proportions["scale"]

    # ── Duplicate (collapsed) landmarks ────────────────────────────────────
    # Two keypoints closer than a few percent of the face scale are the
    # same point. A real face never has two of its five keypoints on top
    # of each other.
    distances = _pairwise_distances(points)
    off_diagonal = distances[np.triu_indices(points.shape[0], k=1)]
    smallest = float(off_diagonal.min()) if off_diagonal.size else scale
    collapsed = smallest < DUPLICATE_EPS_FRACTION * scale

    # ── Proportions ────────────────────────────────────────────────────────
    ratio = proportions["eye_mouth_ratio"]
    nose_split = proportions["nose_split"]

    # The eye region and the lower face are judged separately so the
    # reason string can say *which* part of the face looks covered.
    eye_score = _band_score(
        ratio,
        EYE_MOUTH_RATIO_MIN,
        EYE_MOUTH_RATIO_MAX,
        EYE_MOUTH_MARGIN_LOW,
        EYE_MOUTH_MARGIN_HIGH,
    )
    lower_score = _band_score(
        ratio,
        EYE_MOUTH_RATIO_MAX,
        EYE_MOUTH_RATIO_MAX,
        EYE_MOUTH_MARGIN_HIGH,
        EYE_MOUTH_MARGIN_HIGH,
    )
    split_score = _band_score(
        nose_split,
        NOSE_SPLIT_MIN,
        NOSE_SPLIT_MAX,
        NOSE_SPLIT_MARGIN_LOW,
        NOSE_SPLIT_MARGIN_HIGH,
    )
    lower_score = max(lower_score, split_score)

    score = max(eye_score, lower_score)
    if collapsed:
        score = max(score, COLLAPSE_SCORE)

    signals = {
        "eye_mouth_ratio": round(ratio, 4),
        "nose_split": round(nose_split, 4),
        "eye_score": round(eye_score, 4),
        "lower_face_score": round(lower_score, 4),
        "collapsed_landmarks": 1.0 if collapsed else 0.0,
    }

    if not (collapsed or score >= OCCLUSION_THRESHOLD):
        return OcclusionAnalysis(
            occluded=False,
            score=round(score, 3),
            reason="",
            signals=signals,
            mode="keypoints",
        )

    # ── Reason ─────────────────────────────────────────────────────────────
    if collapsed and eye_score >= lower_score:
        reason = (
            "face is partially occluded (mask, sunglasses or hand detected) "
            "- the eye landmarks collapsed onto each other"
        )
    elif collapsed:
        reason = (
            "face is partially occluded (mask, sunglasses or hand detected) "
            "- the mouth landmarks collapsed onto each other"
        )
    elif eye_score >= lower_score:
        reason = (
            "face is partially occluded (mask, sunglasses or hand detected) "
            "- the eye region is covered (the eye corners span "
            f"{ratio:.2f}× the mouth corners, expected "
            f"{CANONICAL_EYE_MOUTH_RATIO:.2f}×)"
        )
    elif split_score >= lower_score:
        reason = (
            "face is partially occluded (mask, sunglasses or hand detected) "
            "- the lower face is covered (the nose tip sits at "
            f"{nose_split:.2f} of the eye-to-mouth distance, expected "
            f"{CANONICAL_NOSE_SPLIT:.2f})"
        )
    else:
        reason = (
            "face is partially occluded (mask, sunglasses or hand detected) "
            "- the lower face is covered (the eye corners span "
            f"{ratio:.2f}× the mouth corners, expected "
            f"{CANONICAL_EYE_MOUTH_RATIO:.2f}×)"
        )

    return OcclusionAnalysis(
        occluded=True,
        score=round(score, 3),
        reason=reason,
        signals=signals,
        mode="keypoints",
    )


# ── Mesh-level signal ───────────────────────────────────────────────────────


def _analyse_mesh(points: np.ndarray) -> OcclusionAnalysis:
    """
    Judge a full face mesh by how concentrated its landmarks are.

    Two independent mesh-level signals are used:

    * **local density** — the number of landmarks inside a neighbourhood
      of radius :data:`MESH_RADIUS_FRACTION` of the face scale, divided
      by the median such count. A real face mesh is uneven (the lips and
      eyes are sampled more finely than the cheeks) but the ratio stays
      in single digits; a collapsed region is an order of magnitude
      denser.
    * **concentration** — the share of the mesh that falls into a single
      cell of a grid over the face.
    """
    distances = _pairwise_distances(points)
    scale = float(distances.max())
    if scale <= 1e-9:
        return OcclusionAnalysis(
            occluded=True,
            score=1.0,
            reason=(
                "face is partially occluded (mask, sunglasses or hand detected) "
                "- the face mesh collapsed onto a single point"
            ),
            signals={"scale": 0.0},
            mode="mesh",
        )

    # ── Local density ──────────────────────────────────────────────────────
    radius = MESH_RADIUS_FRACTION * scale
    counts = (distances <= radius).sum(axis=1) - 1  # exclude the point itself
    positive = counts[counts > 0]
    median_count = float(np.median(positive)) if positive.size else 0.0
    max_count = float(counts.max()) if counts.size else 0.0
    density_ratio = (
        max_count / median_count if median_count > 0 else (1e3 if max_count else 0.0)
    )

    # ── Concentration ──────────────────────────────────────────────────────
    cell = max(MESH_CELL_FRACTION * scale, 1e-6)
    cells = np.floor(points / cell).astype(np.int64)
    _, unique_counts = np.unique(cells, axis=0, return_counts=True)
    total = int(points.shape[0])
    concentration = float(unique_counts.max()) / float(total)

    signals = {
        "density_ratio": round(density_ratio, 4),
        "concentration": round(concentration, 4),
        "max_neighbours": round(max_count, 3),
        "median_neighbours": round(median_count, 3),
    }

    density_score = min(1.0, density_ratio / MESH_DENSITY_FULL)
    concentration_score = min(1.0, concentration / MESH_CONCENTRATION_FULL)
    score = max(density_score, concentration_score)

    if score < OCCLUSION_THRESHOLD:
        return OcclusionAnalysis(
            occluded=False,
            score=round(score, 3),
            reason="",
            signals=signals,
            mode="mesh",
        )

    return OcclusionAnalysis(
        occluded=True,
        score=round(score, 3),
        reason=(
            "face is partially occluded (mask, sunglasses or hand detected) "
            f"- {concentration * 100:.0f}% of the face landmarks collapsed "
            "onto a single spot"
        ),
        signals=signals,
        mode="mesh",
    )


# ── Public API ───────────────────────────────────────────────────────────────


def analyse_occlusion(
    landmarks: Any,
    bbox: Optional[tuple[int, int, int, int]] = None,
    ear: float = 0.0,
) -> OcclusionAnalysis:
    """
    Analyse one detected face for occlusion.

    ``landmarks`` is either the five ArcFace keypoints in the order
    ``[left_eye, right_eye, nose, left_mouth, right_mouth]``, or a full
    face mesh (≥ :data:`MESH_MIN_POINTS` points), in which case the
    mesh-level signal is used instead.

    ``bbox`` and ``ear`` are accepted so a caller can pass a whole
    detection through unchanged. The Eye Aspect Ratio only *corroborates*
    an eye-region collapse (a fully degenerate eye contour measures
    ≈ 0); it can never trigger a detection on its own, because a blink
    collapses the EAR just as thoroughly as a hand over the eyes does.

    Never raises for a malformed input: an unusable array yields
    "not occluded".
    """
    try:
        points = _as_points(landmarks)
    except (ValueError, TypeError):
        return OcclusionAnalysis(occluded=False, score=0.0, reason="")

    if points.shape[0] < 2:
        return OcclusionAnalysis(occluded=False, score=0.0, reason="")

    if points.shape[0] >= MESH_MIN_POINTS:
        return _analyse_mesh(points)

    if points.shape[0] == KEYPOINT_COUNT:
        analysis = _analyse_keypoints(points)
        if not analysis.occluded:
            return analysis
        # An eye-region collapse is much more believable when the eye
        # contour itself is degenerate as well.
        if ear <= EAR_DEGENERATE and "eye" in analysis.reason:
            analysis = OcclusionAnalysis(
                occluded=True,
                score=max(analysis.score, 0.99),
                reason=analysis.reason,
                signals=analysis.signals,
                mode=analysis.mode,
            )
        return analysis

    # Something in between: a handful of points that are neither the
    # keypoint set nor a mesh. Only the collapse signal is meaningful.
    distances = _pairwise_distances(points)
    scale = float(distances.max())
    if scale <= 1e-9:
        return OcclusionAnalysis(
            occluded=True,
            score=1.0,
            reason=(
                "face is partially occluded (mask, sunglasses or hand detected) "
                "- the face landmarks collapsed onto a single point"
            ),
            mode="keypoints",
        )
    off_diagonal = distances[np.triu_indices(points.shape[0], k=1)]
    smallest = float(off_diagonal.min()) if off_diagonal.size else scale
    collapsed = smallest < DUPLICATE_EPS_FRACTION * scale
    return OcclusionAnalysis(
        occluded=collapsed,
        score=COLLAPSE_SCORE if collapsed else 0.0,
        reason=(
            "face is partially occluded (mask, sunglasses or hand detected) "
            "- the face landmarks collapsed onto each other"
        )
        if collapsed
        else "",
        signals={"collapsed_landmarks": 1.0 if collapsed else 0.0},
        mode="keypoints",
    )


def detect_occlusion(
    landmarks: Any,
    bbox: Optional[tuple[int, int, int, int]] = None,
    ear: float = 0.0,
) -> tuple[bool, float]:
    """
    Return ``(is_occluded, score)`` for one detected face.

    ``score`` is 0..1 — the higher it is, the more the face geometry
    looks like something covered it. It is a *confidence*, not a
    certainty: the heuristic cannot tell a mask from an unusual face,
    and it says so in its reason string.
    """
    analysis = analyse_occlusion(landmarks, bbox, ear)
    return analysis.occluded, analysis.score


def describe(
    landmarks: Any,
    bbox: Optional[tuple[int, int, int, int]] = None,
    ear: float = 0.0,
) -> str:
    """
    The user-facing reason string for an occluded face.

    Returns an empty string when the face does **not** look occluded, so
    a caller can simply do ``if message: issues.append(message)``.
    """
    return analyse_occlusion(landmarks, bbox, ear).reason
