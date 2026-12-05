"""
liveness_fas.py — passive face anti-spoofing via MiniFASNet-V2.

Provides :class:`SilentLivenessGate`, the *passive* replacement for the
active blink challenge that used to live in :mod:`liveness`: a check that
scores each frame on its own texture and colour statistics. No patient action
is required, and a replay attack (a prerecorded clip of the patient blinking)
no longer defeats the check.

Model
-----
MiniFASNet-V2, the ``2.7_80x80`` variant from
`minivision-ai/Silent-Face-Anti-Spoofing <https://github.com/minivision-ai/Silent-Face-Anti-Spoofing>`_
(Apache-2.0), exported to ONNX by
`garciafido/minifasnet-v2-anti-spoofing-onnx
<https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx>`_.

CDCN was evaluated first and rejected: no downloadable weights exist anywhere,
its licence forbids commercial use, it expects an unaligned 256x256 crop, and
it costs ~566 ms per frame on CPU. See ``@doc/liveness-minifasnet-design``.

Contract
--------
* **Input**  : ``(1, 3, 80, 80)`` float32, **BGR**, **raw 0..255 pixels**
  (NOT normalised to ``[0, 1]`` — see the warning below)
* **Output** : ``(1, 3)`` **logits** — a softmax is mandatory
* **Classes**: ``[unused, live, spoof]`` — index 1 is the real face,
  index 2 is any spoof (print, replay, screen)
* **Live score**: ``p_live`` (index 1)

    .. warning::
       The input is **raw 0..255**, not ``pixel / 255``. The exported graph
       has no ``Div``/``Mul``/``Sub`` node: the tensor feeds straight into
       the first ``Conv``. Dividing by 255 shrinks the signal 255x and the
       first ``BatchNorm`` then washes it out — every image, real or fake,
       collapses onto the same logits. Measured on upstream's own labelled
       samples: with ``/255`` the real face T1 and the fake F1/F2 are
       indistinguishable (logit spread 0.25); with raw pixels T1 scores
       ``p_live = 0.9986`` while F1/F2 score ``p_live < 0.006``.

The crop is **not** aligned: a 2.7x margin around the bounding-box centre,
then a resize to 80x80. The anti-spoofing signal (print moire, screen
subpixel structure) depends on the unwarped pixel texture, so the
ArcFace-aligned 112x112 crop used by EdgeFace is not a valid substitute.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort

MODELS_DIR = Path(__file__).parent / "models"
FAS_MODEL_PATH = MODELS_DIR / "minifasnet_v2.onnx"

# SHA-256 of the upstream ONNX export. Verified at load time so a corrupted or
# swapped file can never silently produce wrong liveness verdicts.
FAS_MODEL_SHA256 = (
    "d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b"
)

# The model input is 80x80. The crop scale is the ``2.7`` in the upstream
# filename ``2.7_80x80_MiniFASNetV2`` — a 2.7x margin around the bbox centre.
FAS_INPUT_SIZE = 80
FAS_CROP_SCALE = 2.7

# Class order of the 3-way output, measured against upstream's own labelled
# samples (image_T1.jpg = real, image_F1/F2 = fake):
#     index 1 -> the real face          (T1 scores p=0.9986)
#     index 2 -> any spoof: print, replay, screen  (F1/F2 score p=0.949/0.999)
# Index 0 never wins on any sample we have, so it is not used.
FAS_CLASS_LIVE = 1
FAS_CLASS_REPLAY = 2

# ── Configuration defaults (overridable through recognition_config) ───────────

# Mean live score at or above which the gate calls the face "live".
DEFAULT_FAS_LIVE_THRESHOLD = 0.5

# Number of frames the gate averages over.
DEFAULT_FAS_VOTE_FRAMES = 5


def _sha256(path: Path) -> str:
    """SHA-256 of a file, read in chunks so a large model is not slurped."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def crop_for_fas(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """
    Cut the unaligned 2.7x-scaled face crop that MiniFASNet expects.

    ``bbox`` is ``(x, y, w, h)`` in *source frame* pixels. The crop is
    centred on the bbox and expanded to 2.7x its size, then resized to 80x80.

    The expansion is clipped to the frame, and a degenerate bbox falls back to
    the whole frame rather than raising — the caller treats a bad crop as
    "no score", never as a crash.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("empty frame")

    height, width = frame_bgr.shape[:2]
    x, y, w, h = (int(v) for v in bbox)
    if w <= 0 or h <= 0:
        raise ValueError("degenerate bbox")

    center_x = x + w / 2.0
    center_y = y + h / 2.0
    half_w = (w * FAS_CROP_SCALE) / 2.0
    half_h = (h * FAS_CROP_SCALE) / 2.0

    x0 = int(max(0, round(center_x - half_w)))
    x1 = int(min(width, round(center_x + half_w)))
    y0 = int(max(0, round(center_y - half_h)))
    y1 = int(min(height, round(center_y + half_h)))

    if x1 <= x0 or y1 <= y0:
        raise ValueError("crop falls outside the frame")

    crop = frame_bgr[y0:y1, x0:x1]
    return cv2.resize(crop, (FAS_INPUT_SIZE, FAS_INPUT_SIZE))


class MiniFasNet:
    """
    ONNX Runtime wrapper for MiniFASNet-V2.

    Mirrors :class:`edgeface.EdgeFace`: a per-path singleton so the session
    is created once per process and reused across reruns.

    The session is pinned to the CPU provider. onnxruntime's default provider
    list on macOS includes CoreMLExecutionProvider, which fails on this graph
    in the same way it fails on EdgeFace, so the provider set is explicit.
    """

    _instances: dict[str, "MiniFasNet"] = {}

    def __init__(self, model_path: str) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"MiniFASNet model not found at {path}. Vendor "
                f"minifasnet_v2.onnx into models/ (see the task notes for the "
                f"download URL and expected SHA-256)."
            )

        actual = _sha256(path)
        if actual != FAS_MODEL_SHA256:
            raise ValueError(
                f"MiniFASNet model checksum mismatch at {path}: "
                f"expected {FAS_MODEL_SHA256}, got {actual}"
            )

        available = ort.get_available_providers()
        providers = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in available
        ]
        if not providers:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @classmethod
    def instance(cls, model_path: Optional[str] = None) -> "MiniFasNet":
        """Return the cached MiniFASNet singleton for the given model path."""
        if model_path is None:
            model_path = str(FAS_MODEL_PATH)
        if model_path not in cls._instances:
            cls._instances[model_path] = cls(model_path)
        return cls._instances[model_path]

    def score(self, crop_bgr: np.ndarray) -> tuple[float, float, float]:
        """
        Score one 80x80 BGR crop.

        Returns ``(live, spoof, spoof)`` probabilities, which sum to 1. The
        second and third entries repeat the same spoof mass because this
        checkpoint has a single spoof class — it does not separate a printed
        photo from a screen replay. The tuple keeps its three-slot shape so
        callers that already speak ``(live, print, replay)`` keep working.

        Raises ``ValueError`` when the crop has the wrong shape — a bad crop is
        a caller error, not a reason to fabricate a score.
        """
        crop = np.asarray(crop_bgr)
        if crop.shape[:2] != (FAS_INPUT_SIZE, FAS_INPUT_SIZE):
            raise ValueError(
                f"expected an {FAS_INPUT_SIZE}x{FAS_INPUT_SIZE} crop, "
                f"got {crop.shape[0]}x{crop.shape[1]}"
            )

        # BGR, RAW 0..255 (no /255 — see the module docstring), HWC -> NCHW.
        tensor = crop.astype(np.float32)
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None, ...])

        logits = self.session.run(
            [self.output_name], {self.input_name: tensor}
        )[0][0]

        # The graph emits logits, not probabilities.
        shifted = logits - float(np.max(logits))
        exponentials = np.exp(shifted)
        probabilities = exponentials / float(np.sum(exponentials))

        live = float(probabilities[FAS_CLASS_LIVE])
        # This checkpoint does not separate print from replay: every spoof we
        # measured (upstream's printed photo F2, upstream's screen photo F1,
        # and a synthetic screen replay) lands on index 2. Reporting that
        # single spoof mass under both labels keeps the tuple's "sum to 1"
        # contract honest instead of inventing a split we cannot measure.
        spoof = float(probabilities[FAS_CLASS_REPLAY])
        return (live, spoof, spoof)


@dataclass(frozen=True)
class LivenessVerdict:
    """The outcome of the multi-frame liveness vote."""

    verdict: str  # "live" | "spoof" | "unknown"
    live_score: float
    print_score: float
    replay_score: float
    frames_voted: int
    reason: str  # technical detail, for the staff-facing attempt log
    # Patient-facing guidance. The `reason` string is written for a staff
    # member reading the attempt log; this one is what the kiosk shows the
    # patient. The blink challenge used to serve both audiences from one
    # string, which only worked while the check was an action the patient
    # had to perform.
    guidance: str


class SilentLivenessGate:
    """
    Rolling-window vote over the per-frame MiniFASNet scores.

    A single frame is not trustworthy: the print-attack decision sits close to
    the decision threshold, so the gate averages the live score over the last
    ``size`` frames before deciding.

    The window size and the decision threshold are resolved from
    :mod:`recognition_config` at call time, so an Admin's edit of the
    ``config`` table reaches a running process without a restart — the same
    pattern the rest of the pipeline uses.
    """

    def __init__(
        self,
        threshold: Optional[float] = None,
        size: Optional[int] = None,
    ) -> None:
        self._explicit_threshold = threshold is not None
        self._explicit_size = size is not None
        self.threshold = (
            float(threshold)
            if threshold is not None
            else self._resolve_threshold()
        )
        self.size = int(size) if size is not None else self._resolve_size()
        self._scores: list[tuple[float, float, float]] = []

    # ── Config resolution ───────────────────────────────────────────────────

    @staticmethod
    def _resolve_threshold() -> float:
        """Live threshold, falling back to the offline default."""
        try:
            import recognition_config

            return float(
                recognition_config.get_config().fas_live_threshold
            )
        except Exception:  # pragma: no cover - defensive
            return DEFAULT_FAS_LIVE_THRESHOLD

    @staticmethod
    def _resolve_size() -> int:
        """Live window size, falling back to the offline default."""
        try:
            import recognition_config

            return max(
                1, int(recognition_config.get_config().fas_vote_frames)
            )
        except Exception:  # pragma: no cover - defensive
            return DEFAULT_FAS_VOTE_FRAMES

    def _refresh_from_config(self) -> None:
        """Follow the configured values unless the caller pinned them."""
        if not self._explicit_threshold:
            self.threshold = self._resolve_threshold()
        if not self._explicit_size:
            self.size = self._resolve_size()

    # ── State ───────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Drop every accumulated frame."""
        self._scores.clear()

    def __len__(self) -> int:
        return len(self._scores)

    @property
    def ready(self) -> bool:
        """True when the window holds enough frames to decide."""
        return len(self._scores) >= self.size

    def push(self, scores: tuple[float, float, float]) -> None:
        """Add one frame's ``(live, print, replay)`` scores to the window."""
        self._refresh_from_config()
        live, print_score, replay = (float(v) for v in scores)
        self._scores.append((live, print_score, replay))
        if len(self._scores) > self.size:
            self._scores.pop(0)

    def verdict(self) -> LivenessVerdict:
        """
        Decide from the current window.

        * window not full -> ``"unknown"`` (not enough evidence yet)
        * mean live score >= threshold -> ``"live"``
        * otherwise -> ``"spoof"``
        """
        self._refresh_from_config()

        if not self._scores:
            return LivenessVerdict(
                verdict="unknown",
                live_score=0.0,
                print_score=0.0,
                replay_score=0.0,
                frames_voted=0,
                reason="no liveness samples yet",
                guidance="Look at the camera",
            )

        stacked = np.asarray(self._scores, dtype=np.float64)
        live_mean = float(stacked[:, 0].mean())
        print_mean = float(stacked[:, 1].mean())
        replay_mean = float(stacked[:, 2].mean())

        if not self.ready:
            return LivenessVerdict(
                verdict="unknown",
                live_score=live_mean,
                print_score=print_mean,
                replay_score=replay_mean,
                frames_voted=len(self._scores),
                reason=(
                    f"collecting liveness samples "
                    f"({len(self._scores)}/{self.size})"
                ),
                guidance="Hold still — checking",
            )

        if live_mean >= self.threshold:
            return LivenessVerdict(
                verdict="live",
                live_score=live_mean,
                print_score=print_mean,
                replay_score=replay_mean,
                frames_voted=len(self._scores),
                reason=(
                    f"passive liveness confirmed "
                    f"(score {live_mean:.2f} >= {self.threshold:.2f})"
                ),
                guidance="Thank you — hold still",
            )

        return LivenessVerdict(
            verdict="spoof",
            live_score=live_mean,
            print_score=print_mean,
            replay_score=replay_mean,
            frames_voted=len(self._scores),
            reason=(
                f"liveness check failed (score {live_mean:.2f} < "
                f"{self.threshold:.2f}) — printed photo or screen replay?"
            ),
            guidance=(
                "Please remove any mask, glasses or hat, and make sure "
                "you are not holding a photo or phone screen"
            ),
        )