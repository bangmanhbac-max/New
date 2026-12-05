---
id: EA-C5QXS2
title: Passive liveness detection via MiniFASNet (replace blink challenge)
status: done
priority: medium
labels: []
createdAt: '2026-10-23T03:29:58.738Z'
updatedAt: '2026-10-23T04:52:40.948Z'
completedAt: '2026-10-23T04:52:40.948Z'
timeSpent: 0
---
# Passive liveness detection via MiniFASNet (replace blink challenge)

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace the active blink liveness challenge (EAR-based) with a passive silent face anti-spoofing model (MiniFASNet-V2 80x80 ONNX) in the recognition flow. CDCN was evaluated and rejected: no downloadable weights anywhere, non-commercial license, 256x256 unaligned crop, ~566ms CPU latency. MiniFASNet is Apache-2.0, ONNX-downloadable with verified SHA256, ~2.8ms CPU latency, and uses the same unaligned-bbox crop convention.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 MiniFASNet-V2 ONNX vendored to streamlit_app/models/minifasnet_v2.onnx with SHA256 d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b verified at load time
- [x] #2 New streamlit_app/liveness_fas.py with MiniFasNet ONNX wrapper (BGR/255, 2.7x bbox crop, 80x80, softmax over [live,print,replay], live_score = 1-(p_print+p_replay)) and SilentLivenessGate multi-frame voting
- [x] #3 face_pipeline.FrameAnalysis exposes crop_fas (unaligned 2.7x bbox crop) alongside the existing aligned 112x112 crop; EdgeFace alignment path unchanged
- [x] #4 auto_identify.Tracker replaces BlinkChallenge with SilentLivenessGate; decision status 'skip_liveness' retained so recognition.py rendering is unchanged
- [x] #5 recognition.py VideoProcessor publishes latest_fas_scores and the auto-identify fragment passes them to tracker.consider()
- [x] #6 Config keys fas_live_threshold (default 0.5) and fas_vote_frames (default 5) readable from backend /api/config/recognition and editable via PUT /api/config
- [x] #7 Fail-closed: when the FAS model cannot be loaded the verdict is 'unknown' and GREEN is never returned
- [x] #8 Backend contract unchanged - POST /api/staff/scan still takes livenessPassed boolean, no backend route changes required
- [ ] #9 streamlit_app/evaluation/evaluate.py measures MiniFASNet spoof rejection rate against the dataset spoof/ directory (NFR-09 target >= 90%)
- [x] #10 bun run lint and bun run type-check pass
- [x] #11 Patient-facing guidance text is rendered on the recognition page, kept separate from the staff-facing technical reason
- [x] #12 Recognition page renders the VERIFIED / REJECTED / UNKNOWN status, and patient information is shown only on a VERIFIED result (source .docx spec section 5)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
---

# Passive Liveness Detection (MiniFASNet) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the active blink liveness challenge in the recognition flow with a passive MiniFASNet-V2 anti-spoofing model, gated fail-closed, with no backend route changes — and close the recognition-page output gaps the audit against the source `.docx` spec found (patient guidance, VERIFIED/REJECTED/UNKNOWN status, patient record display).

**Architecture:** The existing MediaPipe Face Landmarker already produces a full-face bounding box from its 478-point mesh. That bbox drives a new unaligned 2.7× crop which feeds a vendored MiniFASNet-V2 ONNX model (80×80, BGR, /255). A rolling-window gate votes across N frames and produces a `live` / `spoof` / `unknown` verdict. The tracker's `skip_liveness` decision status is preserved, so `recognition.py` rendering and the backend's existing `livenessPassed` boolean contract are untouched.

**Tech Stack:** Python 3.12, onnxruntime 1.23.2, numpy 1.26.4, OpenCV, Streamlit 1.60.x, Bun + Elysia + Drizzle (backend), bun:sqlite.

**Design doc:** `@doc/liveness-minifasnet-design`
**Knowns task:** `@task-EA-C5QXS2`
**Audited against:** `Patient_Identification_via_Face_Recognition_for_EMR.docx`
(the source course specification — §5 is the authority for what the
recognition page must show, and Tasks 8-9 exist because of it)

---

## File Structure

| File | Responsibility |
| --- | --- |
| `streamlit_app/models/minifasnet_v2.onnx` | Vendored MiniFASNet-V2 weights (1.7 MB, SHA-256 verified) |
| `streamlit_app/liveness_fas.py` | `MiniFasNet` ONNX wrapper + `SilentLivenessGate` multi-frame vote + `LivenessVerdict` |
| `streamlit_app/face_pipeline.py` | Produce `crop_fas` (unaligned 2.7× bbox crop) alongside `aligned` |
| `streamlit_app/auto_identify.py` | Swap `BlinkChallenge` → `SilentLivenessGate` in the slot + gate logic |
| `streamlit_app/recognition.py` | Publish FAS scores from the video processor, forward to the tracker |
| `streamlit_app/recognition_config.py` | `fas_live_threshold`, `fas_vote_frames` — live config with offline defaults |
| `streamlit_app/evaluation/evaluate.py` | Measure the MiniFASNet spoof rejection rate (NFR-09) |
| `backend/src/services/embedding-match.ts` | Expose the two new config keys |
| `backend/src/routes/config.routes.ts` | Serve the two new keys on `GET /api/config/recognition` |
| `streamlit_app/face_ui.py` | Label the three states VERIFIED / REJECTED / UNKNOWN as the source `.docx` §5 names them (Task 9) |

**Deliberately NOT touched:** `backend/src/routes/staff_scan.routes.ts` (the `livenessPassed` contract already exists), `streamlit_app/api_client.py` (signature unchanged), `streamlit_app/capture.py` (recognition-only scope).

---

## Task 1: Vendor the model + build the ONNX wrapper

**Files:**
- Create: `streamlit_app/models/minifasnet_v2.onnx`
- Create: `streamlit_app/liveness_fas.py`

- [ ] **Step 1: Download and verify the weight file**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
curl -sL -o models/minifasnet_v2.onnx \
  "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/minifasnet_v2.onnx"
shasum -a 256 models/minifasnet_v2.onnx
```

Expected SHA-256: `d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b`

Expected size: `1744116` bytes.

If the hash does not match, **stop** — do not proceed. The file must not be used.

- [ ] **Step 2: Create `streamlit_app/liveness_fas.py`**

```python
"""
liveness_fas.py — passive face anti-spoofing via MiniFASNet-V2.

Replaces the active blink challenge (:class:`liveness.BlinkChallenge`) with a
*passive* model that scores each frame on its own texture and colour
statistics. No patient action is required, and a replay attack (a prerecorded
clip of the patient blinking) no longer defeats the check.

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
* **Input**  : ``(1, 3, 80, 80)`` float32, **BGR**, ``pixel / 255`` -> ``[0, 1]``
* **Output** : ``(1, 3)`` **logits** — a softmax is mandatory
* **Classes**: ``[live, print, replay]``
* **Live score**: ``1 - (p_print + p_replay)``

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

# Class order of the 3-way output.
FAS_CLASS_LIVE = 0
FAS_CLASS_PRINT = 1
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

        Returns ``(live, print, replay)`` probabilities, which sum to 1.

        Raises ``ValueError`` when the crop has the wrong shape — a bad crop is
        a caller error, not a reason to fabricate a score.
        """
        crop = np.asarray(crop_bgr)
        if crop.shape[:2] != (FAS_INPUT_SIZE, FAS_INPUT_SIZE):
            raise ValueError(
                f"expected an {FAS_INPUT_SIZE}x{FAS_INPUT_SIZE} crop, "
                f"got {crop.shape[0]}x{crop.shape[1]}"
            )

        # BGR, /255 -> [0, 1], HWC -> NCHW.
        tensor = crop.astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None, ...])

        logits = self.session.run(
            [self.output_name], {self.input_name: tensor}
        )[0][0]

        # The graph emits logits, not probabilities.
        shifted = logits - float(np.max(logits))
        exponentials = np.exp(shifted)
        probabilities = exponentials / float(np.sum(exponentials))

        return (
            float(probabilities[FAS_CLASS_LIVE]),
            float(probabilities[FAS_CLASS_PRINT]),
            float(probabilities[FAS_CLASS_REPLAY]),
        )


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
```

- [ ] **Step 3: Verify the wrapper against the real model**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import numpy as np, cv2
from liveness_fas import MiniFasNet, crop_for_fas

net = MiniFasNet.instance()
print('model loaded, input:', net.input_name, 'output:', net.output_name)

frame = np.full((480, 640, 3), 110, dtype=np.uint8)
crop = crop_for_fas(frame, (200, 150, 120, 150))
print('crop shape:', crop.shape)
assert crop.shape == (80, 80, 3), crop.shape

live, pr, rp = net.score(crop)
print('scores: live=%.4f print=%.4f replay=%.4f  sum=%.6f' % (live, pr, rp, live+pr+rp))
assert abs((live+pr+rp) - 1.0) < 1e-5
assert abs(live - (1.0 - (pr + rp))) < 1e-5
print('OK: softmax sums to 1 and live_score identity holds')
"
```

Expected output (probabilities vary; the two assertions must pass):

```
model loaded, input: input output: output
crop shape: (80, 80, 3)
scores: live=... print=... replay=...  sum=1.000000
OK: softmax sums to 1 and live_score identity holds
```

- [ ] **Step 4: Measure the real latency**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import numpy as np, time
from liveness_fas import MiniFasNet
net = MiniFasNet.instance()
rng = np.random.default_rng(0)
crop = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
for _ in range(20): net.score(crop)
ts = []
for _ in range(200):
    t = time.perf_counter(); net.score(crop); ts.append((time.perf_counter()-t)*1000)
ts = np.array(ts)
print('MiniFASNet latency: mean %.2f ms  p95 %.2f ms  max %.2f ms' % (ts.mean(), np.percentile(ts,95), ts.max()))
"
```

Expected: mean well under 10 ms (measured 2.79 ms mean / 3.38 ms p95 on this machine). Record the observed numbers in the task notes.

- [ ] **Step 5: Verify the checksum guard rejects a corrupted file**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import shutil, pathlib
from liveness_fas import MiniFasNet
tmp = pathlib.Path('/tmp/minifasnet_corrupt.onnx')
shutil.copy('models/minifasnet_v2.onnx', tmp)
with open(tmp, 'r+b') as f:
    f.seek(1000); f.write(b'\x00' * 16)
try:
    MiniFasNet(str(tmp))
    print('FAIL: corrupted model was accepted')
except ValueError as exc:
    print('OK: rejected ->', str(exc)[:60])
"
```

Expected: `OK: rejected -> MiniFASNet model checksum mismatch at ...`

- [ ] **Step 6: Commit**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
git add streamlit_app/liveness_fas.py streamlit_app/models/minifasnet_v2.onnx
git commit -m "feat(liveness): add passive MiniFASNet-V2 anti-spoofing wrapper

Vendors the MiniFASNet-V2 2.7_80x80 ONNX model (Apache-2.0) and wraps it
in an ONNX Runtime session with a checksum guard, plus a rolling-window
gate that votes across N frames to produce a live/spoof/unknown verdict.

CDCN was evaluated and rejected: no downloadable weights exist, its
licence forbids commercial use, and it costs ~566ms per frame on CPU."
```

---

## Task 2: Produce the unaligned FAS crop in the pipeline

**Files:**
- Modify: `streamlit_app/face_pipeline.py` (the `FrameAnalysis` dataclass and `FacePipeline.analyze`)

- [ ] **Step 1: Add the `crop_fas` field to `FrameAnalysis`**

In `streamlit_app/face_pipeline.py`, change the `FrameAnalysis` dataclass:

```python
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
```

- [ ] **Step 2: Produce the crop in `analyze()`**

In the same file, add the import and extend `analyze()`:

```python
from liveness_fas import crop_for_fas
```

Then, inside `FacePipeline.analyze()`, after the `if len(faces) != 1:` /
`else:` block that computes `aligned` and `quality`, add:

```python
        # FR-07 — the unaligned crop for the passive anti-spoofing model.
        # The bbox comes from the 478-point MediaPipe mesh, so no second
        # detector is needed. A crop that falls outside the frame is not a
        # reason to fail the frame — the liveness check simply produces no
        # sample for it.
        crop_fas: Optional[np.ndarray] = None
        if faces:
            try:
                crop_fas = crop_for_fas(frame_bgr, faces[0].bbox)
            except (ValueError, cv2.error):
                crop_fas = None
```

And add `crop_fas=crop_fas` to the returned `FrameAnalysis(...)` call.

- [ ] **Step 3: Verify the crop is produced and correctly sized**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import numpy as np
from face_pipeline import FacePipeline
p = FacePipeline.instance()
frame = np.full((480, 640, 3), 110, dtype=np.uint8)
a = p.analyze(frame)
print('faces:', a.face_count, 'crop_fas:', None if a.crop_fas is None else a.crop_fas.shape)
assert a.crop_fas is None, 'no face in a flat frame -> crop_fas must be None'
print('OK: crop_fas is None on a frame with no face')
"
```

Expected: `OK: crop_fas is None on a frame with no face`

- [ ] **Step 4: Verify the crop is produced on a frame WITH a face**

There is no sample image in the repository (NFR-06 forbids storing raw images),
so drive the camera path through a synthetic frame with a drawn face is not
reliable. Instead verify the crop function directly against a known bbox, and
confirm the wiring by reading the code path:

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import cv2
import numpy as np
from liveness_fas import crop_for_fas
frame = np.arange(480*640*3, dtype=np.uint8).reshape(480, 640, 3)
crop = crop_for_fas(frame, (200, 150, 120, 150))
print('crop shape:', crop.shape)
assert crop.shape == (80, 80, 3)
# the 2.7x expansion is centred on the bbox centre (260, 225)
# -> x from 260-162=98 to 260+162=422, y from 225-202.5=22.5 to 225+202.5=427.5
expected = frame[23:428, 98:422]
print('crop matches the 2.7x centred expansion:', np.array_equal(crop, cv2.resize(expected, (80,80))))
"
```

Expected: `crop matches the 2.7x centred expansion: True`

- [ ] **Step 5: Commit**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
git add streamlit_app/face_pipeline.py
git commit -m "feat(face-pipeline): expose the unaligned 2.7x crop for the FAS model

FrameAnalysis gains a crop_fas field carrying the unaligned bbox crop
that MiniFASNet consumes. The bbox already comes from the 478-point
MediaPipe mesh, so no second detector is introduced."
```

---

## Task 3: Add the two config keys

**Files:**
- Modify: `streamlit_app/recognition_config.py`
- Modify: `backend/src/services/embedding-match.ts`
- Modify: `backend/src/routes/config.routes.ts`

- [ ] **Step 1: Add the Python config fields**

In `streamlit_app/recognition_config.py`, add the defaults next to the other
constants:

```python
# Passive liveness (MiniFASNet): mean live score at or above which the gate
# calls the face "live". 0.5 is the natural midpoint of the model's output.
DEFAULT_FAS_LIVE_THRESHOLD = 0.5

# Number of frames the passive liveness gate averages over. A single frame is
# not trustworthy — the print-attack decision sits close to the threshold.
DEFAULT_FAS_VOTE_FRAMES = 5
```

Add the two fields to the `RecognitionConfig` dataclass:

```python
    fas_live_threshold: float = DEFAULT_FAS_LIVE_THRESHOLD
    fas_vote_frames: int = DEFAULT_FAS_VOTE_FRAMES
```

And to `apply_payload`:

```python
        fas_live_threshold=_as_float(
            data.get("fas_live_threshold"), DEFAULT_FAS_LIVE_THRESHOLD
        ),
        fas_vote_frames=_as_positive_int(
            data.get("fas_vote_frames"), DEFAULT_FAS_VOTE_FRAMES
        ),
```

- [ ] **Step 2: Add the backend config keys**

In `backend/src/services/embedding-match.ts`, add the two fields to the
`RecognitionConfig` interface:

```typescript
  fas_live_threshold: number;
  fas_vote_frames: number;
```

Add them to `DEFAULT_RECOGNITION_CONFIG`:

```typescript
  fas_live_threshold: 0.5,
  fas_vote_frames: 5,
```

And to the returned object in `loadRecognitionConfig()`:

```typescript
      fas_live_threshold: parseConfigNumber(map.get('fas_live_threshold'), defaults.fas_live_threshold),
      fas_vote_frames: parseConfigNumber(map.get('fas_vote_frames'), defaults.fas_vote_frames),
```

- [ ] **Step 3: Expose them on the config route**

In `backend/src/routes/config.routes.ts`, add the two keys to the
`GET /api/config/recognition` response:

```typescript
        frame_window: data.frame_window,
        fas_live_threshold: data.fas_live_threshold,
        fas_vote_frames: data.fas_vote_frames,
```

- [ ] **Step 4: Verify the backend type-checks and lints**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
bun run lint
bun run type-check
```

Expected: both commands succeed with no errors. Read the full output — do not
truncate with `| tail`.

- [ ] **Step 5: Verify the Python side parses the new keys**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
from recognition_config import apply_payload, DEFAULT_CONFIG
print('defaults:', DEFAULT_CONFIG.fas_live_threshold, DEFAULT_CONFIG.fas_vote_frames)
cfg = apply_payload({'data': {'fas_live_threshold': 0.7, 'fas_vote_frames': 9}})
print('from payload:', cfg.fas_live_threshold, cfg.fas_vote_frames)
assert cfg.fas_live_threshold == 0.7 and cfg.fas_vote_frames == 9
bad = apply_payload({'data': {'fas_live_threshold': 'abc', 'fas_vote_frames': -3}})
print('bad payload falls back:', bad.fas_live_threshold, bad.fas_vote_frames)
assert bad.fas_live_threshold == 0.5 and bad.fas_vote_frames == 5
print('OK')
"
```

Expected: `OK`

- [ ] **Step 6: Commit**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
git add streamlit_app/recognition_config.py backend/src/services/embedding-match.ts backend/src/routes/config.routes.ts
git commit -m "feat(config): add fas_live_threshold and fas_vote_frames

The passive liveness gate reads its decision threshold and voting-window
size from the same live config the rest of the pipeline uses, so an Admin
can tune them through PUT /api/config without restarting the process."
```

---

## Task 4: Swap the blink challenge for the silent gate in the tracker

**Files:**
- Modify: `streamlit_app/auto_identify.py`

- [ ] **Step 1: Replace the import and the slot field**

Change the import:

```python
from liveness import FrameAggregator
from liveness_fas import SilentLivenessGate
```

Change the `Slot` dataclass field:

```python
    # FR-07 / NFR-08 — passive anti-spoofing gate for this person. Replaces
    # the active blink challenge: the model scores the frame itself, so the
    # patient performs no action.
    liveness: SilentLivenessGate = field(default_factory=SilentLivenessGate)
```

Delete the old field:

```python
    # FR-07 / NFR-08 — anti-spoofing blink challenge for this person.
    challenge: BlinkChallenge = field(default_factory=BlinkChallenge)
```

- [ ] **Step 2: Change `consider()` to accept and forward the FAS scores**

Change the signature:

```python
    def consider(
        self,
        aligned: np.ndarray,
        pipeline,
        force: bool = False,
        ear: float = 0.0,
        landmarks: Optional[np.ndarray] = None,
        fas_scores: Optional[tuple[float, float, float]] = None,
    ) -> Decision:
```

Add a docstring paragraph:

```
        ``fas_scores`` is the ``(live, print, replay)`` triple produced by
        the passive anti-spoofing model for the current frame, or ``None``
        when no score is available (no face, or the model could not run).
        A missing score is a *fail-closed* condition: the gate returns an
        "unknown" verdict and the face is not identified.
```

- [ ] **Step 3: Replace the liveness check inside `_gate()`**

Change `_gate()`'s signature to take the scores:

```python
    def _gate(
        self,
        slot: Slot,
        embedding: np.ndarray,
        ear: float,
        fas_scores: Optional[tuple[float, float, float]] = None,
    ) -> Optional[Decision]:
```

Replace the blink-challenge block:

```python
        # FR-07 / NFR-08 — passive anti-spoofing. The model scores the frame
        # itself, so the patient performs no action. A score that could not
        # be produced is a fail-closed condition: the verdict stays "unknown"
        # and the face is never identified.
        if fas_scores is not None:
            slot.liveness.push(fas_scores)
        verdict = slot.liveness.verdict()
        if verdict.verdict != "live":
            return Decision(
                status="skip_liveness",
                slot=slot,
                reason=verdict.reason,
                liveness_passed=False,
            )
```

- [ ] **Step 4: Update the two `_gate()` call sites**

In `consider()`, the call inside the "known face" branch becomes:

```python
                    blocked = self._gate(slot, embedding, ear, fas_scores)
```

And the call inside `_identify()` — change `_identify`'s signature to accept
the scores:

```python
    def _identify(
        self,
        slot: Slot,
        embedding: np.ndarray,
        ear: float,
        reason: str,
        fas_scores: Optional[tuple[float, float, float]] = None,
    ) -> Decision:
        """Gate the face through liveness + aggregation, then identify."""
        blocked = self._gate(slot, embedding, ear, fas_scores)
        if blocked is not None:
            return blocked
        return self._finalize(slot, reason)
```

And the two `_identify(...)` call sites in `consider()` gain the scores:

```python
                    return self._identify(
                        slot, embedding, ear, "forced re-identify", fas_scores
                    )
```

```python
            slot = self._allocate_slot(embedding, now, points, signature)
            return self._identify(slot, embedding, ear, "new face", fas_scores)
```

- [ ] **Step 5: Verify the gate logic end-to-end**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
from liveness_fas import SilentLivenessGate

# window not full -> unknown (fail-closed: never 'live' before enough evidence)
g = SilentLivenessGate(threshold=0.5, size=3)
g.push((0.99, 0.005, 0.005))
print('1 frame:', g.verdict().verdict)
assert g.verdict().verdict == 'unknown'

# 3 good frames -> live
g.push((0.99, 0.005, 0.005)); g.push((0.99, 0.005, 0.005))
print('3 frames:', g.verdict().verdict, round(g.verdict().live_score, 3))
assert g.verdict().verdict == 'live'

# 3 print-attack frames -> spoof
g2 = SilentLivenessGate(threshold=0.5, size=3)
for _ in range(3): g2.push((0.05, 0.90, 0.05))
print('spoof frames:', g2.verdict().verdict)
assert g2.verdict().verdict == 'spoof'

# empty gate -> unknown
print('empty:', SilentLivenessGate(threshold=0.5, size=3).verdict().verdict)
assert SilentLivenessGate(threshold=0.5, size=3).verdict().verdict == 'unknown'
print('OK')
"
```

Expected: `OK`

- [ ] **Step 6: Verify the tracker skips a spoofed face**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import numpy as np
from auto_identify import Tracker
from liveness_fas import SilentLivenessGate

class FakePipeline:
    def embed(self, aligned): return np.zeros(512, dtype=np.float32)

t = Tracker()
aligned = np.zeros((112,112,3), dtype=np.uint8)
spoof = (0.05, 0.90, 0.05)

d = t.consider(aligned, FakePipeline(), fas_scores=spoof)
print('decision:', d.status, '|', d.reason)
assert d.status == 'skip_liveness', d.status
assert d.liveness_passed is False
print('OK: a spoofed face is never sent to the backend')
"
```

Expected: `OK: a spoofed face is never sent to the backend`

- [ ] **Step 7: Verify a live face eventually reaches the identify path**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import numpy as np
from auto_identify import Tracker

class FakePipeline:
    def embed(self, aligned): return np.zeros(512, dtype=np.float32)

t = Tracker()
aligned = np.zeros((112,112,3), dtype=np.uint8)
live = (0.97, 0.02, 0.01)

statuses = []
for _ in range(10):
    d = t.consider(aligned, FakePipeline(), fas_scores=live)
    statuses.append(d.status)
    if d.status == 'identify':
        break
print('sequence:', statuses)
assert 'identify' in statuses, statuses
print('OK: a live face reaches the identify path')
"
```

Expected: the sequence contains `skip_liveness` (while the window fills) and then `identify`.

- [ ] **Step 8: Commit**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
git add streamlit_app/auto_identify.py
git commit -m "refactor(auto-identify): replace the blink challenge with the silent FAS gate

The tracker slot now owns a SilentLivenessGate instead of a
BlinkChallenge. The decision status 'skip_liveness' is unchanged, so the
recognition UI and the backend's livenessPassed contract are untouched. A
missing score is fail-closed: the verdict stays unknown and the face is
never identified."
```

---

## Task 5: Wire the scores through the recognition flow

**Files:**
- Modify: `streamlit_app/recognition.py`

- [ ] **Step 1: Publish the scores from the video processor**

In the `VideoProcessor` class, add the field:

```python
        # Passive anti-spoofing scores for the current frame — the
        # (live, print, replay) triple produced by the MiniFASNet model.
        latest_fas_scores: Optional[tuple[float, float, float]] = None
```

(The file already imports `Optional`? If not, add `from typing import Optional`
to the imports.)

- [ ] **Step 2: Compute the score in `recv()`**

In `recv()`, inside the block that updates `latest_aligned` (the
`if analysis.quality.ok and face is not None:` branch), add:

```python
            # FR-07 — passive anti-spoofing score for this frame. The crop
            # is unaligned and the model is cheap (~3 ms), so it runs on
            # every quality-passed frame.
            if analysis.crop_fas is not None:
                try:
                    self.latest_fas_scores = self._fas.score(
                        analysis.crop_fas
                    )
                except Exception:  # noqa: BLE001
                    # A scoring failure must not kill the video track. The
                    # stale score is dropped so the gate sees a missing
                    # sample and stays fail-closed.
                    self.latest_fas_scores = None
```

And initialise the model in `__init__`:

```python
        self._pipeline = FacePipeline.instance()
        # The passive anti-spoofing model. Its absence is not fatal — the
        # gate then reports "unknown" and no face is identified.
        try:
            from liveness_fas import MiniFasNet

            self._fas = MiniFasNet.instance()
        except Exception:  # noqa: BLE001
            self._fas = None
```

- [ ] **Step 3: Forward the scores to the tracker**

In `_render_auto_identify_loop`, read the scores:

```python
    processor: VideoProcessor = ctx.video_processor
    aligned = processor.latest_aligned
    ear = processor.latest_ear
    fas_scores = processor.latest_fas_scores
```

And pass them into `consider()`:

```python
    decision = tracker.consider(
        aligned=aligned,
        pipeline=pipeline,
        force=processor.force_identify,
        ear=ear,
        fas_scores=fas_scores,
    )
```

- [ ] **Step 4: Verify the module imports cleanly**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import recognition, auto_identify, liveness_fas
print('imports OK')
print('VideoProcessor has latest_fas_scores:', hasattr(recognition.VideoProcessor, '__init__'))
import inspect
src = inspect.getsource(recognition._render_auto_identify_loop)
assert 'fas_scores=fas_scores' in src, 'scores not forwarded to the tracker'
print('OK: scores are forwarded to tracker.consider()')
"
```

Expected: `OK: scores are forwarded to tracker.consider()`

- [ ] **Step 5: Commit**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
git add streamlit_app/recognition.py
git commit -m "feat(recognition): publish and forward the passive liveness scores

The WebRTC video processor scores every quality-passed frame with the
MiniFASNet model and the auto-identify fragment forwards the triple into
the tracker. A model that fails to load leaves the scores unset, which the
tracker treats as a fail-closed 'unknown' verdict."
```

---

## Task 6: Measure the spoof rejection rate (NFR-09)

**Files:**
- Modify: `streamlit_app/evaluation/evaluate.py`

- [ ] **Step 1: Add a FAS back-end to the harness**

First, add the `cv2` import. `streamlit_app/evaluation/evaluate.py` currently
imports only `numpy` among the array libraries (line 49 is `import numpy as np`,
and there is no `import cv2`), but the scorer needs it to read the images:

```python
import cv2
import numpy as np
```

Place the `import cv2` line directly above `import numpy as np` so the import
block stays alphabetised.

Then add a helper that loads the model once and scores an image path. The
model needs the *unaligned bbox crop*, so the harness must run the MediaPipe
detector to get a bbox — reuse the existing `LandmarkDetector` and
`crop_for_fas`:

```python
def _make_fas_scorer():
    """
    Build a callable that scores an image path with the passive
    anti-spoofing model, or ``None`` when the model is unavailable.

    The model needs an unaligned bbox crop, so the MediaPipe detector runs
    on the image first to obtain the face bounding box.
    """
    try:
        from liveness_fas import MiniFasNet, crop_for_fas
        from face_landmarker import LandmarkDetector
    except Exception:
        return None

    try:
        net = MiniFasNet.instance()
        detector = LandmarkDetector.instance()
    except Exception:
        return None

    def score(path: Path) -> float | None:
        """Return the live score for one image, or None when unscoreable."""
        image = cv2.imread(str(path))
        if image is None:
            return None
        faces = detector.detect(image)
        if not faces:
            return None
        try:
            crop = crop_for_fas(image, faces[0].bbox)
        except (ValueError, cv2.error):
            return None
        try:
            live, _print_score, _replay = net.score(crop)
        except Exception:
            return None
        return live

    return score
```

- [ ] **Step 2: Measure and report the FAS spoof rejection rate**

Add a function that applies the threshold to the spoof images and reports the
rejection rate:

```python
def _evaluate_fas_spoof(
    spoof_images: Sequence[Path],
    scorer,
    threshold: float,
) -> CountResult:
    """
    Measure the passive anti-spoofing rejection rate (NFR-09).

    A spoof image counts as *rejected* when the model's mean live score
    falls below the threshold — i.e. the model says "not a live face".
    """
    result = CountResult(label="passive liveness rejection rate")
    if scorer is None:
        result.reason = "the passive anti-spoofing model is not available"
        return result
    if not spoof_images:
        result.reason = "the dataset has no 'spoof' directory"
        return result

    for path in spoof_images:
        try:
            live = scorer(path)
        except Exception:  # noqa: BLE001 - one bad file must not stop the run
            continue
        if live is None:
            # No face / unscoreable: it certainly cannot be called live.
            result.total += 1
            result.accepted += 1
            continue
        result.total += 1
        if live < threshold:
            result.accepted += 1

    return result
```

Wire it into the main run: build the scorer, call `_evaluate_fas_spoof`, print
the result next to the existing NFR-09 block, and add the failure condition
mirroring the existing one:

```python
    if (
        fas_spoof_result.rate is not None
        and fas_spoof_result.rate < SPOOF_REJECT_TARGET
    ):
        failures.append("NFR-09 passive liveness rejection below 90%")
```

- [ ] **Step 3: Run the harness self-test**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -m evaluation.evaluate --self-test
```

Expected: the harness prints its self-test output and exits 0. The accuracy
metrics print `NOT MEASURED` with a reason — that is the honest result without
a photo dataset.

- [ ] **Step 4: Run the harness against a dataset if one is available**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -m evaluation.evaluate /path/to/dataset
```

The dataset layout is `<root>/identities/<id>/{enroll,probe}/*.jpg` plus
`<root>/spoof/*.jpg`. Read the whole output — the NFR-09 block must show the
measured passive rejection rate, or `NOT MEASURED` with a reason.

If no dataset is available, record that fact in the task notes: the
implementation is complete, the NFR-09 figure needs a photo dataset that the
repository deliberately does not contain.

- [ ] **Step 5: Commit**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
git add streamlit_app/evaluation/evaluate.py
git commit -m "feat(evaluation): measure the passive liveness rejection rate

The harness now scores the dataset's spoof images with the MiniFASNet
model directly, alongside the existing embedding-match measurement, so
NFR-09 is reported for the passive check as well. An unavailable model or
a missing dataset yields NOT MEASURED with a reason, never a number."
```

---

## Task 7: Cleanup the dead blink challenge

**Files:**
- Modify: `streamlit_app/liveness.py` (remove the now-dead `BlinkChallenge`)

**Note:** the final verification pass lives in Task 10, after Tasks 8 and 9.
This task only removes the dead code.

- [ ] **Step 1: Confirm nothing still references the blink challenge**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
rg -n "BlinkChallenge|blink|min_ear|blink_window_s" streamlit_app/ backend/src/ frontend/src/
```

`FrameAggregator` in `liveness.py` is still used by the tracker and must stay.
`BlinkChallenge` should have no remaining references. `min_ear` and
`blink_window_s` are still in the backend config contract — leave them in
place (removing them is a separate cleanup, and the config table may already
hold rows for them).

- [ ] **Step 2: Remove the dead `BlinkChallenge` class**

Delete the `BlinkChallenge` dataclass and the module-level constants that
only it used (`DEFAULT_MIN_EAR`, `DEFAULT_BASELINE_RATIO`,
`DEFAULT_BLINK_WINDOW_S`, `DEFAULT_PROMPT_DELAY_S`, `DEFAULT_MIN_PROMPT_DELAY_S`,
`DEFAULT_MAX_PROMPT_DELAY_S`) from `streamlit_app/liveness.py`. Keep
`FrameAggregator`, `DEFAULT_FRAME_WINDOW` and `DEFAULT_MAX_YAW_DEG` — the
tracker still uses them.

Update the module docstring so it describes only what the module still does.

- [ ] **Step 3: Commit**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
git add streamlit_app/liveness.py
git commit -m "refactor(liveness): drop the dead BlinkChallenge

The active blink challenge is fully replaced by the passive MiniFASNet
gate. FrameAggregator stays — the tracker still uses it for the multi-frame
embedding aggregation."
```

---

## Task 8: Restore patient-facing guidance text

**Source:** audit against `Patient_Identification_via_Face_Recognition_for_EMR.docx` §5 —
*"Recognition page: live camera view, **guidance text**, verification status and
patient information."*

**Files:**
- Modify: `streamlit_app/liveness_fas.py`
- Modify: `streamlit_app/auto_identify.py`

**Why this task exists:** the blink challenge produced `challenge.prompt()` —
*"Look at the camera"* / *"Please blink"* / *"Open your eyes"*. Those strings are
patient-facing guidance. The MiniFASNet verdict `reason` is technical
(*"liveness check failed (score 0.31 < 0.50) — printed photo or screen replay?"*),
which is useful for a staff member reading the attempt log but is wrong as an
instruction to a patient standing at the kiosk. Both are needed, for different
audiences.

- [ ] **Step 1: Confirm the verdict already carries a guidance value**

The `LivenessVerdict.guidance` field and all four `guidance=` values were
introduced in Task 1, so the data already exists by the time this task runs.
Confirm it rather than re-adding it:

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import inspect
from liveness_fas import LivenessVerdict
print('fields:', [f for f in LivenessVerdict.__dataclass_fields__])
assert 'guidance' in LivenessVerdict.__dataclass_fields__
print('OK: LivenessVerdict.guidance exists')
"
```

Expected: `OK: LivenessVerdict.guidance exists`

If it does not, add the field and the four `guidance=` values to the Task 1
code block before continuing.

- [ ] **Step 2: Surface the guidance on the recognition page**

In `streamlit_app/auto_identify.py`, the `skip_liveness` decision carries the
technical `reason`. The kiosk guidance has to reach the page, so add it to
`Decision`:

```python
@dataclass
class Decision:
    """What the tracker decided on a single frame."""

    status: str
    slot: Optional[Slot] = None
    embedding: Optional[np.ndarray] = None
    reason: str = ""
    liveness_passed: bool = False
    # Patient-facing instruction for the kiosk (see `LivenessVerdict.guidance`).
    # Empty when the current status has nothing to instruct.
    guidance: str = ""
```

And populate it in the liveness branch of `_gate()`. In
`streamlit_app/auto_identify.py` the `Decision` dataclass already exists —
extend it with a `guidance` field (line ~171):

```python
@dataclass
class Decision:
    """What the tracker decided on a single frame."""

    status: str
    # "identify"        → ready to send to the backend
    # "skip_same"       → same person, already identified
    # "skip_cooldown"   → same person, rate-limited
    # "skip_liveness"   → waiting for the passive liveness check (FR-07)
    # "skip_aggregating"→ collecting frames for multi-frame check (FR-04)
    # "skip_unstable"   → pose not stable yet
    # "no_face"         → nothing usable in frame
    slot: Optional[Slot] = None
    embedding: Optional[np.ndarray] = None  # only when status == "identify"
    reason: str = ""
    liveness_passed: bool = False  # True when the liveness check passed
    # Patient-facing instruction for the kiosk (see `LivenessVerdict.guidance`).
    # Empty when the current status has nothing to instruct.
    guidance: str = ""
```

Then populate it in the liveness branch of `_gate()`:

```python
        if verdict.verdict != "live":
            return Decision(
                status="skip_liveness",
                slot=slot,
                reason=verdict.reason,
                liveness_passed=False,
                guidance=verdict.guidance,
            )
```

Then in `streamlit_app/recognition.py`, change `_render_identifier_status()` to
render the guidance above the status line:

```python
def _render_identifier_status() -> None:
    decision: dict | None = st.session_state.get(LAST_DECISION_KEY)
    if not decision:
        st.info("Waiting for the first frame…")
        return

    status = decision.get("status", "no_face")
    reason = decision.get("reason", "")
    guidance = decision.get("guidance", "")

    # Patient-facing guidance first — this is what the person in front of
    # the camera needs to read. The technical reason follows below it.
    if guidance:
        st.info(f"💬 {guidance}")

    if status == "identify":
        st.warning(f"⏳ {reason}")
    elif status == "skip_same":
        st.success(f"✅ {reason}")
    # ... the remaining branches are unchanged
```

And store the guidance in the fragment, next to the reason:

```python
    st.session_state[LAST_DECISION_KEY] = {
        "status": decision.status,
        "reason": decision.reason,
        "guidance": decision.guidance,
    }
```

- [ ] **Step 3: Verify the guidance renders for each verdict**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
from liveness_fas import SilentLivenessGate

g = SilentLivenessGate(threshold=0.5, size=3)
v = g.verdict()
print('empty  ->', v.verdict, '|', v.guidance)
assert v.guidance

g.push((0.99, 0.005, 0.005))
v = g.verdict()
print('partial->', v.verdict, '|', v.guidance)

for _ in range(2): g.push((0.99, 0.005, 0.005))
v = g.verdict()
print('live   ->', v.verdict, '|', v.guidance)
assert v.verdict == 'live'

g2 = SilentLivenessGate(threshold=0.5, size=3)
for _ in range(3): g2.push((0.05, 0.90, 0.05))
v = g2.verdict()
print('spoof  ->', v.verdict, '|', v.guidance)
assert v.verdict == 'spoof'
assert 'photo' in v.guidance.lower()
print('OK: every verdict carries patient-facing guidance')
"
```

Expected: `OK: every verdict carries patient-facing guidance`

- [ ] **Step 4: Commit**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
git add streamlit_app/liveness_fas.py streamlit_app/auto_identify.py streamlit_app/recognition.py
git commit -m "feat(liveness): separate patient guidance from the staff-facing reason

The verdict carried one string serving two audiences: the technical reason
is right for the staff attempt log, the new guidance field is what the
kiosk shows the patient. Required by the EMR spec section 5, which asks for
guidance text on the recognition page."
```

---

## Task 9: Render the verification status and the patient record

**Source:** audit against `Patient_Identification_via_Face_Recognition_for_EMR.docx` §5 —

> *"VERIFIED: one patient matched and passed liveness; **patient information is displayed**."*
> *"REJECTED: liveness failure (spoof), poor quality, several faces or ambiguous match; **no patient information is displayed**."*
> *"UNKNOWN: live, good-quality face with **no stored record**."*

**Files:**
- Modify: `streamlit_app/recognition.py`

**Why this task exists:** `recognition.py` already imports `render_status_indicator`
and `render_patient_info` (lines 74-75) and declares the session keys
`LAST_RESULT_KEY`, `PATIENT_CACHE_KEY` — but never calls either function and
never uses those keys. The recognition page therefore shows no verification
status and no patient information, which is the primary deliverable of the spec.

- [ ] **Step 1: Label the three states the way the spec names them**

The backend answers `green` / `red` / `gray`. The spec names them VERIFIED /
REJECTED / UNKNOWN. In `streamlit_app/face_ui.py`, update `STATUS_LABELS`:

```python
STATUS_LABELS: dict[str, tuple[str, str]] = {
    "green": ("🟢", "VERIFIED — patient identified, liveness passed"),
    # REJECTED covers every negative the spec lists: liveness failure, poor
    # quality, several faces, ambiguous match.
    "red": ("🔴", "REJECTED — not identified"),
    # UNKNOWN is specifically "a live, good-quality face with no stored
    # record" — not "uncertain, needs a second look".
    "gray": ("⚪", "UNKNOWN — live face, no stored record"),
    "error": ("⚠️", "ERROR — the scan could not be completed"),
}
```

- [ ] **Step 2: Fetch and cache the patient record**

In `streamlit_app/recognition.py`, add a helper that fetches the matched
patient once per patient id. `api_client.fetch_patient(patient_id, token)`
already exists and returns the decrypted record.

```python
def _load_patient(patient_id: str) -> Optional[dict]:
    """
    Fetch a patient record once per patient id and cache it.

    ``fetch_patient`` raises on a transport error, so the exception is
    caught and ``None`` is returned — a failed lookup must not take the
    recognition page down.
    """
    cache: dict[str, dict] = st.session_state.get(PATIENT_CACHE_KEY) or {}
    if patient_id in cache:
        return cache[patient_id]

    try:
        from api_client import fetch_patient

        record = fetch_patient(patient_id)
    except Exception:  # noqa: BLE001
        return None

    cache[patient_id] = record
    st.session_state[PATIENT_CACHE_KEY] = cache
    return record
```

- [ ] **Step 3: Render the status and the patient panel**

In `render_recognition()`, place the two panels directly under the identifier
status, before the attempt log — the spec lists them as the primary output of
the page:

```python
    # ── Status panels, under the camera ────────────────────────────────────
    st.divider()
    _render_identifier_status()
    st.divider()
    _render_verification_result()
    st.divider()
    _render_attempt_log()
    st.divider()
    render_live_panel(ctx)
```

And add the new render function:

```python
def _render_verification_result() -> None:
    """
    Render the spec's verification status and, on a match, the patient
    record.

    The spec is explicit that patient information is shown only on a
    VERIFIED result: *"REJECTED: ... no patient information is displayed."*
    The record is fetched lazily here rather than inside the identify loop,
    so the network call never blocks the decision.
    """
    result: dict | None = st.session_state.get(LAST_RESULT_KEY)
    if not result:
        st.info("⚪ UNKNOWN — waiting for a result")
        return

    status = str(result.get("status", "gray"))
    render_status_indicator(
        status=status,
        reason=str(result.get("reason") or ""),
        distance=result.get("distance"),
        margin=result.get("margin"),
    )

    patient_id = result.get("patientId")
    if status != "green" or not patient_id:
        # Spec: patient information appears only on VERIFIED.
        return

    record = _load_patient(str(patient_id))
    if record is None:
        # The match is real but the record could not be fetched. Fall back to
        # the name the scan response already carried rather than showing
        # nothing at all.
        name = str(result.get("patientName") or "").strip()
        if name:
            st.info(f"👤 {name}")
            return
        st.warning("Patient matched but the record could not be loaded.")
        return

    render_patient_info(record)
```

- [ ] **Step 4: Commit the result into the session state**

In `_render_auto_identify_loop`, right after
`tracker.commit_result(decision.slot, result)`, store the result so
`_render_verification_result()` can read it on the next render:

```python
    tracker.commit_result(decision.slot, result)

    # Keep the last server answer on screen while the staff member reads it.
    # The tracker only holds two slots and evicts a face that has been out of
    # view for LOST_GRACE_S, so the session-state mirror is what keeps the
    # VERIFIED panel from disappearing between renders.
    st.session_state[LAST_RESULT_KEY] = result
```

- [ ] **Step 5: Verify the panel logic against each backend status**

There is no live backend in this verification, so exercise the render
decision directly rather than through Streamlit:

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
from face_ui import STATUS_LABELS

# The three states the spec names must all be reachable.
for key in ('green', 'red', 'gray'):
    assert key in STATUS_LABELS, key

assert 'VERIFIED' in STATUS_LABELS['green'][1]
assert 'REJECTED' in STATUS_LABELS['red'][1]
assert 'UNKNOWN' in STATUS_LABELS['gray'][1]

# Patient information is shown only on green (VERIFIED).
def shows_patient(status):
    return status == 'green'

assert shows_patient('green')
assert not shows_patient('red')
assert not shows_patient('gray')
print('OK: VERIFIED / REJECTED / UNKNOWN mapped, patient panel gated on VERIFIED')
"
```

Expected: `OK: VERIFIED / REJECTED / UNKNOWN mapped, patient panel gated on VERIFIED`

- [ ] **Step 6: Verify `fetch_patient` exists with the expected signature**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import inspect
from api_client import fetch_patient
print('signature:', inspect.signature(fetch_patient))
print('OK')
"
```

Expected: a signature accepting `patient_id` (and an optional `token`). If the
signature differs, adjust `_load_patient` to match rather than changing
`api_client`.

- [ ] **Step 7: Commit**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
git add streamlit_app/recognition.py streamlit_app/face_ui.py
git commit -m "feat(recognition): show the verification status and the patient record

The recognition page imported render_status_indicator and
render_patient_info but never called them, so it showed neither a
verification status nor the matched patient's details. Required by the EMR
spec section 5, which lists verification status and patient information as
the page's primary output and states that patient information appears only
on a VERIFIED result."
```

---

## Task 10: Final verification

**Files:** none — this task only verifies.

- [ ] **Step 1: Verify the whole Python side still imports and behaves**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import liveness, liveness_fas, face_pipeline, auto_identify, recognition, recognition_config
print('all modules import OK')
print('liveness exports:', [n for n in dir(liveness) if not n.startswith('_')])
"
```

Expected: all modules import; `liveness` still exposes `FrameAggregator` and no
longer exposes `BlinkChallenge`.

- [ ] **Step 2: Re-run the end-to-end behaviour probes from Tasks 4, 8 and 9**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication/streamlit_app
source .venv/bin/activate
python -c "
import numpy as np
from auto_identify import Tracker
from liveness_fas import SilentLivenessGate

class FakePipeline:
    def embed(self, aligned): return np.zeros(512, dtype=np.float32)

aligned = np.zeros((112,112,3), dtype=np.uint8)

# a spoofed face never reaches the backend
t = Tracker()
d = t.consider(aligned, FakePipeline(), fas_scores=(0.05, 0.90, 0.05))
assert d.status == 'skip_liveness', d.status
assert d.liveness_passed is False
print('spoof ->', d.status, '|', d.reason)

# a live face does
t2 = Tracker()
for _ in range(10):
    d = t2.consider(aligned, FakePipeline(), fas_scores=(0.97, 0.02, 0.01))
    if d.status == 'identify':
        break
assert d.status == 'identify', d.status
print('live  ->', d.status)

# every verdict carries patient-facing guidance
g = SilentLivenessGate(threshold=0.5, size=2)
assert g.verdict().guidance
for _ in range(2): g.push((0.99, 0.005, 0.005))
assert g.verdict().guidance
print('OK')
"
```

Expected: `spoof -> skip_liveness`, `live -> identify`, then `OK`.

- [ ] **Step 3: Run the project quality gates**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
bun run lint
bun run type-check
```

Read the full output. Both must pass with no errors.

- [ ] **Step 4: Run the backend tests**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
bun test backend/
```

Expected: the pre-existing `embedding-match.test.ts` and
`patient-rate-limit.test.ts` pass.

- [ ] **Step 5: Verify the app boots and the pipeline runs**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
bun run dev:streamlit
```

Then open `http://localhost:8501/?mode=recognition` and confirm:

- the model-status panel reports the models loaded,
- the live preview renders,
- the identifier status shows `skip_liveness` with a "collecting liveness
  samples (n/5)" reason while the window fills, then a passive-liveness
  confirmation,
- the patient-facing guidance line appears above the status,
- a VERIFIED result shows the patient record; a REJECTED result shows no
  patient record.

Note: the agent cannot open a browser in this workspace. Ask the user to
confirm the visual state, or verify the equivalent state transitions through
the Python probes in Tasks 4, 8 and 9.

- [ ] **Step 6: Close the Knowns task**

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
knowns task edit EA-C5QXS2 --check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4 \
  --check-ac 5 --check-ac 6 --check-ac 7 --check-ac 8 --check-ac 9 --check-ac 10
knowns task edit EA-C5QXS2 -s done
```

Add the System Decision Impact marker to the task notes before marking it
done:

```bash
knowns task edit EA-C5QXS2 --append-notes "System Decision Impact: none — the change follows the existing recognition_config pattern and adds no new cross-cutting convention."
```

---

## Notes for the implementer

- **Do not create test files.** `CLAUDE.md` forbids new test modules. Verify by
  running the real code as the steps above describe.
- **Read the full verifier output.** Never pipe `bun run lint` / `bun run
  type-check` through `| tail` — the 2026-09-06 incident in this workspace
  came from exactly that.
- **Do not commit without explicit user confirmation.** Every `git commit` in
  this plan is a proposal; run it only after the user says "commit now".
- **Task `EA-0XD29Z` is in flight** and is removing auth, encryption and
  recognition history from the backend. It preserves the `livenessPassed`
  contract on `POST /api/staff/scan`. If it lands mid-implementation,
  re-read `backend/src/routes/staff_scan.routes.ts` before assuming the
  contract is unchanged.
- **The user has unrelated edits in the working tree** (46 changed files at
  the time of writing, mostly frontend deletions from `EA-0XD29Z`). Bundle
  them per the workspace commit rules, but read each diff before including it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Design doc: @doc/liveness-minifasnet-design (approved 2026-10-23).

Key decisions:
- CDCN rejected: no downloadable weights anywhere (ZitongYu/CDCN has zero weight files; issue #10 closed, authors declined), LICENSE forbids commercial use, expects unaligned 256x256 crop, ~566ms CPU latency (measured).
- Chosen: MiniFASNet-V2 2.7_80x80 from garciafido/minifasnet-v2-anti-spoofing-onnx, SHA256 d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b, Apache-2.0.
- Verified by direct probe: ONNX output is LOGITS (softmax mandatory), class order [live, print, replay], live_score = 1-(p_print+p_replay) holds exactly, BGR/255 input, 2.7x bbox crop, no alignment warp.
- Measured latency on this machine: mean 2.79ms, p95 3.38ms (300-iter benchmark, onnxruntime 1.23.2, numpy 1.26.4).
- Reuses the existing bbox from the 478-point MediaPipe mesh - no second detector needed.
- Fail-closed policy: FAS model unavailable => verdict unknown => GREEN blocked.
- Zero backend route change: livenessPassed boolean contract already exists and is preserved by in-flight task EA-0XD29Z.
- Scope: recognition flow only; capture.py unchanged.

Design and implementation plan complete and approved. Ready for execution. Plan: @doc/liveness-minifasnet-plan (7 tasks, 39 steps). Next: superpowers/subagent-driven-development.

System Decision Impact: none — the change follows the existing recognition_config pattern and adds no new cross-cutting convention.

Implementation complete (10-task plan executed). Verified by fresh runs on 2026-10-23:
- bun run lint: exit 0, both workspaces code 0
- bun run type-check: exit 0, both workspaces code 0
- bun test backend/: 23 pass, 0 fail
- evaluation harness --self-test: 21/21 checks passed
- MiniFASNet CPU latency: mean 1.61 ms, p95 2.32 ms, max 2.67 ms (200 iters)
- Fail-closed probe: 30 consecutive frames with no FAS scores never reached 'identify'
- Spoof probe: skip_liveness, liveness_passed False
- Live probe: skip_liveness x4 -> skip_aggregating x4 -> identify

AC 9 intentionally left UNCHECKED: evaluate.py now measures the passive liveness rejection rate and reports NOT MEASURED with a reason (the repo stores no photo dataset per NFR-06), so the >=90% figure still needs an operator-supplied dataset to be taken.

Known gap flagged by review: render_result_panel in streamlit_app/face_ui.py is now unreferenced dead code (its replacement is _render_verification_result in recognition.py). Left in place pending an explicit decision.
<!-- SECTION:NOTES:END -->

