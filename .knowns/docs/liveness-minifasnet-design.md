---
id: doc-5ff7773107a73330b1a031ea09c9b304
title: Passive Liveness Detection (MiniFASNet) — Design
description: Design for replacing the active blink challenge with a passive MiniFASNet-V2 anti-spoofing model in the recognition flow. Covers why CDCN was rejected, the chosen model, architecture, config keys, fail-closed policy, and verification.
createdAt: '2026-10-23T03:31:19.526Z'
updatedAt: '2026-10-23T03:31:38.799Z'
tags:
  - liveness
  - design
---

# Passive Liveness Detection (MiniFASNet) — Design

> Task: `@task-EA-C5QXS2` — Passive liveness detection via MiniFASNet (replace blink challenge)
> Status: design approved, pending implementation plan
> Date: 2026-10-23

---

## 1. Problem

The recognition flow currently gates every identification on an **active** blink
challenge (`liveness.BlinkChallenge`): the patient is prompted to blink, and the
Eye Aspect Ratio must drop below a threshold and recover.

Two problems with this:

- **Active = friction.** The patient must understand the instruction and perform
  an action while standing at a kiosk. Every recognition costs at least one
  prompt delay (0.8–2.5 s, randomized) plus the blink itself.
- **Blink is not the threat.** NFR-09 requires rejecting *printed photos* and
  *phone screens*. A blink challenge does reject a still photo (a print cannot
  blink) but it does **not** reject a replay attack — a prerecorded clip of the
  patient blinking defeats it. The random prompt delay narrows the window for
  a replay, but does not close it.

A **passive** model evaluates the frame itself and needs no patient action.

---

## 2. Why not CDCN

CDCN (Central Difference Convolutional Networks, CVPR 2020) was the requested
model. It was investigated in depth and **rejected** for this project:

| Blocker | Detail |
| --- | --- |
| **No weights** | `ZitongYu/CDCN` contains **zero** weight files. [Issue #10](https://github.com/ZitongYu/CDCN/issues/10) asking for pretrained models was closed with the authors declining to release them. The `.pkl` names in the source are hardcoded `torch.load` paths, not provided artifacts. |
| **No ONNX anywhere** | No CDCN FAS model on HuggingFace. The one third-party CDCN++ ONNX (`Roll-Face/anti-spoofing` → `88_CDCNpp_zalo.onnx`) is a **404** on every branch. |
| **License blocks it** | The CDCN `LICENSE` states: *"It is just for research purpose, and commercial use should be contacted with authors first."* An EMR authentication product is commercial. |
| **Wrong input contract** | CDCN expects an **unaligned** axis-aligned bbox crop at **256×256**, normalized `(img − 127.5)/128` → `[-1, 1]`, fed as RGB. The project only produces an ArcFace-aligned 112×112 crop today. |
| **Not real-time on CPU** | Measured on an i9-9880H (16 cores) with ONNX Runtime CPU EP: CDCN **566 ms** (4 threads) / **1641 ms** (1 thread) per frame; CDCN++ **572 ms** (4 threads) / **1424 ms** (1 thread). MiniFASNet-V2 on the same machine: **2.27 ms** (4 threads) / **2.64 ms** (1 thread). The project is an interactive kiosk. *(CDCN numbers come from a PyTorch re-implementation of the official `ZitongYu/CDCN` architecture exported to ONNX with **random weights** — no pretrained weights exist to export. Only the inference COST is meaningful; outputs are not.)* |

**Decision:** use **MiniFASNet-V2 (80×80)** from
[minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
(Apache-2.0, commercial-friendly). It is the same *family* of solution —
a silent/passive face anti-spoofing CNN that scores each frame on its own
texture and color statistics — and it shares CDCN's input convention
(unaligned bbox crop, no alignment warp).

---

## 3. Chosen model

**MiniFASNet-V2, `2.7_80x80` variant.**

| Property | Value |
| --- | --- |
| ONNX source | `garciafido/minifasnet-v2-anti-spoofing-onnx` (HuggingFace) |
| SHA-256 | `d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b` |
| Size | 1 744 116 bytes (1.7 MB) |
| License | Apache-2.0 (upstream) |
| Input | `(1, 3, 80, 80)` float32, **BGR**, `/255` → `[0, 1]` |
| Output | `(1, 3)` **logits** — softmax required |
| Class order | `[live, print, replay]` |
| Live score | `1 − (p_print + p_replay)` |
| Latency (measured, this machine) | mean **2.79 ms**, median 2.74 ms, p95 3.38 ms, min 2.17 ms (300-iteration benchmark); a shorter 200-iteration re-run measured median **2.64 ms** (1 thread) / **2.27 ms** (4 threads) |

### Verified facts (measured, not assumed)

- The ONNX output is **logits**, not probabilities. A zero-input probe returns
  `[-3.4480898, -0.7002985, 4.149278]` — softmax is mandatory.
- After softmax the three probabilities sum to 1.0 and
  `1 − (p_print + p_replay) == p_live` holds exactly (atol 1e-6).
- The crop is **not** aligned: 2.7× scale margin around the bbox centre, then
  resize to 80×80. This matches the `2.7_80x80` filename prefix.

### Deployment

The weight file is **vendored into the repository** at
`streamlit_app/models/minifasnet_v2.onnx`, exactly like the existing
`edgeface_base.onnx` and `face_landmarker.task`. Nothing is downloaded at
runtime — NFR-06 requires a fully offline system.

The SHA-256 is verified when the model is loaded. A mismatch is treated as a
load failure (see §6).

---

## 4. Architecture

Liveness runs **on the same frame** as recognition. There is no second video
path and no second detector.

```
                    ┌──────────────────────────────────────┐
webcam frame ──────►│ FacePipeline.analyze(bgr)            │
                    │   ├─ MediaPipe → 478 lm, bbox, pose   │
                    │   ├─ align → 112×112  → EdgeFace      │  ← UNCHANGED
                    │   └─ quality gate (blur/bright/occ)   │  ← UNCHANGED
                    └──────────────┬───────────────────────┘
                                   │ FrameAnalysis
                                   │   .faces[0].bbox  (from the 478-pt mesh)
                                   │   .crop_fas       (unaligned 2.7× crop)
                                   ▼
              ┌──────────────────────────────────────────┐
              │ MiniFasNet.score(crop_fas)                │  ← NEW, ~2.8 ms
              │   softmax(logits) → live/print/replay     │
              └──────────────┬───────────────────────────┘
                             ▼
              ┌──────────────────────────────────────────┐
              │ SilentLivenessGate — multi-frame vote     │  ← NEW
              │   rolling window of N frames              │
              │   mean(live_score) vs fas_live_threshold  │
              │   → verdict: live | spoof | unknown        │
              └──────────────┬───────────────────────────┘
                             ▼
              ┌──────────────────────────────────────────┐
              │ Tracker._gate()  (auto_identify.py)        │  ← MODIFIED
              │   verdict != "live" → skip_liveness        │
              └──────────────┬───────────────────────────┘
                             ▼
                    POST /api/staff/scan
                    { embedding, livenessPassed }
```

### The bbox is already there

`LandmarkDetector.detect()` computes `bbox` via `_bbox_from_landmarks(all_points[:, :2])`
— i.e. from the **full 478-point mesh**, not the 5 ArcFace points. It is
therefore already a full-face bounding box and can drive the unaligned crop
directly. **No second detector is needed.**

### Two crops, two purposes

| Crop | Size | Consumer | Alignment |
| --- | --- | --- | --- |
| `aligned` | 112×112 | EdgeFace embedding | ArcFace similarity transform (unchanged) |
| `crop_fas` | 80×80 | MiniFASNet | unaligned bbox crop (new) |

The two are **not** interchangeable. Feeding the aligned crop to MiniFASNet
would silently degrade accuracy, because the anti-spoofing signal (print moiré,
screen subpixel structure) depends on the unwarped pixel texture.

---

## 5. Component changes

### 5.1 `streamlit_app/liveness_fas.py` (new)

```python
@dataclass(frozen=True)
class LivenessVerdict:
    verdict: str        # "live" | "spoof" | "unknown"
    live_score: float   # 0..1
    print_score: float
    replay_score: float
    frames_voted: int
    reason: str


class MiniFasNet:
    """ONNX Runtime wrapper. Singleton per model path, like ``EdgeFace``."""
    @classmethod
    def instance(cls, model_path: str | None = None) -> "MiniFasNet": ...
    def score(self, crop_bgr: np.ndarray) -> tuple[float, float, float]:
        """Return (live, print, replay) probabilities for an 80×80 BGR crop."""


class SilentLivenessGate:
    """Rolling-window vote over the per-frame live scores."""
    def push(self, scores: tuple[float, float, float]) -> None: ...
    def verdict(self) -> LivenessVerdict: ...
    def reset(self) -> None: ...
```

The gate keeps the last `fas_vote_frames` scores and compares their **mean
live score** against `fas_live_threshold`. Voting across frames matters: the
print-attack decision sits close to the threshold, so a single frame is not
trustworthy.

### 5.2 `streamlit_app/face_pipeline.py` (modified)

`FrameAnalysis` gains one field:

```python
crop_fas: Optional[np.ndarray]   # unaligned 2.7× bbox crop, None when no face
```

It is produced in `analyze()` from `faces[0].bbox` and is `None` whenever the
frame has no face. The existing `aligned` field and the whole EdgeFace path are
untouched.

### 5.3 `streamlit_app/auto_identify.py` (modified)

`Slot.challenge: BlinkChallenge` becomes `Slot.liveness: SilentLivenessGate`.

In `_gate()`:

```python
# before
slot.challenge.update(ear)
if not slot.challenge.passed:
    return Decision(status="skip_liveness", reason=slot.challenge.prompt(), ...)

# after
slot.liveness.push(scores)
verdict = slot.liveness.verdict()
if verdict.verdict != "live":
    return Decision(status="skip_liveness", reason=verdict.reason, ...)
```

The decision status string **`"skip_liveness"` is retained**, so
`recognition.py`'s rendering branch and the `LOCAL_REJECTION_STATUSES` set in
`recognition.py` need no change.

The EAR value is still published by the video processor and still used by
`face_occlusion` — only its role as the liveness signal goes away.

### 5.4 `streamlit_app/recognition.py` (modified)

`VideoProcessor` gains `latest_fas_scores` and publishes it alongside
`latest_ear`. The auto-identify fragment reads it and passes it into
`tracker.consider(..., fas_scores=...)`.

### 5.5 `streamlit_app/api_client.py` (unchanged)

`scan(embedding, liveness_passed=...)` keeps its signature. The meaning of
`liveness_passed` changes from "a blink was observed" to "MiniFASNet says
live", but the wire contract is identical.

### 5.6 Backend (unchanged)

`POST /api/staff/scan` already accepts `livenessPassed?: boolean` and already
downgrades GREEN → RED when it is false (`backend/src/routes/staff_scan.routes.ts:140`).
**No backend route change is required.** The in-flight task `@task-EA-0XD29Z`
(which removes auth, encryption and recognition history) keeps this contract
intact.

### 5.7 Configuration

Two new config keys, following the existing `recognition_config` pattern
(live values fetched from the backend, cached, with offline defaults):

| Key | Default | Meaning |
| --- | --- | --- |
| `fas_live_threshold` | `0.5` | mean live score ≥ this ⇒ verdict `live` |
| `fas_vote_frames` | `5` | frames in the voting window |

Touch points:

- `streamlit_app/recognition_config.py` — `RecognitionConfig` dataclass,
  `DEFAULT_CONFIG`, `apply_payload`.
- `backend/src/services/embedding-match.ts` — `RecognitionConfig` interface,
  `DEFAULT_RECOGNITION_CONFIG`, `loadRecognitionConfig()`.
- `backend/src/routes/config.routes.ts` — expose the two keys on
  `GET /api/config/recognition`.

---

## 6. Failure handling — fail-closed

**Decision: fail closed.**

| Situation | Verdict | Effect on recognition |
| --- | --- | --- |
| Model loads, score ≥ threshold | `live` | GREEN allowed |
| Model loads, score < threshold | `spoof` | GREEN blocked |
| Model missing / SHA mismatch / load error | `unknown` | **GREEN blocked** |
| No face in frame | — | no score produced; existing no-face path applies |

Rationale: NFR-02 demands **0 misidentifications**. A fail-open policy would let
a spoof attack succeed whenever the FAS model was unavailable — an attacker
who can delete a file on the server has already won, but the *design* should
not reward it. Fail-closed keeps the security invariant intact: if liveness
cannot be evaluated, no identification is confirmed.

The trade-off is explicit and accepted: **if the model file is removed or
corrupted, the kiosk stops identifying patients.** The model is vendored in
git, its SHA-256 is verified at load, and the file is 1.7 MB — the failure mode
is "someone edited the repo", not "the disk rotted".

`FacePipeline` must therefore keep working when the FAS model is absent: the
EdgeFace + MediaPipe path is independent, so the quality gate, the embedding
and the live preview all continue to function. Only the liveness verdict
becomes `unknown`.

---

## 7. Verification

### 7.1 Unit-level (no new test files)

Per `CLAUDE.md`, no new test files are created. Verification is by running the
real code:

- `bun run lint` and `bun run type-check` for the backend / frontend.
- A direct Python probe of `MiniFasNet` confirming: softmax sums to 1,
  `1 − (p_print + p_replay) == p_live`, and the crop path produces the right
  tensor shape.

### 7.2 Accuracy (NFR-09)

`streamlit_app/evaluation/evaluate.py` already measures a spoof rejection rate
against a dataset laid out as `<root>/spoof/*.jpg`. The harness is extended so
the **MiniFASNet** score is measured on those images directly, alongside the
existing embedding-match measurement. The NFR-09 target is **≥ 90 %**.

The harness prints `NOT MEASURED` with a reason when the dataset is absent —
it never fabricates a number. A dataset must be supplied by the user to
produce a real figure; the implementation itself cannot produce one.

### 7.3 Latency

Measured with ONNX Runtime on CPU: mean 2.79 ms / p95 3.38 ms per frame
(measured on this machine, 300-iteration benchmark). The end-to-end pipeline
cost is the existing MediaPipe detection (~25 ms) plus EdgeFace embedding
(~13 ms) plus this ~2.8 ms.

---

## 8. Out of scope

- **Capture flow** (`capture.py`) is unchanged — the decision was
  recognition-only. A printed photo can still be used to enrol a patient; that
  is a separate decision with a separate threat model.
- **Backend** is unchanged — no route, schema or config-contract change beyond
  the two new threshold keys.
- **Audit trail for liveness scores.** `recognition_history` is being removed
  by `@task-EA-0XD29Z`, so there is nowhere to persist a per-attempt liveness
  score today. Not added.
- **CDCN.** Not deployed, not vendored, not stubbed.

---

## 9. Files touched

| File | Change |
| --- | --- |
| `streamlit_app/models/minifasnet_v2.onnx` | new — vendored weights (1.7 MB) |
| `streamlit_app/liveness_fas.py` | new — `MiniFasNet`, `SilentLivenessGate` |
| `streamlit_app/face_pipeline.py` | modified — `FrameAnalysis.crop_fas` |
| `streamlit_app/auto_identify.py` | modified — swap `BlinkChallenge` → gate |
| `streamlit_app/recognition.py` | modified — publish + forward FAS scores |
| `streamlit_app/recognition_config.py` | modified — 2 new config fields |
| `streamlit_app/evaluation/evaluate.py` | modified — FAS spoof measurement |
| `backend/src/services/embedding-match.ts` | modified — 2 new config keys |
| `backend/src/routes/config.routes.ts` | modified — expose 2 new keys |
| `streamlit_app/liveness.py` | **left in place** — `FrameAggregator` is still used; the `BlinkChallenge` class becomes dead code and is removed in a follow-up once nothing references it |
