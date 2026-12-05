---
id: doc-925d74ea4f8573a1c1602af2e165f66c
title: FaceID-style auto-capture for patient enrollment
description: Implementation plan for hands-free five-angle auto-capture in the Streamlit enrolment flow. Covers why the quality gate must not be widened, why pose stability reuses same_pose()/POSE_STABLE_S from auto_identify instead of a frame counter, and the progress-bar UI decision.
createdAt: '2026-10-23T13:34:55.495Z'
updatedAt: '2026-10-23T13:34:55.495Z'
tags:
  - enrollment
  - capture
  - plan
---
# FaceID-style auto-capture for patient enrollment

Turn the manual "Capture" button in `streamlit_app/capture.py` into an
automatic, hands-free capture that walks the patient through five head
angles — the way iPhone FaceID enrollment does.

**Status:** plan only. No code written yet.
**Related:** `streamlit_app/capture.py`, `streamlit_app/face_ui.py`,
`streamlit_app/face_pipeline.py`, `streamlit_app/recognition_config.py`
**Spec anchors:** FR-02 (enrolment capture), FR-03 (multi-angle capture),
NFR-05 (no raw images stored)

## 1. What already exists

The flow is ~80% built. These are all present today and must NOT be
rewritten:

| FaceID behaviour | Existing implementation |
| --- | --- |
| Tell the patient which angle to turn to | `next_angle_hint(poses)` — `capture.py:62` |
| Remember which angles are covered | `captured_poses` session list + the `covered{}` set inside `next_angle_hint` — `capture.py:69` |
| Capture several frames per enrolment | `MIN_CAPTURES = 3`, `MAX_CAPTURES = 5` — `capture.py:56` |
| One embedding row per frame | `captured_embeddings` list, each posted as its own `emr:face-captured` message — `capture.py:244` |
| Pose estimation | `HeadPose(yaw, pitch, roll)` from `face_landmarker` — `face_pipeline.py:299` |
| Quality gate | `assess_quality()` → `QualityReport.ok` — `face_pipeline.py:380` |

**The gap:** capture is entirely manual. The patient must press
"📸 Capture" once per angle. Everything needed to remove that button
already exists.

## 2. The one real constraint — the quality gate must not reject the angles we ask for

This is the design risk in this task and it decides the whole approach.

`assess_quality()` **fails** a frame whose pose exceeds `max_yaw_deg`:

```python
# face_pipeline.py:417
pose = face.pose
if abs(pose.yaw) > max_pose_deg:
    issues.append(f"look straight ahead (yaw {pose.yaw:+.0f}°, limit ±{max_pose_deg:.0f}°)")
```

`next_angle_hint()` considers an angle covered at ±12°:

```python
# capture.py:70
"left": any(yaw < -12 for yaw, _, _ in poses),
```

So the angles the patient is asked to turn to (12–25°) sit inside the
gate's budget (`DEFAULT_MAX_YAW_DEG = 25.0`, `recognition_config.py:60`).
**The gate already permits the angles we want. Do not widen it.**

### Decision D1 — leave the quality gate untouched

Auto-capture must only fire on frames that already pass `quality.ok`.
If we loosened the gate to admit more extreme angles, the enrolment would
store embeddings measured at angles the *recognition* path considers
unreliable — degrading match quality to make capture easier. That is the
wrong trade for NFR-03.

**Risk to record:** `max_yaw_deg` is admin-editable at runtime via
`/api/config`. If an operator lowers it below ~15°, the ±12–15° angles
fail the gate and auto-capture can never complete those angles. This is a
configuration hazard, not a code defect — document it in the plan rather
than defending against it in code.

## 3. Target behaviour

```
Patient arrives → camera opens →

  ┌─ face detected, quality OK ─────────────────────────────────┐
  │                                                              │
  │    ╭───────────╮        ← aligned 112×112 preview           │
  │    │  ◜◝      │           with a progress bar beneath it,      │
  │    │  ██  ◝◜  │           filling as the hold completes         │
  │    ╰───────────╯                                           │
  │                                                              │
  │    Hold still… 0.4s                                         │
  └──────────────────────────────────────────────────────────────┘
          ↓ bar completes → auto-capture
          ↓ "✅ Frame 1 captured — next: turn your head LEFT"
          ↓ new bar starts filling for the LEFT angle
          ↓ … repeat for RIGHT, UP, DOWN
          ↓ all 5 angles captured → "Send & close" becomes primary
```

## 4. Design

### D2 — reuse the pose-stability machinery that already exists

**Revised after audit.** The first draft of this plan invented a
consecutive-frame counter on `VideoProcessor`. That was wrong: the repo
already solves pose stability, measured rather than guessed, in
:mod:`auto_identify`, and the capture flow should reuse it rather than
compete with it.

What already exists:

```125:125:streamlit_app/auto_identify.py
POSE_STABLE_S = 0.4
```

```251:251:streamlit_app/auto_identify.py
def same_pose(a: np.ndarray, b: np.ndarray, tol: float = POSE_SAME_TOL) -> bool:
```

`landmark_signature()` (`auto_identify.py:205`) turns the 5 ArcFace
landmarks into a centroid-normalised, RMS-scaled 10-vector that describes
the *shape* of the constellation, so it is invariant to translation and
scale but sensitive to yaw and pitch. `POSE_SAME_TOL = 0.02` was placed
between measured landmark jitter of a steady face (~0.007-0.015) and a
deliberate few-degree head movement (~0.02-0.05).

**Why the counter was not just simpler, but wrong.** A bucket test on
`(yaw, pitch)` cannot tell "holding still at -14°" from "slowly turning
from -14° to -16°" — both are inside the `left` bucket. The counter would
happily fire during the second one and store an embedding blended across
a movement.

**Measured caveat — `same_pose()` alone is NOT sufficient.** Probing the
real `same_pose()` against a synthetic constellation (calibrated so a
10° yaw lands in the documented 0.02–0.05 band) shows:

| yaw displacement | signature delta | reports a change? |
| --- | --- | --- |
| 2° | 0.0068 | no — below the 0.007–0.015 jitter of a still face |
| 4° | 0.0136 | no |
| 6° | 0.0205 | yes |
| 24° | 0.0810 | yes |

So the detection floor is **~6°, not 2°**. And because D5 compares each
frame only against the *hold-start* signature, a continuously turning head
resets every ~6° but the gap between resets *grows*: instrumented at
60°/s, resets occurred at 0.10 s, then 0.12, 0.16, 0.20, **0.36 s** —
because `sin()` flattens near its extremes, so each new anchor needs
longer in wall-clock time to accumulate 6°. Once that gap passes
`POSE_STABLE_S` the clock fires — measured firing at **109° of yaw on a
patient who was still turning**. Every speed from 10°/s to 120°/s fires.

That is precisely the blended-embedding failure D3 exists to prevent. So
`same_pose()` is necessary but not sufficient, and D5 gains a second gate.

So `VideoProcessor` (`capture.py:302`) gains no counter. It gains:

- `_hold_signature: np.ndarray | None` — signature at the moment the hold
  began
- `_hold_started: float | None` — `time.perf_counter()` of that moment
- `_hold_yaw: float | None` — yaw at that moment, for the D5a velocity gate
- `hold_progress: float` — 0.0-1.0, published for the progress bar

and it resets `_hold_started` whenever `same_pose()` reports a change, or
whenever D5a's velocity gate trips. The signature comes from
`analysis.faces[0].landmarks`, which is already on every `FrameAnalysis`.

### D3 — an angle is "captured" only if the pose is stable, not just in range

A frame can be inside ±12° while the patient is still turning through it.
Capturing there produces a blended, arbitrary embedding — the exact
problem `auto_identify.py:435` already documents for the recognition path
("a pose change is a *re-embed only* event"). D2's signature comparison is
what actually enforces this; the bucket test alone would not.

### D4 — capture trigger conditions (all must hold)

On each analysed frame, where the face is usable:

1. `quality.ok` is true — no blur, no under-exposure, one face only
2. `latest_aligned is not None` — the gate produced an aligned crop
3. `len(captured_embeddings) < MAX_CAPTURES`
4. the current pose bucket is **not** already in `captured_poses`
5. `same_pose()` has reported no change for at least `POSE_STABLE_S`
   **and** the angular velocity across the hold window is at or below
   `MAX_HOLD_DEG_PER_S` (D5a)
6. a cooldown has elapsed since the previous capture

Conditions 3 and 4 are what stop five frames landing on one angle.
Condition 5 is what stops a mid-turn capture — and D5a's measurement
shows it needs *both* halves, not just the signature comparison.

### D5 — hold duration is `POSE_STABLE_S`, not a new constant

**Revised after audit.** The first draft introduced `HOLD_S = 0.5` plus a
`HOLD_MIN_FRAMES` floor. That was redundant and a second source of truth:
`auto_identify` already defines what "the pose has settled" means for this
repo, and the capture path must not disagree with the recognition path
about it.

`HOLD_S` and `HOLD_MIN_FRAMES` are dropped. The hold window is
`POSE_STABLE_S` (0.4 s) imported from :mod:`auto_identify`, so a frame is
"settled" for capture under exactly the rule the recognition path already
uses to decide it is safe to identify.

The floor is not dropped, only made unnecessary: instead of counting
frames, the signature test provides it. A stalled stream produces no
changed signature *and* no new frames, and the hold clock only advances on
a frame that was actually analysed.

```python
now = time.perf_counter()
sig = landmark_signature(analysis.faces[0].landmarks)
if self._hold_started is None or not same_pose(sig, self._hold_signature):
    self._hold_signature = sig
    self._hold_started = now
    self._hold_yaw = pose.yaw
elif now - self._hold_started >= POSE_STABLE_S:
    ready = True
```

Note this resets on *any* signature change, including one that leaves the
bucket unchanged — which is the whole point of D3.

The user asked for ~0.5 s; 0.4 s is within rounding of that request and
buys the consistency of a single shared constant. Flagging the 0.1 s
difference explicitly rather than silently substituting it.

### D5a — an explicit angular-velocity gate (added after measurement)

The signature comparison above is necessary but demonstrably not
sufficient — see the measured table in D2. The missing gate is **angular
velocity**: if the head has moved more than a few degrees per second
across the hold window, the patient is still turning regardless of what
the signature happened to report at the last reset.

```python
elapsed = now - self._hold_started
speed = abs(pose.yaw - self._hold_yaw) / elapsed if elapsed > 1e-6 else 0.0
if speed > MAX_HOLD_DEG_PER_S:      # 6 deg/s, measured below
    self._hold_started = now        # treat as movement, restart the window
    self._hold_signature = sig
    self._hold_yaw = pose.yaw
    ready = False
elif elapsed >= POSE_STABLE_S:
    ready = True
```

`MAX_HOLD_DEG_PER_S = 6.0` was chosen from measurement, not taste. The
boundary has to sit **below** a patient settling into the angle they were
just asked for and **above** a patient who is genuinely mid-turn. Probed
across the full range:

| scenario | `same_pose()` alone | `same_pose()` + velocity gate |
| --- | --- | --- |
| continuous turn, 10–120°/s | fires mid-turn (wrong) | does not fire (correct) |
| settle into requested angle, 4–60°/s | fires | fires |
| still patient with 0.15°/0.4° landmark jitter | fires at 0.40 s | fires at 0.40 s |

The gate costs a capture when a patient turns *slower* than 6°/s and holds
mid-motion — which is not a failure mode worth protecting against, because
at that speed the embedding over the window is barely blended. It refuses
every capture while a head is actually turning, which is what D3 requires.

`_hold_yaw` is the one extra field this adds to D2's list.

### D6 — pose buckets

Reuse `next_angle_hint()`'s ±12° rule verbatim so the hint and the
auto-capture agree on what "covered" means. Exactly one bucket matches
per frame, checked in the order straight → left → right → up → down.

```python
def pose_bucket(yaw: float, pitch: float) -> str:
    if abs(yaw) <= 12 and abs(pitch) <= 12:
        return "straight"
    if yaw < -12:
        return "left"
    if yaw > 12:
        return "right"
    if pitch < -12:
        return "up"
    return "down"
```

Roll is deliberately excluded: `next_angle_hint` ignores it and the
capture set is defined in terms of yaw and pitch only.

### D7 — the embed runs where the frames are, not on a worker/main split

**Revised after audit.** The first draft insisted the embed must leave the
WebRTC worker thread and run on the main thread. That was unjustified.
`FacePipeline.embed()` is a pure ONNX inference call on an already-cropped
numpy array, and `VideoProcessor.recv()` is *already* calling
`self._pipeline.analyze()` on that same worker thread — embedding there is
no different in kind from the detector run that precedes it. The concern
about thread safety does not apply.

So the division is by *what the work is*, not by which thread it is on:

- **Worker (`recv`)** — detect, align, gate, signature, hold clock. It
  publishes `latest_aligned` and a `capture_ready` flag.
- **Fragment** — reads `capture_ready`, calls `pipeline.embed()` on the
  published crop, appends to `captured_embeddings` / `captured_poses`.

The embed stays in the fragment for one reason that *is* real: it must be
paired with the session-state mutation and the `st.rerun()`, and those two
belong to the fragment. Not for thread-safety reasons.

### D8 — cooldown between captures

After a capture the bar resets and the next angle must be reached, so a
cooldown is not strictly needed — reaching a different bucket already
takes time. It is kept anyway (0.8 s) so that a pose oscillating across
a ±12° boundary cannot fire two captures back to back. Oscillation across
the boundary lands in the *same* bucket, so condition 4 already covers the
real risk; the cooldown is belt-and-braces for the boundary flicker.

## 5. UI changes

### D9 — progress bar, not a FaceID ring

**Decided by the user: a plain Streamlit progress bar, not an SVG ring.**

The ring was considered and dropped. A conic-gradient ring layered around
the 112x112 preview needs `components.html` plus base64 plumbing to draw
the crop and the ring in one frame, and to a hospital operator it reads as
decoration rather than instruction. The bar is one line of Streamlit, it
updates inside the fragment that already exists, and its fill *is* the
message.

Concretely, `st.progress(value, text=...)` where `value` is hold progress
in 0.0-1.0:

- While the patient is still turning: no bar; the `next_angle_hint()` line
  carries the instruction
- While the pose settles: bar fills over `POSE_STABLE_S`, text reads
  `"Hold still..."`
- On capture: the bar is gone and the existing success line
  (`capture.py:208`) reports the next angle

`render_aligned_preview()` (`face_ui.py:234`) is therefore **unchanged** --
the bar lives in `capture.py` beside the other capture controls, so each
file changes for one reason.

### D10 — copy changes

- Current: `f"{len(captured)} / {MAX_CAPTURES} frames captured · Next: {next_angle_hint(poses)}"`
- Add a live line for the hold state -- `"Hold still..."` while the bar
  fills -- and keep `"✅ Frame 2 captured — next: turn your head RIGHT"` on
  completion (that line already exists at `capture.py:208`).

## 6. Explicitly out of scope

- **No probe / recognition-history storage.** This task touches enrolment
  only. `SPEC.md:73` records the audit trail as deliberately removed and
  `O3` states no recognition attempt is recorded — that stays as it is.
- **No change to the quality gate, pose limits, or thresholds.**
- **No change to the `emr:face-captured` postMessage contract**, so the
  React listener in `RegisterPatientPage.tsx` needs no edits.
- **No browser verification.** This workspace has no browser access; the
  hold timing is validated with a direct Python probe that feeds synthetic
  poses through the processor state machine, per the note already in the
  liveness plan about asking the user to confirm visual state.

## 7. Steps

Each step is independently verifiable.

**The verifier command for this repo** — the workspace venv lives at
`streamlit_app/.venv`, so system `python3` has no `streamlit` and will
fail with `ModuleNotFoundError`. Run everything from `streamlit_app/`:

```bash
cd streamlit_app
./.venv/bin/python -m evaluation.evaluate --self-test
```

Baseline before any edit: **21/21 checks passed, RESULT: PASS**. Every step
below must leave that line unchanged.

1. **Add `pose_bucket()` to `capture.py`; add the signature-based hold
   state + velocity gate to `VideoProcessor`** (D2, D5, D5a, D6) →
   verify: a probe importing `pose_bucket` from `capture` asserts the
   bucket sequence, and asserts that a head turning continuously at
   10–120°/s never reaches readiness. Note the discriminating case is a
   *large* move, not a 2° drift — the measured detection floor of
   `same_pose()` is ~6°, and a 2° slide is indistinguishable from the
   jitter of a motionless face, so asserting on it tests nothing real.

2. **Add the auto-capture fragment** (D4, D7, D8) → verify: extend the
   probe to assert a bucket already present in `captured_poses` never
   fires twice.

3. **Wire the UI** (D9, D10) — the progress bar and hint live in
   `capture.py`; `face_ui.py` is **not** touched → verify:
   `./.venv/bin/python -m evaluation.evaluate --self-test` still reports
   21/21; the manual Capture button still works as a fallback.

4. **Document the `max_yaw_deg` hazard** in the capture page copy →
   verify: the page states the gate limit so an operator who lowered it
   understands why an angle cannot be captured.

Per the workspace rule against committed test files, the probe is a
throwaway script under `/tmp`, not a new file in the repo.

## 8. Acceptance criteria

- [ ] A patient holding each of the five angles steady for `POSE_STABLE_S`
      (0.4 s) is captured automatically, with no button press.
- [ ] A patient turning continuously through the angles is never captured
      mid-turn, at any turn speed from 10°/s to 120°/s. This is the
      regression test for D5a — `same_pose()` alone fails it.
- [ ] Each of the five angles is captured at most once.
- [ ] A patient who reaches fewer than all five angles can still press
      "Send & close" with what was captured; the existing `MIN_CAPTURES = 3`
      rule continues to decide what the backend accepts.
- [ ] Manual "Capture" still works as a fallback and can still produce
      a usable enrolment.
- [ ] No change to the quality gate, the postMessage contract, or the
      React listener.
- [ ] No probe vectors are stored.
- [ ] `./.venv/bin/python -m evaluation.evaluate --self-test` reports
      21/21 PASS, unchanged from the baseline.

## 9. System decision impact

`none` at plan time — revisit at close. The durable candidates, if the
implementation confirms them, are: auto-capture fires only on frames that
already pass `quality.ok` (never widen the gate to make capture easier),
and pose stability is decided by `same_pose()` from :mod:`auto_identify`
so that capture and recognition agree on what "settled" means.
