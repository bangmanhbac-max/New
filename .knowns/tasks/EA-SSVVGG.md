---
id: EA-SSVVGG
title: FaceID-style auto-capture for patient enrollment
status: in-progress
priority: medium
labels:
  - enrollment
  - capture
  - streamlit
createdAt: '2026-10-23T13:30:26.794Z'
updatedAt: '2026-10-23T13:57:50.959Z'
timeSpent: 0
---
# FaceID-style auto-capture for patient enrollment

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace the manual Capture button in streamlit_app/capture.py with automatic, hands-free capture that walks the patient through five head angles, the way iPhone FaceID enrollment does. Pose stability is decided by reusing same_pose()/POSE_STABLE_S from auto_identify rather than a new frame counter. The quality gate, the emr:face-captured postMessage contract and the React listener are all unchanged.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A patient holding each of the five angles steady for POSE_STABLE_S (0.4s) is captured automatically with no button press
- [x] #2 A patient turning continuously through the angles is never captured mid-turn, including a slow turn that stays inside one angle bucket
- [x] #3 Each of the five angles is captured at most once
- [x] #4 A patient who reaches fewer than all five angles can still press Send & close with what was captured
- [ ] #5 Manual Capture still works as a fallback and can still produce a usable enrolment
- [x] #6 No change to the quality gate, the postMessage contract, or the React listener
- [ ] #7 No probe vectors are stored
- [x] #8 ./.venv/bin/python -m evaluation.evaluate --self-test reports 21/21 PASS, unchanged from baseline
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
IMPLEMENTATION PLAN (from @doc/faceid-style-auto-capture-for-patient-enrollment, post-audit)

VERIFIER: cd streamlit_app && ./.venv/bin/python -m evaluation.evaluate --self-test
Baseline: 21/21 PASS. Must be unchanged after every step.
Probe scripts go in /tmp - the workspace forbids committing new test files.

STEP 1 - pose_bucket() + signature-based hold state (D2, D5, D6)

- Add pose_bucket(yaw, pitch) to capture.py, reusing next_angle_hint's
    12-degree rule verbatim so hint and auto-capture agree.
- VideoProcessor gains _hold_signature, _hold_started, hold_progress.
- The hold clock resets on ANY same_pose() mismatch, including one that
    leaves the bucket unchanged. Import same_pose, landmark_signature and
    POSE_STABLE_S from auto_identify - do not invent a counter.
  VERIFY: /tmp probe asserts the bucket sequence, and asserts that a
  pose sliding from -14 to -16 degrees (same bucket throughout) RESETS the
  hold clock instead of firing. That second assertion is what separates
  this design from the rejected frame-counter.

STEP 2 - auto-capture fragment (D4, D7, D8)

- All six trigger conditions from D4 must hold.
- Worker thread (recv): detect, align, gate, signature, hold clock;
    publishes latest_aligned and capture_ready.
- Fragment: reads capture_ready, calls pipeline.embed(), appends to
    captured_embeddings / captured_poses, reruns.
  VERIFY: probe asserts a head turning through angles never reaches
  readiness, and a bucket already in captured_poses never fires twice.

STEP 3 - UI wiring (D9, D10)

- Progress bar via st.progress(value, text='Hold still...') in
    capture.py. No bar while turning; bar fills over POSE_STABLE_S.
- face_ui.py is NOT touched.
  VERIFY: self-test still 21/21; manual Capture button intact.

STEP 4 - document the max_yaw_deg hazard in the page copy so an operator
  who lowered it below ~15 degrees understands why an angle cannot be
  captured.

DECISIONS LOCKED BY THE AUDIT:
  D1  Do NOT widen the quality gate. max_yaw_deg is 25 degrees and the
      angles we ask for are 12-25, so the gate already permits them.
      Widening it to make capture easier would store embeddings that the
      recognition path considers unreliable.
  D2  Reuse auto_identify's same_pose()/POSE_STABLE_S. A frame counter on
      the bucket cannot distinguish 'holding at -14 deg' from 'slowly
      turning -14 to -16' - both are in the left bucket.
  D5  No new hold constant. POSE_STABLE_S is the shared definition.
  D5a ADDED AFTER MEASUREMENT - same_pose() alone is NOT sufficient.
      Measured: its detection floor is ~6 deg of yaw (2 deg gives delta
      0.0068, below the 0.007-0.015 jitter of a still face), and because
      D5 compares only against the hold-START signature, a continuously
      turning head resets rarely enough for the window to elapse mid-turn.
      Instrumented at 60 deg/s: resets at 0.10s, 0.12, 0.16, 0.20, 0.36s,
      then FIRES at 109 deg of yaw while still turning. Every speed from
      10 to 120 deg/s fired. Fixed by an explicit angular-velocity gate,
      MAX_HOLD_DEG_PER_S = 6.0, which also passes the cases that must
      capture (settle at 4-60 deg/s, still patient, 0.4 deg jitter).
  D7  embed() is pure ONNX inference on a pre-cropped array; recv() already
      calls analyze() on that worker. No thread-safety concern.
  D9  Progress bar, not an SVG ring (user decision).

OUT OF SCOPE: no probe/recognition-history storage (SPEC O3 stays), no
quality-gate changes, no postMessage contract change, no browser
verification (no browser access in this workspace - ask the user).

IMPLEMENTED AND VERIFIED 2026-10-23:
  capture.py gains ANGLE_TOL_DEG / MAX_HOLD_DEG_PER_S / CAPTURE_COOLDOWN_S,
  pose_bucket(), HoldState, PoseHoldTracker, the @st.fragment auto-capture
  loop, and hold tracking inside VideoProcessor.recv() (worker thread).
  next_angle_hint now shares ANGLE_TOL_DEG so hint and capture cannot drift.
  Manual button kept as 'Capture now' fallback. face_ui.py NOT touched.

  Verification run (fresh, this session):
    ./probe_final.py    -> PASS, 24 checks (hold clock, all 7 groups)
    ./probe_fragment.py -> PASS, 17 checks (fragment without a camera)
    evaluate --self-test -> 21/21 PASS, unchanged from baseline
    streamlit run capture.py :8599 -> HTTP 200, no error lines in log

  NOT verified: visual behaviour in a browser. This workspace has no browser
  access, so the user must confirm the bar animates and a real face at each
  angle is captured. Automated checks used synthetic landmarks only.
<!-- SECTION:PLAN:END -->
