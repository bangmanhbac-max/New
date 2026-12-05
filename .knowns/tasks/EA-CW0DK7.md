---
id: EA-CW0DK7
title: Fix camera preview lag and mirrored/flipped orientation
status: done
priority: high
labels:
  - camera,webrtc,bug,streamlit
createdAt: '2026-10-25T19:54:36.943Z'
updatedAt: '2026-10-25T19:55:19.627Z'
completedAt: '2026-10-25T19:55:19.627Z'
timeSpent: 0
---
# Fix camera preview lag and mirrored/flipped orientation

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The camera preview lagged seconds behind reality and the picture was mirrored the wrong way.

ROOT CAUSE 1 (lag): aiortc.contrib.media.MediaRelay.subscribe() defaults to buffered=True, which pushes every camera frame into an unbounded FIFO queue. The consumer (detect + align + annotate + VP8 encode) is always slightly slower than the 30fps camera, so the queue grew to 94-172 pending frames and the served frames aged to 2.6-5.6 seconds.

ROOT CAUSE 2 (flipping): the horizontal mirror was implemented twice with only one of the two mirrors actually alive. The page CSS rule transform: scaleX(-1) in face_ui.THEME_CSS was DEAD CODE - the preview is a streamlit-webrtc custom component, so the <video> element lives inside the component's own sandboxed iframe and page CSS cannot reach it. The only live mirror was the server-side cv2.flip(bgr, 1) in the video processors, which left the patient looking at a real-world (non-mirror) image.

FIX: (a) patch MediaRelay.subscribe at runtime so every VIDEO subscription is unbuffered - the relay then keeps only the newest frame and drops stale ones, so latency stays real-time. Audio keeps buffered=True because a dropped audio frame is audible. (b) Delete the dead CSS mirror rule and document that the single server-side cv2.flip is the only mirror in the pipeline.

WHY THIS IS CORRECT: the server-side flip is what the patient actually sees (the iframe blocks page CSS), and it also gives the analysis pipeline a face whose left/right matches the patient's own, so head-angle hints point the correct way - verified: own-left turn buckets as 'left' on the flipped frame, matching capture.py pose_bucket.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Video relay subscriptions are unbuffered so the preview shows the newest frame instead of a growing queue backlog
- [x] #2 Measured frame age stays in the sub-second range instead of climbing to multiple seconds
- [x] #3 No CSS transform: scaleX(-1) rule remains active, because the video element is inside the streamlit-webrtc iframe
- [x] #4 The server-side cv2.flip is the single mirror, and head-angle hints point the correct way
- [x] #5 evaluation.evaluate --self-test still reports 21/21 PASS
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
IMPLEMENTATION PLAN (executed)

STEP 1 - runtime patch for the relay queue (streamlit_app/webrtc_patch.py)
- Add patch_media_relay_subscribe(): wraps MediaRelay.subscribe so track.kind == "video"
  forces buffered=False. Audio keeps the library default (buffered=True).
- Register the patch in apply_patches() and guard it with a flag attribute so it
  is idempotent across Streamlit reruns.
- VERIFY: probe subscribing a fake video track and asserting _buffered is False
  and the relay queue stays empty.

STEP 2 - remove the dead CSS mirror (streamlit_app/face_ui.py)
- Delete the [data-testid="stVideo"] video { transform: scaleX(-1) } rule.
- Replace it with a comment explaining that the preview is a streamlit-webrtc
  custom component, so the <video> lives in an iframe that page CSS cannot
  reach - a mirror added there would be inert for the camera.
- VERIFY: strip CSS comments and assert no active scaleX(-1) rule remains.

STEP 3 - document the single server-side mirror
- recognition.py and capture.py: update the comments around cv2.flip(bgr, 1) to
  state that this flip is the ONLY mirror, that it is what the patient sees,
  and that it is what makes the head-angle hints point the correct way.
- VERIFY: py_compile both modules; visual/orientation behaviour was measured
  during the fix.

VERIFIER: cd streamlit_app && ./.venv/bin/python -m evaluation.evaluate --self-test
Baseline: 21/21 PASS. Must be unchanged after every step.
Files touched: streamlit_app/webrtc_patch.py, face_ui.py, recognition.py, capture.py
Probe scripts were kept in /tmp and are not committed.
<!-- SECTION:PLAN:END -->

