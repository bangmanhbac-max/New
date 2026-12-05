---
id: EA-0RESZT
title: Swap YuNet/OpenCV detector for MediaPipe Face Landmarker + spec-gap review
status: in-progress
priority: medium
labels: []
createdAt: '2026-10-21T15:00:49.551Z'
updatedAt: '2026-10-21T15:01:06.308Z'
timeSpent: 0
---
# Swap YuNet/OpenCV detector for MediaPipe Face Landmarker + spec-gap review

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace opencv-python-headless YuNet detection in streamlit_app with MediaPipe Face Landmarker (478 landmarks, head pose, EAR). Add pose gate, blink liveness, multi-frame aggregation. Review the 4-layer AI pipeline plan against the EMR spec (FR-01..FR-11, NFR-01..NFR-09) and document gaps.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 MediaPipe Face Landmarker replaces YuNet as the face detector in streamlit_app/face_pipeline.py
- [ ] #2 opencv-python-headless removed from requirements.txt; mediapipe pinned; face_landmarker.task vendored locally (offline, NFR-06)
- [ ] #3 Head pose (yaw/pitch/roll) computed from MediaPipe transformation matrix and yaw gate applied per spec max-yaw 25deg
- [ ] #4 EAR computed per eye from MediaPipe landmarks and used by a blink liveness challenge (FR-07)
- [ ] #5 Multi-frame aggregation: 5 successive quality-passed embeddings averaged and L2-normalised (FR-04/NFR-03)
- [ ] #6 Backend no longer hardcodes livenessPassed=true; client-reported liveness gates GREEN
- [ ] #7 All streamlit pytest tests pass; backend bun test + type-check pass
- [ ] #8 Spec gap analysis document written to .knowns/docs and summarised to the user
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. requirements.txt: drop opencv-python-headless, add mediapipe>=0.10.21 (pulls opencv-contrib-python, numpy<2)
2. New streamlit_app/face_landmarker.py: FaceLandmarker wrapper (VIDEO mode, local models/face_landmarker.task), 5-point ArcFace subset, head pose from 4x4 transformation matrix, EAR per eye
3. face_pipeline.py: replace FaceDetector(YuNet) with MediaPipe detector; keep align_face/estimate_similarity; add pose gate + quality gate; drop YuNet model file usage
4. New streamlit_app/liveness.py: blink challenge state machine (EAR baseline, drop below min_ear, recover) + multi-frame aggregation helper
5. recognition.py / capture.py: wire pose + liveness + multi-frame aggregation
6. backend: livenessPassed no longer hardcoded true in staff_scan/recognition; honor client liveness flag in decide()
7. Tests: rewrite test_face_pipeline.py against MediaPipe; add test_liveness.py
8. Docs: spec-gap analysis
<!-- SECTION:PLAN:END -->

