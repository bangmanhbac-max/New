---
id: m689ru
title: MediaPipe Face Landmarker matrix layout + blur kernel
layer: project
category: pattern
status: proposed
tags:
  - mediapipe
  - face-landmark
  - quality-gate
createdAt: '2026-10-15T16:50:33.571Z'
updatedAt: '2026-10-15T16:50:33.571Z'
---

MediaPipe Face Landmarker facialTransformationMatrixes is column-major (per com/google/mediapipe/tasks/vision/facelandmarker/FaceLandmarkerResult.java + framework/formats/matrix_data.proto). Yaw extraction from the flat 16-element array: atan2(-m[2], m[0]) — the m[0..3] block is column 0 (the rotated X-axis). For blur detection, use 8-connected Laplacian kernel (1,1,1; 1,-8,1; 1,1,1), not 4-connected — calibrate laplacianFloor against OpenCV's Laplacian which uses the same 8-connected form
