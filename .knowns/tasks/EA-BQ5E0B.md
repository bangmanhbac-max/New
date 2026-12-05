---
id: EA-BQ5E0B
title: 'Patient web app: enrollment + check-in kiosk'
status: archived
priority: medium
labels: []
createdAt: '2026-10-15T15:27:15.224Z'
updatedAt: '2026-10-23T03:33:03.148Z'
timeSpent: 0
---
# Patient web app: enrollment + check-in kiosk

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Self-service patient-facing web app for face enrollment and check-in. Lives under /patient/* in the existing Vite+React frontend, reuses the existing emr-auth-backend SQLite and AES-256-GCM encryption. Runs MediaPipe Face Landmarker + EdgeFace gamma-05 (ONNX Runtime Web) in the browser, sends embeddings (never frames) to the backend, which runs the same dual-threshold decision as the staff app. See .knowns/docs/patient-web-spec.md for the full spec.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Frontend: /patient, /patient/enroll, /patient/checkin routes are reachable without a session
- [x] #2 Frontend: hooks/useFaceLandmarker loads MediaPipe and detects 478 landmarks on a webcam frame
- [x] #3 Frontend: lib/edgeface/quality.ts enforces 1 face, 0.5-1.0 m distance, Laplacian >= 100, brightness, yaw <= 25 deg
- [ ] #4 Frontend: lib/edgeface/align.ts warps a face crop to 112x112 using 5 landmarks
- [ ] #5 Frontend: hooks/useEdgeFace loads edgeface_gamma_05.onnx via onnxruntime-web and returns a 512-d L2-normalized Float32Array
- [ ] #6 Frontend: useFrameLoop implements the blink EAR challenge (NFR-09, >= 90% rejection of photos)
- [x] #7 Frontend: 5-frame rolling average of L2-normalized embeddings before any API call
- [ ] #8 Backend: services/embedding-match.ts is the single source of truth for cosine distance + dual-threshold decision, called by both /api/recognize and /api/patient/checkin
- [ ] #9 Backend: /api/patient/enroll/begin returns a sessionId + consent text (no auth, IP rate-limited to 5/min)
- [ ] #10 Backend: /api/patient/enroll/finalize stores AES-256-GCM-encrypted demographics + 3 face_embeddings in a single transaction
- [ ] #11 Backend: /api/patient/checkin returns GREEN / GRAY / RED per the dual-threshold rules in spec section 4 Layer 3
- [ ] #12 Security: no raw images are ever written to disk (NFR-06)
- [ ] #13 Security: every sensitive field is AES-256-GCM-encrypted with a unique 12-byte nonce (NFR-07)
- [ ] #14 Quality: bun run type-check, bun run lint, bun run build all exit 0 in both packages
- [ ] #15 Quality: bun test passes all new and existing backend tests
- [ ] #16 E2E: end-to-end enroll then check-in flow returns GREEN within 2 s on a real webcam
- [ ] #17 E2E: showing a phone photo of the patient to the camera returns RED (blink fails)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
ARCHIVED 2026-10-16: Pivoted to unified staff scan flow. Patient React kiosk code (pages/patient/*, components/Patient/GuidanceOverlay, hooks/useEdgeFace, lib/edgeface/*, lib/patientApi.ts, public/models/edgeface_base.onnx) was deleted. Face recognition moved to streamlit_app/ (Python+onnxruntime). Staff React app's RegisterPatientPage now opens Streamlit capture widget in a new tab. Elysia backend added POST /api/staff/scan (no-auth, IP rate-limited) at backend/src/routes/staff_scan.routes.ts. Dead code in backend/src/routes/patient.routes.ts and patient-rate-limit.ts to be removed in follow-up. See .knowns/memories/ for the full pivot record.

## Superseded by @task-EA-0XD29Z — 2026-10-23

The patient-facing kiosk this task describes was removed during the
simplification to 1 backend + 1 management frontend:

- `/patient/*` routes and `backend/src/routes/patient.routes.ts` deleted.
- In-browser MediaPipe / EdgeFace pipeline deleted; face detection and
  recognition now run exclusively in the Python Streamlit client, which calls
  `POST /api/staff/scan`.
- `recognition_history` table and all its write paths removed.
- AES-256-GCM encryption removed; demographics are plaintext and embedding
  blobs are raw 2048-byte float32 vectors.

The unchecked acceptance criteria below are intentionally left unchecked —
they describe work that was deleted rather than completed. The archived
status is what `knowns validate --strict` flags as a non-standard status.
<!-- SECTION:NOTES:END -->

