---
id: vfo9m7
title: Patient kiosk replaced by unified staff scan flow (2026-10-16)
layer: project
category: pattern
status: proposed
tags:
  - face-recognition
  - pivot
  - streamlit
  - react
createdAt: '2026-10-16T18:41:14.014Z'
updatedAt: '2026-10-16T18:41:14.014Z'
---

On 2026-10-16 the user pivoted away from the patient React kiosk toward a unified staff-side face recognition flow. Reasoning: (a) kiosks are prone to misuse, (b) the staff app is the more reliable operator for medical identification, (c) the user wanted a single face-recognition API instead of two parallel flows. After the pivot: the patient React app (pages/patient/*, components/Patient/GuidanceOverlay, hooks/useFrameLoop, hooks/useEdgeFace, lib/edgeface/*, lib/patientApi.ts, public/models/edgeface_base.onnx) is gone; the face recognition code now lives in streamlit_app/ (Python+onnxruntime); the staff React app's RegisterPatientPage opens the Streamlit capture widget in a new tab and receives embeddings via window.postMessage. The Elysia backend got POST /api/staff/scan (no-auth, IP rate-limited) and POST /api/patients was extended with an optional embedding field. Two backend files (backend/src/routes/patient.routes.ts and backend/src/routes/patient-rate-limit.ts) are now dead but were intentionally left in tree to avoid an out-of-scope deletion. EdgeFace model file: streamlit_app/models/edgeface_base.onnx (69.7 MB, restored from git on 2026-10-16 after the patient-kiosk cleanup accidentally deleted it — model was originally at backend/edgeface_base.onnx, then frontend/public/models/edgeface_base.onnx in commit 79505f9). Onnx model inputs: input [batch, 3, 112, 112] (ImageNet norm mean=0.5 std=0.5), outputs embedding [batch, 512] (already L2-normalized in the model). The corresponding task EA-BQ5E0B is now archived with this note attached. To restore: the Streamlit app's two flows are 'recognition' (standalone, no React app) and 'capture' (opened from React RegisterPatientPage, postMessage back, then window.close).
