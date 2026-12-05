---
id: doc-068f228bfa66f28121daa4463a099401
title: patient-web-spec
description: ''
createdAt: '2026-10-23T03:28:40.092Z'
updatedAt: '2026-10-23T03:28:40.087Z'
tags: []
---

# Patient-Facing Web App — Spec + Implementation Plan

> **SUPERSEDED — 2026-10-23.** This document described a patient-facing
> self-enrollment / check-in kiosk (`/patient/*` routes, `patient.routes.ts`,
> `recognition_history` audit rows, encrypted demographics).
>
> All of that was removed when the app was simplified to **one backend + one
> management frontend** with no authentication, no field encryption, and no
> recognition history. See `SPEC.md` at the repository root for the current
> source of truth.
>
> Specifically superseded:
> - `POST /api/patient/enroll/begin` / `finalize` / `checkin` — removed.
> - `backend/src/routes/patient.routes.ts` — deleted.
> - `recognition_history` table and every write path to it — removed.
> - AES-256-GCM encryption of `dob` / `phone` / `blood_type` / `allergies` and
>   of `embedding_vector` — removed. Fields are plaintext; embedding blobs are
>   raw 2048-byte float32 vectors.
> - `consent_receipt` and `created_by` columns — removed.
> - Frontend kiosk routes, `useFaceLandmarker` / `useEdgeFace` / `useFrameLoop`
>   hooks, and the in-browser EdgeFace pipeline — removed. Face detection and
>   recognition run exclusively in the Python Streamlit client
>   (`streamlit_app/`), which calls `POST /api/staff/scan`.
>
> The React frontend is now strictly a **data management** app for patients and
> their face embeddings.

## Current architecture

| App | Role |
| --- | ---- |
| `backend/` (Elysia + Drizzle + SQLite) | Patients, face embeddings, recognition matching, thresholds |
| `frontend/` (React + Vite) | Management UI — patients and their face data |
| `streamlit_app/` (Python) | Webcam capture, alignment, quality gates, liveness, ONNX inference |

## Decision record

The decisions that produced this supersession are recorded in task
`@task-EA-0XD29Z` and in `SPEC.md` §5 (access control), §7 (schema), and the
removed-features note in §4.
