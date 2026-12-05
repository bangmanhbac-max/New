# Face Data Management — Specification

> Single source of truth. All implementation decisions must trace back to this document.

---

## 1. Project Scope

A **face data management application**: enroll patients with face embeddings,
maintain their records, and delete them when required.

Face **detection** and **recognition** are performed by the Python Streamlit
client (`streamlit_app/`). This app stores and serves the data that client
matches against.

| App | Port | Responsibility |
| --- | ---- | -------------- |
| `backend/` | 3001 | Patients, face embeddings, recognition matching, thresholds |
| `frontend/` | 5173 | Management UI — patients and their face data |
| `streamlit_app/` | 8501 | Webcam capture, alignment, quality gates, liveness, ONNX inference |

There is no authentication, no field encryption, and no recognition history.

---

## 2. Tech Stack

| Layer | Technology |
| ----- | ---------- |
| Frontend | React + Vite + TypeScript |
| Backend | Elysia + TypeScript (Bun runtime) |
| Database | SQLite via `bun:sqlite` + Drizzle ORM |
| Face Recognition | EdgeFace (ONNX) + MediaPipe Face Landmarker — **Python only** |
| Styling | Tailwind CSS v4 |
| Design | @radix-ui/themes + Radix Primitives |

---

## 3. Functional Requirements

| ID | Requirement | Priority |
| -- | ----------- | -------- |
| FR-01 | Patient listing with search and pagination | M |
| FR-02 | Patient enrollment — demographics + consent + multi-frame embedding capture | M |
| FR-03 | Multi-angle capture — embeddings from varied head angles, one row per frame | M |
| FR-04 | Patient detail view — demographics + embedding inventory | M |
| FR-05 | Update patient records | M |
| FR-06 | Delete patient record (cascades to embeddings) | M |
| FR-07 | Duplicate-face detection on enrollment | M |
| FR-08 | Recognition endpoint — best distance ≤ threshold | M |
| FR-09 | Status signal — Green / Red / Gray | M |
| FR-10 | Cross-verification — stateless comparison of a secondary ID | M |
| FR-11 | Configurable recognition thresholds | M |
| FR-12 | Rate limiting on the recognition endpoint | S |

Camera capture, face alignment, quality gating and liveness (FR-01/02/07/08
in earlier revisions) are **not** implemented here — they belong to the
Streamlit client, which is the only component that runs the face models.

---

## 4. Non-Functional Requirements

| ID | Area | Requirement |
| -- | ---- | ----------- |
| NFR-01 | Accuracy | True-accept rate ≥ 95% under standard lighting |
| NFR-02 | Safety | 0 misidentifications; return Red/Gray when uncertain |
| NFR-03 | Accuracy | Multi-frame, multi-angle aggregation |
| NFR-04 | Range | Patient 0.5–1.0 m from webcam |
| NFR-05 | Privacy | Fully offline; no cloud; **no raw images stored** |
| NFR-06 | Performance | Recognition returns within 500 ms at 100 enrolled patients |

**Removed:** AES-256-GCM field and embedding encryption, and the recognition
history audit trail. See §7 for the current schema.

---

## 5. Access Control

None. The application is unauthenticated and has no roles. Every endpoint is
reachable by anyone who can reach the server, including all delete operations.

The deployment is expected to sit on a trusted network. **This is a deliberate
trade-off**: removing authentication removes the RBAC matrix and the audit log
in exchange for a much smaller surface area and no credential management.

---

## 6. Routes

| Path | Description |
| ---- | ----------- |
| `GET /health` | Liveness probe |
| `GET /api/patients` | List patients (search, pagination) |
| `GET /api/patients/:id` | Patient detail |
| `POST /api/patients` | Enroll patient + embeddings |
| `PUT /api/patients/:id` | Update patient |
| `DELETE /api/patients/:id` | Soft-delete patient |
| `GET /api/patients/:id/embeddings` | List a patient's embeddings |
| `POST /api/patients/:id/embeddings` | Store a single embedding |
| `DELETE /api/embeddings/:id` | Delete one embedding |
| `POST /api/staff/scan` | Recognition — used by the Streamlit client |
| `POST /api/recognize` | Recognition (alternate contract) |
| `POST /api/recognize/verify` | Cross-verification — stateless verdict |
| `GET /api/config/recognition` | Public read of recognition thresholds |

---

## 7. Database Schema

```sql
CREATE TABLE patients (
  id TEXT PRIMARY KEY,
  full_name TEXT NOT NULL,
  dob TEXT NOT NULL,
  phone TEXT,
  sex TEXT NOT NULL CHECK(sex IN ('M','F','O')),
  blood_type TEXT,
  allergies TEXT,
  consent_timestamp INTEGER NOT NULL,
  status TEXT DEFAULT 'active' CHECK(status IN ('active','deleted')),
  created_at INTEGER DEFAULT (unixepoch()),
  updated_at INTEGER DEFAULT (unixepoch())
);

CREATE TABLE face_embeddings (
  id TEXT PRIMARY KEY,
  patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
  embedding_vector BLOB NOT NULL,
  capture_quality REAL DEFAULT 0.0,
  created_at INTEGER DEFAULT (unixepoch())
);

CREATE TABLE config (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at INTEGER DEFAULT (unixepoch())
);
```

Demographics are stored as **plaintext**. Embedding blobs hold the raw 2048
bytes of a 512-d float32 vector. There is no `user`, `session`, `account`,
`verification`, or `recognition_history` table.

---

## 8. Acceptance Criteria

- **O1**: A patient can be enrolled from the React UI using frames captured by
  the Streamlit popup, with one `face_embeddings` row per captured frame.
- **O2**: The Streamlit client can identify an enrolled patient via
  `POST /api/staff/scan` and receives a Green/Red/Gray verdict.
- **O3**: No endpoint requires a credential; no field is written encrypted; no
  recognition attempt is recorded.
- **O4**: Deleting a patient removes their embeddings.