# EMR Face Recognition — Streamlit App

Standalone Python app for staff face recognition, powered by
[EdgeFace](https://github.comBa/edgeface) and ONNX Runtime.

---

## Overview

This app runs independently of the React staff app and exposes two
flows controlled by a `?mode=` query parameter:

| Mode | URL | Use case |
|------|-----|----------|
| **Recognition** (default) | `http://localhost:8501` | Standalone patient identification (protected by biometric staff gate) |
| **Staff Login** | `http://localhost:8501/?mode=staff_login` | Biometric staff authentication popup; returns signed token via `postMessage` |
| **Capture** | `http://localhost:8501/?mode=capture` | Opened as a popup from the React forms; sends embeddings back via `postMessage` |

---

## Setup

### 1 — Python virtual environment

```bash
cd streamlit_app
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2 — ONNX model

Place `edgeface_base.onnx` in the `models/` subdirectory:

```
streamlit_app/
└── models/
    └── edgeface_base.onnx   ← your model file
```

The app looks for it at `models/edgeface_base.onnx` relative to the
app directory. No configuration is needed if the file is in the right
place.

### 3 — Elysia backend

The backend **must be running** on `http://localhost:3001` before the
app can scan or authenticate (configured via root `.env` `BACKEND_PORT`).

To start the backend (from the repo root):

```bash
cd backend
bun run src/index.ts
```

### 4 — Start Streamlit

```bash
cd streamlit_app
source .venv/bin/activate
streamlit run app.py
```

Streamlit will open `http://localhost:8501` in your browser automatically.
If it doesn't, open it manually.

---

## Flow A — Recognition (standalone)

1. Open `http://localhost:8501` in a browser.
2. Allow camera access when prompted.
3. Position the patient's face 0.5–1.0 m from the camera.
4. Click **🆔 Identify**.
5. The app shows a result card:

   | Status | Meaning |
   |--------|---------|
   | 🟢 GREEN | Match found — shows patient name and distance |
   | 🔴 RED | Ambiguous — distance is in the grey band |
   | ⚪ GRAY | No match — every candidate exceeds `t_reject` |
   | ⚠️ Error | Backend unreachable or returned an error |

6. Click **🛑 Stop camera** when done.

---

## Flow B — Capture (React popup)

The React "Create Patient" form opens this app as a popup to capture
one face embedding before saving the patient record.

### React side — opening the popup

```typescript
// In your CreatePatient form component
const popup = window.open(
  "http://localhost:8501/?mode=capture",
  "faceCapture",
  "width=720,height=640,menubar=no,toolbar=no"
);

// Listen for the embedding
window.addEventListener("message", (event) => {
  if (event.data?.type === "emr:face-captured") {
    // event.data.embedding is a base64-encoded 2048-byte string
    setCapturedEmbedding(event.data.embedding);
    popup?.close();
  }
});
```

### What the app does

1. Staff positions the patient's face and clicks **📸 Capture**.
2. The frame is embedded via EdgeFace (512-d float32).
3. The embedding is base64-encoded and sent to the React opener via
   `window.postMessage`:

   ```json
   {
     "type": "emr:face-captured",
     "embedding": "<base64-2048-bytes>"
   }
   ```

4. The popup closes automatically (200 ms delay to allow dispatch).

### Embedding format

The `embedding` field is a **base64-encoded raw Float32 buffer**:

- Decoded length: **2048 bytes** (512 dims × 4 bytes/float)
- Backend stores it as a SQLite BLOB (`blob mode = 'buffer'`)
- Compatible with `Buffer.from(str, 'base64')` on the Node.js side

---

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ELYSIA_URL` | `http://localhost:3000` | Base URL of the Elysia backend |

Example:

```bash
ELYSIA_URL=http://192.168.1.100:3000 streamlit run app.py
```

---

## File structure

```
streamlit_app/
├── app.py              # Entry point — mode router
├── recognition.py      # Flow A: standalone webcam recognition
├── capture.py          # Flow B: postMessage popup
├── edgeface.py        # ONNX Runtime singleton wrapper
├── api_client.py       # Backend HTTP client
├── requirements.txt    # Python dependencies
├── .streamlit/
│   └── config.toml    # Port 8501, CORS off
├── models/
│   └── edgeface_base.onnx  # ONNX model (place here)
└── README.md
```

---

## Troubleshooting

**Camera not working**
Ensure the browser has camera permissions. Some browsers require HTTPS
for camera access — if running over HTTP on Chrome, use `chrome://flags`
or switch to Firefox/Safari for local development.

**Backend connection refused**
Confirm the Elysia backend is running on `http://localhost:3000`.
Check the terminal running `bun run src/index.ts`.

**ONNX model not found**
The app looks for `models/edgeface_base.onnx` relative to `app.py`.
Move the file there if it is elsewhere.
