"""
face_ui.py — shared status UI for the camera flows.

Both ``recognition.py`` (flow A) and ``capture.py`` (flow B) show the same
three things:

1. **Model state** — whether the detector and the embedding model are
   loaded.
2. **Live pipeline state** — how many faces are visible, the quality score
   of the current frame, and whether the frame is usable right now.
3. **The overlay** — drawn by :mod:`face_pipeline` straight onto the video
   frames that go back to the browser. The overlay is deliberately minimal:
   only the face bounding box is drawn, so nothing covers the subject. Every
   other signal (quality, pose, verdict, patient record) is reported in the
   panels *below* the camera, where it is readable.

The live panel is a Streamlit fragment that re-runs on a timer, so the
numbers refresh without the user having to click anything.

On top of that, this module holds the panels the staff identification
flow needs:

* :func:`render_status_indicator` — the FR-08 VERIFIED / REJECTED / UNKNOWN
  signal.
* :func:`render_patient_info` — the FR-05 record-retrieval panel.

All of them are pure presentation: the caller fetches the data and hands
the finished ``dict`` over. This module deliberately does not import
``api_client`` so the UI layer stays free of network concerns.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional

import streamlit as st

from face_pipeline import FacePipeline

MODEL_STATE_KEY = "face_model_state"

# ── Page theme ───────────────────────────────────────────────────────────────

# The camera preview is the focus of the page, so the surrounding chrome is
# toned down: a tighter type scale, a soft card look for the panels, and a
# rounded, shadowed frame around the video element. The verdict colours are
# the same green/amber/red the backend uses, so the panel under the camera
# and the bounding box on the frame read as one system.
THEME_CSS = """
<style>
  /* ── Page chrome ─────────────────────────────────────────────────────── */
  .block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
  }

  h1 {
    font-weight: 700;
    letter-spacing: -0.02em;
    font-size: 2.1rem;
    margin-bottom: 0.25rem;
  }

  /* The lead paragraph under the title. */
  h1 + div p, [data-testid="stMarkdownContainer"] p {
    color: var(--text-color, #4b5563);
  }

  /* ── Camera frame ────────────────────────────────────────────────────── */
  /* Round the corners of the video element and lift it off the page. */
  [data-testid="stVideo"] video,
  video {
    border-radius: 16px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.18);
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: #0b1220;
  }

  /* NO horizontal mirror here, on purpose.

     The preview is a Streamlit custom component, so the <video> element
     lives inside the component's own sandboxed iframe. CSS written in the
     page document does not reach into an iframe, so a `transform:
     scaleX(-1)` rule on `video` is inert for the camera - it only ever
     styles a <video> that the page itself renders.

     The mirror the patient expects comes from the server instead: both
     video processors flip each frame once (see ``recognition.py`` and
     ``capture.py``) before anything else touches it. That single flip
     gives the patient the natural mirror view, and it gives the server a
     face whose left/right matches the patient's own, so the head-angle
     hints ("turn your head to the LEFT") point the right way.

     Adding a second mirror on top of that one would cancel it and show
     the picture backwards again - which is the bug the server-side flip
     was introduced to fix. Do not add one here. */

  /* ── Panels ──────────────────────────────────────────────────────────── */
  /* Style the default alerts as cards so the verdict reads as a panel
     rather than a flat coloured strip. */
  [data-testid="stAlert"] {
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.30);
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    padding: 0.85rem 1rem;
  }

  /* ── Metrics ─────────────────────────────────────────────────────────── */
  [data-testid="stMetric"] {
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 0.7rem 0.9rem;
  }

  [data-testid="stMetricLabel"] p {
    font-size: 0.78rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    opacity: 0.75;
  }

  /* ── Buttons ─────────────────────────────────────────────────────────── */
  .stButton > button {
    border-radius: 10px;
    font-weight: 600;
    transition: transform 0.08s ease, box-shadow 0.08s ease;
  }

  .stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
  }

  /* ── Dividers ────────────────────────────────────────────────────────── */
  hr {
    margin: 1.6rem 0;
    border-color: rgba(148, 163, 184, 0.25);
  }
</style>
"""


def render_theme() -> None:
    """
    Apply the page theme.

    Call once, near the top of the page, after ``st.set_page_config``.
    Streamlit's markdown blocks accept raw HTML/CSS, so the theme is
    injected as a single ``<style>`` block.
    """
    st.markdown(THEME_CSS, unsafe_allow_html=True)


@dataclass
class ModelState:
    """Whether the models are loaded, and how they were loaded."""

    status: str = "loading"  # loading | ready | error
    detail: str = "Loading the face models…"


def ensure_models_loaded() -> ModelState:
    """
    Load the detector and the embedding model, once per process.

    The models are loaded eagerly when the page opens rather than on the
    first button press, so the page can show whether the models are actually
    available before the user tries to use them.
    """
    state: Optional[ModelState] = st.session_state.get(MODEL_STATE_KEY)

    if state is not None and state.status in ("ready", "error"):
        return state

    try:
        FacePipeline.instance()
        state = ModelState(status="ready")
    except Exception as exc:  # noqa: BLE001
        state = ModelState(
            status="error",
            detail=f"Could not load the models: {exc}",
        )
    st.session_state[MODEL_STATE_KEY] = state
    return state


def render_model_error(state: ModelState) -> None:
    """
    Render the model-state block.

    Only the failure path is rendered: the camera preview and the live
    panel already tell the user the models are working, so a banner
    saying so would just be noise.
    """
    if state.status == "error":
        st.error(state.detail)
    elif state.status != "ready":
        st.info(state.detail)
def _latest_analysis(ctx: Any) -> Optional[Any]:
    """Pull the newest :class:`FrameAnalysis` off the video processor."""
    if ctx is None:
        return None
    processor = getattr(ctx, "video_processor", None)
    if processor is None:
        return None
    return getattr(processor, "latest_analysis", None)


@st.fragment(run_every=0.5)
def render_live_panel(ctx: Any) -> None:
    """
    Live pipeline state, refreshed twice a second.

    Rendered as a fragment so the numbers update on their own timer while
    the rest of the page stays put.
    """
    analysis = _latest_analysis(ctx)

    if analysis is None:
        st.info("Waiting for the first video frame…")
        return

    quality = analysis.quality
    faces = analysis.faces

    if quality.ok:
        st.success("✅ Face detected and ready to capture")
    else:
        st.warning(f"⏳ {quality.summary()}")

    left, right = st.columns(2)
    with left:
        st.metric("Faces", analysis.face_count)
        st.metric("Quality score", f"{quality.score:.2f}")
    with right:
        st.metric("Sharpness", f"{quality.sharpness:.0f}")
        st.metric("Brightness", f"{quality.brightness:.0f}")

    if faces:
        face = max(faces, key=lambda f: f.score)
        st.caption(
            f"Detector confidence {face.score:.2f} · "
            f"face size {face.size} px · "
            f"pipeline {analysis.inference_ms:.0f} ms"
        )
    else:
        st.caption(f"Pipeline {analysis.inference_ms:.0f} ms")


# ── FR-07 passive liveness panel ─────────────────────────────────────────────

# Emoji + CSS colour for each liveness verdict. The same mapping the
# monitor page uses, so the kiosk and the debug page read the same way.
LIVENESS_VERDICT_STYLE: dict[str, tuple[str, str]] = {
    "live": ("🟢", "#16a34a"),
    "spoof": ("🔴", "#dc2626"),
    "unknown": ("⚪", "#a1a1aa"),
}


@st.fragment(run_every=0.5)
def render_liveness_panel(ctx: Any) -> None:
    """
    Show the anti-spoofing verdict for the current frame.

    The model scores every frame on its own; this panel makes that verdict
    visible instead of hiding it behind the identification outcome. Without
    it a patient holding a photo sees only "collecting frames" and cannot
    tell a spoof from a slow camera.

    Three states:

    * **live** — the model says this is a real face
    * **spoof** — the model says this is a print, a screen replay, or a
      photo of the patient
    * **unknown** — not enough evidence yet: no score for this frame, or
      the rolling window is still filling
    """
    processor = getattr(ctx, "video_processor", None) if ctx else None
    scores = getattr(processor, "latest_fas_scores", None) if processor else None

    if scores is None:
        # The kiosk drops the score when the quality gate fails or the frame
        # does not hold exactly one face. Saying so keeps this panel honest
        # about why nothing is being scored.
        emoji, colour = LIVENESS_VERDICT_STYLE["unknown"]
        st.markdown(
            f"<div style='font-size:2.4rem;color:{colour};"
            f"font-weight:700'>{emoji} UNKNOWN</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "No liveness score for this frame — the quality gate failed, "
            "or the frame does not hold exactly one face."
        )
        return

    live_score = float(scores[0])
    spoof_score = float(scores[1])

    # A single frame is not the verdict — the kiosk decides over a rolling
    # window. This badge shows the *frame's* reading, and the caption says
    # so, so the two are never confused.
    #
    # The threshold comes from the same config the gate uses, so the badge
    # and the gate never disagree about where the line is. An Admin's edit
    # of `fas_live_threshold` reaches both.
    threshold = _liveness_threshold()
    verdict = "live" if live_score >= threshold else "spoof"
    emoji, colour = LIVENESS_VERDICT_STYLE[verdict]

    left, right = st.columns([2, 3])
    with left:
        st.markdown(
            f"<div style='font-size:2.4rem;color:{colour};"
            f"font-weight:700'>{emoji} {verdict.upper()}</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.metric("Live score (this frame)", f"{live_score:.4f}")
        st.caption(
            f"spoof {spoof_score:.4f} · threshold {threshold:.2f} · "
            f"the kiosk confirms this over a rolling window of frames"
        )


def _liveness_threshold() -> float:
    """
    The live-score threshold the liveness gate is using right now.

    Resolved from the same config source as the gate itself, falling back
    to the offline default when the backend config cannot be read. Never
    raises: a missing config must not take the kiosk down.
    """
    try:
        import recognition_config

        return float(recognition_config.get_config().fas_live_threshold)
    except Exception:  # noqa: BLE001 - fall back to the offline default
        try:
            from liveness_fas import DEFAULT_FAS_LIVE_THRESHOLD

            return float(DEFAULT_FAS_LIVE_THRESHOLD)
        except Exception:  # noqa: BLE001 - the model module is missing too
            return 0.5


# ── Performance instrumentation panel ─────────────────────────────────────────

# The end-to-end delay above which the preview is considered visibly
# behind the patient. 200 ms is roughly the point where a person
# notices their own movement is out of sync with the picture.
LAG_BUDGET_MS = 200.0


@st.fragment(run_every=1.0)
def render_perf_panel(ctx: Any) -> None:
    """
    Live measurements of the video path.

    Every number here is measured inside the running app — in the
    WebRTC worker thread that receives the frames, and again when each
    frame is written back — not estimated from the pipeline's own
    timings. Nothing is recomputed by this panel; it only reads the
    counters :mod:`perf_probe` maintains.

    What each number means:

    * **fps in** — frames per second arriving from the camera. A camera
      that only delivers 10 fps cannot be made to feel real-time no
      matter how fast the server is.
    * **fps out** — frames per second handed back to the browser. When
      this is below fps in, the server is the bottleneck.
    * **pipeline** — CPU time inside the detector and the rest of the
      analysis. This is the part the server can be made faster.
    * **lag** — end-to-end delay: arrival to send-back. This is what the
      patient perceives as "the picture does not keep up".
    """
    import perf_probe

    snapshot = perf_probe.get_counters().snapshot()

    if snapshot["frames_in"] == 0:
        st.info(
            "Waiting for the first video frame… "
            "the measurements appear as soon as the camera delivers one."
        )
        return

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("fps in", f"{snapshot['fps_in']:.1f}")
    col_b.metric("fps out", f"{snapshot['fps_out']:.1f}")
    col_c.metric("pipeline", f"{snapshot['stage_ms']:.1f} ms")
    col_d.metric("lag", f"{snapshot['lag_ms']:.0f} ms")

    # Frame accounting — the gap between in and out is the frames the
    # server never sent back.
    st.caption(
        f"frames in {snapshot['frames_in']} · out {snapshot['frames_out']} · "
        f"dropped {snapshot['frames_dropped']} · "
        f"pipeline max {snapshot['stage_max_ms']:.0f} ms · "
        f"lag max {snapshot['lag_max_ms']:.0f} ms"
    )

    # Per-stage breakdown — where the milliseconds actually go.
    substages = snapshot.get("substages") or {}
    if substages:
        parts = " · ".join(
            f"{name} {value:.1f} ms" for name, value in substages.items()
        )
        st.caption(f"stages — {parts}")

    if snapshot["lag_ms"] > LAG_BUDGET_MS:
        st.warning(
            f"⏱ The preview is {snapshot['lag_ms']:.0f} ms behind the "
            f"camera — over the {LAG_BUDGET_MS:.0f} ms budget. The patient "
            f"will see their movement out of sync with the picture."
        )
    elif snapshot["fps_out"] > 0 and snapshot["fps_out"] < snapshot["fps_in"] * 0.8:
        st.warning(
            f"📉 The server sends back {snapshot['fps_out']:.1f} fps while "
            f"the camera delivers {snapshot['fps_in']:.1f} fps — frames are "
            f"being dropped server-side."
        )


def render_aligned_preview(ctx: Any) -> None:
    """Show the 112×112 aligned crop that actually goes into the model."""
    processor = getattr(ctx, "video_processor", None) if ctx else None
    aligned = getattr(processor, "latest_aligned", None) if processor else None

    if aligned is None:
        return

    import cv2
    from PIL import Image

    rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
    st.image(
        Image.fromarray(rgb),
        caption="Aligned 112×112 crop sent to the model",
        width=112,
    )


# ── FR-08 status signal ───────────────────────────────────────────────────────

# Emoji + label for each backend status. The backend answers with
# 'green' | 'red' | 'gray'; 'error' only appears when the scan call
# itself failed (network / non-2xx).
STATUS_LABELS: dict[str, tuple[str, str]] = {
    "green": ("🟢", "VERIFIED — patient identified, liveness passed"),
    # REJECTED covers every negative the spec lists: liveness failure, poor
    # quality, several faces, ambiguous match.
    "red": ("🔴", "REJECTED — not identified"),
    # UNKNOWN is specifically "a live, good-quality face with no stored
    # record" — not "uncertain, needs a second look".
    "gray": ("⚪", "UNKNOWN — live face, no stored record"),
    "error": ("⚠️", "ERROR — the scan could not be completed"),
}


def render_status_indicator(
    status: Optional[str],
    reason: str = "",
    distance: Optional[float] = None,
    margin: Optional[float] = None,
) -> None:
    """
    Render the FR-08 status signal: a VERIFIED / REJECTED / UNKNOWN
    indicator with a text label, the backend's reason and the matching
    metrics.

    Purely presentational — the caller passes the already-fetched values.
    """
    if not status:
        st.info("⚪ UNKNOWN — waiting for a result")
        return

    icon, label = STATUS_LABELS.get(status.lower(), ("⚪", f"UNKNOWN — {status}"))

    if status.lower() == "green":
        st.success(f"{icon} {label}")
    elif status.lower() == "red":
        st.error(f"{icon} {label}")
    elif status.lower() == "error":
        st.error(f"{icon} {label}")
    else:
        st.warning(f"{icon} {label}")

    details: list[str] = []
    if reason:
        details.append(reason)
    if distance is not None:
        details.append(f"distance {distance:.4f}")
    if margin is not None:
        details.append(f"margin {margin:.4f}")
    if details:
        st.caption(" · ".join(details))


# ── Combined verdict + patient panel (below the camera) ─────────────────────

# Human-readable explanation for each backend ``reason`` code. The backend
# returns a short machine token; the operator needs a sentence.
REASON_TEXT: dict[str, str] = {
    "no_enrollments": "No patient has been enrolled yet.",
    "no_match": "The face in front of the camera does not match any enrolled patient.",
    "liveness_failed": "The liveness check was not passed.",
    "ambiguous_match": "The match was too close to call between two patients.",
}


# ── FR-05 record retrieval ────────────────────────────────────────────────────


def _parse_dob(dob: Any) -> Optional[date]:
    """Parse the decrypted DOB into a ``date``; ``None`` when unusable."""
    if not dob or not isinstance(dob, str):
        return None
    text = dob.strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        return None


def age_from_dob(dob: Any) -> Optional[int]:
    """
    Age in whole years from a decrypted DOB string. ``None`` when the DOB
    is missing or cannot be parsed.
    """
    parsed = _parse_dob(dob)
    if parsed is None:
        return None
    today = date.today()
    years = today.year - parsed.year
    if (today.month, today.day) < (parsed.month, parsed.day):
        years -= 1
    return max(years, 0)


def _sex_label(sex: Any) -> str:
    mapping = {"M": "Male", "F": "Female", "O": "Other"}
    if not sex:
        return "—"
    return mapping.get(str(sex).strip().upper(), str(sex))


def render_patient_info(patient: dict) -> None:
    """
    Render the FR-05 patient info panel: full name, age, sex, blood type
    and allergies.

    ``patient`` is the decrypted record as returned by
    ``GET /api/patients/:id`` — the caller fetches it, this module only
    draws it.
    """
    if not patient:
        st.info("No patient record available.")
        return

    name = patient.get("fullName") or patient.get("patientName") or "Unknown patient"
    age = age_from_dob(patient.get("dob"))
    age_text = f"{age} years" if age is not None else "—"

    st.subheader(f"👤 {name}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Age", age_text)
    with c2:
        st.metric("Sex", _sex_label(patient.get("sex")))
    with c3:
        blood = patient.get("bloodType")
        st.metric("Blood type", blood if blood else "—")

    allergies = patient.get("allergies")
    if allergies:
        st.warning(f"⚠️ Allergies: {allergies}")

    records = patient.get("medicalRecords") or []
    if records:
        latest = records[0]
        st.info(
            f"📋 **Medical Records ({len(records)})** — Latest: **{latest.get('diagnosis', '—')}** "
            f"({latest.get('recordType', 'Bệnh án')} · {latest.get('department', '—')})"
        )
    else:
        st.caption("📋 No medical records logged yet for this patient.")
