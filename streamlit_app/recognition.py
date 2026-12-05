"""
recognition.py — Flow A: standalone patient identification.

How identification works
────────────────────────
The page runs two loops side by side:

1. **Detection loop** — the WebRTC worker thread runs the
   :mod:`face_pipeline` on every incoming frame, stores the latest
   aligned crop + Eye Aspect Ratio into the video processor, and forwards
   the annotated frame back to the browser.
2. **Auto-identify loop** — a Streamlit fragment (``_render_auto_identify_loop``)
   ticks at ~2 Hz on the main script thread, reads the latest aligned
   crop from the video processor, asks the :mod:`auto_identify` tracker
   whether this is a new person, and POSTs to ``/api/staff/scan`` if so.

The tracker keeps up to two slots alive (``Tracker.MAX_SLOTS = 2``), each
holding the last-known embedding of one identified face. Re-appearing
faces are matched against those slots via cosine distance. A face that
has been out of view for longer than ``LOST_GRACE_S`` is evicted so its
return is treated as a new identification.

Layout
──────
┌──────────────────────────────────────────────────────────────┐
│  🏥 Patient Identification                                   │
│  Sit 0.5–1.0 m from the camera — identification is automatic │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │    Live webcam feed (full width, with face overlay)  │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌──────────────────────────┐  ┌──────────────────────────┐  │
│  │  Model status            │  │  Live pipeline state     │  │
│  │  ────────────────────    │  │  ────────────────────    │  │
│  │  Identifier status       │  │  (faces, quality, ms)   │  │
│  └──────────────────────────┘  └──────────────────────────┘  │
│                                                              │
│  [ 🔁 Re-identify now ]  [ 🛑 Stop camera ]                 │
└──────────────────────────────────────────────────────────────┘

Backend contract
───────────────
POST /api/staff/scan  { "embedding": "<base64-2048-bytes>" }

Response shapes (mirrors Elysia decide()):
  green  → { status:"green",  patientName, distance, patientId, ... }
  red    → { status:"red",    reason,       distance }
  gray   → { status:"gray",   reason }
  error  → { status:"error",  message }
"""
from __future__ import annotations

import time
from typing import Optional

import streamlit as st
import av
import cv2
import numpy as np

from streamlit_webrtc import (
    WebRtcMode,
    VideoProcessorBase,
    webrtc_streamer,
)

import api_client
import perf_probe
from auto_identify import Tracker
from face_pipeline import FrameAnalysis, FacePipeline
from face_ui import (
    REASON_TEXT,
    ensure_models_loaded,
    render_live_panel,
    render_liveness_panel,
    render_model_error,
    render_patient_info,
    render_perf_panel,
    render_status_indicator,
    render_theme,
)


# ── Session-state keys ────────────────────────────────────────────────────────

TRACKER_KEY = "auto_identify_tracker"
LAST_DECISION_KEY = "auto_identify_last_decision"

# Mirror of the last result committed to a tracker slot. The tracker keeps
# only two slots and evicts a face that has been out of view for
# ``LOST_GRACE_S``, so the mirror keeps the last answer on screen while the
# staff member types the secondary identifier.
LAST_RESULT_KEY = "recognition_last_result"

# patient_id → fetch outcome (``{"ok": True, "patient": {...}}`` or
# ``{"ok": False, "error": "..."}``). The patient record is fetched once
# per patient id and never again for the same patient.
PATIENT_CACHE_KEY = "recognition_patient_cache"

# Tracker slot the mirrored result came from. ``LAST_RESULT_KEY`` is
# deliberately *not* cleared when a face leaves — the record has to stay
# readable while the staff member types the secondary identifier — so the
# panel must be able to tell "the same person is still here" from "a
# different person has walked up". The id of the slot the answer was
# committed to is what makes that distinction: a new identification in a
# different slot overwrites the mirror, while the same slot re-rendering
# leaves the record in place.
LAST_RESULT_SLOT_KEY = "recognition_last_result_slot"

# Cross-verification outcome for the current patient (FR-06).
VERIFY_STATE_KEY = "recognition_verify_state"

# FR-09 attempt log: one entry per attempt, server-answered or rejected
# locally. Newest first.
ATTEMPTS_KEY = "recognition_attempts"

# Last tracker decision that was rejected locally — used to avoid logging
# the same standing rejection on every tick.
LAST_LOCAL_STATUS_KEY = "recognition_last_local_status"

# How many attempt-log entries are kept. The log is a diagnostic aid for
# the staff member, not an audit trail, so it is bounded to keep the
# Streamlit session state from growing without limit.
MAX_ATTEMPTS_LOG = 50

# Tracker decisions that mean "rejected locally" — the request never
# reached the backend, so there is no server answer to record.
LOCAL_REJECTION_STATUSES = frozenset(
    {"no_face", "skip_liveness", "skip_aggregating", "skip_unstable"}
)


def _get_tracker() -> Tracker:
    tracker: Tracker | None = st.session_state.get(TRACKER_KEY)
    if tracker is None:
        tracker = Tracker()
        st.session_state[TRACKER_KEY] = tracker
    return tracker


def _log_attempt(
    status: str, reason: str, *, local: bool, result: dict | None = None
) -> None:
    """
    Append one entry to the FR-09 attempt log.

    The log is kept newest-first and bounded to ``MAX_ATTEMPTS_LOG``
    entries, so the Streamlit session state cannot grow without limit.
    """
    attempts = st.session_state.get(ATTEMPTS_KEY)
    if not isinstance(attempts, list):
        attempts = []
        st.session_state[ATTEMPTS_KEY] = attempts

    entry = {
        "timestamp": time.time(),
        "status": status,
        "reason": reason,
        "local": bool(local),
    }
    if result is not None:
        entry["result"] = result

    attempts.insert(0, entry)
    del attempts[MAX_ATTEMPTS_LOG:]
    st.session_state[ATTEMPTS_KEY] = attempts


def _log_local_rejection(status: str, reason: str) -> None:
    """
    Record a *local* rejection (never sent to the backend) exactly once
    per standing condition.

    The auto-identify loop ticks every 0.5 s. A patient who is waiting
    for the liveness gate would otherwise produce two log entries per
    second, so the last logged status is remembered in
    ``LAST_LOCAL_STATUS_KEY`` and the entry is only appended when the
    status actually changes.
    """
    if st.session_state.get(LAST_LOCAL_STATUS_KEY) == status:
        return
    st.session_state[LAST_LOCAL_STATUS_KEY] = status
    _log_attempt(status, reason, local=True)


def _reset_local_rejection() -> None:
    """Forget the last local rejection (the standing condition ended)."""
    st.session_state[LAST_LOCAL_STATUS_KEY] = None


def render_recognition() -> None:
    st.set_page_config(page_title="Patient Identification", page_icon="🏥")
    render_theme()

    # ── Biometric Staff Gate ─────────────────────────────────────────────────
    # Patient identification + record lookup require an active staff Bearer
    # token. Either React passes `?token=...` when opening the scanner, or the
    # staff member verifies their face directly via `render_staff_auth`.
    query_token = st.query_params.get("token")
    if query_token and st.session_state.get("staff_auth_token") != query_token:
        staff_profile = api_client.auth_me(query_token)
        if staff_profile:
            st.session_state["staff_auth_token"] = query_token
            st.session_state["staff_auth_user"] = staff_profile

    staff_token: Optional[str] = st.session_state.get("staff_auth_token")
    staff_user: Optional[dict] = st.session_state.get("staff_auth_user")

    if not staff_token:
        from staff_auth import render_staff_auth

        render_staff_auth(inline_unlock=True)
        return

    header_col, lock_col = st.columns([4, 1])
    with header_col:
        st.title("🏥 Patient Identification")
        if isinstance(staff_user, dict):
            st.caption(
                f"🔐 Verified operator: **{staff_user.get('fullName', 'Staff')}** "
                f"(`{str(staff_user.get('role', '')).upper()}` · {staff_user.get('department', '')})"
            )
    with lock_col:
        st.write("")
        if st.button("🔒 Lock Scanner", use_container_width=True):
            st.session_state.pop("staff_auth_token", None)
            st.session_state.pop("staff_auth_user", None)
            st.session_state.pop(LAST_RESULT_KEY, None)
            st.session_state.pop(PATIENT_CACHE_KEY, None)
            st.rerun()

    st.write(
        "Sit 0.5–1.0 m from the camera. Identification is automatic — the "
        "current face is matched against the server on its own. Replace "
        "the patient in front of the camera to identify the next one."
    )

    # ── session-state initialisation ──────────────────────────────────────────
    if "camera_on" not in st.session_state:
        st.session_state.camera_on = True  # auto-start on first load

    # ── Load the models up front so the page can report their state ──────────
    model_state = ensure_models_loaded()
    if model_state.status == "error":
        render_model_error(model_state)
        st.stop()

    # ── layout: camera full width, status panels stacked underneath ────────
    ctx = webrtc_streamer(
        key="recog",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=VideoProcessor,
        media_stream_constraints={
            "video": {"width": 1280, "height": 720},
            "audio": False,
        },
        async_processing=True,
        # desired_playing_state hides the built-in Start/Stop toolbar
        # and makes the stream start/stop follow our session flag.
        desired_playing_state=st.session_state.camera_on,
        media_toggle_controls=False,
        # Browser-side ICE: use the same STUN server as the server side, so
        # both ends gather a server-reflexive candidate. Setting it
        # explicitly also avoids the library probing for HF / Twilio TURN
        # credentials on every render.
        frontend_rtc_configuration={"iceServers": [{"urls": "stun:stun.l.google.com:19302"}]},
        # Server-side ICE: use a STUN server so the server gathers a
        # server-reflexive candidate. Without STUN the server only offers
        # its LAN host candidate, which a browser on a different network
        # cannot reach — the ICE handshake then fails and the stream never
        # connects.
        #
        # STUN was previously disabled here to work around an aioice bug
        # where a STUN retry timer outlived the peer connection and crashed
        # on the next Streamlit rerun. `webrtc_patch.apply_patches()` (see
        # app.py) cancels those pending transactions before the transport is
        # closed, so the crash can no longer happen and STUN is safe to use.
        # The browser side already uses the same STUN server, so the two
        # ends are now symmetric.
        server_rtc_configuration={"iceServers": [{"urls": "stun:stun.l.google.com:19302"}]},
        # Expand the preview: the video element fills the whole column
        # width and keeps its 16:9 ratio, so the camera is as large as
        # the viewport allows instead of sitting in a narrow sidebar.
        #
        # NOTE: passing `video_html_attrs` at all REPLACES the library
        # default (`DEFAULT_VIDEO_HTML_ATTRS` = autoPlay + controls +
        # width 100%). It is not merged with it. So the playback-critical
        # attributes have to be restated here, otherwise the <video>
        # element gets no `autoplay` attribute, never starts playing the
        # MediaStream, and the preview stays black — even though the
        # server-side pipeline still receives and analyses every frame.
        # `muted` is required as well: Chrome blocks autoplay of a stream
        # with an unmuted audio track.
        video_html_attrs={
            "autoPlay": True,
            "muted": True,
            "playsInline": True,
            "controls": False,
            "width": "100%",
            "style": {
                "width": "100%",
                "height": "auto",
                "objectFit": "contain",
            },
        },
    )

    # ── Result panel, directly under the camera ─────────────────────────────
    # The spec's verification status (VERIFIED / REJECTED / UNKNOWN) plus the
    # patient record when the face was recognised. The camera preview itself
    # stays clean (only the bounding box is drawn on it), so everything
    # readable lives here.
    st.divider()
    _render_verification_result()

    # ── Status panels, under the camera ────────────────────────────────────
    st.divider()
    _render_identifier_status()
    st.divider()
    render_liveness_panel(ctx)
    st.divider()
    render_perf_panel(ctx)
    st.divider()
    _render_attempt_log()
    st.divider()
    render_live_panel(ctx)

    # ── Auto-identify loop ───────────────────────────────────────────────────
    # Runs as a fragment on its own timer so the camera feed and the
    # identification logic are decoupled: the heavy per-frame work lives
    # on the WebRTC worker thread, this fragment just samples the latest
    # frame a few times a second.
    _render_auto_identify_loop(ctx)

    # ── Manual overrides + camera toggle ────────────────────────────────────
    st.divider()
    col_re, col_tog = st.columns(2)
    with col_re:
        if st.button(
            "🔁 Re-identify now",
            use_container_width=True,
            help="Force the API call for the currently-visible face.",
        ):
            if ctx and ctx.video_processor:
                processor: VideoProcessor = ctx.video_processor
                processor.force_identify = True
                st.toast("Will re-identify on the next frame")
            else:
                st.warning("Camera is not active.")
    with col_tog:
        if st.session_state.camera_on:
            stop_label = "🛑 Stop camera"
        else:
            stop_label = "▶️ Start camera"
        if st.button(stop_label, use_container_width=True):
            st.session_state.camera_on = not st.session_state.camera_on
            st.rerun()


# ── Auto-identify loop ────────────────────────────────────────────────────────


@st.fragment(run_every=0.5)
def _render_auto_identify_loop(ctx) -> None:
    """
    Sample the latest frame a few times a second and forward it to the
    tracker. Wrapped as a fragment so it can re-render on its own timer
    without rerunning the whole page (which would tear down the video
    processor and reset the camera).
    """
    if not (ctx and getattr(ctx, "video_processor", None)):
        return

    processor: VideoProcessor = ctx.video_processor
    aligned = processor.latest_aligned
    ear = processor.latest_ear
    fas_scores = processor.latest_fas_scores

    if aligned is None:
        st.session_state[LAST_DECISION_KEY] = {
            "status": "no_face",
            "reason": "no usable face in view",
            "liveness_verdict": "",
            "guidance": "",
        }
        _log_local_rejection("no_face", "no usable face in view")
        return

    tracker = _get_tracker()
    pipeline = FacePipeline.instance()

    decision = tracker.consider(
        aligned=aligned,
        pipeline=pipeline,
        force=processor.force_identify,
        ear=ear,
        fas_scores=fas_scores,
    )
    processor.force_identify = False  # single-shot

    st.session_state[LAST_DECISION_KEY] = {
        "status": decision.status,
        "reason": decision.reason,
        "liveness_verdict": decision.liveness_verdict,
        "guidance": decision.guidance,
    }

    if decision.status != "identify" or decision.slot is None:
        # A face is in view but it is not going to the backend this tick —
        # it is the same person, or the gates have not cleared. If it is a
        # *different* person from the one the mirrored answer belongs to,
        # the record on screen is stale and must come down.
        _clear_result_if_other_face(decision.slot)
        # FR-09 — a local rejection never reaches the backend, so record it
        # here, once per standing condition.
        if decision.status in LOCAL_REJECTION_STATUSES:
            _log_local_rejection(decision.status, decision.reason)
        else:
            _reset_local_rejection()
        return

    # The local rejection is over — the face is going to the backend.
    _reset_local_rejection()

    # Fire the API call on the main thread. We are inside a fragment run,
    # which is safe to make HTTP calls from.
    staff_token: Optional[str] = st.session_state.get("staff_auth_token")
    try:
        with st.spinner("Identifying the face in front of the camera…"):
            from api_client import scan

            result = scan(
                decision.embedding,
                liveness_passed=decision.liveness_passed,
                auth_token=staff_token,
            )
    except Exception as exc:  # noqa: BLE001
        if "401" in str(exc):
            st.session_state.pop("staff_auth_token", None)
            st.session_state.pop("staff_auth_user", None)
            st.rerun()
        result = {"status": "error", "message": str(exc)}

    tracker.commit_result(decision.slot, result)

    # Keep the last answer on screen while the staff member reads it. The
    # tracker only holds two slots and evicts a face that has been out of
    # view for LOST_GRACE_S, so the session-state mirror is what keeps the
    # VERIFIED panel from disappearing between renders. The slot is recorded
    # alongside it so a different person's arrival can retire the mirror.
    st.session_state[LAST_RESULT_KEY] = result
    st.session_state[LAST_RESULT_SLOT_KEY] = decision.slot

    # A recognised face gets its record fetched, so the panel below the
    # camera can show who is standing in front of it.
    if str(result.get("status", "")) == "green":
        patient_id = result.get("patientId")
        if patient_id:
            _load_patient(patient_id)

    # FR-09 — record the server answer alongside the local rejections.
    status = "unknown"
    reason = decision.reason
    if isinstance(result, dict):
        status = str(result.get("status", "unknown"))
        reason = str(result.get("reason") or result.get("message") or decision.reason)
    _log_attempt(status, reason, local=False, result=result)


def _load_patient(patient_id: str) -> Optional[dict]:
    """
    Fetch a patient record and cache it for the session.

    The record is fetched once per patient id — the panel below the camera
    re-renders on a timer, and re-fetching on every tick would hammer the
    backend (which is rate-limited).

    Returns the record, or ``None`` when the lookup failed.
    """
    cache = st.session_state.get(PATIENT_CACHE_KEY)
    if not isinstance(cache, dict):
        cache = {}

    if patient_id in cache:
        entry = cache[patient_id]
        return entry.get("patient") if entry.get("ok") else None

    try:
        from api_client import fetch_patient

        patient = fetch_patient(
            patient_id,
            auth_token=st.session_state.get("staff_auth_token"),
        )
        cache[patient_id] = {"ok": True, "patient": patient}
        st.session_state[PATIENT_CACHE_KEY] = cache
        return patient
    except Exception:  # noqa: BLE001
        # A failed lookup must not break the identification panel — the
        # verdict is still valid, only the record is missing.
        cache[patient_id] = {"ok": False, "error": "lookup failed"}
        st.session_state[PATIENT_CACHE_KEY] = cache
        return None


# ── Right-panel status bits ───────────────────────────────────────────────────


def _clear_result_if_other_face(slot) -> None:
    """
    Drop the mirrored result when the face now in view is not the one the
    mirrored answer belongs to.

    ``LAST_RESULT_KEY`` is intentionally *not* cleared merely because the
    face left the frame: the record has to stay readable while the staff
    member reads it and types the secondary identifier, and a `no_face`
    tick fires constantly during a blink, a head turn or a moment of
    motion blur — clearing there would make the VERIFIED panel flicker away
    mid-read.

    What *is* a correctness problem is showing one patient's record while a
    *different* person stands in front of the camera: in an EMR that risks
    confirming the wrong identity. The tracker hands back the slot the
    current face belongs to, so a slot that is not the one the answer was
    committed to means a different person is here and the mirror is stale.
    The slot object itself is stored (not its ``id()``) so it cannot be
    collected and have its address reused by a later slot, which would
    make two different faces compare equal.

    ``slot=None`` (nothing usable in frame) is left alone on purpose —
    see above.
    """
    if slot is None:
        return
    if st.session_state.get(LAST_RESULT_SLOT_KEY) is slot:
        return
    st.session_state[LAST_RESULT_KEY] = None
    st.session_state[LAST_RESULT_SLOT_KEY] = None


def _render_verification_result() -> None:
    """
    Render the spec's verification status and, on a match, the patient
    record.

    The spec is explicit that patient information is shown only on a
    VERIFIED result: *"REJECTED: ... no patient information is
    displayed."* The record is read from the per-patient cache rather than
    fetched here, so the network call never blocks the render — the fetch
    happens once in the identify loop.
    """
    result = st.session_state.get(LAST_RESULT_KEY)

    if not isinstance(result, dict) or not result:
        st.info("👀 Waiting for a face — no identification attempt yet.")
        return

    status = str(result.get("status", "gray"))
    reason = str(result.get("reason") or result.get("message") or "")

    # Prefer the human sentence for a machine reason code over the raw
    # token, so the caption the staff member reads is prose.
    explanation = REASON_TEXT.get(reason)
    detail = explanation if explanation and status != "error" else reason

    render_status_indicator(
        status=status,
        reason=detail,
        distance=result.get("distance"),
        margin=result.get("margin"),
    )

    processing = result.get("processingTimeMs")
    if isinstance(processing, (int, float)):
        st.caption(f"Server took {int(processing)} ms")

    patient_id = result.get("patientId")
    if status != "green" or not patient_id:
        # Spec: patient information appears only on VERIFIED.
        return

    record = _load_patient(str(patient_id))
    if isinstance(record, dict) and record:
        render_patient_info(record)
        return

    # The match is real but the record could not be fetched. Fall back to
    # the name the scan response already carried rather than showing
    # nothing at all.
    name = str(result.get("patientName") or "").strip()
    if name:
        st.info(f"👤 {name}")
        return
    st.warning("Patient matched but the record could not be loaded.")


def _render_identifier_status() -> None:
    decision: dict | None = st.session_state.get(LAST_DECISION_KEY)
    if not decision:
        st.info("Waiting for the first frame…")
        return

    status = decision.get("status", "no_face")
    reason = decision.get("reason", "")
    guidance = decision.get("guidance", "")
    liveness_verdict = decision.get("liveness_verdict", "")

    # Patient-facing guidance first — this is what the person standing in
    # front of the camera needs to read. The technical `reason` follows
    # below it, aimed at the staff member reading the attempt log.
    if guidance:
        st.info(f"💬 {guidance}")

    if status == "identify":
        st.warning(f"⏳ {reason}")
    elif status == "skip_same":
        st.success(f"✅ {reason}")
    elif status == "skip_cooldown":
        st.info(f"💤 {reason}")
    elif status == "skip_liveness":
        # "spoof" and "unknown" both land here, but they mean different
        # things to the patient: a spoof is a rejection, "unknown" is
        # "keep trying". The liveness panel above carries the same
        # distinction, in colour.
        if liveness_verdict == "spoof":
            st.error(f"🚫 {reason}")
        else:
            st.info(f"👁 {reason}")
    elif status == "skip_aggregating":
        st.info(f"🖼 {reason}")
    elif status == "skip_unstable":
        st.warning(f"📸 {reason}")
    elif status == "no_face":
        st.info(f"👀 {reason}")
    else:
        st.write(f"`{status}` — {reason}")


def _render_attempt_log() -> None:
    """
    Render the FR-09 attempt log.

    Shows the recent attempts — both the ones the backend answered and
    the ones that were rejected *locally* (no face, liveness check still
    running, multi-frame window still filling, pose not stable) — so the
    operator can see why an identification did not happen.
    """
    attempts = st.session_state.get(ATTEMPTS_KEY)
    if not attempts:
        st.caption("No attempts recorded yet.")
        return

    st.caption(f"Recent attempts ({len(attempts)})")
    for entry in attempts[:10]:
        timestamp = entry.get("timestamp")
        if isinstance(timestamp, (int, float)):
            when = time.strftime("%H:%M:%S", time.localtime(timestamp))
        else:
            when = "--:--:--"
        status = entry.get("status", "?")
        reason = entry.get("reason", "")
        if entry.get("local"):
            st.write(f"`{when}` — ⚠️ **local** `{status}` — {reason}")
        else:
            st.write(f"`{when}` — 🖥️ **server** `{status}` — {reason}")


# ── WebRTC video processor ────────────────────────────────────────────────────


class VideoProcessor(VideoProcessorBase):
    """
    Streamlit-WebRTC video processor.

    Runs the face pipeline on every incoming frame and stores the latest
    aligned crop, the Eye Aspect Ratio, and the analysis. The annotated
    frame is what gets sent back to the browser, so the bounding box and
    landmarks are drawn on the live preview.

    The auto-identify fragment samples ``latest_aligned``, ``latest_ear``
    and ``latest_fas_scores`` on its own timer.
    """

    # Passive anti-spoofing scores for the current frame — the
    # (live, print, replay) triple produced by the MiniFASNet model.
    latest_fas_scores: Optional[tuple[float, float, float]] = None

    def __init__(self) -> None:
        self.latest_frame: np.ndarray | None = None
        self.latest_analysis: FrameAnalysis | None = None
        self.latest_aligned: np.ndarray | None = None
        # Eye Aspect Ratio of the current frame — the input to the
        # occlusion heuristic (the EAR of a closed eye reads as degenerate).
        self.latest_ear: float = 0.0
        # Force-identify signal, set by the Streamlit thread and consumed
        # by the auto-identify fragment.
        self.force_identify = False

        self._pipeline = FacePipeline.instance()
        # The passive anti-spoofing model. Its absence is not fatal — the
        # gate then reports "unknown" and no face is identified.
        try:
            from liveness_fas import MiniFasNet

            self._fas = MiniFasNet.instance()
        except Exception:  # noqa: BLE001
            self._fas = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        # ── Instrumentation ────────────────────────────────────────────────
        # The frame has arrived from the browser. This is the start of the
        # end-to-end latency the patient perceives.
        perf = perf_probe.get_counters()
        arrived_at = perf.record_in()

        # av hands us RGB; the pipeline (OpenCV) works in BGR.
        rgb = frame.to_ndarray(format="rgb24")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Un-mirror the feed. A webcam delivers a left/right-reversed view,
        # so the frame is flipped here to put it back into real-world
        # orientation. Everything server-side — detection, landmarks, the
        # aligned crop, the anti-spoofing crop, the annotated preview —
        # then works on a face whose left/right matches the patient's
        # actual left/right.
        #
        # This single flip is also what puts the *patient's* view back to a
        # natural mirror: the annotated frame that goes back to the browser
        # is drawn in real-world orientation, and this flip is what the
        # patient sees. A second mirror must NOT be added on the <video>
        # element — the preview is a Streamlit custom component, so the
        # <video> lives in the component's own iframe where page CSS cannot
        # reach it anyway, and where a mirror would cancel this one and
        # show the picture backwards.
        #
        # The flip is also required for the head-angle hints to point the
        # right way: measured on a real turned portrait, the raw frame
        # buckets an own-left turn as "right" (pose_bucket → 'right'),
        # while the flipped frame buckets it as "left", which is what
        # next_angle_hint() tells the patient to do.
        bgr = cv2.flip(bgr, 1)

        try:
            stage_started = time.perf_counter()
            analysis = self._pipeline.analyze(bgr)
            perf.record_stage(
                (time.perf_counter() - stage_started) * 1000.0
            )
        except Exception:  # noqa: BLE001
            # Never let a detection failure kill the video track — pass the
            # frame through unannotated instead. The frame produced no
            # sample, so the previous frame's score is dropped: keeping it
            # would let a stale score stand in for a frame nobody scored.
            self.latest_fas_scores = None
            perf.record_drop()
            return frame

        self.latest_frame = bgr
        self.latest_analysis = analysis

        # We only update ``latest_aligned`` when the quality gate passes
        # so the auto-identify fragment never sees a crop that the gate
        # would reject.
        face = analysis.faces[0] if analysis.face_count == 1 else None
        if analysis.quality.ok and face is not None:
            self.latest_aligned = analysis.aligned
            # The EAR is published even when the quality gate fails: a
            # closed or half-closed eye reads as a degenerate EAR, and the
            # occlusion heuristic must see that transition.
            self.latest_ear = face.ear
            # FR-07 — passive anti-spoofing score for this frame. The crop
            # is unaligned and the model is cheap (~3 ms), so it runs on
            # every quality-passed frame. ``self._fas is None`` is checked
            # explicitly rather than relying on the bare ``except`` below,
            # so a missing model costs one attribute test per frame instead
            # of raising (and catching) an ``AttributeError`` on every one.
            if self._fas is not None and analysis.crop_fas is not None:
                try:
                    fas_started = time.perf_counter()
                    self.latest_fas_scores = self._fas.score(
                        analysis.crop_fas
                    )
                    perf.record_substage(
                        "fas",
                        (time.perf_counter() - fas_started) * 1000.0,
                    )
                except Exception:  # noqa: BLE001
                    # A scoring failure must not kill the video track. The
                    # stale score is dropped so the gate sees a missing
                    # sample and stays fail-closed.
                    self.latest_fas_scores = None
        else:
            # This frame failed the quality gate, so it produced no sample.
            # Drop the previous frame's score rather than letting the
            # auto-identify fragment pair an unscored crop with a stale
            # score — the gate must see a missing sample here and stay
            # fail-closed.
            self.latest_fas_scores = None
        # ``latest_aligned`` is left pointing at the last good crop so the
        # auto-identify fragment can show its decision when the gate is
        # briefly failing (motion blur, briefly turned away).

        annotated_rgb = cv2.cvtColor(analysis.annotated, cv2.COLOR_BGR2RGB)
        out = av.VideoFrame.from_ndarray(annotated_rgb, format="rgb24")
        # Preserve the original timing so the send-back encoder keeps a
        # monotonic PTS sequence.
        out.pts = frame.pts
        out.time_base = frame.time_base
        # The frame is on its way back to the browser. The gap between this
        # moment and ``arrived_at`` is the latency the patient sees.
        perf.record_out(arrived_at)
        return out
