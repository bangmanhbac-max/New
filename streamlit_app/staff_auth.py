"""
staff_auth.py — Biometric authentication gate for authorized medical staff.

Used in two places:
1. ``?mode=staff_login`` — launched as a popup from the React EMR Login Gate.
   Verifies live staff face via MediaPipe + MiniFASNet-V2 + EdgeFace against
   ``POST /api/auth/staff-login`` and sends the signed session token back to
   the React opener via ``window.postMessage``.
2. Inline inside ``recognition.py`` when someone opens the Streamlit scanner
   directly without an already-authenticated staff token.
"""
from __future__ import annotations

import json
import time
from typing import Optional

import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import WebRtcMode, webrtc_streamer

import api_client
from auto_identify import Tracker
from face_pipeline import FacePipeline
from face_ui import (
    ensure_models_loaded,
    render_live_panel,
    render_liveness_panel,
    render_model_error,
    render_theme,
)

STAFF_TRACKER_KEY = "staff_auth_tracker"
STAFF_LAST_RESULT_KEY = "staff_auth_last_result"
STAFF_POSTED_KEY = "staff_auth_posted_token"


def _get_staff_tracker() -> Tracker:
    tracker: Tracker | None = st.session_state.get(STAFF_TRACKER_KEY)
    if tracker is None:
        tracker = Tracker()
        st.session_state[STAFF_TRACKER_KEY] = tracker
    return tracker


def render_staff_auth(inline_unlock: bool = False) -> None:
    """
    Render the biometric staff authentication screen.

    When ``inline_unlock=False`` (popup mode), sends
    ``{ type: 'emr:staff-authenticated', token, staff }`` to ``window.opener``.
    When ``inline_unlock=True`` (inline gate in ``recognition.py``), saves the
    token into ``st.session_state`` and reruns to unlock patient scanning.
    """
    if not inline_unlock:
        st.set_page_config(page_title="Staff Biometric Login", page_icon="🔐")
        render_theme()

    st.title("🔐 Staff Biometric Authentication")
    st.write(
        "Authorized medical staff (Doctor / Nurse / Admin) must verify their "
        "live face before accessing EMR patient records."
    )

    if "staff_camera_on" not in st.session_state:
        st.session_state.staff_camera_on = True

    # Ensure at least one staff member exists before asking for face login
    try:
        status_info = api_client.bootstrap_status()
        if not status_info.get("hasEnrolledStaff"):
            st.warning(
                "No authorized staff member is enrolled yet. Open the React EMR "
                "web app first to complete Initial Staff Setup."
            )
            return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Cannot reach EMR backend: {exc}")
        return

    model_state = ensure_models_loaded()
    if model_state.status == "error":
        render_model_error(model_state)
        st.stop()

    # Lazy import avoids circular dependency with recognition.py
    from recognition import VideoProcessor

    ctx = webrtc_streamer(
        key="staff-auth-cam",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=VideoProcessor,
        media_stream_constraints={
            "video": {"width": 1280, "height": 720},
            "audio": False,
        },
        async_processing=True,
        desired_playing_state=st.session_state.staff_camera_on,
        media_toggle_controls=False,
        frontend_rtc_configuration={
            "iceServers": [{"urls": "stun:stun.l.google.com:19302"}]
        },
        server_rtc_configuration={
            "iceServers": [{"urls": "stun:stun.l.google.com:19302"}]
        },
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

    st.divider()
    _render_staff_auth_result(inline_unlock=inline_unlock)
    st.divider()
    render_liveness_panel(ctx)
    st.divider()
    render_live_panel(ctx)

    _render_staff_auth_loop(ctx, inline_unlock=inline_unlock)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔁 Scan my face again", use_container_width=True):
            st.session_state[STAFF_LAST_RESULT_KEY] = None
            st.session_state[STAFF_TRACKER_KEY] = Tracker()
            if ctx and ctx.video_processor:
                ctx.video_processor.force_identify = True
            st.rerun()
    with col2:
        label = (
            "🛑 Stop camera"
            if st.session_state.staff_camera_on
            else "▶️ Start camera"
        )
        if st.button(label, use_container_width=True):
            st.session_state.staff_camera_on = not st.session_state.staff_camera_on
            st.rerun()


@st.fragment(run_every=0.5)
def _render_staff_auth_loop(ctx, *, inline_unlock: bool) -> None:
    if not (ctx and getattr(ctx, "video_processor", None)):
        return

    # Stop polling once a valid token has already been issued in this session
    existing = st.session_state.get(STAFF_LAST_RESULT_KEY)
    if isinstance(existing, dict) and existing.get("status") == "green":
        return

    processor = ctx.video_processor
    aligned = processor.latest_aligned
    if aligned is None:
        return

    tracker = _get_staff_tracker()
    pipeline = FacePipeline.instance()

    decision = tracker.consider(
        aligned=aligned,
        pipeline=pipeline,
        force=processor.force_identify,
        ear=processor.latest_ear,
        fas_scores=processor.latest_fas_scores,
    )
    processor.force_identify = False

    if decision.status != "identify" or decision.slot is None:
        return

    try:
        with st.spinner("Verifying staff credentials…"):
            result = api_client.staff_login(
                decision.embedding,
                liveness_passed=decision.liveness_passed,
            )
    except Exception as exc:  # noqa: BLE001
        result = {"status": "error", "message": str(exc)}

    tracker.commit_result(decision.slot, result)
    st.session_state[STAFF_LAST_RESULT_KEY] = result

    if result.get("status") == "green" and result.get("token"):
        if inline_unlock:
            st.session_state["staff_auth_token"] = result["token"]
            st.session_state["staff_auth_user"] = result.get("staff")
            st.rerun()
        else:
            st.rerun()


def _render_staff_auth_result(*, inline_unlock: bool) -> None:
    result = st.session_state.get(STAFF_LAST_RESULT_KEY)
    if not isinstance(result, dict):
        st.info(
            "👀 Looking for an authorized staff face — hold still 0.5–1.0 m from the camera."
        )
        return

    status = str(result.get("status", "gray"))
    if status == "green":
        staff = result.get("staff") or {}
        dist = result.get("distance")
        dist_str = f" (cosine distance {dist:.3f})" if isinstance(dist, (int, float)) else ""
        st.success(
            f"✅ Verified: **{staff.get('fullName', 'Staff')}** — "
            f"`{str(staff.get('role', '')).upper()}` · {staff.get('department', '')}{dist_str}"
        )

        token = result.get("token")
        if not inline_unlock and token and st.session_state.get(STAFF_POSTED_KEY) != token:
            st.session_state[STAFF_POSTED_KEY] = token
            sid = st.query_params.get("sid", "")
            if sid:
                api_client.relay_auth(sid, token, staff)
            payload_json = json.dumps(
                {
                    "type": "emr:staff-authenticated",
                    "token": token,
                    "staff": staff,
                    "distance": dist,
                }
            )
            components.html(
                f"""
                <script>
                (function () {{
                    var msg = {payload_json};
                    var target = (
                        window.opener ||
                        (window.parent && window.parent.opener) ||
                        (window.top && window.top.opener)
                    );
                    var hostWin = window.top || window.parent || window;
                    if (target) {{
                        target.postMessage(msg, "*");
                    }}
                    setTimeout(function () {{ hostWin.close(); }}, 350);
                }})();
                </script>
                """,
                height=0,
                scrolling=False,
            )
            st.caption("Unlocking EMR Web Portal… you can close this window if it stays open.")
        return

    if status == "error":
        st.error(f"⚠️ Error contacting backend: {result.get('message', 'Unknown error')}")
        return

    reason = result.get("reason") or result.get("message") or "Access denied"
    st.error(f"🔴 **ACCESS DENIED** — `{reason}`. Only enrolled medical staff can unlock EMR records.")
