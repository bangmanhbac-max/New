"""
capture.py — Flow B: launched by the React staff app "Create Patient" form.

The React app opens this Streamlit page in a popup window via:
    window.open("http://localhost:8501/?mode=capture", "_blank", ...)

Once the staff captures a face the embedding is sent back via:

    window.opener.postMessage(
        { type: "emr:face-captured", embedding: "<base64-2048-bytes>" },
        "*"
    )
    window.close()

The React listener on the opener side:
    window.addEventListener("message", (event) => {
        if (event.data?.type === "emr:face-captured") {
            setCapturedEmbedding(event.embedding)   // base64 string
        }
    })

The embedding is produced from an *aligned* 112×112 face crop, not from a
resized full webcam frame — see :mod:`face_pipeline` for why.

Multi-angle capture (FR-03)
---------------------------
The spec requires 3–5 embeddings taken from *varied* angles (straight,
left, right, up, down) saved with the record in one transaction. This
page therefore keeps a rolling set of captured embeddings and tells the
operator which angle to try next, based on the head pose MediaPipe
reports. The React side averages the set it receives.

Automatic capture
-----------------
The patient does not press anything. Once the face is detected and the
quality gate passes, :class:`PoseHoldTracker` decides whether the head has
settled into an angle, and when it has the frame is captured on its own.

Settling is decided by two independent gates, not one:

* :func:`auto_identify.same_pose` on the 5-point landmark signature. This
  detects a *deliberate* pose change — measured detection floor is about
  6 degrees of yaw, so anything below that is indistinguishable from the
  landmark jitter of a motionless face.
* an explicit angular-velocity gate (:data:`MAX_HOLD_DEG_PER_S`). This
  exists because the signature comparison alone is **not** sufficient:
  measured against a continuously turning head, comparing only to the
  hold-start signature lets the clock creep past ``POSE_STABLE_S`` while
  the head is still moving, because the gap between successive resets
  grows as ``sin()`` flattens near its extremes. Both gates together
  reject every capture while the head is turning.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import av
import cv2
from streamlit_webrtc import (
    WebRtcMode,
    VideoProcessorBase,
    webrtc_streamer,
)

from auto_identify import POSE_STABLE_S, landmark_signature, same_pose
from face_pipeline import FrameAnalysis, FacePipeline
from recognition_config import get_config
from face_ui import (
    ensure_models_loaded,
    render_aligned_preview,
    render_live_panel,
    render_model_error,
    render_theme,
)
from api_client import float32_to_base64, relay_frame

# The spec asks for 3–5 embeddings per patient.
MIN_CAPTURES = 3
MAX_CAPTURES = 5

# Angle boundaries, shared with next_angle_hint() below so the instruction
# the patient reads and the bucket the auto-capture acts on always agree.
ANGLE_TOL_DEG = 12.0

# Angular speed above which the head counts as *moving* rather than settled.
# Chosen from measurement, not taste — see the module docstring. It must sit
# below the speed at which a patient settles into a requested angle (measured
# 4–60 deg/s still captures) and above zero, so an essentially still head is
# never blocked.
MAX_HOLD_DEG_PER_S = 6.0

# Belt-and-braces against a pose oscillating across a bucket boundary firing
# two captures back to back. Reaching a different bucket already takes time;
# this only shortens the worst case.
CAPTURE_COOLDOWN_S = 0.8


def next_angle_hint(poses: list[tuple[float, float, float]]) -> str:
    """
    Return a short instruction for the next capture.

    ``poses`` is the list of (yaw, pitch, roll) triples captured so far.
    The hint asks for the angle that has not been covered yet, falling
    back to "hold still" once every angle is covered.
    """
    covered = {
        "left": any(yaw < -ANGLE_TOL_DEG for yaw, _, _ in poses),
        "right": any(yaw > ANGLE_TOL_DEG for yaw, _, _ in poses),
        "up": any(pitch < -ANGLE_TOL_DEG for _, pitch, _ in poses),
        "down": any(pitch > ANGLE_TOL_DEG for _, pitch, _ in poses),
        "straight": any(
            abs(yaw) <= ANGLE_TOL_DEG and abs(pitch) <= ANGLE_TOL_DEG
            for yaw, pitch, _ in poses
        ),
    }
    if not covered["straight"]:
        return "Look straight at the camera"
    if not covered["left"]:
        return "Turn your head slightly to the LEFT"
    if not covered["right"]:
        return "Turn your head slightly to the RIGHT"
    if not covered["up"]:
        return "Tilt your head slightly UP"
    if not covered["down"]:
        return "Tilt your head slightly DOWN"
    return "Hold still — one more frame"


def pose_bucket(yaw: float, pitch: float) -> str:
    """
    Map a head pose onto exactly one of the five capture angles.

    Uses the same ``ANGLE_TOL_DEG`` boundary as :func:`next_angle_hint`, so
    the angle the patient is told to reach and the angle that counts as
    covered never drift apart. Exactly one bucket matches per call; roll is
    deliberately ignored because ``next_angle_hint`` ignores it too.
    """
    if abs(yaw) <= ANGLE_TOL_DEG and abs(pitch) <= ANGLE_TOL_DEG:
        return "straight"
    if yaw < -ANGLE_TOL_DEG:
        return "left"
    if yaw > ANGLE_TOL_DEG:
        return "right"
    if pitch < -ANGLE_TOL_DEG:
        return "up"
    return "down"


class HoldState:
    """What :class:`PoseHoldTracker` reports for one analysed frame."""

    __slots__ = ("ready", "progress", "bucket", "moving")

    def __init__(
        self,
        ready: bool,
        progress: float,
        bucket: Optional[str],
        moving: bool,
    ) -> None:
        self.ready = ready
        self.progress = progress
        self.bucket = bucket
        self.moving = moving


class PoseHoldTracker:
    """
    Decides when the head has settled long enough to capture.

    Owned by :class:`VideoProcessor`, so it is fed on the WebRTC worker
    thread from ``recv()`` and only ever sees frames that were actually
    analysed.

    Both gates reset the hold window:

    * ``same_pose()`` — the landmark signature changed since the hold began
    * the velocity gate — the head moved faster than
      :data:`MAX_HOLD_DEG_PER_S` during the window

    Readiness is reported only once the window has lasted
    ``POSE_STABLE_S`` with neither gate tripping. The velocity gate is the
    part that ``same_pose()`` alone cannot do: comparing only against the
    hold-start signature lets a continuously turning head reset rarely
    enough for the window to elapse mid-turn.
    """

    def __init__(self) -> None:
        self._signature: np.ndarray | None = None
        self._started: float | None = None
        self._yaw: float | None = None
        self._last_capture: float | None = None

    def update(
        self,
        signature: np.ndarray,
        yaw: float,
        pitch: float,
        now: float,
    ) -> HoldState:
        """Feed one analysed frame and report the current settle state."""
        elapsed = 0.0 if self._started is None else now - self._started
        speed = (
            abs(yaw - self._yaw) / elapsed
            if self._started is not None and self._yaw is not None and elapsed > 1e-6
            else 0.0
        )

        signature_changed = (
            self._signature is None or not same_pose(signature, self._signature)
        )
        moving = signature_changed or speed > MAX_HOLD_DEG_PER_S

        if moving:
            self._signature = signature
            self._started = now
            self._yaw = yaw
            elapsed = 0.0
        elif elapsed >= POSE_STABLE_S:
            if self._last_capture is not None and (
                now - self._last_capture < CAPTURE_COOLDOWN_S
            ):
                return HoldState(False, 1.0, pose_bucket(yaw, pitch), False)
            return HoldState(True, 1.0, pose_bucket(yaw, pitch), False)

        progress = (
            0.0 if self._started is None
            else min(elapsed / POSE_STABLE_S, 1.0)
        )
        return HoldState(False, progress, pose_bucket(yaw, pitch), moving)

    def mark_captured(self, now: float) -> None:
        """Record a capture so the cooldown can suppress an immediate re-fire."""
        self._last_capture = now

    def cooldown_pending(self, now: float) -> bool:
        """True while a capture would be refused by the cooldown."""
        return (
            self._last_capture is not None
            and (now - self._last_capture) < CAPTURE_COOLDOWN_S
        )


@st.fragment(run_every=0.2)
def _render_auto_capture(ctx) -> None:
    """
    Take a frame automatically once the head has settled.

    Runs on its own timer so the patient never has to press anything. It
    only *reacts* to what :class:`PoseHoldTracker` already decided on the
    worker thread — the fragment does no pose reasoning of its own.

    The bar it draws is the patient's only feedback while they hold still,
    so it is deliberately a plain progress bar rather than decoration.
    """
    captured: list[np.ndarray] = st.session_state.captured_embeddings
    if len(captured) >= MAX_CAPTURES:
        return

    processor = getattr(ctx, "video_processor", None) if ctx else None
    if processor is None:
        return

    state = getattr(processor, "hold_state", None)
    if state is None:
        return

    # The bar is the settling signal: full means "hold still, almost there".
    if 0.0 < state.progress < 1.0:
        st.progress(state.progress, text="Hold still…")
    elif state.moving:
        st.progress(0.0, text="👆 " + next_angle_hint(
            st.session_state.captured_poses
        ))

    if not state.ready or state.bucket is None:
        return

    # Never take the same angle twice, and never exceed the cap.
    poses: list[tuple[float, float, float]] = st.session_state.captured_poses
    already = {
        pose_bucket(yaw, pitch) for yaw, pitch, _ in poses
    }
    if state.bucket in already:
        return

    aligned = processor.latest_aligned
    analysis = processor.latest_analysis
    if aligned is None or analysis is None:
        return

    pipeline = FacePipeline.instance()
    vec = pipeline.embed(aligned)
    st.session_state.captured_embeddings = captured + [vec]
    pose = analysis.quality.pose
    st.session_state.captured_poses = poses + [
        (pose.yaw, pose.pitch, pose.roll)
    ]
    st.session_state.captured_embedding = None
    processor.mark_captured()

    st.success(
        f"✅ Frame {len(captured) + 1} captured — "
        f"next: {next_angle_hint(st.session_state.captured_poses)}"
    )


def render_capture() -> None:
    st.set_page_config(
        page_title="Capture Patient Face",
        page_icon="📷",
        initial_sidebar_state="collapsed",
    )
    render_theme()
    st.title("📷 Capture Patient Face")
    st.write(
        "No buttons to press. Hold each requested angle steady for a moment "
        "and the frame is captured automatically. The guide below tells the "
        "patient which angle to reach next; each captured frame is sent to "
        "the form straight away."
    )
    st.caption(
        f"Angles beyond ±{get_config().max_yaw_deg:.0f}° are refused by the "
        "quality gate — if an angle never completes, the recognition limit "
        "may have been lowered in settings."
    )

    # ── session-state initialisation ──────────────────────────────────────────
    if "captured_embedding" not in st.session_state:
        st.session_state.captured_embedding = None
    if "captured_embeddings" not in st.session_state:
        st.session_state.captured_embeddings = []
    if "captured_poses" not in st.session_state:
        st.session_state.captured_poses = []
    if "posted_count" not in st.session_state:
        st.session_state.posted_count = 0
    if "finish_capture" not in st.session_state:
        st.session_state.finish_capture = False
    if "camera_on" not in st.session_state:
        st.session_state.camera_on = True  # auto-start on first load

    # ── Load the models up front so the page can report their state ──────────
    model_state = ensure_models_loaded()
    if model_state.status == "error":
        render_model_error(model_state)
        st.stop()

    # ── WebRTC streamer ──────────────────────────────────────────────────────
    ctx = webrtc_streamer(
        key="capture",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=VideoProcessor,
        media_stream_constraints={
            "video": {"width": 1280, "height": 720},
            "audio": False,
        },
        async_processing=True,
        # Hide built-in Start/Stop toolbar and follow our session flag.
        desired_playing_state=st.session_state.camera_on,
        media_toggle_controls=False,
        # Browser-side ICE: same STUN server as the server side. See the
        # note in recognition.py.
        frontend_rtc_configuration={"iceServers": [{"urls": "stun:stun.l.google.com:19302"}]},
        # Server-side ICE: use a STUN server so the server gathers a
        # server-reflexive candidate. Without STUN the server only offers
        # its LAN host candidate, which a browser on a different network
        # cannot reach — the ICE handshake then fails and the stream never
        # connects. See the note in recognition.py for why STUN is safe
        # here despite the aioice bug that once forced it off.
        server_rtc_configuration={"iceServers": [{"urls": "stun:stun.l.google.com:19302"}]},
        # Expand the preview: the video element fills the whole page width
        # and keeps its 16:9 ratio.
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

    # ── Live pipeline state, under the camera ───────────────────────────────
    st.divider()
    col_live, col_crop = st.columns([3, 1])
    with col_live:
        render_live_panel(ctx)
    with col_crop:
        render_aligned_preview(ctx)

    # ── Progress + next-angle guidance (FR-03) ──────────────────────────────
    captured: list[np.ndarray] = st.session_state.captured_embeddings
    poses: list[tuple[float, float, float]] = st.session_state.captured_poses

    # ── Automatic capture ────────────────────────────────────────────────────
    # The fragment ticks several times a second, reads whatever the worker
    # thread decided about settling, and takes the frame when it is ready.
    _render_auto_capture(ctx)

    captured = st.session_state.captured_embeddings
    poses = st.session_state.captured_poses

    if captured:
        st.progress(min(len(captured) / MIN_CAPTURES, 1.0))
        st.caption(
            f"{len(captured)} / {MAX_CAPTURES} frames captured "
            f"(minimum {MIN_CAPTURES}) · Next: {next_angle_hint(poses)}"
        )
    else:
        st.info(f"👆 {next_angle_hint(poses)}")

    # ── Manual capture (fallback) ────────────────────────────────────────────
    # Kept deliberately: auto-capture refuses a frame that fails the quality
    # gate, and an operator should be able to take one anyway rather than
    # retrying the pose.
    if st.button("📸 Capture now", use_container_width=True):
        if ctx and ctx.video_processor:
            aligned = ctx.video_processor.latest_aligned
            analysis = ctx.video_processor.latest_analysis
            if aligned is not None and len(captured) < MAX_CAPTURES:
                pipeline = FacePipeline.instance()
                vec = pipeline.embed(aligned)
                st.session_state.captured_embeddings = captured + [vec]
                pose = analysis.quality.pose if analysis else None
                st.session_state.captured_poses = poses + [
                    (pose.yaw, pose.pitch, pose.roll) if pose else (0.0, 0.0, 0.0)
                ]
                st.session_state.captured_embedding = None
                ctx.video_processor.mark_captured()
                st.success(
                    f"✅ Frame {len(captured) + 1} captured — "
                    f"next: {next_angle_hint(st.session_state.captured_poses)}"
                )
                st.rerun()
            elif aligned is not None:
                st.warning(
                    f"Maximum of {MAX_CAPTURES} frames reached. "
                    "Close the window to send them to the form."
                )
            elif analysis is not None:
                st.warning(
                    "The current frame is not usable: "
                    f"{analysis.quality.summary()}"
                )
            else:
                st.warning(
                    "No frame available yet. Wait a moment for the camera "
                    "to initialise and try again."
                )
        else:
            st.warning("Camera is not active. Please enable the camera first.")

    # ── postMessage back to the React opener ─────────────────────────────────
    # Each captured frame is posted as its own message, in the same
    # `{ type: "emr:face-captured", embedding }` shape the React listener
    # already understands. The opener appends each one to its list and
    # averages them (L2-normalised) before posting to the API.
    #
    # Everything happens in ONE injected iframe so the messages are
    # guaranteed to be dispatched before the window closes.
    posted: int = st.session_state.posted_count
    pending = captured[posted:]
    close_window = bool(st.session_state.finish_capture)
    sid = st.query_params.get("sid", "")
    if pending or close_window:
        frames = [float32_to_base64(v) for v in pending]
        if sid:
            for b64 in frames:
                relay_frame(sid, b64)
        components.html(
            f"""
            <script>
            (function () {{
                var frames = {frames!r};
                var target = (
                    window.opener ||
                    (window.parent && window.parent.opener) ||
                    (window.top && window.top.opener)
                );
                var hostWin = window.top || window.parent || window;
                if (target) {{
                    for (var i = 0; i < frames.length; i++) {{
                        target.postMessage(
                            {{ type: "emr:face-captured", embedding: frames[i] }},
                            "*"
                        );
                    }}
                    if ({"true" if close_window else "false"}) {{
                        setTimeout(function () {{ hostWin.close(); }}, 200);
                    }}
                }} else if ({"true" if close_window else "false"}) {{
                    setTimeout(function () {{ hostWin.close(); }}, 200);
                }}
            }})();
            </script>
            """,
            height=0,
            scrolling=False,
        )
        st.session_state.posted_count = len(captured)

    if captured:
        st.success(
            f"✅ {len(captured)} frame(s) sent to the form. "
            "You can close this window now."
        )
        if not st.session_state.finish_capture:
            if st.button("📤 Send & close", use_container_width=True):
                st.session_state.finish_capture = True
                st.rerun()

    # ── Camera toggle (single button, below Capture) ─────────────────────────
    if st.session_state.camera_on:
        stop_label = "🛑 Stop camera"
    else:
        stop_label = "▶️ Start camera"

    if st.button(stop_label, use_container_width=True):
        st.session_state.camera_on = not st.session_state.camera_on
        st.rerun()


class VideoProcessor(VideoProcessorBase):
    """
    Streamlit-WebRTC video processor for the capture flow.

    Identical in behaviour to the one in recognition.py. Stored here so each
    module has its own definition (avoids import ambiguity when
    streamlit_webrtc reloads modules).

    Also the owner of the settle decision. ``recv()`` runs on the WebRTC
    worker thread, so the tracker only ever sees frames that were actually
    analysed — counting them here rather than in the UI fragment, which
    ticks at a lower rate and would miss frames.
    """

    def __init__(self) -> None:
        self.latest_frame: np.ndarray | None = None
        self.latest_analysis: FrameAnalysis | None = None
        self.latest_aligned: np.ndarray | None = None
        self.hold_state: HoldState | None = None

        self._pipeline = FacePipeline.instance()
        self._hold = PoseHoldTracker()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        rgb = frame.to_ndarray(format="rgb24")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Un-mirror the feed, exactly as recognition.py does. A webcam
        # delivers a left/right-reversed image; flipping it here puts the
        # frame back into real-world orientation so detection, landmarks
        # and the aligned crop all work on a face whose left/right matches
        # the patient's actual left/right.
        #
        # Without this, the capture page analysed mirrored faces while the
        # recognition page analysed un-mirrored ones: the same patient
        # produced a different aligned crop on each page, and the yaw
        # sign was inverted between them.
        #
        # This flip is the ONLY mirror in the pipeline. It also gives the
        # patient the natural mirror view, because the annotated frame
        # sent back to the browser is in real-world orientation. No second
        # mirror is applied on the <video> element — the preview is a
        # Streamlit custom component, so its <video> lives in the
        # component's own iframe where page CSS cannot reach it.
        bgr = cv2.flip(bgr, 1)

        try:
            analysis = self._pipeline.analyze(bgr)
        except Exception:  # noqa: BLE001
            return frame

        self.latest_frame = bgr
        self.latest_analysis = analysis
        self.latest_aligned = analysis.aligned

        # Settle tracking only runs on frames the quality gate accepted.
        # On a rejected frame there is no pose worth trusting, and feeding
        # one in would reset the hold window on a detection artefact rather
        # than on patient movement.
        if analysis.quality.ok and analysis.faces:
            face = analysis.faces[0]
            self.hold_state = self._hold.update(
                landmark_signature(face.landmarks),
                face.pose.yaw,
                face.pose.pitch,
                time.perf_counter(),
            )
        else:
            self.hold_state = HoldState(
                False,
                0.0 if self.hold_state is None else self.hold_state.progress,
                None,
                True,
            )

        annotated_rgb = cv2.cvtColor(analysis.annotated, cv2.COLOR_BGR2RGB)
        out = av.VideoFrame.from_ndarray(annotated_rgb, format="rgb24")
        out.pts = frame.pts
        out.time_base = frame.time_base
        return out

    def mark_captured(self) -> None:
        """Called by the fragment once it has taken a frame."""
        self._hold.mark_captured(time.perf_counter())
