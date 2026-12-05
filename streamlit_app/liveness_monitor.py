"""
liveness_monitor.py — in-app liveness monitor page.

Served by app.py at ``/?mode=monitor``. Same origin and port as the
kiosk (localhost:8501) — no separate process, no second webcam grab.

Why this page exists
--------------------
The kiosk is fail-closed: when the passive anti-spoofing model scores a
real face below threshold, the patient sees "printed photo or screen
replay?" and is never identified. That is correct behaviour, but when it
happens to a real, enrolled patient it is indistinguishable from an
actual attack without looking at the numbers.

This page shows those numbers live, using the *production* components —
:class:`recognition.VideoProcessor` (the WebRTC frame callback the kiosk
itself uses) and :class:`liveness_fas.SilentLivenessGate` (the rolling
verdict the kiosk decides on). It adds no scoring of its own, so a
difference between this page and the kiosk would be a real bug, not a
measurement artifact.

What it shows
-------------
* the per-frame ``(live, print, replay)`` probabilities
* the rolling window the gate actually averages over
* the verdict and the exact ``reason`` string the kiosk writes to the
  attempt log, plus the patient-facing guidance text
* the resolved threshold, window size and where they came from
  (backend ``config`` row vs offline defaults)

Use it to answer one question: is the model wrong, or is the config
wrong? Nothing here can change a decision.
"""
from __future__ import annotations

import time

import streamlit as st
import numpy as np

import recognition_config as rc
from face_ui import render_perf_panel
from liveness_fas import MiniFasNet, SilentLivenessGate

# The rolling verdicts this page accumulates. Bounded so a long-running
# kiosk session cannot grow the session state without limit.
MAX_SAMPLES = 300

# How often the KPI strip repaints. The video itself runs at whatever
# the browser sends; this only controls the numbers' refresh rate.
REFRESH_S = 0.5

# How often the score chart is allowed to redraw. The chart ships the
# whole series to the browser on every redraw, so tying it to REFRESH_S
# competes with the video for websocket bandwidth and reads as lag in the
# preview. The chart is a trend, not a readout — 3 s is plenty.
CHART_EVERY_S = 3.0


def _model_ready() -> tuple[bool, str]:
    """Load the anti-spoofing model, reporting rather than raising."""
    try:
        MiniFasNet.instance()
    except Exception as exc:  # noqa: BLE001 - surface it in the UI
        return False, str(exc)
    return True, ""


def _verdict_style(verdict: str) -> tuple[str, str]:
    """(emoji, CSS colour) for a verdict string."""
    return {
        "live": ("🟢", "#16a34a"),
        "spoof": ("🔴", "#dc2626"),
        "unknown": ("⚪", "#a1a1aa"),
    }.get(verdict, ("⚪", "#a1a1aa"))


def render_monitor() -> None:
    """Render the monitor page."""
    from recognition import VideoProcessor  # the kiosk's own frame callback

    st.set_page_config(
        page_title="Liveness monitor", page_icon="🔬", layout="wide"
    )

    st.title("🔬 Passive liveness monitor")
    st.caption(
        "Runs the production frame callback and the production verdict gate. "
        "Read-only — it cannot change any decision the kiosk makes."
    )

    ready, error = _model_ready()
    if not ready:
        st.error(f"MiniFASNet unavailable: {error}")
        st.stop()

    # ── Resolved configuration ───────────────────────────────────────────────
    # Shown up front: a wrong threshold is the most common cause of a real
    # face being called a spoof, and it must be visible before the numbers.
    snapshot = rc.get_config_snapshot()
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Threshold", f"{snapshot['fas_live_threshold']:.3f}")
    col_b.metric("Window", f"{snapshot['fas_vote_frames']} frames")
    col_c.metric("Config source", snapshot["source"])
    col_d.metric(
        "Model",
        "loaded" if MiniFasNet.instance() is not None else "missing",
    )

    if snapshot["source"] != "backend":
        st.warning(
            "Config is coming from **offline defaults**, not the backend. "
            "An Admin's `PUT /api/config` is not reaching this process."
        )

    st.divider()

    # ── State ────────────────────────────────────────────────────────────────
    # One gate for the session, mirroring the kiosk's per-slot gate.
    if "monitor_gate" not in st.session_state:
        st.session_state.monitor_gate = SilentLivenessGate()
        st.session_state.monitor_samples = []
        st.session_state.monitor_verdicts = {"live": 0, "spoof": 0, "unknown": 0}
        st.session_state.monitor_chart_at = 0.0

    gate: SilentLivenessGate = st.session_state.monitor_gate

    # ── Video ────────────────────────────────────────────────────────────────
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    # Mirrors recognition.py's webrtc_streamer(...) call. SENDRECV, not
    # SENDONLY: this page shows the annotated preview, and SENDONLY would
    # leave the video column with no picture.
    ctx = webrtc_streamer(
        key="monitor",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=VideoProcessor,
        media_stream_constraints={
            "video": {"width": 1280, "height": 720},
            "audio": False,
        },
        async_processing=True,
        desired_playing_state=True,
        media_toggle_controls=False,
        frontend_rtc_configuration={
            "iceServers": [{"urls": "stun:stun.l.google.com:19302"}]
        },
    )

    if not ctx.video_processor:
        st.info("Start the camera to begin monitoring.")
        return

    processor = ctx.video_processor

    @st.fragment(run_every=REFRESH_S)
    def _panel() -> None:
        """Repaint the read-out from whatever the processor last produced."""
        scores = getattr(processor, "latest_fas_scores", None)
        analysis = getattr(processor, "latest_analysis", None)

        # ── Performance ────────────────────────────────────────────────────
        # The same measurements the kiosk's own panel shows. They live
        # here too so the liveness numbers and the latency numbers are
        # read at the same moment — a lag spike and a spoof verdict often
        # arrive together.
        st.subheader("Video path performance")
        render_perf_panel(ctx)

        if analysis is None:
            st.write("Waiting for the first frame…")
            return

        left, right = st.columns([3, 2])

        with left:
            if scores is None:
                # The kiosk drops the score here (quality gate failed, or the
                # frame is not exactly one face). Showing the same message
                # keeps this page honest about *why* a frame contributed
                # nothing to the rolling window.
                st.subheader("No score this frame")
                st.info(
                    "The kiosk drops the score for this frame "
                    "(quality gate failed, not exactly one face, or no crop). "
                    "It contributes nothing to the rolling window."
                )
            else:
                st.subheader("This frame")
                m1, m2 = st.columns(2)
                m1.metric("live", f"{scores[0]:.4f}")
                # This checkpoint emits a single "spoof" class: every fake we
                # measured (upstream's printed photo, upstream's screen
                # photo, a synthetic screen replay) lands on the same index.
                # Reporting one spoof mass rather than two invented splits
                # keeps the numbers honest.
                m2.metric("spoof", f"{scores[1]:.4f}")

        with right:
            if scores is not None:
                gate.push(scores)
                samples: list = st.session_state.monitor_samples
                samples.append(scores)
                if len(samples) > MAX_SAMPLES:
                    samples.pop(0)

            verdict = gate.verdict()
            counts: dict = st.session_state.monitor_verdicts
            counts[verdict.verdict] = counts.get(verdict.verdict, 0) + 1

            emoji, colour = _verdict_style(verdict.verdict)
            st.subheader("Kiosk verdict")
            st.markdown(
                f"<div style='font-size:2.4rem;color:{colour};"
                f"font-weight:700'>{emoji} {verdict.verdict.upper()}</div>",
                unsafe_allow_html=True,
            )
            st.caption(verdict.reason)
            if verdict.guidance:
                st.info(f"Patient sees: {verdict.guidance}")
            st.caption(
                f"rolling mean over {verdict.frames_voted} frame(s)"
            )

        # The chart is the expensive part of this page: every redraw ships the
    # whole series to the browser over the websocket. Repainting it on the
    # hot 0.5s fragment tick starved the video of bandwidth and showed up
    # as lag in the preview. The numbers and the verdict still refresh at
    # fragment speed; only the chart is throttled.
    samples = st.session_state.monitor_samples
    now = time.monotonic()
    chart_due = now - st.session_state.monitor_chart_at >= CHART_EVERY_S
    if chart_due:
        st.session_state.monitor_chart_at = now

    if len(samples) >= 2 and chart_due:
        arr = np.asarray(samples, dtype=np.float64)
        st.subheader("Live score over time")
        st.line_chart(
            {
                "live": arr[:, 0],
                "spoof": arr[:, 1],
            }
        )
        st.caption(
            f"live mean {arr[:, 0].mean():.4f} · "
            f"min {arr[:, 0].min():.4f} · "
            f"max {arr[:, 0].max():.4f} · "
            f"n={len(samples)}"
        )

        counts = st.session_state.monitor_verdicts
        total = sum(counts.values())
        if total:
            parts = " · ".join(
                f"{k} {100 * v / total:.0f}%" for k, v in counts.items()
            )
            st.caption(f"ticks since page load — {parts}")

    _panel()