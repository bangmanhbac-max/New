"""
perf_probe.py — runtime instrumentation for the kiosk video path.

Why this exists
───────────────
The kiosk preview lagged behind the real world, and the cause was never
measured. Guessing produced three wrong answers in a row (the detector,
the embedder, the chart redraw). This module measures instead.

What it measures
────────────────
Four numbers, per frame, taken from inside the running app:

``fps_in``
    Frames arriving from the browser per second. This is the camera's
    real capture rate as it reaches the server.

``stage_ms``
    Wall-clock spent inside :meth:`FacePipeline.analyze` — the detector
    plus the alignment, quality gate, anti-spoofing crop and overlay.
    This is the CPU cost of the work the kiosk does per frame.

``fps_out``
    Frames handed back to the browser per second. If ``fps_out`` is much
    lower than ``fps_in``, the server is dropping frames or the send-back
    encoder is the bottleneck.

``lag_ms``
    The end-to-end delay the *patient* sees: how long a frame waits
    between arriving at the server and being written back out. This is
    the number that explains "the picture does not keep up with the real
    person" — it is not the same as the per-frame CPU cost.

All four are measured, never estimated. The panel that renders them reads
the counters this module maintains; it does not recompute anything.

Thread safety
─────────────
``recv()`` runs on the WebRTC worker thread while the panel reads from
the Streamlit main thread, so the counters are guarded by a lock. The
lock is held for microseconds — the counters are plain integers.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

# How many per-frame samples to keep for the rolling averages. At 30 fps
# this is one second of history; the panel shows the mean over it.
MAX_SAMPLES = 60


@dataclass
class PerfSample:
    """One frame's worth of measurements."""

    # Wall-clock time when the frame arrived from the browser.
    arrived_at: float
    # Wall-clock time when the frame was handed back to the browser.
    sent_at: float = 0.0
    # Time spent inside the analysis pipeline.
    stage_ms: float = 0.0


# The individual stages inside :meth:`FacePipeline.analyze`, plus the
# embedding and the anti-spoofing score. Each is measured separately so
# the panel can say *which* part is slow instead of only how slow the
# whole thing is.
STAGE_NAMES = ("detect", "align", "crop", "overlay", "embed", "fas")


@dataclass
class PerfCounters:
    """
    Live counters for the video path.

    One instance per app session. The counters are read by the panel
    fragment and written by the WebRTC worker thread, so every mutation
    happens under :attr:`lock`.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)

    # Counters.
    frames_in: int = 0
    frames_out: int = 0
    frames_dropped: int = 0

    # Timing accumulators.
    stage_ms_total: float = 0.0
    lag_ms_total: float = 0.0

    # Rolling per-stage timings: name -> recent values.
    stage_times: dict = field(default_factory=dict)

    # Rolling sample window.
    samples: deque = field(default_factory=lambda: deque(maxlen=MAX_SAMPLES))

    # Timestamps for the rate windows.
    _in_window_start: float = 0.0
    _out_window_start: float = 0.0

    # Latest rates, refreshed by the reader.
    fps_in: float = 0.0
    fps_out: float = 0.0
    stage_ms: float = 0.0
    lag_ms: float = 0.0

    def record_in(self) -> float:
        """Record a frame arriving from the browser. Returns its timestamp."""
        now = time.monotonic()
        with self.lock:
            self.frames_in += 1
            if self._in_window_start == 0.0:
                self._in_window_start = now
            self.samples.append(PerfSample(arrived_at=now))
        return now

    def record_stage(self, millis: float) -> None:
        """Record how long the analysis pipeline took for the current frame."""
        with self.lock:
            self.stage_ms_total += millis
            if self.samples:
                self.samples[-1].stage_ms = millis

    def record_substage(self, name: str, millis: float) -> None:
        """
        Record the time spent in one named sub-stage.

        The per-stage history is a short rolling window so the panel can
        show where the time actually goes, without the counters growing
        without bound during a long kiosk session.
        """
        with self.lock:
            window = self.stage_times.setdefault(name, deque(maxlen=MAX_SAMPLES))
            window.append(millis)

    def record_out(self, arrived_at: float) -> None:
        """Record a frame handed back to the browser."""
        now = time.monotonic()
        with self.lock:
            self.frames_out += 1
            if self._out_window_start == 0.0:
                self._out_window_start = now
            # Attach the send time to the sample this frame belongs to.
            # The match is on the arrival timestamp, which is unique per
            # frame — matching on "oldest unmatched" instead would let a
            # frame that never left (a dropped frame) hold the slot and
            # make every later frame report a wrong latency.
            for sample in self.samples:
                if sample.arrived_at == arrived_at:
                    sample.sent_at = now
                    return
            # The sample window rolled past this frame (more than MAX_SAMPLES
            # frames arrived since). Fall back to the oldest unmatched one.
            for sample in self.samples:
                if sample.sent_at == 0.0:
                    sample.sent_at = now
                    return

    def record_drop(self) -> None:
        """Record a frame the pipeline could not analyse."""
        with self.lock:
            self.frames_dropped += 1

    def snapshot(self) -> dict:
        """
        Current rates and averages, recomputed from the counters.

        Called by the panel fragment. The rates are measured over the
        last whole second of traffic, so they reflect what the user is
        seeing right now rather than a lifetime average.
        """
        now = time.monotonic()
        with self.lock:
            in_elapsed = now - self._in_window_start if self._in_window_start else 0.0
            out_elapsed = (
                now - self._out_window_start if self._out_window_start else 0.0
            )

            # Roll the rate window over once it has covered a second, so
            # the reported rate is "frames per second right now".
            if in_elapsed >= 1.0:
                self.fps_in = self._count_arrived(self._in_window_start) / in_elapsed
                self._in_window_start = now
            if out_elapsed >= 1.0:
                self.fps_out = self._count_sent(self._out_window_start) / out_elapsed
                self._out_window_start = now

            samples = list(self.samples)
            stage_values = [s.stage_ms for s in samples if s.stage_ms > 0.0]
            lag_values = [
                (s.sent_at - s.arrived_at) * 1000.0
                for s in samples
                if s.sent_at > 0.0
            ]

            if stage_values:
                self.stage_ms = sum(stage_values) / len(stage_values)
            if lag_values:
                self.lag_ms = sum(lag_values) / len(lag_values)

            substages: dict[str, float] = {}
            for name, window in self.stage_times.items():
                values = list(window)
                if values:
                    substages[name] = sum(values) / len(values)

            return {
                "frames_in": self.frames_in,
                "frames_out": self.frames_out,
                "frames_dropped": self.frames_dropped,
                "fps_in": self.fps_in,
                "fps_out": self.fps_out,
                "stage_ms": self.stage_ms,
                "lag_ms": self.lag_ms,
                "samples": len(samples),
                "stage_max_ms": max(stage_values) if stage_values else 0.0,
                "lag_max_ms": max(lag_values) if lag_values else 0.0,
                "substages": substages,
            }

    def _count_arrived(self, start: float) -> int:
        """
        Count the frames that arrived at or after ``start``.

        The sample window holds the recent frames, so counting the ones
        that arrived after ``start`` gives the traffic of the last
        second without keeping a separate per-second tally.
        """
        return sum(1 for s in self.samples if s.arrived_at >= start)

    def _count_sent(self, start: float) -> int:
        """
        Count the frames that were actually sent back, at or after ``start``.

        Sent frames are counted separately from arriving frames: a frame
        that arrived but was never sent back is exactly the case the
        panel needs to surface, and counting it as "sent" would hide the
        drop.
        """
        return sum(
            1
            for s in self.samples
            if s.sent_at > 0.0 and s.sent_at >= start
        )


# ── Session access ────────────────────────────────────────────────────────────

_COUNTERS_KEY = "perf_counters"


def get_counters() -> PerfCounters:
    """
    The counters for the current Streamlit session.

    Created on first use so the module can be imported and used outside
    a Streamlit session (the tests and the monitor page do both).
    """
    try:
        import streamlit as st

        counters = st.session_state.get(_COUNTERS_KEY)
        if counters is None:
            counters = PerfCounters()
            st.session_state[_COUNTERS_KEY] = counters
        return counters
    except Exception:  # pragma: no cover - bare mode (no Streamlit runtime)
        return _FALLBACK


# A module-level fallback for use outside a Streamlit session.
_FALLBACK = PerfCounters()


def reset() -> None:
    """Clear every counter. Used when the camera is restarted."""
    counters = get_counters()
    with counters.lock:
        counters.frames_in = 0
        counters.frames_out = 0
        counters.frames_dropped = 0
        counters.stage_ms_total = 0.0
        counters.lag_ms_total = 0.0
        counters.samples.clear()
        counters._in_window_start = 0.0
        counters._out_window_start = 0.0
        counters.fps_in = 0.0
        counters.fps_out = 0.0
        counters.stage_ms = 0.0
        counters.lag_ms = 0.0
