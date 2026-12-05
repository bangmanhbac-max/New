"""
liveness.py — multi-frame embedding aggregation.

:class:`FrameAggregator` implements the FR-04 / NFR-03 multi-frame
aggregation. A single frame is noisy; five successive quality-passed
embeddings are averaged and re-normalised before the cosine distance
is computed, which measurably lowers the false-reject rate.

The window size defaults to the values listed in the spec's
configuration section and can be overridden per instance.

The window size itself is not hard-coded: it is resolved from
:mod:`recognition_config` at call time, so an Admin editing a value in
the backend's ``config`` table changes the behaviour of a running
process without a restart (SPEC §5 RBAC — "Configure recognition
threshold" is Admin-only, so the threshold has to be genuinely
editable). When the backend is unreachable, the offline defaults are
used and recognition keeps working (NFR-06: fully offline).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

import recognition_config

# ── Defaults (spec §4 "Configuration") ───────────────────────────────────────

# These constants are the *fallback* values, used when the backend is
# unreachable. The live values are read from ``recognition_config`` at
# call time, because an Admin may edit a threshold at any time and the
# change has to take effect without restarting the process (SPEC §5
# RBAC — "Configure recognition threshold" is Admin-only).

# Number of successive frames averaged before a recognition call.
DEFAULT_FRAME_WINDOW = 5

# A frame is only admitted to the aggregation window while the face is
# within this many degrees of frontal.
DEFAULT_MAX_YAW_DEG = 25.0


# ── Multi-frame aggregation ───────────────────────────────────────────────────


class FrameAggregator:
    """
    Rolling window of recent embeddings (FR-04 / NFR-03).

    Only frames that passed the quality gate are admitted. When the window
    is full, the embeddings are averaged and the mean is re-normalised to
    unit length, which is what the cosine distance is computed against.

    The window is cleared whenever the person in front of the camera
    changes, so an aggregation never mixes two different faces.

    The window size defaults to the live ``frame_window`` value from
    :mod:`recognition_config`; passing an explicit ``size`` pins it.
    """

    def __init__(self, size: Optional[int] = None) -> None:
        self._explicit_size = size is not None
        self.size = self._resolve_size(size)
        self._vectors: list[np.ndarray] = []

    @staticmethod
    def _resolve_size(size: Optional[int]) -> int:
        """Live ``frame_window``, falling back to the offline default."""
        if size is not None:
            return max(1, int(size))
        try:
            return max(1, int(recognition_config.get_config().frame_window))
        except Exception:  # pragma: no cover - defensive
            return DEFAULT_FRAME_WINDOW

    def _refresh_from_config(self) -> None:
        """Follow the configured window size unless the caller pinned it."""
        if not self._explicit_size:
            self.size = self._resolve_size(None)

    def __len__(self) -> int:
        return len(self._vectors)

    @property
    def ready(self) -> bool:
        """True when the window holds enough frames to aggregate."""
        return len(self._vectors) >= self.size

    def reset(self) -> None:
        """Drop every accumulated frame."""
        self._vectors.clear()

    def push(self, vector: np.ndarray) -> None:
        """Add one embedding to the window, evicting the oldest if full."""
        self._refresh_from_config()
        self._vectors.append(np.asarray(vector, dtype=np.float32))
        if len(self._vectors) > self.size:
            self._vectors.pop(0)

    def aggregate(self) -> Optional[np.ndarray]:
        """
        Return the L2-normalised mean of the buffered embeddings, or
        ``None`` when the window is not full yet.
        """
        if not self.ready:
            return None
        mean = np.mean(np.stack(self._vectors), axis=0)
        norm = float(np.linalg.norm(mean))
        if norm < 1e-9:
            return None
        return (mean / norm).astype(np.float32)
