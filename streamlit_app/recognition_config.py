"""
recognition_config.py — runtime recognition thresholds, editable by an Admin.

The spec's RBAC table makes "Configure recognition threshold" an
Admin-only action, and the backend stores those values in the ``config``
table (SPEC §7). For that setting to mean anything, the *recognition
pipeline itself* has to read the values at runtime — a threshold edited
through ``PUT /api/config`` must change the next frame's behaviour, not
the next process start.

This module is the single place where the Python side resolves those
values:

* :data:`DEFAULT_CONFIG` holds the offline defaults (spec §4
  "Configuration"), so the app is fully functional with no backend at all
  (NFR-06: fully offline, no cloud).
* :func:`get_config` returns the live values, fetched from
  ``GET {ELYSIA_URL}/api/config/recognition`` and cached for
  :data:`CACHE_TTL_S` seconds so the per-frame pipeline never blocks on
  the network.
* Every failure mode — backend down, non-200 response, malformed JSON,
  a missing key, a NaN — falls back to the defaults and never raises.
  A misconfigured backend must never be able to stop a patient from
  being identified.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from typing import Any, Optional


# ── Defaults (spec §4 "Configuration" + NFR-05 working range) ────────────────

# Variance of the Laplacian of the aligned crop. Below this the crop is
# motion-blurred or out of focus and the embedding is unreliable.
DEFAULT_MIN_SHARPNESS = 100.0

# Mean pixel value of the aligned crop, 0..255. Outside this band the
# face is either under-exposed or blown out. These two are *not* exposed
# by the backend — they stay local.
DEFAULT_MIN_BRIGHTNESS = 40.0
DEFAULT_MAX_BRIGHTNESS = 225.0

# Working range of the face bounding box, in source pixels (NFR-05:
# patient 0.5–1.0 m from the webcam). Below the minimum the face carries
# too little detail; above the maximum the face fills the frame and the
# alignment degrades.
DEFAULT_MIN_FACE_PX = 80.0
DEFAULT_MAX_FACE_PX = 420.0

# Largest head rotation, in degrees, that still yields a usable embedding.
DEFAULT_MAX_YAW_DEG = 25.0

# Number of successive frames averaged before a recognition call.
DEFAULT_FRAME_WINDOW = 5

# Passive liveness (MiniFASNet): mean live score at or above which the gate
# calls the face "live". 0.5 is the natural midpoint of the model's output.
DEFAULT_FAS_LIVE_THRESHOLD = 0.5

# Number of frames the passive liveness gate averages over. A single frame is
# not trustworthy — the print-attack decision sits close to the threshold.
DEFAULT_FAS_VOTE_FRAMES = 5


# ── Backend access ───────────────────────────────────────────────────────────


def _backend_url() -> str:
    """Base URL of the Elysia backend, from the root ``.env``."""
    try:  # pragma: no cover - trivial import guard
        from api_client import ELYSIA_URL  # type: ignore[import-not-found]

        return str(ELYSIA_URL)
    except Exception:
        # Importing env_config also populates os.environ["ELYSIA_URL"].
        from env_config import ELYSIA_URL  # type: ignore[import-not-found]

        return str(ELYSIA_URL)


# How long a fetched configuration stays valid. Short enough that an
# Admin's edit takes effect within a second or two, long enough that the
# per-frame pipeline does not hit the network on every tick.
CACHE_TTL_S = 30.0

# Hard cap on the HTTP round-trip. The pipeline is interactive, so a
# slow or unreachable backend must not stall the video loop.
HTTP_TIMEOUT_S = 2.0


# ── Config carrier ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RecognitionConfig:
    """
    The resolved recognition thresholds used by the pipeline.

    Every field is a plain number so the dataclass can be compared,
    logged and serialised without any conversion. ``t_match``,
    ``t_reject`` and ``margin`` mirror the backend's matching
    thresholds; they are informational for the Python side (the backend
    applies them) but are carried here so the whole configuration can be
    inspected from one place.
    """

    min_sharpness: float = DEFAULT_MIN_SHARPNESS
    min_brightness: float = DEFAULT_MIN_BRIGHTNESS
    max_brightness: float = DEFAULT_MAX_BRIGHTNESS
    min_face_px: float = DEFAULT_MIN_FACE_PX
    max_face_px: float = DEFAULT_MAX_FACE_PX
    max_yaw_deg: float = DEFAULT_MAX_YAW_DEG
    frame_window: int = DEFAULT_FRAME_WINDOW
    fas_live_threshold: float = DEFAULT_FAS_LIVE_THRESHOLD
    fas_vote_frames: int = DEFAULT_FAS_VOTE_FRAMES
    t_match: Optional[float] = None
    t_reject: Optional[float] = None
    margin: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict view of the configuration."""
        return asdict(self)


DEFAULT_CONFIG = RecognitionConfig()


# ── Parsing helpers ──────────────────────────────────────────────────────────


def _as_float(value: Any, default: float) -> float:
    """
    Coerce ``value`` to a finite float, falling back to ``default``.

    ``bool`` is rejected explicitly (``True`` would silently become
    ``1.0``), as are NaN and infinity.
    """
    if isinstance(value, bool) or value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def _as_optional_float(value: Any) -> Optional[float]:
    """Coerce ``value`` to a finite float, or ``None`` when unusable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _as_positive_int(value: Any, default: int) -> int:
    """Coerce ``value`` to an int ≥ 1, falling back to ``default``."""
    number = _as_float(value, float(default))
    if number < 1:
        return default
    return int(number)


def apply_payload(payload: Any) -> RecognitionConfig:
    """
    Merge a backend payload onto the defaults.

    Unknown keys are ignored, missing or unusable keys keep their default
    value, and the result is always a valid configuration.
    """
    if not isinstance(payload, dict):
        return DEFAULT_CONFIG

    data = payload.get("data")
    if not isinstance(data, dict):
        data = payload

    return replace(
        DEFAULT_CONFIG,
        min_sharpness=_as_float(data.get("min_sharpness"), DEFAULT_MIN_SHARPNESS),
        min_brightness=_as_float(
            data.get("min_brightness"), DEFAULT_MIN_BRIGHTNESS
        ),
        max_brightness=_as_float(
            data.get("max_brightness"), DEFAULT_MAX_BRIGHTNESS
        ),
        min_face_px=_as_float(data.get("min_face_px"), DEFAULT_MIN_FACE_PX),
        max_face_px=_as_float(data.get("max_face_px"), DEFAULT_MAX_FACE_PX),
        max_yaw_deg=_as_float(data.get("max_yaw_deg"), DEFAULT_MAX_YAW_DEG),
        frame_window=_as_positive_int(
            data.get("frame_window"), DEFAULT_FRAME_WINDOW
        ),
        fas_live_threshold=_as_float(
            data.get("fas_live_threshold"), DEFAULT_FAS_LIVE_THRESHOLD
        ),
        fas_vote_frames=_as_positive_int(
            data.get("fas_vote_frames"), DEFAULT_FAS_VOTE_FRAMES
        ),
        t_match=_as_optional_float(data.get("t_match")),
        t_reject=_as_optional_float(data.get("t_reject")),
        margin=_as_optional_float(data.get("margin")),
    )


def _fetch_payload() -> Optional[dict[str, Any]]:
    """
    Fetch the raw configuration document from the backend.

    Returns ``None`` on any failure — the caller then keeps the
    defaults. This function never raises.
    """
    url = f"{_backend_url().rstrip('/')}/api/config/recognition"
    try:
        request = urllib.request.Request(
            url, method="GET", headers={"Accept": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
            if getattr(response, "status", 200) != 200:
                return None
            body = response.read()
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError):
        return None
    except Exception:  # pragma: no cover - defensive: never break the pipeline
        return None

    try:
        document = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    except Exception:  # pragma: no cover - defensive
        return None

    if not isinstance(document, dict):
        return None
    return document


# ── Cached access ────────────────────────────────────────────────────────────

_lock = threading.Lock()
_cached: Optional[RecognitionConfig] = None
_cached_at: float = 0.0
_source: str = "defaults"


def refresh(force: bool = False) -> RecognitionConfig:
    """
    Return the live configuration, re-fetching it from the backend when
    the cache has expired (or when ``force`` is set).

    Never raises: a failed fetch leaves the defaults in place.
    """
    global _cached, _cached_at, _source

    with _lock:
        now = time.monotonic()
        if (
            not force
            and _cached is not None
            and (now - _cached_at) < CACHE_TTL_S
        ):
            return _cached

        payload = _fetch_payload()
        if payload is None:
            config = DEFAULT_CONFIG
            source = "defaults"
        else:
            config = apply_payload(payload)
            source = "backend"

        _cached = config
        _cached_at = now
        _source = source
        return config


def get_config() -> RecognitionConfig:
    """
    The configuration the pipeline should use right now.

    The value is cached for :data:`CACHE_TTL_S` seconds, so calling this
    from the per-frame path is cheap and never blocks on the network for
    more than :data:`HTTP_TIMEOUT_S` seconds.
    """
    return refresh(force=False)


def get_config_snapshot() -> dict[str, Any]:
    """
    A dict view of the current configuration, for logging and debugging.

    Includes the provenance of the values (``"backend"`` or
    ``"defaults"``) so it is obvious whether an Admin's edit has reached
    this process.
    """
    config = get_config()
    snapshot = config.to_dict()
    snapshot["source"] = _source
    snapshot["cached"] = _cached is not None
    return snapshot
