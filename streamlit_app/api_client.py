"""
api_client.py — Thin HTTP client for the Elysia backend.

Handles base64 serialisation of 512-d float32 embedding vectors, and the
patient record lookup used by the recognition result card.

Authentication
──────────────
    None. The backend is unauthenticated and has no roles, so no credential is
    sent. ``POST /api/staff/scan`` additionally rate-limits to 5 calls/min per
    IP.

Recognition attempts are not recorded — there is no history endpoint to read.

Endpoints
─────────
    The backend base URL comes from the repository-root ``.env`` via
    :mod:`env_config`, not a hardcoded literal. ``BACKEND_PORT`` in that file
    is the single source of truth shared with the backend and the frontend.
"""
from __future__ import annotations

import base64
import os
from typing import Any

import requests

# MUST be imported before ELYSIA_URL is read below: it parses the root .env
# into os.environ. Importing it second would silently keep the old default.
from env_config import ELYSIA_URL as _ENV_ELYSIA_URL  # noqa: F401

ELYSIA_URL = os.environ.get("ELYSIA_URL") or _ENV_ELYSIA_URL

# Every network call gets the same short timeout so a hung backend can
# never freeze the Streamlit page.
REQUEST_TIMEOUT = 10


def float32_to_base64(vec: Any) -> str:
    """
    Encode a numpy float32 array (or any buffer protocol object) to a
    base64-encoded ASCII string containing the raw 2048-byte
    (512 dims × 4 bytes) payload.
    """
    return base64.b64encode(vec.tobytes()).decode("ascii")


# ── Staff biometric authentication ────────────────────────────────────────────


def bootstrap_status() -> dict[str, Any]:
    """Check whether at least one authorized staff member is enrolled."""
    response = requests.get(
        f"{ELYSIA_URL}/api/auth/bootstrap-status",
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def staff_login(embedding, liveness_passed: bool = True) -> dict[str, Any]:
    """
    POST a 512-d Float32 vector to ``/api/auth/staff-login`` to authenticate
    an authorized medical staff member (doctor / nurse / admin).

    Returns the parsed JSON payload even on 401 so callers can inspect the
    verdict (``status``, ``reason``, ``distance``).
    """
    payload = {
        "embedding": float32_to_base64(embedding),
        "livenessPassed": bool(liveness_passed),
    }
    response = requests.post(
        f"{ELYSIA_URL}/api/auth/staff-login",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    if response.status_code in (200, 401):
        data = response.json()
        data["_http_status"] = response.status_code
        return data
    response.raise_for_status()
    return response.json()


def auth_me(auth_token: str) -> dict[str, Any] | None:
    """Validate an existing staff Bearer token against ``/api/auth/me``."""
    if not auth_token:
        return None
    try:
        response = requests.get(
            f"{ELYSIA_URL}/api/auth/me",
            headers={"Authorization": f"Bearer {auth_token}"},
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code == 200:
            return response.json().get("staff")
        return None
    except Exception:  # noqa: BLE001
        return None


# ── Patient scan (requires staff Bearer token) ────────────────────────────────


def scan(
    embedding,
    liveness_passed: bool = True,
    auth_token: str | None = None,
) -> dict[str, Any]:
    """
    POST a 512-d Float32 vector to ``/api/staff/scan`` on the Elysia backend.

    Parameters
    ----------
    embedding
        Any object implementing the buffer protocol (e.g. ``np.ndarray``).
    liveness_passed
        Whether the passive liveness check passed. The backend downgrades the
        decision to RED when this is false, so a printed photo can never
        produce a GREEN match.
    auth_token
        Staff session Bearer token obtained from ``/api/auth/staff-login``.
    """
    payload = {
        "embedding": float32_to_base64(embedding),
        "livenessPassed": bool(liveness_passed),
    }
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    response = requests.post(
        f"{ELYSIA_URL}/api/staff/scan",
        json=payload,
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


# ── Patient record ────────────────────────────────────────────────────────────


def fetch_patient(
    patient_id: str,
    auth_token: str | None = None,
) -> dict[str, Any]:
    """
    GET the patient record for the result info panel.
    """
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    response = requests.get(
        f"{ELYSIA_URL}/api/patients/{patient_id}",
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


# ── Ephemeral popup relay helpers ─────────────────────────────────────────────


def relay_frame(sid: str, embedding_b64: str) -> None:
    """Push a captured frame to the backend relay as a postMessage fallback."""
    if not sid:
        return
    try:
        requests.post(
            f"{ELYSIA_URL}/api/auth/relay/{sid}/frame",
            json={"embedding": embedding_b64},
            timeout=5,
        )
    except Exception:  # noqa: BLE001
        pass


def relay_auth(sid: str, token: str, staff: dict[str, Any]) -> None:
    """Push staff authentication result to the backend relay."""
    if not sid or not token:
        return
    try:
        requests.post(
            f"{ELYSIA_URL}/api/auth/relay/{sid}/auth",
            json={"token": token, "staff": staff},
            timeout=5,
        )
    except Exception:  # noqa: BLE001
        pass