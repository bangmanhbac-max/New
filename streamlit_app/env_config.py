"""
env_config.py — Load the monorepo-root ``.env`` into ``os.environ``.

Why this module exists
──────────────────────
The backend (bun) and the frontend (vite) both read the repository-root
``.env`` automatically. The Streamlit client does not: ``streamlit run`` does
not load a ``.env``, and ``python-dotenv`` is not installed in the project
venv. Without this module the Streamlit side silently falls back to its
hardcoded default (``http://localhost:3000``), which is **not** the port the
backend actually listens on (``3001``), and every scan fails with a
connection error that looks like a backend outage.

So this module parses the same root ``.env`` and exports two variables:

``ELYSIA_URL``
    Absolute base URL of the backend, e.g. ``http://localhost:3001``.
``STREAMLIT_URL``
    Absolute base URL of this Streamlit app, e.g. ``http://localhost:8501``.
    The backend uses it as the allowed CORS ``origin`` and the frontend uses
    it for the capture popup + ``postMessage`` origin guard.

Import this module **before** ``api_client`` in any entry point so the values
are set before the module-level ``ELYSIA_URL`` constant is read.

Precedence
──────────
Real environment variables win over the ``.env`` file, so an explicit
``ELYSIA_URL=... streamlit run app.py`` still overrides the file.
"""
from __future__ import annotations

import os
from pathlib import Path

# streamlit_app/env_config.py -> repository root is two levels up.
REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = REPO_ROOT / ".env"

DEFAULTS: dict[str, str] = {
    "BACKEND_PORT": "3001",
    "STREAMLIT_PORT": "8501",
    "LAN_ORIGINS": "http://localhost:5173,http://127.0.0.1:5173",
}


def parse_env_file(path: Path = ENV_FILE) -> dict[str, str]:
    """
    Read ``KEY=VALUE`` pairs from a ``.env`` file.

    Blank lines and ``#`` comments are skipped, an optional ``export`` prefix
    is tolerated, and surrounding single/double quotes are stripped. Values
    that are already present in ``os.environ`` are ignored so a real
    environment variable always wins.
    """
    parsed: dict[str, str] = {}

    if not path.is_file():
        return parsed

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()

        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]

        if not key:
            continue

        # A real env var always beats the file.
        if key in os.environ:
            continue

        os.environ[key] = value
        parsed[key] = value

    return parsed


def _resolve_base_url(
    host: str, port_var: str, default_port: str, url_var: str
) -> str:
    """Build ``http://<host>:<port>`` from a port env var, honouring overrides."""
    if url_var in os.environ and os.environ[url_var]:
        return os.environ[url_var]
    port = os.environ.get(port_var) or DEFAULTS.get(port_var, default_port)
    return f"http://{host}:{port}"


def load_env() -> tuple[str, str]:
    """
    Populate ``os.environ`` from the root ``.env`` and return
    ``(ELYSIA_URL, STREAMLIT_URL)``.

    Safe to call more than once — already-populated variables are left alone.
    """
    parse_env_file()

    elysia_url = _resolve_base_url("localhost", "BACKEND_PORT", "3001", "ELYSIA_URL")
    streamlit_url = _resolve_base_url(
        "localhost", "STREAMLIT_PORT", "8501", "STREAMLIT_URL"
    )

    os.environ["ELYSIA_URL"] = elysia_url
    os.environ["STREAMLIT_URL"] = streamlit_url
    # The backend CORS allowlist is expressed in .env as LAN_ORIGINS; export a
    # single-origin form for callers that need exactly one value.
    os.environ.setdefault(
        "STREAMLIT_ORIGIN", f"http://localhost:{os.environ.get('STREAMLIT_PORT', '8501')}"
    )

    return elysia_url, streamlit_url


ELYSIA_URL, STREAMLIT_URL = load_env()