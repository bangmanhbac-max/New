"""
app.py — Streamlit entry point with mode router.
Three modes via ?mode= query parameter:

    mode=recognize   (default) → standalone patient identification (staff-gated)
    mode=staff_login             → biometric staff authentication popup
    mode=capture                 → launched by React app, sends embeddings via postMessage
    mode=monitor                 → live read-out of the passive-liveness gate
"""
from __future__ import annotations

import streamlit as st

# Must be applied before any aioice/aiortc peer connection is created.
from webrtc_patch import apply_patches

apply_patches()


def main() -> None:
    mode = st.query_params.get("mode", "recognize")

    if mode == "capture":
        from capture import render_capture

        render_capture()
    elif mode == "staff_login":
        from staff_auth import render_staff_auth

        render_staff_auth()
    elif mode == "monitor":
        from liveness_monitor import render_monitor

        render_monitor()
    else:
        from recognition import render_recognition

        render_recognition()


if __name__ == "__main__":
    main()
