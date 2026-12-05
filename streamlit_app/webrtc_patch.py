"""
webrtc_patch.py — runtime shim for the aioice teardown race.

Why this exists
───────────────
When Streamlit reruns the script (any button click), the WebRTC worker
tears down the aiortc peer connection, which calls
``aioice.ice.Connection.close()``. That in turn closes every
``StunProtocol``, and ``StunProtocol.close()`` is:

    async def close(self) -> None:
        self.transport.close()
        await self.__closed

``self.transport.close()`` nulls the UDP socket in asyncio's
``_call_connection_lost()`` (``self._sock = None``), but the pending
``stun.Transaction`` objects are never cancelled. Each of them owns a
retry timer scheduled via ``loop.call_later(..., self.__retry)``.

The orphaned timer fires a moment later and executes

    self.__protocol.send_stun(self.__request, self.__addr)
      → aioice/ice.py: self.transport.sendto(bytes(message), addr)
      → asyncio/selector_events.py: self._sock.sendto(data, addr)
      → AttributeError: 'NoneType' object has no attribute 'sendto'

and the follow-up ``_fatal_error()`` raises a second AttributeError on
``self._loop.call_exception_handler`` because ``_loop`` was nulled too.

The shim cancels the pending transactions' retry timers and resolves
their futures with ``TransactionTimeout`` *before* the transport is
closed, so no orphan timer survives the teardown. Because
``TransactionTimeout`` is a ``stun.TransactionError``, aiortc's
existing ``except stun.TransactionError`` handling in
``aioice/ice.py::check_start`` deals with it normally.

This targets an upstream defect: aioice never cancels
``stun.Transaction.__timeout_handle`` when the owning protocol closes.


The second shim: the relay's unbounded frame queue
---------------------------------------------------
``aiortc.contrib.media.MediaRelay.subscribe(track)`` defaults to
``buffered=True``. In that mode the relay pushes EVERY frame the camera
produced into an unbounded FIFO queue and the consumer pops one frame per
iteration::

    # aiortc/contrib/media.py :: MediaRelay.__run_track
    proxy._queue.put_nowait(frame)

Any consumer that runs slower than the camera rate therefore accumulates a
backlog, and the frames it finally serves are progressively OLDER than the
moment they were captured. The picture then lags behind reality by the whole
backlog - measured between 2.6 s and 5.6 s of frame age with the default,
against 0.08 s - 0.35 s with ``buffered=False`` (which keeps only the newest
frame and drops the rest). The relay queue grew to 94-172 pending frames in
the same runs; with the fix it never exceeds 0.

The camera consumer here is exactly the "slower than the camera" case: the
frame is analysed (MediaPipe landmarks + EdgeFace + the anti-spoofing model),
annotated and VP8-encoded before it is sent back to the browser, so the
encode + send path is always a little behind the 30 fps camera.

This shim makes every VIDEO relay subscription unbuffered. Audio keeps the
library default, because dropping audio packets is audible whereas dropping
a video frame is not - the next one is already on its way.
"""

from __future__ import annotations

import aioice.ice
import aioice.stun
import aiortc.contrib.media

_PATCH_FLAG = "_emr_aioice_close_patched"
_RELAY_PATCH_FLAG = "_emr_media_relay_subscribe_patched"

# ``stun.Transaction`` name-mangles its private attributes, so the retry
# timer is reachable as ``_Transaction__timeout_handle`` and the future
# as ``_Transaction__future``.
_TIMEOUT_HANDLE_ATTR = "_Transaction__timeout_handle"
_FUTURE_ATTR = "_Transaction__future"


def _cancel_pending_transactions(protocol: aioice.ice.StunProtocol) -> None:
    """Cancel the retry timers of every in-flight STUN transaction."""
    transactions = getattr(protocol, "transactions", None)
    if not transactions:
        return

    for transaction in list(transactions.values()):
        handle = getattr(transaction, _TIMEOUT_HANDLE_ATTR, None)
        if handle is not None:
            handle.cancel()

        # Resolve the awaiting transaction with a normal TransactionError
        # instead of cancelling the task, so aioice's existing
        # ``except stun.TransactionError`` branch handles it.
        future = getattr(transaction, _FUTURE_ATTR, None)
        if future is not None and not future.done():
            future.set_exception(aioice.stun.TransactionTimeout())


def patch_stun_protocol_close() -> None:
    """Idempotently wrap ``aioice.StunProtocol.close`` with the shim."""
    if getattr(aioice.ice.StunProtocol, _PATCH_FLAG, False):
        return

    original_close = aioice.ice.StunProtocol.close

    async def close(self: aioice.ice.StunProtocol) -> None:
        # Cancel the retry timers BEFORE the transport is closed, while
        # the socket is still alive.
        _cancel_pending_transactions(self)
        await original_close(self)

    aioice.ice.StunProtocol.close = close  # type: ignore[method-assign]
    setattr(aioice.ice.StunProtocol, _PATCH_FLAG, True)


def patch_media_relay_subscribe() -> None:
    """
    Make every VIDEO relay subscription unbuffered (keep only the newest frame).

    ``MediaRelay.subscribe`` is the single entry point every consumer of a
    relayed track goes through, so patching it here fixes the camera path
    without touching the library or each call site.

    ``buffered=False`` does not drop frames silently: ``RelayStreamTrack``
    keeps the most recent frame in ``_frame`` and signals it with an event,
    so a consumer that catches up receives the freshest frame rather than
    the oldest queued one. That is the correct behaviour for a live
    preview - the stale frame has no value once a newer one exists.
    """
    if getattr(aiortc.contrib.media.MediaRelay, _RELAY_PATCH_FLAG, False):
        return

    original_subscribe = aiortc.contrib.media.MediaRelay.subscribe

    def subscribe(self, track, buffered: bool = True):
        # Only video is changed. An audio track keeps the library default:
        # the browser's jitter buffer wants every packet, and a dropped
        # audio frame is audible, while a dropped video frame is not.
        if track.kind == "video":
            buffered = False
        return original_subscribe(self, track, buffered=buffered)

    aiortc.contrib.media.MediaRelay.subscribe = subscribe  # type: ignore[method-assign]
    setattr(aiortc.contrib.media.MediaRelay, _RELAY_PATCH_FLAG, True)


def apply_patches() -> None:
    """Apply all runtime shims. Safe to call more than once."""
    patch_stun_protocol_close()
    patch_media_relay_subscribe()
