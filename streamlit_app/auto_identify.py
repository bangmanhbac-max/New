"""
auto_identify.py — background tracking + auto-identification loop.

Lives on top of the face pipeline used by ``recognition.py``. Sits between
the video processor (which runs on the streamlit-webrtc worker thread) and
the backend ``/api/staff/scan`` endpoint (which is rate-limited to
5 calls/min).

State machine (one ``Tracker`` per face-slot)
─────────────────────────────────────────────
::

    UNKNOWN ──detect usable face──► CANDIDATE ──cd to current < TRACK_DIST──► IDENTIFIED
                                       │          (liveness + multi-frame aggregation
                                       │           still gate the very first call)
                                       ▼
                                   TRACKING ──cd ≥ TRACK_DIST──► CANDIDATE (new slot)
                                       │
                                       ├─pose changed──► re-embed only, no new API call
                                       ├─pose not stable for POSE_STABLE_S──► skip_unstable
                                       └─no face for >= LOST_GRACE──► evict (slot freed)

Two slots so that "Face A → B → A" keeps results for A while B is in view.
Each slot stores:

* the embedding that was sent to the backend (used to compare against
  the *next* incoming face and to detect "is this a person we have
  already identified before?");
* the identification result;
* the last-seen timestamp;
* the 5-point landmark set of the face it was created for, plus the
  derived :func:`landmark_signature` — a pose descriptor used to know
  when the *same* physical person changes pose enough that the stored
  embedding should be refreshed (so the embedding stays fresh —
  multi-angle aggregation in the SPEC is the reason this matters).

Landmark signature (pose descriptor)
------------------------------------
:func:`landmark_signature` turns the 5 ArcFace landmarks into a
translation- and scale-invariant shape vector: the points are centred on
their centroid and divided by their RMS radius, so the descriptor
describes the *shape* of the landmark constellation and nothing else.
It does not depend on the face bounding box at all — only on the five
landmark coordinates. Because the shape of the constellation changes
with the head pose (a yaw changes the eye/nose/mouth geometry, a roll
rotates it), comparing two signatures with :func:`same_pose` answers
"is this the same face seen from the same angle?".

Detection-key (when is an incoming face "a new person"?)
--------------------------------------------------------
We compare a fresh embedding of the aligned crop against every currently
identified slot's stored embedding with cosine distance. Distances:

* ``< 0.35`` → same person as that slot, no new identify call;
* ``>= 0.35`` → different person, take a free slot or replace the
  stale-slot whose last-seen is older than LOST_GRACE.

The 0.35 threshold matches :mod:`embedding-match`'s ``t_match`` default,
so anything the backend would already consider "the same patient" is
also "not a new person" from the tracker's perspective.

Cooldown
--------
Even for the same face in the same slot, we do not call the backend
every frame. Each slot has a ``last_identified_at`` and the next identify
call is suppressed for ``COOLDOWN_S`` after the previous one finished.
This stops the rate limiter from firing when the user just blinks or
turns their head.

Liveness and multi-frame aggregation
------------------------------------
Each slot also owns two objects that implement the two remaining
spec-mandated pipeline stages:

* a :class:`liveness_fas.SilentLivenessGate` — the FR-07 / NFR-08
  anti-spoofing check. The check is *passive*: a MiniFASNet-V2 model
  scores the frame itself from its texture and colour statistics, so the
  patient performs no action. The gate votes over a rolling window of
  per-frame ``(live, spoof, spoof)`` scores and only lets a face through
  once the window is full and the mean live score clears the configured
  threshold. A frame the model could not score is *fail-closed*: the
  verdict stays "unknown" and the face is never identified.
* a :class:`liveness.FrameAggregator` — the FR-04 / NFR-03 multi-frame
  aggregation. Successive quality-passed embeddings are averaged and
  re-normalised before the cosine distance is computed, so the decision
  is not taken on a single noisy frame.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from liveness import FrameAggregator
from liveness_fas import SilentLivenessGate

# ── Tunables (kept here so they are easy to find during tuning) ───────────────

# Cosine distance under which two embeddings are considered the same
# person. Matches the backend's t_match default so user-visible behaviour
# is consistent: "not a new identify call" ⇔ "would have been the same
# match if we had asked".
TRACK_DIST = 0.35

# How long a slot stays alive after its face has disappeared. Longer than
# the average blink / head turn (≈ 200 ms) but short enough that a person
# who has actually left is forgotten on their return.
LOST_GRACE_S = 2.0

# After a successful identify, wait this long before a second identify for
# the same slot. Stops the 5/min rate limiter from blowing up when the
# face is steady in the frame.
COOLDOWN_S = 1.5

# How long the head pose has to stay unchanged before the face is allowed
# to be identified. A face that is still turning produces a landmark
# constellation that changes every frame, so its embedding is unstable and
# a decision taken on it would be arbitrary. 0.4 s is long enough to span
# two or three frames of a slow head turn and short enough that the
# patient is not kept waiting — the auto-identify loop ticks at 2 Hz, so
# this costs at most one extra tick.
POSE_STABLE_S = 0.4

# Tolerance used by :func:`same_pose` when comparing two landmark
# signatures. It is the mean absolute difference between the two
# normalised signature vectors.
#
# How it was chosen (measured, not guessed). The signature is the
# RMS-normalised, centroid-centred landmark constellation, so every
# coordinate lives roughly in [-1.5, 1.5]. Measured on a synthetic
# ArcFace constellation:
#
# * landmark jitter of a *steady* face (MediaPipe noise of ~0.5 px on a
#   100-200 px wide face): mean absolute difference 0.007 - 0.015;
# * a deliberate head movement: a 5 deg roll moves the constellation by
#   ~0.05, a 10 deg yaw by ~0.02 - 0.05 (the exact number depends on
#   how deep the nose sits in the 3-D face model).
#
# 0.02 sits between the two: above the jitter of a steady face, below a
# deliberate head movement. A jitter-driven "pose change" is harmless —
# it only refreshes the stored embedding, it never fires an API call.
POSE_SAME_TOL = 0.02


# ── Data structures ───────────────────────────────────────────────────────────


@dataclass
class Slot:
    """One identified face in the world."""

    embedding: np.ndarray  # (512,) Float32, what we sent to the backend
    result: dict  # backend response: green / red / gray / error
    last_seen: float  # time.time() of the most recent frame
    last_identified_at: float = 0.0
    # FR-07 / NFR-08 — passive anti-spoofing gate for this person. Replaces
    # the active blink challenge: the model scores the frame itself, so the
    # patient performs no action.
    liveness: SilentLivenessGate = field(default_factory=SilentLivenessGate)
    # FR-04 / NFR-03 — rolling window of embeddings to aggregate.
    aggregator: FrameAggregator = field(default_factory=FrameAggregator)
    # The 5 ArcFace landmarks of the face this slot was created for
    # (``(5, 2)`` float32), or None when the caller did not supply them.
    landmarks: Optional[np.ndarray] = None
    # The pose descriptor derived from ``landmarks`` (see
    # :func:`landmark_signature`). None until landmarks are supplied.
    signature: Optional[np.ndarray] = None
    # time.time() of the most recent pose change. Used together with
    # ``last_seen`` to enforce the POSE_STABLE_S stability window.
    pose_changed_at: float = 0.0


@dataclass
class Decision:
    """What the tracker decided on a single frame."""

    status: str
    # "identify"        → ready to send to the backend
    # "skip_same"       → same person, already identified
    # "skip_cooldown"   → same person, rate-limited
    # "skip_liveness"   → passive liveness gate has not cleared yet (FR-07)
    # "skip_aggregating"→ collecting frames for multi-frame check (FR-04)
    # "skip_unstable"   → pose not stable yet
    # "no_face"         → nothing usable in frame
    slot: Optional[Slot] = None
    embedding: Optional[np.ndarray] = None  # only when status == "identify"
    reason: str = ""
    liveness_passed: bool = False  # True when the gate voted "live"
    # The gate's own verdict string — "live" | "spoof" | "unknown" — so the
    # UI can tell "a spoof was detected" apart from "not enough evidence
    # yet". Without it both cases collapse into the same "skip_liveness"
    # status and the kiosk cannot show which one happened.
    liveness_verdict: str = ""
    # Patient-facing instruction for the kiosk (see
    # `LivenessVerdict.guidance`). Empty when the current status has nothing
    # to instruct, so an unrelated status never shows stale patient text.
    guidance: str = ""


# ── Helpers ───────────────────────────────────────────────────────────────────


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def landmark_signature(landmarks: np.ndarray) -> np.ndarray:
    """
    Turn the 5 ArcFace landmarks into a pose-sensitive shape descriptor.

    The five points are centred on their own centroid and divided by their
    RMS radius, then flattened into a ``(10,)`` ``float32`` vector. The
    result therefore describes the *shape* of the landmark constellation
    and nothing else:

    * **translation invariant** — shifting every landmark by the same
      offset does not change the signature (the centroid is removed);
    * **uniform-scale invariant** — scaling every landmark by a positive
      constant does not change the signature (the RMS radius is removed);
    * **bounding-box independent** — the signature is derived from the
      five landmark coordinates only, so it does not depend on the
      reported face bounding box in any way, not even on its size;
    * **pose sensitive** — the constellation's shape changes with the
      head pose (a yaw changes the relative eye/nose/mouth geometry, a
      roll rotates the constellation), so the signature changes too.

    A degenerate input (all five points identical, i.e. a zero radius) is
    guarded: the divisor is clamped away from zero, so the function never
    divides by zero and never raises.

    Parameters
    ----------
    landmarks:
        ``(5, 2)`` array of ``(x, y)`` landmark coordinates in the
        ArcFace order ``[left_eye, right_eye, nose, left_mouth,
        right_mouth]``.

    Returns
    -------
    numpy.ndarray
        A ``(10,)`` ``float32`` array.
    """
    points = np.asarray(landmarks, dtype=np.float64).reshape(-1, 2)
    centred = points - points.mean(axis=0)
    radius = float(np.sqrt(np.mean(np.sum(centred * centred, axis=1))))
    if not np.isfinite(radius) or radius < 1e-9:
        # Degenerate constellation — return the (zero) centred shape
        # instead of dividing by zero.
        return centred.reshape(-1).astype(np.float32)
    return (centred / radius).reshape(-1).astype(np.float32)


def same_pose(a: np.ndarray, b: np.ndarray, tol: float = POSE_SAME_TOL) -> bool:
    """
    True when two landmark signatures describe the same head pose.

    The comparison is the mean absolute difference between the two
    signature vectors; it is below ``tol`` when the pose is unchanged.

    ``tol`` defaults to :data:`POSE_SAME_TOL` (0.02), which sits above the
    landmark jitter of a steady face (~0.007-0.015) and below a deliberate
    head movement of a few degrees (~0.02-0.05).

    Either argument may be ``None`` — a missing signature means "pose
    unknown", which is treated as "same pose" so that a caller without
    landmark information keeps its previous behaviour.
    """
    if a is None or b is None:
        return True
    first = np.asarray(a, dtype=np.float64).reshape(-1)
    second = np.asarray(b, dtype=np.float64).reshape(-1)
    if first.size == 0 or second.size == 0:
        return True
    if first.size != second.size:
        return False
    return bool(np.mean(np.abs(first - second)) <= tol)


# ── Tracker ───────────────────────────────────────────────────────────────────


class Tracker:
    """
    Multi-slot face tracker.

    A single instance is kept in ``st.session_state`` so it survives
    Streamlit reruns. The shared state is protected by a lock because
    one thread (the video processor) writes pose info into the slots and
    another (the auto-identify fragment) reads them and fires API calls.
    """

    MAX_SLOTS = 2  # enough for "A → B → A" to keep both results warm

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: list[Slot] = []

    # ── Slot read helpers (called from the auto-identify thread) ────────────

    def snapshot(self) -> list[Slot]:
        with self._lock:
            return list(self._slots)

    def evict_stale(self, now: float | None = None) -> None:
        """Drop slots whose face has been missing for longer than LOST_GRACE_S."""
        if now is None:
            now = time.time()
        with self._lock:
            self._slots = [
                s for s in self._slots if (now - s.last_seen) < LOST_GRACE_S
            ]

    # ── Decide what to do with a new frame ──────────────────────────────────

    def consider(
        self,
        aligned: np.ndarray,
        pipeline,
        force: bool = False,
        ear: float = 0.0,
        landmarks: Optional[np.ndarray] = None,
        fas_scores: Optional[tuple[float, float, float]] = None,
    ) -> Decision:
        """
        Examine the current frame and return a decision for the auto-identify
        loop. Mutates the slot list in-place (pose-stable timestamps, etc.).

        ``force=True`` bypasses the "same person" shortcut and the cooldown,
        so the face is sent to the backend again regardless of what was
        cached. This backs the manual "Re-identify now" button.

        ``landmarks`` is the ``(5, 2)`` ArcFace landmark set of the current
        face. It is **optional**: when it is ``None`` (the default, and what
        the existing callers in :mod:`recognition` pass) the tracker behaves
        exactly as before — no signature, no pose-stability gate, no
        re-embed. When it is supplied, the tracker additionally

        * derives a pose signature (:func:`landmark_signature`) and compares
          it with the one stored on the slot;
        * re-embeds the slot (without a new API call) when the pose changed;
        * refuses to identify a face whose pose is still moving
          (``skip_unstable``).

        ``fas_scores`` is the ``(live, spoof, spoof)`` triple produced by
        the passive anti-spoofing model for the current frame, or ``None``
        when no score is available (no face, or the model could not run).
        A missing score is a *fail-closed* condition: the gate returns an
        "unknown" verdict and the face is not identified.

        The returned embedding is the *aggregated* vector over the slot's
        rolling window (FR-04 / NFR-03), not the raw per-frame embedding.
        """
        now = time.time()

        # One embedding per call. The auto-identify fragment ticks at 2 Hz
        # and the embedder costs ~13 ms, so this is cheap — and it gives the
        # multi-frame aggregator a fresh sample on every tick.
        embedding = pipeline.embed(aligned)

        # The pose descriptor of the current face (None when the caller did
        # not supply landmarks — then every pose-aware branch below is
        # skipped and the behaviour is exactly the pre-landmark one).
        if landmarks is not None:
            points = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
            signature: Optional[np.ndarray] = landmark_signature(points)
        else:
            points = None
            signature = None

        with self._lock:
            # Drop stale slots so capacity is freed for genuinely new people.
            self._slots = [
                s for s in self._slots if (now - s.last_seen) < LOST_GRACE_S
            ]

            # 1. If this looks like a known face, refresh its timestamp
            #    and continue with the existing result. We compare a
            #    *fresh* embedding against every live slot.
            for slot in self._slots:
                if force:
                    # Manual re-identify: reuse this slot, refresh its
                    # embedding, and fall through to the identify path.
                    slot.embedding = embedding
                    slot.last_seen = now
                    if signature is not None:
                        slot.landmarks = points
                        slot.signature = signature
                    return self._identify(
                        slot, embedding, ear, "forced re-identify", fas_scores
                    )

                distance = _cosine_distance(embedding, slot.embedding)
                if distance < TRACK_DIST:
                    slot.last_seen = now

                    # ── Pose bookkeeping ──────────────────────────────────
                    # A pose change is a *re-embed only* event: the stored
                    # embedding is refreshed so the next comparison uses an
                    # embedding that matches the current head angle, but no
                    # API call is made for it.
                    pose_changed = False
                    if signature is not None:
                        if slot.signature is None:
                            # First time this slot sees landmarks — this
                            # frame defines the reference pose.
                            slot.landmarks = points
                            slot.signature = signature
                        elif not same_pose(slot.signature, signature):
                            pose_changed = True
                            slot.landmarks = points
                            slot.signature = signature
                            slot.embedding = embedding
                            if slot.last_identified_at != 0.0:
                                # Only an *identified* slot has a pose it
                                # can be unstable about. A slot that has
                                # never reached the backend has no
                                # identified pose yet, so the stability
                                # timer is not started for it — its first
                                # identification must still fall through
                                # to the identify path.
                                slot.pose_changed_at = now
                        else:
                            # Pose unchanged — keep the stored embedding
                            # as the representative one (no churn), but
                            # keep the stored landmarks/signature fresh.
                            slot.landmarks = points
                            slot.signature = signature

                    # The liveness gate and the multi-frame window
                    # gate every identification — including a re-scan of
                    # a person who is already in front of the camera.
                    blocked = self._gate(slot, embedding, ear, fas_scores)
                    if blocked is not None:
                        return blocked

                    # ── Pose stability ─────────────────────────────────────
                    # A face whose pose is still moving must not be
                    # identified: the embedding would be a blend of two
                    # head angles and the decision arbitrary.
                    #
                    # * the frame in which the pose changed reports the
                    #   change itself (re-embed only, no API call);
                    # * the frames that follow it, while the pose is still
                    #   settling, report "not stable yet".
                    if pose_changed and slot.last_identified_at != 0.0:
                        return Decision(
                            status="skip_same",
                            slot=slot,
                            reason=(
                                f"same person, pose changed — re-embedded "
                                f"(dist {distance:.3f})"
                            ),
                        )
                    if (
                        signature is not None
                        and slot.pose_changed_at > 0.0
                        and (now - slot.pose_changed_at) < POSE_STABLE_S
                    ):
                        elapsed = now - slot.pose_changed_at
                        return Decision(
                            status="skip_unstable",
                            slot=slot,
                            reason=(
                                f"pose not stable yet ({elapsed:.1f}s since the "
                                f"last pose change, {POSE_STABLE_S - elapsed:.1f}s "
                                f"left)"
                            ),
                            liveness_passed=True,
                        )

                    # A slot that has never been sent to the backend still
                    # needs its *first* API call. "Same person" only
                    # suppresses repeat calls, so the first identification
                    # has to fall through to the identify path — otherwise
                    # the tracker matches the face, fills the window, and
                    # then reports "skip_same" forever without ever
                    # asking the backend who the patient is.
                    if slot.last_identified_at == 0.0:
                        return self._finalize(slot, "new face")

                    # Cooldown: don't re-fire the API yet
                    if (now - slot.last_identified_at) < COOLDOWN_S:
                        return Decision(
                            status="skip_cooldown",
                            slot=slot,
                            reason=f"same person, cooldown "
                            f"({COOLDOWN_S - (now - slot.last_identified_at):.1f}s left)",
                        )
                    return Decision(
                        status="skip_same",
                        slot=slot,
                        reason=f"same person (dist {distance:.3f})",
                    )

            # 2. Unknown face. Allocate a slot if we have room, else
            #    replace the oldest one.
            slot = self._allocate_slot(embedding, now, points, signature)
            return self._identify(slot, embedding, ear, "new face", fas_scores)

    def _gate(
        self,
        slot: Slot,
        embedding: np.ndarray,
        ear: float,
        fas_scores: Optional[tuple[float, float, float]] = None,
    ) -> Optional[Decision]:
        """
        Run the passive liveness gate and the multi-frame aggregation
        for a slot.

        Returns a :class:`Decision` when the face is **not yet** ready to
        be sent to the backend (liveness not passed, or the multi-frame
        window is not full yet), or ``None`` when it is ready.

        Order matters: the liveness gate gates *everything*, because a
        printed photo would otherwise occupy a slot and produce a GRAY
        result that the staff member could mistake for "not enrolled".
        """
        # FR-07 / NFR-08 — passive anti-spoofing. The model scores the frame
        # itself, so the patient performs no action. A score that could not
        # be produced is a fail-closed condition: the verdict stays "unknown"
        # and the face is never identified.
        if fas_scores is not None:
            slot.liveness.push(fas_scores)
        verdict = slot.liveness.verdict()
        if verdict.verdict != "live":
            return Decision(
                status="skip_liveness",
                slot=slot,
                reason=verdict.reason,
                liveness_passed=False,
                liveness_verdict=verdict.verdict,
                guidance=verdict.guidance,
            )

        # FR-04 / NFR-03 — multi-frame aggregation.
        slot.aggregator.push(embedding)
        if not slot.aggregator.ready:
            return Decision(
                status="skip_aggregating",
                slot=slot,
                reason=(
                    f"collecting frames for multi-frame check "
                    f"({len(slot.aggregator)}/{slot.aggregator.size})"
                ),
                liveness_passed=True,
                liveness_verdict="live",
            )

        return None

    def _identify(
        self,
        slot: Slot,
        embedding: np.ndarray,
        ear: float,
        reason: str,
        fas_scores: Optional[tuple[float, float, float]] = None,
    ) -> Decision:
        """Gate the face through liveness + aggregation, then identify."""
        blocked = self._gate(slot, embedding, ear, fas_scores)
        if blocked is not None:
            return blocked
        return self._finalize(slot, reason)

    def _finalize(self, slot: Slot, reason: str) -> Decision:
        """
        Turn a gated slot into an ``identify`` decision.

        The slot has already passed the liveness gate and its
        aggregation window is full, so all that is left is to hand the
        aggregated embedding to the caller, which posts it to the backend.
        """
        aggregated = slot.aggregator.aggregate()
        if aggregated is None:  # pragma: no cover - guarded by _gate
            return Decision(
                status="skip_aggregating",
                slot=slot,
                reason="multi-frame window not ready",
                liveness_passed=True,
                liveness_verdict="live",
            )

        return Decision(
            status="identify",
            slot=slot,
            embedding=aggregated,
            reason=reason,
            liveness_passed=True,
            liveness_verdict="live",
        )

    def _allocate_slot(
        self,
        embedding: np.ndarray,
        now: float,
        landmarks: Optional[np.ndarray] = None,
        signature: Optional[np.ndarray] = None,
    ) -> Slot:
        if len(self._slots) < self.MAX_SLOTS:
            slot = Slot(
                embedding=embedding,
                result={},
                last_seen=now,
                landmarks=landmarks,
                signature=signature,
            )
            self._slots.append(slot)
            return slot

        # Replace the slot whose face we have not seen for the longest.
        oldest_idx = min(
            range(len(self._slots)), key=lambda i: self._slots[i].last_seen
        )
        slot = Slot(
            embedding=embedding,
            result={},
            last_seen=now,
            landmarks=landmarks,
            signature=signature,
        )
        self._slots[oldest_idx] = slot
        return slot

    # ── Updates from the API call returning ─────────────────────────────────

    def commit_result(self, slot: Slot, result: dict) -> None:
        """Called once the backend has answered for a face."""
        now = time.time()
        with self._lock:
            slot.result = dict(result)
            slot.last_seen = now
            slot.last_identified_at = now
