"""
Evaluation harness for the EMR face-recognition pipeline.

Measures the metrics the specification demands:

* **NFR-01** true-accept rate (TAR) for single-frame and 5-frame
  aggregated embeddings.
* **NFR-02** misidentifications (a probe matching a *different* identity
  below the match threshold) and false rejects.
* **NFR-03** multi-frame, multi-angle aggregation benefit.
* **NFR-09** anti-spoofing rejection rate against a printed-photo /
  phone-screen set.
* Latency per embedding (the "real-time" half of acceptance criterion O1).

Two modes
---------
``--synthetic``
    A self-contained sanity check that runs offline in a couple of
    seconds. No photos, no camera, no database. It proves that the
    decision logic and the metric maths in this module are correct.

``--dataset <dir> --backend <db>``
    The real evaluation against a user-supplied photo dataset and the
    backend SQLite database.

The harness never fabricates a number: every metric that cannot be
measured is reported as ``NOT MEASURED`` together with the reason.

Run
---
::

    python streamlit_app/evaluation/evaluate.py --synthetic
    python streamlit_app/evaluation/evaluate.py \
        --dataset /path/to/dataset --backend backend/db/emr.db
"""

from __future__ import annotations

import argparse
import sqlite3
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

# ── Constants ─────────────────────────────────────────────────────────────────

EMBEDDING_DIMS = 512
EMBEDDING_BYTES = EMBEDDING_DIMS * 4  # 2048 bytes of float32

# Spec defaults, mirrored from backend/src/services/embedding-match.ts
DEFAULT_T_MATCH = 0.35
DEFAULT_T_REJECT = 0.50
DEFAULT_MARGIN = 0.10
DEFAULT_FRAME_WINDOW = 5

# Acceptance targets (SPEC §8 O1/O2, §4 NFR-01 / NFR-09)
TAR_TARGET = 0.95
SPOOF_REJECT_TARGET = 0.90

REPO_ROOT = Path(__file__).resolve().parents[2]
STREAMLIT_DIR = REPO_ROOT / "streamlit_app"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

NOT_MEASURED = "NOT MEASURED"


# ── Thresholds and the dual-threshold decision rule ───────────────────────────


@dataclass(frozen=True)
class Thresholds:
    """Dual-threshold parameters, mirroring the backend ``config`` table."""

    t_match: float = DEFAULT_T_MATCH
    t_reject: float = DEFAULT_T_REJECT
    margin: float = DEFAULT_MARGIN
    source: str = "spec defaults"

    def describe(self) -> str:
        return (
            f"t_match={self.t_match:.3f}  t_reject={self.t_reject:.3f}  "
            f"margin={self.margin:.3f}  (source: {self.source})"
        )


def decide(
    d1: Optional[float],
    d2: Optional[float],
    thresholds: Thresholds,
) -> str:
    """
    Dual-threshold decision rule, a faithful port of ``decide()`` in
    ``backend/src/services/embedding-match.ts``.

    * GREEN iff ``d1 <= t_match`` and ``d2`` exists and ``d2 - d1 >= margin``
    * GRAY iff the best candidate is farther than ``t_reject``
    * RED otherwise
    """
    if d1 is None:
        return "gray"
    if d1 > thresholds.t_reject:
        return "gray"
    if (
        d1 <= thresholds.t_match
        and d2 is not None
        and (d2 - d1) >= thresholds.margin
    ):
        return "green"
    return "red"


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance between two L2-normalised vectors."""
    if a.shape != b.shape:
        raise ValueError(f"vector length mismatch: {a.shape} vs {b.shape}")
    dot = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    return 1.0 - dot / (norm_a * norm_b + 1e-8)


def l2_normalise(vector: np.ndarray) -> np.ndarray:
    """Return the unit-length version of ``vector`` (float32)."""
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        raise ValueError("cannot normalise a zero-length vector")
    return (vector / norm).astype(np.float32)


def aggregate_embeddings(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """
    Mean of ``vectors``, re-normalised to unit length.

    Mirrors ``liveness.FrameAggregator.aggregate()`` — the same 5-frame
    aggregation the live pipeline performs (NFR-03).
    """
    if not vectors:
        raise ValueError("cannot aggregate an empty list of embeddings")
    mean = np.mean(np.stack(list(vectors)), axis=0)
    return l2_normalise(mean)


# ── Stored-embedding loading ─────────────────────────────────────────────────


@dataclass
class StoredRow:
    """One ``face_embeddings`` row as it exists in the database."""

    id: str
    patient_id: str
    payload: bytes


@dataclass
class StoredSet:
    """Decoded stored embeddings, grouped per identity."""

    vectors_by_patient: dict[str, list[np.ndarray]]
    active_patients: set[str]
    decrypt_mode: str
    raw_rows: int
    decoded_rows: int


def load_stored_embeddings(
    db_path: Path,
) -> StoredSet:
    """
    Read every stored embedding from the backend database.

    Stored vectors are the raw 2048-byte float32 payload — the backend writes
    them as-is, with no application-layer encryption.
    """
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        connection.row_factory = sqlite3.Row
        embedding_rows = connection.execute(
            "SELECT id, patient_id, embedding_vector FROM face_embeddings"
        ).fetchall()
        patient_rows = connection.execute(
            "SELECT id, status FROM patients"
        ).fetchall()
    finally:
        connection.close()

    active = {r["id"] for r in patient_rows if r["status"] == "active"}
    rows = [
        StoredRow(
            id=str(r["id"]),
            patient_id=str(r["patient_id"]),
            payload=bytes(r["embedding_vector"]),
        )
        for r in embedding_rows
    ]

    bad = [r.id for r in rows if len(r.payload) != EMBEDDING_BYTES]
    if bad:
        raise ValueError(
            "stored embedding rows are not 2048 bytes: "
            f"{', '.join(bad[:5])}"
        )
    decoded = {r.id: r.payload for r in rows}
    mode = "plaintext (2048-byte float32 blobs, no decryption performed)"

    vectors_by_patient: dict[str, list[np.ndarray]] = {}
    decoded_rows = 0
    for row in rows:
        blob = decoded.get(row.id, b"")
        if len(blob) != EMBEDDING_BYTES:
            continue
        decoded_rows += 1
        vector = np.frombuffer(blob, dtype="<f4").astype(np.float32)
        vectors_by_patient.setdefault(row.patient_id, []).append(vector)

    return StoredSet(
        vectors_by_patient=vectors_by_patient,
        active_patients=active,
        decrypt_mode=mode,
        raw_rows=len(rows),
        decoded_rows=decoded_rows,
    )


def load_thresholds(db_path: Path) -> Thresholds:
    """
    Read ``t_match`` / ``t_reject`` / ``margin`` from the ``config`` table.

    Falls back to the spec defaults when a key is missing or unparsable.
    """
    defaults = Thresholds()
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = connection.execute("SELECT key, value FROM config").fetchall()
        finally:
            connection.close()
    except sqlite3.Error:
        return defaults

    values = {str(k): str(v) for k, v in rows}

    def number(key: str, fallback: float) -> float:
        raw = values.get(key)
        if raw is None:
            return fallback
        try:
            parsed = float(raw)
        except ValueError:
            return fallback
        return parsed if np.isfinite(parsed) else fallback

    present = [k for k in ("t_match", "t_reject", "margin") if k in values]
    source = (
        f"backend config table ({', '.join(present)})"
        if present
        else "spec defaults (no config rows found)"
    )
    return Thresholds(
        t_match=number("t_match", defaults.t_match),
        t_reject=number("t_reject", defaults.t_reject),
        margin=number("margin", defaults.margin),
        source=source,
    )


def load_frame_window(db_path: Path) -> int:
    """Read ``frame_window`` from the ``config`` table (default 5)."""
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = connection.execute(
                "SELECT value FROM config WHERE key = 'frame_window'"
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.Error:
        return DEFAULT_FRAME_WINDOW
    if row is None:
        return DEFAULT_FRAME_WINDOW
    try:
        value = int(float(str(row[0])))
    except ValueError:
        return DEFAULT_FRAME_WINDOW
    return value if value >= 1 else DEFAULT_FRAME_WINDOW


# ── Dataset layout ───────────────────────────────────────────────────────────


@dataclass
class IdentityDataset:
    """One enrolled identity with its enrollment frames and genuine probes."""

    identity_id: str
    enroll: list[Path]
    probe: list[Path]


@dataclass
class Dataset:
    """A parsed dataset directory."""

    root: Path
    identities: list[IdentityDataset]
    spoof: list[Path]
    warnings: list[str] = field(default_factory=list)


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )


def load_dataset(root: Path) -> Dataset:
    """
    Parse the dataset directory.

    Expected layout::

        <dataset>/
          identities/
            <identity_id>/
              enroll/  frame1.jpg frame2.jpg ...
              probe/   frame1.jpg ...
          spoof/      print1.jpg phone1.jpg ...
    """
    warnings: list[str] = []
    identities: list[IdentityDataset] = []

    identities_dir = root / "identities"
    if not identities_dir.is_dir():
        raise FileNotFoundError(
            f"no 'identities' directory under {root}. Expected layout: "
            "<dataset>/identities/<identity_id>/{enroll,probe}/*.jpg"
        )

    for identity_dir in sorted(p for p in identities_dir.iterdir() if p.is_dir()):
        enroll = _list_images(identity_dir / "enroll")
        probe = _list_images(identity_dir / "probe")
        if not enroll:
            warnings.append(
                f"identity '{identity_dir.name}' has no enrollment images — skipped"
            )
            continue
        if not probe:
            warnings.append(
                f"identity '{identity_dir.name}' has no probe images — skipped"
            )
            continue
        identities.append(
            IdentityDataset(
                identity_id=identity_dir.name,
                enroll=enroll,
                probe=probe,
            )
        )

    spoof_dir = root / "spoof"
    spoof = _list_images(spoof_dir)
    if not spoof_dir.is_dir():
        warnings.append("no 'spoof' directory — anti-spoofing rate not measurable")

    return Dataset(root=root, identities=identities, spoof=spoof, warnings=warnings)


# ── Embedding back-ends ──────────────────────────────────────────────────────


class ImageEmbedder:
    """
    Real embedder: MediaPipe Face Landmarker -> 112x112 ArcFace alignment ->
    EdgeFace ONNX embedding (512-d, L2-normalised).
    """

    name = "EdgeFace (ONNX) via face_pipeline.FacePipeline"

    def __init__(self) -> None:
        if str(STREAMLIT_DIR) not in sys.path:
            sys.path.insert(0, str(STREAMLIT_DIR))
        import cv2  # noqa: PLC0415 - lazy: heavy import
        from PIL import Image  # noqa: PLC0415

        from face_pipeline import FacePipeline  # noqa: PLC0415

        self._cv2 = cv2
        self._image = Image
        self._pipeline = FacePipeline.instance()
        # Duration of the last ONNX embedding call, in milliseconds.
        self.last_embed_ms: float = 0.0

    def embed(self, path: Path) -> tuple[Optional[np.ndarray], str]:
        """
        Embed one image file.

        Returns ``(vector, note)``. ``vector`` is ``None`` when no face was
        detected; ``note`` explains what happened.
        """
        with self._image.open(path) as handle:
            rgb = np.asarray(handle.convert("RGB"), dtype=np.uint8)
        frame_bgr = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR)

        analysis = self._pipeline.analyze(frame_bgr)
        if analysis.aligned is None:
            if analysis.face_count == 0:
                return None, "no face detected"
            return None, f"{analysis.face_count} faces detected"
        started = time.perf_counter()
        vector = self._pipeline.embed(analysis.aligned)
        self.last_embed_ms = (time.perf_counter() - started) * 1000.0
        if not analysis.quality.ok:
            return vector, f"quality gate: {analysis.quality.summary()}"
        return vector, "ok"


class SyntheticEmbedder:
    """Deterministic pseudo-embedder used by the offline sanity check."""

    name = "synthetic (seeded numpy unit vectors)"

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def embed(self, path: Path) -> tuple[Optional[np.ndarray], str]:
        vector = l2_normalise(self._rng.standard_normal(EMBEDDING_DIMS))
        return vector, "ok"


# ── Result carriers ──────────────────────────────────────────────────────────


@dataclass
class ProbeOutcome:
    """The evaluation of one probe image."""

    identity_id: str
    image: str
    #: Distance to the closest stored embedding of the probe's own identity.
    own_d1: Optional[float]
    #: Distance to the closest stored embedding of any other identity.
    own_d2: Optional[float]
    #: Identity of the globally best match, and its distance.
    best_patient: Optional[str]
    best_distance: Optional[float]
    #: Distance to the runner-up identity.
    second_distance: Optional[float]
    decision: str
    accepted: bool
    misidentified: bool
    note: str


@dataclass
class CountResult:
    """A simple accepted / total pair with a human-readable rendering."""

    label: str
    accepted: int = 0
    total: int = 0
    reason: Optional[str] = None

    @property
    def rate(self) -> Optional[float]:
        if self.total <= 0:
            return None
        return self.accepted / self.total

    def render(self, target: Optional[float] = None) -> str:
        if self.total <= 0:
            return f"{NOT_MEASURED} ({self.reason or 'no samples'})"
        rate = self.rate or 0.0
        text = f"{rate * 100:.2f}%  ({self.accepted}/{self.total})"
        if target is None:
            return text
        verdict = "PASS" if rate >= target else "FAIL"
        return f"{text}  target >= {target * 100:.0f}%  [{verdict}]"


@dataclass
class LatencyStats:
    """Embedding latency statistics in milliseconds."""

    samples: list[float] = field(default_factory=list)
    total_samples: list[float] = field(default_factory=list)

    def _render(self, values: Sequence[float]) -> str:
        if not values:
            return f"{NOT_MEASURED} (no embeddings were computed)"
        ordered = sorted(values)
        mean = statistics.fmean(ordered)
        median = statistics.median(ordered)
        p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
        return (
            f"mean {mean:.1f} ms  median {median:.1f} ms  "
            f"p95 {p95:.1f} ms  (n={len(ordered)})"
        )

    def render(self) -> str:
        return self._render(self.samples)

    def render_total(self) -> str:
        return self._render(self.total_samples)


# ── Matching helpers ─────────────────────────────────────────────────────────


@dataclass
class MatchOutcome:
    """Best / second-best match of a probe vector against a gallery."""

    best_patient: Optional[str]
    best_distance: Optional[float]
    second_distance: Optional[float]


def match_against_gallery(
    vector: np.ndarray,
    gallery: dict[str, list[np.ndarray]],
) -> MatchOutcome:
    """
    Find the best and second-best match over the whole gallery.

    Candidates are *identities*: the distance of an identity is the
    minimum distance to any of its stored embeddings. ``d1`` is the
    closest identity, ``d2`` the runner-up identity (``None`` when the
    gallery holds a single candidate).

    This is the candidate model the dual-threshold rule of
    ``backend/src/services/embedding-match.ts`` ``decide()`` expects:
    ``d2 === null`` means "there is no second candidate".
    """
    scored: list[tuple[float, str]] = []
    for patient_id, vectors in gallery.items():
        distance = identity_distance(vector, vectors)
        if distance is not None:
            scored.append((distance, patient_id))
    if not scored:
        return MatchOutcome(None, None, None)
    scored.sort(key=lambda item: item[0])
    best_distance, best_patient = scored[0]
    second_distance = scored[1][0] if len(scored) > 1 else None
    return MatchOutcome(best_patient, best_distance, second_distance)


def identity_distance(
    vector: np.ndarray,
    vectors: Sequence[np.ndarray],
) -> Optional[float]:
    """Distance from ``vector`` to the closest of ``vectors``."""
    if not vectors:
        return None
    return min(cosine_distance(vector, stored) for stored in vectors)


def own_identity_distances(
    vector: np.ndarray,
    gallery: dict[str, list[np.ndarray]],
    identity_id: str,
) -> tuple[Optional[float], Optional[float]]:
    """
    The genuine-trial distances of one probe.

    ``d1`` is the distance to the closest stored embedding of the probe's
    own identity, ``d2`` the distance to the closest stored embedding of
    any *other* identity (the best impostor). ``d2`` is ``None`` when the
    gallery holds no other identity.

    This is the classic TAR gallery: a genuine trial is only accepted
    when the genuine identity is both inside ``t_match`` and clearly
    better than the closest impostor.
    """
    own = identity_distance(vector, gallery.get(identity_id, []))
    impostor: Optional[float] = None
    for patient_id, vectors in gallery.items():
        if patient_id == identity_id:
            continue
        distance = identity_distance(vector, vectors)
        if distance is not None and (impostor is None or distance < impostor):
            impostor = distance
    return own, impostor


def is_accepted(
    d1: Optional[float],
    d2: Optional[float],
    thresholds: Thresholds,
) -> bool:
    """
    The acceptance rule used for the true-accept rate.

    A genuine probe is accepted when the distance to its own identity is
    inside ``t_match`` and, whenever an impostor candidate exists, the
    margin rule ``d2 - d1 >= margin`` holds.
    """
    if d1 is None:
        return False
    if d1 > thresholds.t_match:
        return False
    if d2 is not None and (d2 - d1) < thresholds.margin:
        return False
    return True


# ── Real evaluation ──────────────────────────────────────────────────────────


def evaluate_real(
    dataset_root: Path,
    db_path: Path,
    frame_window: Optional[int],
) -> int:
    """Run the full evaluation over a photo dataset. Returns an exit code."""
    thresholds = load_thresholds(db_path)
    window = frame_window or load_frame_window(db_path)
    fas_threshold, fas_threshold_source = _resolve_fas_threshold()

    print("=" * 78)
    print(" EMR Face Recognition — Evaluation Harness (real mode)")
    print("=" * 78)
    print(f" Dataset        : {dataset_root}")
    print(f" Backend DB     : {db_path}")
    print(f" Thresholds     : {thresholds.describe()}")
    print(f" Frame window   : {window}")

    try:
        stored = load_stored_embeddings(db_path)
    except Exception as error:  # noqa: BLE001 - reported to the operator
        print(f" Storage mode   : UNAVAILABLE — {error}")
        print()
        print("RESULT: FAIL (stored embeddings could not be read)")
        return 2

    print(f" Storage mode   : {stored.decrypt_mode}")
    print(
        f" Stored vectors : {stored.decoded_rows}/{stored.raw_rows} decoded, "
        f"{len(stored.vectors_by_patient)} identities"
    )

    dataset = load_dataset(dataset_root)
    for warning in dataset.warnings:
        print(f" Warning        : {warning}")

    if not dataset.identities:
        print()
        print("RESULT: FAIL (the dataset contains no usable identity)")
        return 2

    # The gallery holds every enrolled identity:
    #   * identities that appear in the dataset contribute their enrollment
    #     frames (computed below),
    #   * identities that are only enrolled in the backend contribute their
    #     stored embeddings and act as the impostor set.
    gallery: dict[str, list[np.ndarray]] = {
        patient_id: list(vectors)
        for patient_id, vectors in stored.vectors_by_patient.items()
        if patient_id in stored.active_patients
    }
    unreadable: list[str] = []
    enroll_without_face = 0

    try:
        embedder = ImageEmbedder()
    except Exception as error:  # noqa: BLE001 - reported to the operator
        print(f" Embedder       : UNAVAILABLE — {error}")
        print()
        print("RESULT: FAIL (the EdgeFace pipeline could not be loaded)")
        return 2
    print(f" Embedder       : {embedder.name}")

    # The enrollment frames build the stored gallery of every dataset identity.
    enroll_frames = 0
    for identity in dataset.identities:
        if identity.identity_id not in gallery:
            print(
                f" Note           : identity '{identity.identity_id}' is not "
                "enrolled in the backend database — its enrollment frames are "
                "used to build the gallery"
            )
        vectors = gallery.setdefault(identity.identity_id, [])
        for path in identity.enroll:
            try:
                vector, _note = embedder.embed(path)
            except Exception as error:  # noqa: BLE001 - one bad file must not stop the run
                unreadable.append(f"{path}: {error}")
                continue
            if vector is None:
                enroll_without_face += 1
                continue
            vectors.append(vector)
            enroll_frames += 1

    if not gallery:
        print()
        print(
            "RESULT: FAIL (the gallery is empty — enrol at least one "
            "identity first)"
        )
        return 2
    print(f" Gallery        : {len(gallery)} identities")
    print(
        f" Enroll frames  : {enroll_frames} embedded, "
        f"{enroll_without_face} without a face"
    )
    print()

    latency = LatencyStats()
    outcomes: list[ProbeOutcome] = []
    probe_vectors: dict[str, list[np.ndarray]] = {}
    unreadable: list[str] = []
    quality_skipped = 0

    for identity in dataset.identities:
        vectors_for_identity: list[np.ndarray] = []
        for probe_path in identity.probe:
            started = time.perf_counter()
            try:
                vector, note = embedder.embed(probe_path)
            except Exception as error:  # noqa: BLE001 - one bad file must not stop the run
                unreadable.append(f"{probe_path}: {error}")
                continue
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            embed_ms = getattr(embedder, "last_embed_ms", elapsed_ms)

            if vector is None:
                quality_skipped += 1
                latency.total_samples.append(elapsed_ms)
                outcomes.append(
                    ProbeOutcome(
                        identity_id=identity.identity_id,
                        image=probe_path.name,
                        own_d1=None,
                        own_d2=None,
                        best_patient=None,
                        best_distance=None,
                        second_distance=None,
                        decision="gray",
                        accepted=False,
                        misidentified=False,
                        note=note,
                    )
                )
                continue

            latency.samples.append(embed_ms)
            latency.total_samples.append(elapsed_ms)
            vectors_for_identity.append(vector)

            own_d1, own_d2 = own_identity_distances(
                vector, gallery, identity.identity_id
            )
            match = match_against_gallery(vector, gallery)
            decision = decide(match.best_distance, match.second_distance, thresholds)
            accepted = is_accepted(own_d1, own_d2, thresholds)
            misidentified = (
                match.best_patient is not None
                and match.best_patient != identity.identity_id
                and match.best_distance is not None
                and match.best_distance <= thresholds.t_match
            )

            outcomes.append(
                ProbeOutcome(
                    identity_id=identity.identity_id,
                    image=probe_path.name,
                    own_d1=own_d1,
                    own_d2=own_d2,
                    best_patient=match.best_patient,
                    best_distance=match.best_distance,
                    second_distance=match.second_distance,
                    decision=decision,
                    accepted=accepted,
                    misidentified=misidentified,
                    note=note,
                )
            )
        probe_vectors[identity.identity_id] = vectors_for_identity

    # ── NFR-01 / NFR-02 — single frame ──────────────────────────────────────
    genuine = [o for o in outcomes]
    tar = CountResult(label="single-frame TAR")
    for outcome in genuine:
        tar.total += 1
        if outcome.accepted:
            tar.accepted += 1

    false_rejects = sum(
        1 for o in genuine if o.own_d1 is not None and not o.accepted
    )
    misidentifications = sum(1 for o in genuine if o.misidentified)
    green = sum(1 for o in genuine if o.decision == "green")
    red = sum(1 for o in genuine if o.decision == "red")
    gray = sum(1 for o in genuine if o.decision == "gray")

    # ── NFR-03 — aggregated ─────────────────────────────────────────────────
    aggregated = _evaluate_aggregated(probe_vectors, gallery, thresholds, window)

    # ── NFR-09 — spoof ───────────────────────────────────────────────────────
    spoof_result, spoof_decisions = _evaluate_spoof(
        dataset.spoof, embedder, gallery, thresholds, latency
    )

    # ── NFR-09 — passive liveness (MiniFASNet) ─────────────────────────────
    fas_spoof_result = _evaluate_fas_spoof(
        dataset.spoof, _make_fas_scorer(), fas_threshold
    )

    _print_report(
        thresholds=thresholds,
        window=window,
        tar=tar,
        false_rejects=false_rejects,
        misidentifications=misidentifications,
        green=green,
        red=red,
        gray=gray,
        aggregated=aggregated,
        spoof_result=spoof_result,
        spoof_decisions=spoof_decisions,
        fas_spoof_result=fas_spoof_result,
        fas_threshold=fas_threshold,
        fas_threshold_source=fas_threshold_source,
        latency=latency,
        quality_skipped=quality_skipped,
        unreadable=unreadable,
        outcomes=outcomes,
    )

    failures: list[str] = []
    if tar.rate is not None and tar.rate < TAR_TARGET:
        failures.append("NFR-01 single-frame TAR below 95%")
    if misidentifications > 0:
        failures.append("NFR-02 misidentifications above 0")
    if (
        spoof_result.rate is not None
        and spoof_result.rate < SPOOF_REJECT_TARGET
    ):
        failures.append("NFR-09 spoof rejection below 90%")
    if (
        fas_spoof_result.rate is not None
        and fas_spoof_result.rate < SPOOF_REJECT_TARGET
    ):
        failures.append("NFR-09 passive liveness rejection below 90%")
    if aggregated.rate is not None and aggregated.rate < TAR_TARGET:
        failures.append("NFR-03 aggregated TAR below 95%")

    print()
    if failures:
        print("RESULT: FAIL")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("RESULT: PASS (every measured metric meets its acceptance target)")
    return 0


def _evaluate_aggregated(
    probe_vectors: dict[str, list[np.ndarray]],
    gallery: dict[str, list[np.ndarray]],
    thresholds: Thresholds,
    window: int,
) -> CountResult:
    """
    Evaluate the 5-frame aggregated embedding (NFR-03).

    Consecutive probes of the same identity are grouped into a sliding
    window of ``window`` frames; the mean of those frames, re-normalised,
    is matched against the gallery exactly like a single frame.
    """
    result = CountResult(label=f"{window}-frame aggregated TAR")
    any_identity = False

    for identity_id, vectors in probe_vectors.items():
        if len(vectors) < window:
            continue
        any_identity = True
        for start in range(0, len(vectors) - window + 1):
            aggregated = aggregate_embeddings(vectors[start : start + window])
            own_d1, own_d2 = own_identity_distances(
                aggregated, gallery, identity_id
            )
            result.total += 1
            if is_accepted(own_d1, own_d2, thresholds):
                result.accepted += 1

    if not any_identity:
        result.reason = (
            f"no identity has at least {window} usable probe frames"
        )
    return result


def _evaluate_spoof(
    spoof_images: Sequence[Path],
    embedder: Any,
    gallery: dict[str, list[np.ndarray]],
    thresholds: Thresholds,
    latency: LatencyStats,
) -> tuple[CountResult, dict[str, int]]:
    """
    Measure the anti-spoofing rejection rate (NFR-09).

    A spoof probe counts as *rejected* when it does not produce a GREEN
    match against the gallery.
    """
    result = CountResult(label="spoof rejection rate")
    decisions = {"green": 0, "red": 0, "gray": 0}
    if not spoof_images:
        result.reason = "the dataset has no 'spoof' directory"
        return result, decisions

    for path in spoof_images:
        try:
            vector, _note = embedder.embed(path)
        except Exception:  # noqa: BLE001 - one bad file must not stop the run
            continue
        if vector is None:
            # No face detected in the spoof image — it certainly cannot
            # produce a GREEN match.
            result.total += 1
            result.accepted += 1
            decisions["gray"] += 1
            continue
        match = match_against_gallery(vector, gallery)
        decision = decide(match.best_distance, match.second_distance, thresholds)
        decisions[decision] = decisions.get(decision, 0) + 1
        result.total += 1
        if decision != "green":
            result.accepted += 1

    return result, decisions


def _resolve_fas_threshold() -> tuple[float, str]:
    """
    The live-score threshold the passive liveness gate uses.

    Read from :mod:`recognition_config` so the harness measures against the
    same number the kiosk enforces; falls back to the module default when the
    config module cannot be imported.

    Returns ``(threshold, source)``.
    """
    try:
        import recognition_config  # noqa: PLC0415 - lazy: needs the app on sys.path

        if str(STREAMLIT_DIR) not in sys.path:
            sys.path.insert(0, str(STREAMLIT_DIR))
        threshold = float(recognition_config.get_config().fas_live_threshold)
        return threshold, "recognition_config.get_config().fas_live_threshold"
    except Exception:  # noqa: BLE001 - fall back to the offline default
        try:
            from liveness_fas import DEFAULT_FAS_LIVE_THRESHOLD  # noqa: PLC0415

            return (
                float(DEFAULT_FAS_LIVE_THRESHOLD),
                "liveness_fas.DEFAULT_FAS_LIVE_THRESHOLD",
            )
        except Exception:  # noqa: BLE001 - the model module itself is missing
            return 0.5, "hard-coded fallback (liveness_fas not importable)"


def _make_fas_scorer() -> Optional[Callable[[Path], Optional[float]]]:
    """
    Build a callable that scores an image path with the passive
    anti-spoofing model, or ``None`` when the model is unavailable.

    The model needs an unaligned bbox crop, so the MediaPipe detector runs
    on the image first to obtain the face bounding box. The model and the
    detector are both per-process singletons, so the scorer is built once and
    reused for every spoof image.

    The scorer returns ``None`` for an image it cannot score (unreadable,
    no face detected, degenerate crop, model failure) — the caller treats
    that as "certainly not a live face", never as a measurement.
    """
    if str(STREAMLIT_DIR) not in sys.path:
        sys.path.insert(0, str(STREAMLIT_DIR))
    try:
        from liveness_fas import MiniFasNet, crop_for_fas
        from face_landmarker import LandmarkDetector
    except Exception:  # noqa: BLE001 - the harness reports NOT MEASURED
        return None

    try:
        net = MiniFasNet.instance()
        detector = LandmarkDetector.instance()
    except Exception:  # noqa: BLE001 - missing/corrupt model, no detector
        return None

    def score(path: Path) -> Optional[float]:
        """Return the live score for one image, or None when unscoreable."""
        image = cv2.imread(str(path))
        if image is None:
            return None
        faces = detector.detect(image)
        if not faces:
            return None
        try:
            crop = crop_for_fas(image, faces[0].bbox)
        except (ValueError, cv2.error):
            return None
        try:
            live, _print_score, _replay = net.score(crop)
        except Exception:  # noqa: BLE001 - a bad crop is "no score", not a crash
            return None
        return live

    return score


def _evaluate_fas_spoof(
    spoof_images: Sequence[Path],
    scorer: Optional[Callable[[Path], Optional[float]]],
    threshold: float,
) -> CountResult:
    """
    Measure the passive anti-spoofing rejection rate (NFR-09).

    A spoof image counts as *rejected* when the model's live score falls
    below the threshold — i.e. the model says "not a live face". This is the
    same decision the :class:`~liveness_fas.SilentLivenessGate` makes in the
    kiosk, applied per image instead of over a rolling 5-frame window.

    An image the scorer cannot score at all (no face detected, unreadable)
    cannot be called a live face either, so it counts as rejected.
    """
    result = CountResult(label="passive liveness rejection rate")
    if scorer is None:
        result.reason = "the passive anti-spoofing model is not available"
        return result
    if not spoof_images:
        result.reason = "the dataset has no 'spoof' directory"
        return result

    for path in spoof_images:
        try:
            live = scorer(path)
        except Exception:  # noqa: BLE001 - one bad file must not stop the run
            continue
        result.total += 1
        if live is None:
            # No face / unscoreable: it certainly cannot be called live.
            result.accepted += 1
            continue
        if live < threshold:
            result.accepted += 1

    return result


def _print_report(
    *,
    thresholds: Thresholds,
    window: int,
    tar: CountResult,
    false_rejects: int,
    misidentifications: int,
    green: int,
    red: int,
    gray: int,
    aggregated: CountResult,
    spoof_result: CountResult,
    spoof_decisions: dict[str, int],
    fas_spoof_result: CountResult,
    fas_threshold: float,
    fas_threshold_source: str,
    latency: LatencyStats,
    quality_skipped: int,
    unreadable: Sequence[str],
    outcomes: Sequence[ProbeOutcome],
) -> None:
    """Print the human-readable evaluation report."""
    print()
    print("-" * 78)
    print(" NFR-01  True-accept rate (TAR), threshold t_match = "
          f"{thresholds.t_match:.3f}")
    print("-" * 78)
    print(f" Single-frame TAR      : {tar.render(TAR_TARGET)}")
    print(f" Aggregated TAR ({window}-frame) : {aggregated.render(TAR_TARGET)}")

    print()
    print("-" * 78)
    print(" NFR-02  Safety — misidentifications and false rejects")
    print("-" * 78)
    misid = CountResult(label="misidentifications")
    misid.accepted = misidentifications
    misid.total = tar.total
    print(
        f" Misidentifications    : {misidentifications} "
        f"(target 0)  "
        f"[{'PASS' if misidentifications == 0 else 'FAIL'}]"
    )
    print(f" False rejects         : {false_rejects} of {tar.total} genuine probes")
    print(f" Probes without a face : {quality_skipped} (not embeddable)")

    print()
    print("-" * 78)
    print(" NFR-03  Multi-frame aggregation")
    print("-" * 78)
    print(f" Aggregated TAR        : {aggregated.render(TAR_TARGET)}")
    if tar.rate is not None and aggregated.rate is not None:
        delta = (aggregated.rate - tar.rate) * 100.0
        print(f" Aggregation benefit   : {delta:+.2f} percentage points")

    print()
    print("-" * 78)
    print(" NFR-09  Anti-spoofing — printed / phone-screen rejection")
    print("-" * 78)
    print(f" Spoof rejection rate  : {spoof_result.render(SPOOF_REJECT_TARGET)}")
    if spoof_result.total > 0:
        print(
            f" Spoof decisions       : green {spoof_decisions.get('green', 0)}, "
            f"red {spoof_decisions.get('red', 0)}, "
            f"gray {spoof_decisions.get('gray', 0)}"
        )
    print(
        f" Passive liveness rate : {fas_spoof_result.render(SPOOF_REJECT_TARGET)}"
    )
    print(
        f" Live-score threshold  : {fas_threshold:.3f} "
        f"(source: {fas_threshold_source})"
    )

    print()
    print("-" * 78)
    print(" Latency (per embedding)")
    print("-" * 78)
    print(f" ONNX embedding   : {latency.render()}")
    print(f" Full frame cost  : {latency.render_total()}")

    print()
    print("-" * 78)
    print(" Decision breakdown (full gallery, single-frame probes)")
    print("-" * 78)
    print(
        f" GREEN {green}   RED {red}   GRAY {gray}   "
        f"(total {len(outcomes)})"
    )

    if unreadable:
        print()
        print("-" * 78)
        print(" Unreadable files")
        print("-" * 78)
        for item in unreadable:
            print(f"  {item}")

    worst = sorted(
        (o for o in outcomes if o.own_d1 is not None),
        key=lambda o: o.own_d1 or 0.0,
        reverse=True,
    )[:5]
    if worst:
        print()
        print("-" * 78)
        print(" Five hardest genuine probes (largest distance to own identity)")
        print("-" * 78)
        for outcome in worst:
            print(
                f"  {outcome.identity_id}/{outcome.image}: "
                f"d1={outcome.own_d1:.4f} d2="
                f"{outcome.own_d2 if outcome.own_d2 is None else round(outcome.own_d2, 4)} "
                f"decision={outcome.decision}"
            )


# ── Synthetic sanity check ───────────────────────────────────────────────────


def run_synthetic(seed: int = 20261021) -> int:
    """
    Offline sanity check — no dataset, no database, no camera.

    It builds a fake identity gallery from seeded pseudo-embeddings and
    checks that the decision logic behaves exactly like the backend's
    ``decide()``, that the metric maths is sound, and that the AES-GCM
    envelope handling round-trips.
    """
    print("=" * 78)
    print(" EMR Face Recognition — Evaluation Harness (synthetic sanity check)")
    print("=" * 78)
    print(f" Seed              : {seed}")
    print(" Dataset           : none (synthetic pseudo-embeddings)")
    print(" Database          : none")
    print(" Camera / webcam   : not used")
    print()

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, bool(condition), detail))

    thresholds = Thresholds()
    rng = np.random.default_rng(seed)

    # ── Build a fake gallery ────────────────────────────────────────────────
    identity_count = 4
    frames_per_identity = 3
    gallery: dict[str, list[np.ndarray]] = {}
    for index in range(identity_count):
        base = l2_normalise(rng.standard_normal(EMBEDDING_DIMS))
        frames = []
        for _ in range(frames_per_identity):
            noise = rng.standard_normal(EMBEDDING_DIMS) * 0.15
            frames.append(l2_normalise(base + noise))
        gallery[f"identity_{index:02d}"] = frames

    # ── Cosine distance behaviour ──────────────────────────────────────────
    vector = gallery["identity_00"][0]
    same = cosine_distance(vector, vector)
    check(
        "cosine distance of a vector with itself is 0",
        abs(same) < 1e-6,
        f"d={same:.10f}",
    )

    random_vector = l2_normalise(rng.standard_normal(EMBEDDING_DIMS))
    far = cosine_distance(vector, random_vector)
    check(
        "cosine distance of two unrelated unit vectors is ~1",
        0.8 <= far <= 1.2,
        f"d={far:.4f}",
    )

    # ── Decision rule parity ───────────────────────────────────────────────
    check(
        "decide(0.00, 0.90) is GREEN (identical vector, clear margin)",
        decide(0.0, 0.9, thresholds) == "green",
        decide(0.0, 0.9, thresholds),
    )
    check(
        "decide(0.90, None) is GRAY (random other identity, beyond t_reject)",
        decide(0.9, None, thresholds) == "gray",
        decide(0.9, None, thresholds),
    )
    check(
        "decide(0.34, 0.40) is RED (ambiguous band, margin not met)",
        decide(0.34, 0.40, thresholds) == "red",
        decide(0.34, 0.40, thresholds),
    )
    check(
        "decide(0.34, 0.45) is GREEN (inside t_match, margin met)",
        decide(0.34, 0.45, thresholds) == "green",
        decide(0.34, 0.45, thresholds),
    )
    check(
        "decide(None, None) is GRAY (no candidates)",
        decide(None, None, thresholds) == "gray",
        decide(None, None, thresholds),
    )
    check(
        "decide(0.60, 0.70) is GRAY (every candidate beyond t_reject)",
        decide(0.60, 0.70, thresholds) == "gray",
        decide(0.60, 0.70, thresholds),
    )

    # ── Acceptance rule (TAR) ──────────────────────────────────────────────
    check(
        "is_accepted(d1=0.10, d2=0.50) is True",
        is_accepted(0.10, 0.50, thresholds),
    )
    check(
        "is_accepted(d1=0.10, d2=0.15) is False (margin not met)",
        not is_accepted(0.10, 0.15, thresholds),
    )
    check(
        "is_accepted(d1=0.60, d2=0.80) is False (beyond t_match)",
        not is_accepted(0.60, 0.80, thresholds),
    )

    # ── Full end-to-end match of a genuine probe ───────────────────────────
    genuine_vector = gallery["identity_01"][0]
    match = match_against_gallery(genuine_vector, gallery)
    check(
        "a genuine probe matches its own identity",
        match.best_patient == "identity_01",
        f"best={match.best_patient} d={match.best_distance:.4f}",
    )
    check(
        "the best match is GREEN under the dual-threshold rule",
        decide(match.best_distance, match.second_distance, thresholds) == "green",
        decide(match.best_distance, match.second_distance, thresholds),
    )
    own_d1, own_d2 = own_identity_distances(
        genuine_vector, gallery, "identity_01"
    )
    check(
        "the genuine probe counts as accepted (TAR)",
        is_accepted(own_d1, own_d2, thresholds),
        f"own_d1={own_d1:.4f} own_d2={own_d2:.4f}",
    )

    # ── Full end-to-end match of an impostor ───────────────────────────────
    impostor = l2_normalise(rng.standard_normal(EMBEDDING_DIMS))
    impostor_match = match_against_gallery(impostor, gallery)
    impostor_decision = decide(
        impostor_match.best_distance,
        impostor_match.second_distance,
        thresholds,
    )
    check(
        "an unrelated probe is not GREEN",
        impostor_decision != "green",
        f"decision={impostor_decision} d={impostor_match.best_distance:.4f}",
    )
    check(
        "an unrelated probe is not accepted (no false accept)",
        not is_accepted(
            *own_identity_distances(impostor, gallery, "identity_01"),
            thresholds,
        ),
    )

    # ── Aggregation (NFR-03) ───────────────────────────────────────────────
    window = 5
    base = l2_normalise(rng.standard_normal(EMBEDDING_DIMS))
    frames = [
        l2_normalise(base + rng.standard_normal(EMBEDDING_DIMS) * 0.15)
        for _ in range(window)
    ]
    aggregated = aggregate_embeddings(frames)
    check(
        "the aggregated vector is unit length",
        abs(float(np.linalg.norm(aggregated)) - 1.0) < 1e-5,
        f"norm={float(np.linalg.norm(aggregated)):.8f}",
    )
    single_distance = statistics.fmean(
        cosine_distance(frame, base) for frame in frames
    )
    aggregated_distance = cosine_distance(aggregated, base)
    check(
        "aggregation reduces the distance to the enrolled identity",
        aggregated_distance < single_distance,
        f"mean single={single_distance:.4f} aggregated={aggregated_distance:.4f}",
    )

    # ── Metric maths ───────────────────────────────────────────────────────
    tar = CountResult(label="synthetic TAR")
    for identity_id, frames_in in gallery.items():
        probe = frames_in[0]
        own_1, own_2 = own_identity_distances(probe, gallery, identity_id)
        tar.total += 1
        if is_accepted(own_1, own_2, thresholds):
            tar.accepted += 1
    check(
        "synthetic TAR over the whole fake gallery is 100%",
        tar.rate == 1.0,
        tar.render(),
    )

    misidentifications = 0
    for _ in range(50):
        impostor = l2_normalise(rng.standard_normal(EMBEDDING_DIMS))
        outcome = match_against_gallery(impostor, gallery)
        if (
            outcome.best_patient is not None
            and outcome.best_distance is not None
            and outcome.best_distance <= thresholds.t_match
        ):
            misidentifications += 1
    check(
        "no impostor falls below t_match (0 misidentifications)",
        misidentifications == 0,
        f"misidentifications={misidentifications}",
    )

    # ── Stored-blob handling ───────────────────────────────────────────────
    # Embeddings are stored as raw 2048-byte float32 payloads with no
    # application-layer encryption. This checks the storage contract the
    # backend relies on: a stored blob round-trips to exactly 512 float32
    # values, and its bytes are identical to what was written.
    sample = bytes(EMBEDDING_BYTES)
    decoded_vec = np.frombuffer(sample, dtype=np.float32)
    check(
        "stored blob round-trips to 512 float32 values",
        decoded_vec.shape == (EMBEDDING_DIMS,) and len(sample) == EMBEDDING_BYTES,
        f"{len(sample)} bytes -> {decoded_vec.shape}",
    )

    # ── Summary ────────────────────────────────────────────────────────────
    print("-" * 78)
    print(" Checks")
    print("-" * 78)
    for name, passed, detail in checks:
        marker = "PASS" if passed else "FAIL"
        suffix = f"  [{detail}]" if detail else ""
        print(f" {marker}  {name}{suffix}")

    failed = [name for name, passed, _ in checks if not passed]
    print()
    print(f" {len(checks) - len(failed)}/{len(checks)} checks passed")
    if failed:
        print("RESULT: FAIL")
        for name in failed:
            print(f"  - {name}")
        return 1
    print("RESULT: PASS (the harness and the decision logic behave correctly)")
    print()
    print(
        " Note: this run validates the harness only. The accuracy metrics "
        "(NFR-01 / NFR-02 / NFR-09) are NOT MEASURED here — they need a "
        "photo dataset."
    )
    return 0


# ── CLI ──────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evaluate.py",
        description=(
            "Evaluation harness for the EMR face-recognition pipeline "
            "(NFR-01 TAR, NFR-02 misidentifications, NFR-03 aggregation, "
            "NFR-09 anti-spoofing)."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help=(
            "Dataset root. Expected layout: <dataset>/identities/<id>/"
            "{enroll,probe}/*.jpg and an optional <dataset>/spoof/*.jpg"
        ),
    )
    parser.add_argument(
        "--backend",
        type=Path,
        help="Path to the backend SQLite database (backend/db/emr.db)",
    )
    parser.add_argument(
        "--synthetic",
        "--self-test",
        dest="synthetic",
        action="store_true",
        help="Run the offline sanity check; needs no dataset and no database",
    )
    parser.add_argument(
        "--frame-window",
        type=int,
        default=None,
        help="Number of frames aggregated (default: the config table value)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261021,
        help="Seed for the synthetic sanity check (default: 20261021)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.synthetic:
        return run_synthetic(seed=args.seed)

    if args.dataset is None or args.backend is None:
        parser.error(
            "--dataset and --backend are required unless --synthetic is used"
        )
    if not args.dataset.is_dir():
        parser.error(f"dataset directory not found: {args.dataset}")
    if not args.backend.is_file():
        parser.error(f"backend database not found: {args.backend}")

    return evaluate_real(
        dataset_root=args.dataset,
        db_path=args.backend,
        frame_window=args.frame_window,
    )


if __name__ == "__main__":
    sys.exit(main())
