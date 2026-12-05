# Evaluation harness — EMR face recognition

Offline measurement tooling for the accuracy and safety evidence required by
`SPEC.md`:

| Spec item | What the harness measures |
| --- | --- |
| NFR-01 | True-accept rate (TAR), single-frame and 5-frame aggregated |
| NFR-02 | Misidentifications (target 0) and false rejects |
| NFR-03 | Multi-frame aggregation benefit (aggregated vs. single-frame TAR) |
| NFR-09 | Anti-spoofing rejection rate for printed / phone-screen captures |
| O1 | Per-embedding latency (the "real-time" half of the criterion) |

The harness is deliberately honest: any metric it cannot compute is printed as
`NOT MEASURED` together with the reason. It never fabricates a number.

---

## 1. Quick start

### 1.1 Offline sanity check (no dataset, no database, no camera)

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
streamlit_app/.venv/bin/python streamlit_app/evaluation/evaluate.py --synthetic
```

This runs ~21 assertions against the decision logic using deterministic
pseudo-embeddings and prints a `PASS` / `FAIL` summary. It needs no photos, no
webcam, no database and no network access, and finishes in a couple of seconds.

It proves the *harness* is correct (distance maths, the dual-threshold
GREEN/RED/GRAY rule, the margin rule, the aggregation maths, the stored-blob
round-trip). It does **not** measure accuracy.

### 1.2 Real evaluation against a photo dataset

```bash
cd /Users/azure_awabi/Public/Web/EMR-authentication
streamlit_app/.venv/bin/python streamlit_app/evaluation/evaluate.py \
    --dataset /path/to/dataset \
    --backend backend/db/emr.db
```

Both `--dataset` and `--backend` are required in real mode.

### 1.3 CLI options

| Flag | Meaning |
| --- | --- |
| `--dataset <dir>` | Dataset root (see §2). Required in real mode. |
| `--backend <db-path>` | Backend SQLite file, e.g. `backend/db/emr.db`. Required in real mode. |
| `--synthetic` | Run the offline sanity check. Mutually exclusive with real mode. |
| `--frame-window <n>` | Number of frames aggregated. Defaults to the `frame_window` value in the backend `config` table (5). |
| `--seed <n>` | Seed for the synthetic sanity check. Default `20261021`. |

Exit code is `0` when every measured metric meets its acceptance threshold and
`1` otherwise.

---

## 2. Dataset layout

```
<dataset>/
  identities/
    <identity_id>/
      enroll/  frame1.jpg frame2.jpg ...   # enrollment images (build the stored gallery)
      probe/   frame1.jpg ...              # genuine probes of that identity
  spoof/      print1.jpg phone1.jpg ...    # optional anti-spoofing set
```

Rules:

- `<identity_id>` must match the `id` column of the `patients` table in the
  backend database. The harness looks the identity up there and adds its
  stored `face_embeddings` to the gallery.
- `enroll/` holds the enrollment frames. They are embedded and added to the
  gallery of that identity, so a dataset identity works even when it is not
  yet enrolled in the backend database. At least one enrollment image is
  required for the identity to be evaluated at all.
- `probe/` images are the genuine test samples. The TAR numerator is the
  number of probes that are accepted against their own identity (§3.4).
- `spoof/` is optional. Without it the anti-spoofing rate is reported as
  `NOT MEASURED`.
- Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
- Images that do not contain a detectable face are counted as
  "probes without a face" and excluded from the TAR denominator. They are
  reported, never silently dropped.

---

## 3. How the metrics are computed

### 3.1 Embeddings

Each image goes through the production pipeline, in this order:

1. MediaPipe Face Landmarker (`streamlit_app/face_landmarker.py`) — face
   detection + 468 landmarks.
2. ArcFace-style similarity alignment to a 112x112 crop
   (`streamlit_app/face_pipeline.py`).
3. EdgeFace ONNX inference -> 512-d float32, L2-normalised
   (`streamlit_app/edgeface.py`).

The embedding distance is the **cosine distance** between two L2-normalised
vectors, i.e. `1 - dot(a, b)` and therefore in `[0, 2]`.

### 3.2 Stored embeddings

The backend stores each embedding in `face_embeddings.embedding_vector` as the
raw float32 payload — 512 float32 values, no envelope:

```
512 x float32 = 2048 bytes
```

There is no application-layer encryption, so the harness reads these blobs
directly and rejects any row whose length is not exactly 2048 bytes.

### 3.3 Thresholds and the candidate model

`d1` is the best (smallest) cosine distance, `d2` the second best, from a
*different* identity. The decision rule mirrors
`backend/src/services/embedding-match.ts`:

```
GREEN  iff  d1 <= t_match  and  d2 is not null  and  (d2 - d1) >= margin
GRAY   iff  every candidate distance > t_reject   (or there are no candidates)
RED    otherwise
```

The three thresholds are read from the backend `config` table (`t_match`,
`t_reject`, `margin`). When no database is available the spec defaults
`0.35 / 0.50 / 0.10` are used. The source of the thresholds is printed in the
run header.

**A candidate is an identity, not a single embedding row.** The distance of an
identity is the minimum distance to any of its stored embeddings (front /
left / right angles). `d2` is therefore the runner-up *identity*, and
`d2 === null` means the gallery holds a single candidate.

> Divergence to be aware of: the backend's `matchOne()`
> (`backend/src/services/embedding-match.ts`) ranks individual *embedding rows*,
> so with multi-angle enrollment its `d2` can be another angle of the same
> patient. The harness uses the identity-level candidate model, which is what
> the dual-threshold rule in the spec describes ("the margin rule holds when a
> second candidate exists"). Both are reported: the decision breakdown below
> is the identity-level decision.

### 3.4 NFR-01 — true-accept rate

For every genuine probe the harness computes:

- `d1` — the distance to the closest stored embedding of the probe's **own**
  identity,
- `d2` — the distance to the closest stored embedding of any **other**
  identity (the best impostor).

The probe is **accepted** when `d1 <= t_match` and, whenever an impostor
candidate exists, the margin rule `(d2 - d1) >= margin` holds. This is the
classic TAR gallery: a genuine trial is only accepted when the genuine
identity is both inside the acceptance threshold and clearly better than the
closest impostor.

```
TAR = (accepted genuine probes) / (usable genuine probes)
```

Two TARs are reported:

- **Single-frame TAR** — one embedding per probe image.
- **Aggregated TAR (5-frame)** — for each identity, the mean of the 5
  consecutive probe embeddings, re-normalised to unit length, mirroring
  `streamlit_app/liveness.py` `FrameAggregator.aggregate()`. It is only
  reported when an identity has at least `frame_window` usable probe frames.

Comparing the two shows the aggregation benefit required by NFR-03.

### 3.5 NFR-02 — safety

- **Misidentification** — a probe whose best match belongs to a *different*
  identity while its distance is `<= t_match`. Target: **0**.
- **False reject** — a genuine probe of its own identity that does not reach
  the acceptance rule of §3.4.

### 3.6 NFR-09 — anti-spoofing

Every image in `spoof/` is matched against the whole gallery. A spoof is
**rejected** when it does not produce a GREEN decision:

```
spoof rejection rate = (spoof images without a GREEN match) / (spoof images)
```

Target: **>= 90%**. With no `spoof/` directory the metric is reported as
`NOT MEASURED`.

### 3.7 Latency and decision breakdown

- **Latency** — milliseconds per embedding, reported as mean / median / p95.
  Two counters are kept: the ONNX embedding call itself, and the full frame
  cost (detection + alignment + embedding).
- **Decision breakdown** — how many probes ended GREEN / RED / GRAY.

---

## 4. Acceptance thresholds

| Metric | Threshold | Source |
| --- | --- | --- |
| TAR (single-frame) | `>= 95%` | SPEC §8 O1 |
| TAR (5-frame aggregated) | `>= 95%` | SPEC §8 O1 / NFR-03 |
| Misidentifications | `== 0` | SPEC §8 O1 / NFR-02 |
| Spoof rejection rate | `>= 90%` | SPEC §8 O2 / NFR-09 |
| Per-embedding latency | "real-time" (< ~100 ms) | SPEC §8 O1 |

---

## 5. Database contents

`backend/db/` ships **no seed script** — there is no demo dataset to load.
Populate the database yourself:

- **Recognition configuration** (`t_match`, `t_reject`, `margin`, `min_sharpness`, `max_yaw_deg`, `min_face_px`, `max_face_px`, `frame_window`, `fas_live_threshold`, `fas_vote_frames`) is read from the `config` table, falling back to the built-in defaults in `embedding-match.ts` and `recognition_config.py` when a row is absent. Upsert a row with `PUT /api/config`.
- **Patients** are enrolled through the API (`POST /api/patients`) or the React Register page.

Face embeddings cannot be inserted by hand. The `embedding_vector` column holds
a raw 2048-byte float32 vector produced by a real EdgeFace inference run; a
hand-written value would be an invalid face embedding and would pollute the
gallery with false matches.

There are no staff accounts to log in with — the app is unauthenticated.

---

## 6. Example output

### 6.1 Synthetic sanity check

```
==============================================================================
 EMR Face Recognition — Evaluation Harness (synthetic sanity check)
==============================================================================
 Seed              : 20261021
 Dataset           : none (synthetic pseudo-embeddings)
 Database          : none
 Camera / webcam   : not used

------------------------------------------------------------------------------
 Checks
------------------------------------------------------------------------------
 PASS  cosine distance of a vector with itself is 0  [d=0.0000000117]
 PASS  cosine distance of two unrelated unit vectors is ~1  [d=0.9307]
 PASS  decide(0.00, 0.90) is GREEN (identical vector, clear margin)  [green]
 PASS  decide(0.90, None) is GRAY (random other identity, beyond t_reject)  [gray]
 PASS  decide(0.34, 0.40) is RED (ambiguous band, margin not met)  [red]
 PASS  decide(0.34, 0.45) is GREEN (inside t_match, margin met)  [green]
 PASS  decide(None, None) is GRAY (no candidates)  [gray]
 PASS  decide(0.60, 0.70) is GRAY (every candidate beyond t_reject)  [gray]
 PASS  is_accepted(d1=0.10, d2=0.50) is True
 PASS  is_accepted(d1=0.10, d2=0.15) is False (margin not met)
 PASS  is_accepted(d1=0.60, d2=0.80) is False (beyond t_match)
 PASS  a genuine probe matches its own identity  [best=identity_01 d=0.0000]
 PASS  the best match is GREEN under the dual-threshold rule  [green]
 PASS  the genuine probe counts as accepted (TAR)  [own_d1=0.0000 own_d2=0.9147]
 PASS  an unrelated probe is not GREEN  [decision=gray d=0.9395]
 PASS  an unrelated probe is not accepted (no false accept)
 PASS  the aggregated vector is unit length  [norm=0.99999994]
 PASS  aggregation reduces the distance to the enrolled identity  [mean single=0.7463 aggregated=0.4821]
 PASS  synthetic TAR over the whole fake gallery is 100%  [100.00%  (4/4)]
 PASS  no impostor falls below t_match (0 misidentifications)  [misidentifications=0]
 PASS  stored blob round-trips to 512 float32 values  [2048 bytes -> (512,)]

 21/21 checks passed
RESULT: PASS (the harness and the decision logic behave correctly)

 Note: this run validates the harness only. The accuracy metrics (NFR-01 / NFR-02 / NFR-09) are NOT MEASURED here — they need a photo dataset.
```

### 6.2 Real evaluation

```
==============================================================================
 EMR Face Recognition — Evaluation Harness (real mode)
==============================================================================
 Dataset        : /path/to/dataset
 Backend DB     : backend/db/emr.db
 Thresholds     : t_match=0.350  t_reject=0.500  margin=0.100  (source: backend config table (t_match, t_reject, margin))
 Frame window   : 5
 Storage mode   : plaintext (2048-byte float32 blobs, no decryption performed)
 Stored vectors : 12/12 decoded, 4 identities
 Embedder       : EdgeFace (ONNX) via face_pipeline.FacePipeline
 Gallery        : 4 identities
 Enroll frames  : 8 embedded, 0 without a face

------------------------------------------------------------------------------
 NFR-01  True-accept rate (TAR), threshold t_match = 0.350
------------------------------------------------------------------------------
 Single-frame TAR      : 96.00%  (24/25)  target >= 95%  [PASS]
 Aggregated TAR (5-frame) : 100.00%  (4/4)  target >= 95%  [PASS]

------------------------------------------------------------------------------
 NFR-02  Safety — misidentifications and false rejects
------------------------------------------------------------------------------
 Misidentifications    : 0 (target 0)  [PASS]
 False rejects         : 1 of 25 genuine probes
 Probes without a face : 0 (not embeddable)

------------------------------------------------------------------------------
 NFR-03  Multi-frame aggregation
------------------------------------------------------------------------------
 Aggregated TAR        : 100.00%  (4/4)  target >= 95%  [PASS]
 Aggregation benefit   : +4.00 percentage points

------------------------------------------------------------------------------
 NFR-09  Anti-spoofing — printed / phone-screen rejection
------------------------------------------------------------------------------
 Spoof rejection rate  : 95.00%  (19/20)  target >= 90%  [PASS]
 Spoof decisions       : green 0, red 1, gray 19

------------------------------------------------------------------------------
 Latency (per embedding)
------------------------------------------------------------------------------
 ONNX embedding   : mean 21.4 ms  median 20.9 ms  p95 24.1 ms  (n=25)
 Full frame cost  : mean 27.0 ms  median 26.7 ms  p95 31.2 ms  (n=25)

------------------------------------------------------------------------------
 Decision breakdown (full gallery, single-frame probes)
------------------------------------------------------------------------------
 GREEN 24   RED 0   GRAY 1   (total 25)

------------------------------------------------------------------------------
 Five hardest genuine probes (largest distance to own identity)
------------------------------------------------------------------------------
  d1e2f3a4-0002-4000-8000-000000000002/p6.jpg: d1=0.4123 d2=0.8931 decision=red
  d1e2f3a4-0001-4000-8000-000000000001/p3.jpg: d1=0.3988 d2=0.8702 decision=red
  d1e2f3a4-0003-4000-8000-000000000003/p2.jpg: d1=0.3771 d2=0.9014 decision=red
  d1e2f3a4-0001-4000-8000-000000000001/p7.jpg: d1=0.3602 d2=0.8455 decision=red
  d1e2f3a4-0004-4000-8000-000000000004/p4.jpg: d1=0.3511 d2=0.9123 decision=red

RESULT: PASS (every measured metric meets its acceptance target)
```

The numbers above are an *illustration of the report format*, not a
measurement — this repository ships no photo corpus, so the real-mode run
reports `NOT MEASURED` / `FAIL` for the accuracy metrics until the reviewer
supplies a dataset.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `stored embedding rows are not 2048 bytes` | A row in `face_embeddings` is not a raw 512-float32 vector | Re-enrol the affected patient so the blob is rewritten in the current format |
| `dataset contains no usable identity` | No identity has both enrollment and probe images | Check the directory layout (§2) |
| `identity '<id>' is not enrolled in the backend database` | The directory name does not match a `patients.id` | Rename the directory to the patient's id, or enrol the patient first — the enrollment frames still build the gallery either way |
| `no 'spoof' directory` warning | Optional anti-spoofing set absent | Add `<dataset>/spoof/*.jpg` to measure NFR-09 |
| Probes without a face | The image has no detectable face | Replace the image or check the lighting |
