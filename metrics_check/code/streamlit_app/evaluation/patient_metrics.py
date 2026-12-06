"""Reproducible patient-identification measurements. No model or DB writes.

Image benchmark, camera-session runner and tests share the same definitions.
Matching deliberately mirrors the current patient backend (template-ranked d2).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

STREAMLIT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(t_match=0.35, t_reject=0.50, margin=0.10, frame_window=5,
                fas_live_threshold=0.50, fas_vote_frames=5)
CONFIG_KEYS = set(DEFAULTS) | {'min_sharpness','min_brightness','max_brightness',
                              'min_face_px','max_face_px','max_yaw_deg'}
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def read_config(db_path: Path | None) -> dict:
    config = dict(DEFAULTS)
    if db_path is not None:
        with connect_readonly(db_path) as db:
            for key, value in db.execute('SELECT key, value FROM config'):
                if key not in CONFIG_KEYS:
                    continue
                try:
                    number = float(value)
                    if not math.isfinite(number):
                        raise ValueError(f'nonfinite config: {key}')
                    config[key] = number
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'invalid numeric config: {key}') from exc
    if not 0 <= config['t_match'] <= config['t_reject'] <= 2:
        raise ValueError('require 0 <= t_match <= t_reject <= 2')
    if config['margin'] < 0:
        raise ValueError('margin must be nonnegative')
    for key in ('frame_window', 'fas_vote_frames'):
        if config[key] < 1 or int(config[key]) != config[key]:
            raise ValueError(f'{key} must be a positive integer')
        config[key] = int(config[key])
    return config


def connect_readonly(path: Path) -> sqlite3.Connection:
    # as_uri handles Windows drive letters, spaces and non-ASCII names.
    if not path.is_file():
        raise ValueError(f'database not found: {path}')
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def vector(value: Any) -> np.ndarray:
    v = np.asarray(value, dtype=np.float64)
    if v.shape != (512,) or not np.all(np.isfinite(v)) or np.linalg.norm(v) < 1e-12:
        raise ValueError('expected a finite, nonzero 512-dimensional embedding')
    return v


def distance(a: np.ndarray, b: np.ndarray) -> float:
    # Backend adds 1e-8 to the norm product; retain that exact convention.
    return float(1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def aggregate(vectors: list[np.ndarray]) -> np.ndarray:
    v = vector(np.mean(vectors, axis=0))
    return vector(np.asarray(v / np.linalg.norm(v), dtype=np.float32))


def rank(probe: np.ndarray, gallery: list[tuple[str, np.ndarray]]) -> list[tuple[float, str]]:
    # Stable ordering matches matchOne's strict < comparison for tied scores.
    return sorted([(distance(probe, v), identity) for identity, v in gallery], key=lambda x: x[0])


def decide(ranked: list[tuple[float, str]], config: dict) -> str:
    if not ranked or ranked[0][0] > config['t_reject']:
        return 'gray'
    if (ranked[0][0] <= config['t_match'] and len(ranked) > 1
            and ranked[1][0] - ranked[0][0] >= config['margin']):
        return 'green'
    return 'red'


@dataclass
class Metric:
    metric: str
    value: float | None = None
    unit: str = '%'
    numerator: int | None = None
    denominator: int | None = None
    status: str = 'NOT_MEASURED'
    note: str = ''
    target: str = ''


def rate(name: str, numerator: int, denominator: int, note: str = '') -> Metric:
    return Metric(name, 100 * numerator / denominator if denominator else None,
                  '%', numerator, denominator, 'MEASURED' if denominator else 'NOT_MEASURED', note)


def pair_metrics(genuine: list[float], impostor: list[float], tau: float) -> tuple[list[Metric], list[dict]]:
    """Each probe-template comparison is a trial; acquisition failures excluded.

    EER is the mean of FMR/FNMR at the achievable ROC point with the smallest
    absolute difference. It is explicitly an estimate, not calibrated tau.
    """
    g, imp = np.sort(genuine), np.sort(impostor)
    metrics = [rate('FMR', int(np.count_nonzero(imp <= tau)), len(imp), 'impostor pairs; distance <= tau'),
               rate('FNMR', int(np.count_nonzero(g > tau)), len(g), 'genuine pairs; distance > tau')]
    if not len(g) or not len(imp):
        return metrics + [Metric('EER', note='requires both genuine and impostor pairs')], []
    scores = np.unique(np.concatenate((g, imp)))
    thresholds = np.concatenate(([np.nextafter(scores[0], -np.inf)], scores))
    fmr = np.searchsorted(imp, thresholds, side='right') / len(imp)
    fnmr = 1 - np.searchsorted(g, thresholds, side='right') / len(g)
    idx = int(np.argmin(np.abs(fmr - fnmr)))
    rows = [dict(tau=float(t), FMR_percent=float(f * 100), FNMR_percent=float(n * 100))
            for t, f, n in zip(thresholds, fmr, fnmr)]
    metrics += [Metric('EER', float((fmr[idx] + fnmr[idx]) * 50), '%', status='MEASURED',
                       note=f'discrete estimate; FMR={fmr[idx]*100:.6g}%; FNMR={fnmr[idx]*100:.6g}%'),
                Metric('tau_EER', float(thresholds[idx]), 'cosine distance', status='MEASURED',
                       note='descriptive test-set estimate; NOT a deployment threshold')]
    return metrics, rows


def latency_metrics(name: str, values: list[float], note: str) -> list[Metric]:
    if not values:
        return [Metric(name, unit='ms', note=note)]
    return [Metric(name + suffix, float(fn(values)), 'ms', denominator=len(values),
                   status='MEASURED', note=note)
            for suffix, fn in (('_mean', np.mean), ('_median', np.median),
                               ('_p95', lambda x: np.percentile(x, 95)))]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text('', encoding='utf-8-sig')
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def prepare_output(path: Path) -> None:
    # Never accidentally overwrite evidence from another run.
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f'output must be an empty/new directory: {path}')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def finish(out: Path, metrics: list[Metric], metadata: dict, tables: dict[str, list[dict]]) -> None:
    # OCR/NLP extraction is outside this project's confirmed scope.
    for name in ('EMR_extraction_accuracy', 'EMR_extraction_precision',
                 'EMR_extraction_recall', 'EMR_extraction_F1'):
        metrics.append(Metric(name, status='NOT_APPLICABLE', note='identification linked to existing EMR; no OCR/NLP extraction'))
    write_csv(out / 'metrics.csv', [asdict(m) for m in metrics])
    for filename, rows in tables.items():
        write_csv(out / filename, rows)
    metadata.update(created_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                    platform=platform.platform(), numpy=np.__version__,
                    evaluator_sha256=sha256(Path(__file__)),
                    definitions='See PATIENT_METRICS_VI.md; blank value is NOT zero')
    (out / 'run.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    for m in metrics:
        value = f'{m.value:.6g} {m.unit}' if m.value is not None else m.status
        print(f'{m.metric:36} {value}')
    print(f'Results: {out.resolve()}')


class Extractor:
    """Strict quality gate; cold model loading is excluded and reported separately."""

    def __init__(self, config: dict, liveness: bool = False):
        sys.path.insert(0, str(STREAMLIT))
        import cv2
        import recognition_config
        # Freeze the recorded DB snapshot. Do not silently fetch another server's config.
        snapshot = recognition_config.apply_payload(config)
        recognition_config.get_config = lambda: snapshot
        from face_pipeline import FacePipeline
        self.cv2 = cv2
        start = time.perf_counter()
        self.pipeline = FacePipeline.instance()
        self.fas = None
        if liveness:
            from liveness_fas import MiniFasNet
            self.fas = MiniFasNet.instance()
        self.model_load_ms = (time.perf_counter() - start) * 1000
        self.config = config

    def frame(self, frame: np.ndarray, label: str = '') -> tuple[np.ndarray | None, dict]:
        row: dict[str, Any] = dict(sample=label, read_ok=True, usable=False, reason='',
                                   analysis_ms=0., extraction_ms=None, liveness_ms=None, live_score=None)
        start = time.perf_counter()
        analysis = self.pipeline.analyze(frame)
        row['analysis_ms'] = (time.perf_counter() - start) * 1000
        row['quality_score'] = float(analysis.quality.score)
        if analysis.face_count != 1 or analysis.aligned is None or not analysis.quality.ok:
            row['reason'] = analysis.quality.summary()
            return None, row
        if self.fas is not None:
            if analysis.crop_fas is None:
                row['reason'] = 'missing_liveness_crop'
                return None, row
            start = time.perf_counter()
            live, _, _ = self.fas.score(analysis.crop_fas)
            row['liveness_ms'] = (time.perf_counter() - start) * 1000
            row['live_score'] = float(live)
        start = time.perf_counter()
        result = vector(self.pipeline.embed(analysis.aligned))
        row['extraction_ms'] = (time.perf_counter() - start) * 1000
        row['usable'] = True
        return result, row

    def image(self, path: Path) -> tuple[np.ndarray | None, dict]:
        start = time.perf_counter()
        image = self.cv2.imread(str(path))
        read_ms = (time.perf_counter() - start) * 1000
        if image is None:
            return None, dict(sample=str(path), read_ok=False, usable=False, reason='unreadable_image',
                              file_read_ms=read_ms, analysis_ms=0., extraction_ms=None)
        v, row = self.frame(image, str(path))
        row['file_read_ms'] = read_ms
        row['offline_image_ms'] = (time.perf_counter() - start) * 1000
        return v, row


def images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS) if directory.is_dir() else []


def database_gallery(path: Path) -> list[tuple[str, np.ndarray]]:
    gallery = []
    with connect_readonly(path) as db:
        rows = db.execute("SELECT e.patient_id, e.embedding_vector FROM face_embeddings e JOIN patients p ON p.id=e.patient_id WHERE p.status='active' ORDER BY e.rowid").fetchall()
    for identity, blob in rows:
        gallery.append((str(identity), vector(np.frombuffer(blob, dtype='<f4'))))
    if not gallery:
        raise ValueError('no active patient embeddings in database')
    return gallery


def check_link(db_path: Path, predicted: str, expected: str, expected_records: list[str] | None) -> dict:
    """Actually query the selected patient's EMR; do not echo the expected ID."""
    with connect_readonly(db_path) as db:
        patient = db.execute("SELECT id FROM patients WHERE id=? AND status='active'", (predicted,)).fetchone()
        records = db.execute('SELECT id, patient_id FROM medical_records WHERE patient_id=?', (predicted,)).fetchall()
    returned = {str(r[0]) for r in records}
    return dict(link_checked=True, link_ok=bool(patient and str(patient[0]) == expected
                and all(str(r[1]) == expected for r in records)
                and (expected_records is None or returned == set(expected_records))),
                record_count=len(records), records_checked=expected_records is not None,
                emr_present=bool(records))


def identify(v: np.ndarray | None, expected: str, kind: str, gallery: list,
             config: dict, sample: str) -> dict:
    row: dict[str, Any] = dict(sample=sample, expected_id=expected, kind=kind,
        acquired=v is not None, status='not_acquired', predicted_id='', correct=False,
        matching_ms=None, decision_ms=None, link_checked=False, link_ok=False)
    if v is None:
        return row
    start = time.perf_counter()
    ranked = rank(v, gallery)
    row['matching_ms'] = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    status = decide(ranked, config)
    row.update(status=status, predicted_id=ranked[0][1] if status == 'green' else '',
               d1=ranked[0][0] if ranked else None,
               d2=ranked[1][0] if len(ranked) > 1 else None,
               runner_up_same_identity=bool(len(ranked) > 1 and ranked[0][1] == ranked[1][1]))
    row['correct'] = kind == 'known' and status == 'green' and row['predicted_id'] == expected
    row['decision_ms'] = (time.perf_counter() - start) * 1000
    return row


def identification_metrics(rows: list[dict], prefix: str = '') -> list[Metric]:
    known = [r for r in rows if r['kind'] == 'known']
    known_acquired = [r for r in known if r['acquired']]
    unknown = [r for r in rows if r['kind'] == 'unknown' and r['acquired']]
    linked = [r for r in known if r.get('link_checked')]
    return [rate(prefix+'FNIR', sum(not r['correct'] for r in known_acquired), len(known_acquired),
                 'rank-1 failure incl. rejection and wrong identity; acquired enrolled probes only'),
            rate(prefix+'FPIR', sum(r['status'] == 'green' for r in unknown), len(unknown),
                 'accepted non-enrolled searches / acquired non-enrolled searches'),
            rate(prefix+'known_end_to_end_failure', sum(not r['correct'] for r in known), len(known),
                 'includes acquisition failures; separate from matcher FNIR'),
            rate(prefix+'wrong_identity', sum(r['status']=='green' and not r['correct'] for r in known_acquired), len(known_acquired)),
            rate(prefix+'EMR_link_accuracy_conditional', sum(r['link_ok'] for r in linked), len(linked),
                 'selected patient and record ownership correct; denominator is attempted lookups'),
            rate(prefix+'patient_to_record_success', sum(r.get('link_ok',False) and r.get('emr_present',False) for r in known), len(known),
                 'requires successful identification, correct lookup and >=1 existing record')
            if any(r.get('link_evaluation_enabled') or r.get('link_checked') for r in rows)
            else Metric(prefix+'patient_to_record_success', note='EMR lookup evaluation not enabled')]


def run_images(args: argparse.Namespace) -> None:
    prepare_output(args.out)
    config = read_config(args.backend)
    extractor = Extractor(config)
    raw, enrollment, gallery, sets, manifest = [], [], [], [], []
    root = args.dataset.resolve()
    if not (root/'identities').is_dir():
        raise ValueError('expected dataset/identities/<patient_id>/{enroll,probe}')
    # Identical source files must not appear in enrollment and evaluation.
    enrollment_hashes, probe_hashes = set(), set()
    for path in root.rglob('*'):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            digest = sha256(path)
            manifest.append(dict(path=str(path.relative_to(root)), sha256=digest))
            if 'enroll' in path.relative_to(root).parts:
                enrollment_hashes.add(digest)
            else:
                probe_hashes.add(digest)
    if enrollment_hashes & probe_hashes:
        raise ValueError('identical file content occurs in enrollment and probes; split independent captures')
    folders = sorted(p for p in (root/'identities').iterdir() if p.is_dir())
    for folder in folders:
        templates = []
        for path in images(folder/'enroll'):
            v, row = extractor.image(path)
            row.update(role='enroll', identity_id=folder.name)
            raw.append(row)
            if v is not None:
                templates.append(v)
        if args.gallery == 'dataset':
            if not images(folder/'enroll'):
                raise ValueError(f'no enrollment images for {folder.name}; use --gallery database if already enrolled')
            enrolled = len(templates) >= args.enroll_min
            enrollment.append(dict(identity_id=folder.name, usable_templates=len(templates),
                                   required=args.enroll_min, success=enrolled))
            if enrolled:
                gallery.extend((folder.name, v) for v in templates)
        sets.append((folder.name, 'known', images(folder/'probe')))
    if args.gallery == 'database':
        if args.backend is None:
            raise ValueError('--gallery database requires --backend')
        gallery = database_gallery(args.backend)
    gallery_ids = {identity for identity, _ in gallery}
    if not gallery:
        # Still export FTE evidence even if all enrollment attempts failed.
        print('No successful enrollment; recognition metrics will be NOT_MEASURED.')
    unknown_root = root/'unknown'
    if unknown_root.exists():
        for folder in sorted(p for p in unknown_root.iterdir() if p.is_dir()):
            if folder.name in gallery_ids or folder.name in {f.name for f in folders}:
                raise ValueError(f'unknown ID overlaps known/enrolled ID: {folder.name}')
            sets.append((folder.name, 'unknown', images(folder)))
    genuine, impostor, pair_rows, rows, grouped = [], [], [], [], []
    expected_map = json.loads(args.expected_records.read_text(encoding='utf-8')) if args.expected_records else {}
    for identity, kind, paths in sets:
        # Failed enrollments cannot be used to claim matcher FNIR.
        trial_kind = (kind if kind == 'unknown' or identity in gallery_ids else 'not_enrolled') if gallery else 'no_gallery'
        extracted = []
        for path in paths:
            v, raw_row = extractor.image(path)
            raw_row.update(role='probe', identity_id=identity)
            raw.append(raw_row)
            extracted.append((v, path.name))
            if v is not None:
                for template_index, (enrolled_id, template) in enumerate(gallery):
                    score = distance(v, template)
                    is_genuine = identity == enrolled_id
                    (genuine if is_genuine else impostor).append(score)
                    pair_rows.append(dict(probe_id=identity, sample=path.name, enrolled_id=enrolled_id,
                                          template_index=template_index, genuine=is_genuine, distance=score))
            row = identify(v, identity, trial_kind, gallery, config, path.name)
            row['link_evaluation_enabled'] = args.backend is not None
            if args.backend and row['status'] == 'green':
                row.update(check_link(args.backend, row['predicted_id'], identity, expected_map.get(identity)))
            rows.append(row)
        window = config['frame_window']
        # Non-overlapping windows. A bad frame makes its window an acquisition
        # failure; never delete it then join unrelated moments into a window.
        for offset in range(0, len(extracted)-window+1, window):
            chunk = extracted[offset:offset+window]
            v = aggregate([item[0] for item in chunk]) if all(item[0] is not None for item in chunk) else None
            row = identify(v, identity, trial_kind, gallery, config, f'{offset+1}..{offset+window}')
            row['link_evaluation_enabled'] = args.backend is not None
            if args.backend and row['status']=='green':
                row.update(check_link(args.backend, row['predicted_id'], identity, expected_map.get(identity)))
            grouped.append(row)
    metrics, roc = pair_metrics(genuine, impostor, config['t_match'])
    metrics.insert(0, Metric('tau', config['t_match'], 'cosine distance', status='CONFIGURED', note='not calibrated by this evaluation'))
    metrics += identification_metrics(rows) + identification_metrics(grouped, 'aggregated_')
    metrics += [rate('FTE_offline', sum(not r['success'] for r in enrollment), len(enrollment),
                     'one identity directory = one enrollment trial; dataset template-building only'),
                Metric('FTC', note='requires live camera sessions'), Metric('FTA', note='requires live acquisition sessions'),
                Metric('FTE', note='full registration incl. persistence not measured; FTE_offline is separate'),
                Metric('T_capture', unit='ms', note='file decode is not camera capture'),
                Metric('T_system', unit='ms', note='offline images are not end-to-end authentication'),
                Metric('Q', unit='sessions/s', note='requires live session observation window')]
    probes = [r for r in raw if r['role']=='probe']
    metrics += [rate('offline_unusable_image_rate', sum(not r['usable'] for r in probes), len(probes),
                     'includes unreadable files, face-count and strict quality failures; not FTC/FTA')]
    for name, key, source in [('T_extraction','extraction_ms',raw), ('T_analysis','analysis_ms',probes),
                              ('T_offline_image','offline_image_ms',probes), ('T_matching','matching_ms',rows),
                              ('T_decision','decision_ms',rows)]:
        selected = probes if name=='T_extraction' else source
        metrics += latency_metrics(name, [r[key] for r in selected if r.get(key) is not None],
                                   'offline Python benchmark; not server/API latency')
    finish(args.out, metrics, dict(mode='images', config=config, gallery_source=args.gallery,
           gallery_identities=len(gallery_ids), gallery_templates=len(gallery),
           model_load_ms=extractor.model_load_ms, enroll_min=args.enroll_min,
           source_revision=args.revision, matching_policy='backend template-level d1/d2; strict quality',
           db_sha256=sha256(args.backend) if args.backend else None,
           model_hashes={p.name:sha256(p) for p in (STREAMLIT/'models').glob('*') if p.is_file()}),
           {'frames.csv':raw, 'enrollment.csv':enrollment, 'identification.csv':rows,
            'identification_aggregated.csv':grouped, 'pairs.csv':pair_rows, 'roc.csv':roc,
            'dataset_manifest.csv':manifest})


def reconcile(args: argparse.Namespace) -> None:
    """Recompute stored CSV means/counts. Do not treat old summaries as truth."""
    prepare_output(args.out)
    evidence, metrics = [], []
    with (args.results/'probe_results_single_frame.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    for name, key in [('legacy_embedding','onnx_embed_ms'), ('legacy_offline_image','full_frame_ms')]:
        values = [float(r[key]) for r in rows if r.get(key) not in ('', None) and float(r[key]) > 0]
        metrics += latency_metrics(name, values, 'recomputed from stored per-image CSV; historical run, not rerun')
    for label, key, expected in [('legacy_TAR','accepted','True'), ('legacy_no_face','face_detected','False')]:
        metrics.append(rate(label, sum(r[key]==expected for r in rows), len(rows)))
    for filename, column, name in [('probe_results_5frame_aggregated.csv','accepted','legacy_aggregated_TAR'),
                                    ('unknown_impostor_far_test.csv','false_accepted','legacy_unknown_accept_rate')]:
        path = args.results/filename
        if path.exists():
            with path.open(encoding='utf-8-sig', newline='') as handle:
                other = list(csv.DictReader(handle))
            metrics.append(rate(name, sum(r[column]=='True' for r in other), len(other), 'legacy experimental protocol retained'))
    summary = args.results/'summary_metrics.csv'
    if summary.exists():
        with summary.open(encoding='utf-8-sig', newline='') as handle:
            previous = {r['metric']:r['value'] for r in csv.DictReader(handle)}
        for old_key, new_key in [('ONNX Embedding Latency (Mean)','legacy_embedding_mean'),
                                  ('Full Pipeline Latency (Mean)','legacy_offline_image_mean')]:
            current = next(m.value for m in metrics if m.metric==new_key)
            old = float(previous[old_key]) if old_key in previous else None
            evidence.append(dict(source='summary_metrics.csv', metric=new_key, previous_value=old,
                                 recomputed_value=current, within_rounding=old is not None and current is not None and abs(old-current)<=0.011))
    if args.report:
        import re
        text = args.report.read_text(encoding='utf-8-sig')
        for metric, pattern in [('legacy_embedding_mean',r'ONNX embedding\s*:\s*mean\s*([0-9.]+)\s*ms'),
                                ('legacy_offline_image_mean',r'Full frame cost\s*:\s*mean\s*([0-9.]+)\s*ms')]:
            for match in re.finditer(pattern,text):
                old = float(match.group(1)); current = next(m.value for m in metrics if m.metric==metric)
                evidence.append(dict(source=args.report.name, metric=metric, previous_value=old,
                                     recomputed_value=current, within_rounding=current is not None and abs(old-current)<=0.11))
    finish(args.out, metrics, dict(mode='reconcile',source_revision=args.revision,
           source_hashes={p.name:sha256(p) for p in args.results.glob('*.csv')}), {'discrepancies.csv':evidence})


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    from stored_scores import run_scores
    scores = sub.add_parser('scores', help='FMR/FNMR/EER on stored nearest-score CSV/XLSX; no camera/model needed')
    inputs = scores.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--results', type=Path, help='directory containing detailed probe CSVs, not summary only')
    inputs.add_argument('--xlsx', type=Path, help='EMR_Evaluation_Results.xlsx; requires openpyxl')
    scores.add_argument('--mode', choices=['single','aggregated','both'], default='both')
    scores.add_argument('--tau', type=float, default=0.35)
    scores.set_defaults(func=run_scores)
    image = sub.add_parser('images', help='real images; requires existing model dependencies')
    image.add_argument('--dataset', type=Path, required=True)
    image.add_argument('--backend', type=Path)
    image.add_argument('--gallery', choices=['dataset','database'], default='dataset')
    image.add_argument('--enroll-min', type=int, default=5)
    image.add_argument('--expected-records', type=Path, help='JSON {patient_id: [expected_record_ids]} from independent ground truth')
    image.set_defaults(func=run_images)
    rec = sub.add_parser('reconcile', help='audit historical CSV against raw rows')
    rec.add_argument('--results', type=Path, default=Path('evaluation_results'))
    rec.add_argument('--report', type=Path)
    rec.set_defaults(func=reconcile)
    for item in (image, rec, scores):
        item.add_argument('--out', type=Path, required=True)
        item.add_argument('--revision', default='unspecified', help='git revision evaluated')
    return p


def main() -> None:
    args = parser().parse_args()
    if getattr(args,'enroll_min',1) < 1:
        raise SystemExit('--enroll-min must be >=1')
    try:
        args.func(args)
    except (ValueError, sqlite3.Error, OSError) as exc:
        raise SystemExit(f'Evaluation stopped: {exc}') from exc


if __name__ == '__main__':
    main()
