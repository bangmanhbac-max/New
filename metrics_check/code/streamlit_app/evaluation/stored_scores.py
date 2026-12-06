"""Threshold errors on stored nearest scores, not full-system or all-pair errors."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from patient_metrics import Metric, finish, pair_metrics, prepare_output, sha256

TABLES = {
    'single': ('probe_results_single_frame.csv', 'Single-Frame Probes', 'single_frame'),
    'aggregated': ('probe_results_5frame_aggregated.csv', '5-Frame Windows', 'aggregated_5frame'),
}


def csv_table(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {'own_d1','own_d2_impostor'} <= set(reader.fieldnames):
            raise ValueError(f'{path.name}: requires own_d1 and own_d2_impostor; summary CSV is insufficient')
        return list(reader)


def workbook_tables(path, modes):
    try:
        import openpyxl
    except ImportError as exc:
        raise ValueError('XLSX requires openpyxl; install with project Python -m pip install openpyxl, or use CSV --results') from exc
    with path.open('rb') as handle:
        book = openpyxl.load_workbook(handle, data_only=True, read_only=True)
        try:
            result = {}
            for mode in modes:
                name = TABLES[mode][1]
                if name not in book.sheetnames:
                    raise ValueError(f'workbook missing sheet: {name}')
                rows = iter(book[name].values)
                header = next(rows, ())
                if not {'own_d1','own_d2_impostor'} <= set(header):
                    raise ValueError(f'{name}: missing own_d1/own_d2_impostor headers')
                result[mode] = [dict(zip(header,row)) for row in rows if any(v is not None for v in row)]
            return result
        finally:
            book.close()


def numeric(value, name, row):
    if value is None or isinstance(value,str) and not value.strip():
        return None
    if isinstance(value,bool):
        raise ValueError(f'row {row}: {name} is boolean, not a distance')
    try:
        number = float(value)
    except (ValueError,TypeError) as exc:
        raise ValueError(f'row {row}: invalid {name}={value!r}') from exc
    if not math.isfinite(number) or not 0 <= number <= 2:
        raise ValueError(f'row {row}: {name} must be finite in [0,2]')
    return number


def extract_scores(rows, tau):
    genuine, impostor, details = [], [], []
    for index, row in enumerate(rows, start=2):
        g = numeric(row.get('own_d1'), 'own_d1', index)
        i = numeric(row.get('own_d2_impostor'), 'own_d2_impostor', index)
        valid = g is not None and i is not None
        face = row.get('face_detected')
        if valid and (face is False or isinstance(face,str) and face.strip().lower()=='false'):
            raise ValueError(f'row {index}: face_detected=false contradicts numeric scores')
        details.append(dict(source_row=index,identity_id=row.get('identity_id',''),
            sample=row.get('image',row.get('window_index','')),included=valid,
            genuine_distance=g,closest_impostor_distance=i,
            genuine_nonmatch=g>tau if valid else None,
            impostor_match=i<=tau if valid else None,
            exclusion='' if valid else 'missing score; excluded, not counted as matcher error'))
        if valid:
            genuine.append(g); impostor.append(i)
    return genuine, impostor, details


def score_analysis(rows, tau, prefix):
    genuine, impostor, detail = extract_scores(rows, tau)
    metrics, roc = pair_metrics(genuine, impostor, tau)
    for metric in metrics:
        original = metric.metric
        metric.metric = prefix+'_'+original+('_selected_scores' if original in ('FMR','FNMR','EER') else '')
        metric.note = 'Nearest scores ONLY; no margin/liveness; NOT all-pair or full-system error. '+metric.note
    metrics += [Metric(prefix+'_rows_total',len(rows),'rows',status='COUNTED'),
                Metric(prefix+'_score_pairs_used',len(genuine),'score pairs',status='COUNTED'),
                Metric(prefix+'_rows_excluded',len(rows)-len(genuine),'rows',status='COUNTED'),
                Metric(prefix+'_tau_operating',tau,'cosine distance',status='CONFIGURED',note='accept distance <= tau; app threshold unchanged')]
    if roc:
        point = min(roc,key=lambda r:abs(r['FMR_percent']-r['FNMR_percent']))
        gap = abs(point['FMR_percent']-point['FNMR_percent'])
        if gap < 1e-10:
            gap = 0.0  # Floating point roundoff, in percentage points.
        metrics += [Metric(prefix+'_FMR_at_EER_point',point['FMR_percent'],'%',status='MEASURED'),
                    Metric(prefix+'_FNMR_at_EER_point',point['FNMR_percent'],'%',status='MEASURED'),
                    Metric(prefix+'_EER_point_gap',gap,
                           'percentage points',status='MEASURED',note='gap <1e-10 ppt rounded to zero; otherwise EER is a discrete estimate')]
    return metrics, roc, detail


def run_scores(args):
    if not math.isfinite(args.tau) or not 0 <= args.tau <= 2:
        raise ValueError('--tau must be finite and in [0,2]')
    modes = ['single','aggregated'] if args.mode=='both' else [args.mode]
    hashes = {}
    if args.xlsx is not None:
        data = workbook_tables(args.xlsx,modes)
        hashes[args.xlsx.name] = sha256(args.xlsx)
        source = 'xlsx'
    else:
        data = {}
        for mode in modes:
            path = args.results/TABLES[mode][0]
            data[mode] = csv_table(path)
            hashes[path.name] = sha256(path)
        source = 'csv'
    all_metrics, tables = [], {}
    for mode in modes:
        prefix = TABLES[mode][2]
        metrics,roc,detail = score_analysis(data[mode],args.tau,prefix)
        all_metrics.extend(metrics)
        tables[prefix+'_roc.csv'] = roc
        tables[prefix+'_scores.csv'] = detail
    prepare_output(args.out)
    metadata = dict(mode='stored_scores',input_type=source,source_hashes=hashes,
        tau=args.tau,modes=modes,source_revision=args.revision,runner_sha256=sha256(Path(__file__)),
        protocol='nearest genuine vs nearest other-identity distance per saved probe/window',
        acceptance_rule='distance <= tau; sweep every distinct stored score',
        eer_method='mean FMR/FNMR at discrete ROC point minimizing absolute difference',
        not_measured=['all probe-template pair rates','margin/liveness decisions','end-to-end identification','EMR linking'],
        caution='Existing evidence reanalysis; no model/camera rerun; aggregated windows may overlap')
    finish(args.out,all_metrics,metadata,tables)
    lines = ['# FMR, FNMR, EER trên điểm khoảng cách đã lưu','',
        '**Phạm vi:** điểm chính chủ gần nhất và khác người gần nhất; chỉ xét ngưỡng.',
        'Không phải tỷ lệ lỗi toàn hệ thống hoặc toàn bộ cặp probe-template.','',
        f'Ngưỡng đang phân tích: **{args.tau}**. Chấp nhận nếu distance <= tau.','',
        '| Chỉ số | Giá trị | Đơn vị | Tử số/mẫu số |','|---|---:|---|---|']
    for metric in all_metrics:
        value = f'{metric.value:.8g}' if metric.value is not None else metric.status
        fraction = f'{metric.numerator}/{metric.denominator}' if metric.numerator is not None else ''
        lines.append(f'| {metric.metric} | {value} | {metric.unit} | {fraction} |')
    lines += ['', '## Cách đọc','',
        '- FMR_selected_scores: điểm khác người <= ngưỡng / điểm khác người hợp lệ.',
        '- FNMR_selected_scores: điểm chính chủ > ngưỡng / điểm chính chủ hợp lệ.',
        '- EER_selected_scores: trung bình hai tỷ lệ tại điểm quét có chênh lệch nhỏ nhất; xem EER_point_gap.',
        '- tau_EER mô tả tập thử; không tự thay ngưỡng ứng dụng hoặc hiệu chỉnh trên tập test.',
        '- Loại hàng thiếu một trong hai điểm khỏi mẫu số; xem scores.csv và rows_excluded.',
        '- Đây là điểm nhỏ nhất qua nhiều template; không phải tất cả các cặp, các mẫu có thể tương quan.',
        '- Không đồng nhất 0 nhận nhầm danh tính với FMR_selected_scores=0%.',
        '- Không lấy 1-TAR làm FNMR vì TAR cũ còn chịu margin và lỗi thu nhận.',
        '- Không chạy model/camera mới; không suy từng điểm từ biểu đồ hoặc bảng summary.','']
    (args.out/'REPORT_FMR_FNMR_EER.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Read REPORT_FMR_FNMR_EER.md before using these values in a report.')
