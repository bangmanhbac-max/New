"""Measure camera acquisition -> actual patient API -> actual EMR lookup.

Requires an explicit trial plan and an authenticated staff token in an env var.
No pictures, face vectors, tokens or medical record contents are exported.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from patient_metrics import (Extractor, Metric, aggregate, finish, identification_metrics,
                             latency_metrics, prepare_output, rate, read_config, sha256)


def request_json(base: str, path: str, token: str, payload: dict | None = None,
                 timeout: float = 20) -> tuple[int, dict, float]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base.rstrip('/') + path, data=data,
        headers={'Authorization': f'Bearer {token}', 'Content-Type':'application/json'})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            code, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        code, raw = error.code, error.read()
    # Transport/invalid JSON errors abort the run; never turn them into a
    # biometric false reject or claim missing HTTP timing as a measured zero.
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError('expected an API JSON object')
    return code, result, (time.perf_counter()-start)*1000


def encoded(v: np.ndarray) -> str:
    return base64.b64encode(np.asarray(v, dtype='<f4').tobytes()).decode('ascii')


def verify_record(patient: dict, expected: str, expected_records: list[str] | None) -> dict:
    records = patient.get('medicalRecords')
    if not isinstance(records,list):
        return dict(link_checked=True, link_ok=False, emr_present=False,
                    record_count=0, records_checked=False)
    owns = all(isinstance(r,dict) and r.get('patientId') == expected for r in records)
    returned = {str(r.get('id')) for r in records if isinstance(r,dict)}
    return dict(link_checked=True, link_ok=patient.get('id') == expected and owns
                and (expected_records is None or returned == set(expected_records)),
                emr_present=bool(records), record_count=len(records),
                records_checked=expected_records is not None)


def summarize_sessions(rows: list[dict], observed_seconds: float) -> list[Metric]:
    # HTTP/server errors have no biometric verdict and are excluded explicitly.
    searches = [r for r in rows if r['kind'] in ('known','unknown')]
    biometric = [dict(r, acquired=r['acquired'] and r.get('http_status',200)==200)
                 for r in searches]
    captured = [r for r in rows if r['frames_captured'] > 0]
    enroll = [r for r in rows if r['kind']=='enroll']
    verdicts = [r for r in searches if r.get('http_status') == 200]
    metrics = identification_metrics(biometric)
    # Do not label service failures as end-to-end biometric failures.
    for m in metrics:
        if m.metric == 'known_end_to_end_failure':
            m.note += '; includes HTTP errors for operational end-to-end outcome'
    metrics += [rate('FTC', sum(r['frames_captured']==0 for r in rows), len(rows),
                     'session has no successfully read camera frame before deadline'),
                rate('FTA', sum(not r['acquired'] for r in captured), len(captured),
                     'conditional on capture: insufficient quality-approved embeddings before deadline'),
                rate('FTE', sum(not r.get('enrolled',False) for r in enroll), len(enroll),
                     'full enrollment workflow: capture, acquire, liveness, POST and read-back; includes API failures'),
                rate('API_error_rate', sum(r.get('http_status',200)!=200 for r in searches), len(searches)),
                Metric('Q', len(verdicts)/observed_seconds if observed_seconds>0 and searches else None,
                       'decisions/s', len(verdicts), len(searches), 'MEASURED' if searches and observed_seconds>0 else 'NOT_MEASURED',
                       'completed API decisions / observed search-only wall time; includes prompts/pacing between searches, not capacity'),
                Metric('tau', unit='cosine distance', note='see backend configuration in run.json'),
                Metric('FMR', note='run image pair benchmark; search decisions cannot produce pair FMR'),
                Metric('FNMR', note='run image pair benchmark'), Metric('EER', note='run image pair threshold sweep')]
    for name, key, source in [('T_capture','capture_ms',rows), ('T_analysis','analysis_ms',rows),
                              ('T_extraction','extraction_ms',rows), ('T_liveness','liveness_ms',rows),
                              ('T_matching','matching_ms',verdicts), ('T_decision','decision_ms',verdicts),
                              ('T_backend','backend_ms',verdicts), ('T_system','system_ms',searches),
                              ('T_patient_record','patient_record_ms',searches)]:
        # Invalid acquisition has no completed extraction/system verdict.
        selected = [r for r in source if r.get(key) is not None]
        metrics += latency_metrics(name, [r[key] for r in selected],
            'per session, all retries included; camera setup/model load excluded; see documented stage boundaries')
    return metrics


def validate_plan(plan: object, allow_enroll: bool) -> list[dict]:
    if not isinstance(plan,list) or not plan:
        raise ValueError('plan must be a nonempty JSON list')
    for trial in plan:
        if not isinstance(trial,dict) or trial.get('kind') not in ('known','unknown','enroll'):
            raise ValueError('each trial needs kind=known, unknown or enroll')
        if trial['kind'] != 'enroll' and not isinstance(trial.get('expected_id'),str):
            raise ValueError('search trials require an independently assigned expected_id')
        if 'expected_record_ids' in trial and (not isinstance(trial['expected_record_ids'],list)
                or not all(isinstance(x,str) for x in trial['expected_record_ids'])):
            raise ValueError('expected_record_ids must be a list of strings')
        if trial['kind']=='enroll':
            if not allow_enroll:
                raise ValueError('enrollment writes new test patients; pass --allow-enroll explicitly')
            patient=trial.get('patient',{})
            if not isinstance(patient,dict) or any(not patient.get(k) for k in ('fullName','dob','sex','consentTimestamp')):
                raise ValueError('enroll patient requires fullName,dob,sex,consentTimestamp')
    return plan


def run(args: argparse.Namespace) -> None:
    plan = validate_plan(json.loads(args.plan.read_text(encoding='utf-8-sig')), args.allow_enroll)
    token = os.environ.get(args.token_env)
    if not token:
        raise ValueError(f'set the staff token in environment variable {args.token_env}; do not put it in the plan')
    url = urllib.parse.urlparse(args.api_url)
    if url.scheme not in ('http','https') or not url.netloc or url.username or url.password:
        raise ValueError('API URL must be an http(s) origin without embedded credentials')
    if url.scheme != 'https' and url.hostname not in ('localhost','127.0.0.1','::1'):
        raise ValueError('use HTTPS for a remote API with a staff token')
    # Prove authentication before starting trials. No actual patient details saved.
    code, _, _ = request_json(args.api_url, '/api/auth/me', token)
    if code != 200:
        raise ValueError(f'staff authentication preflight failed: HTTP {code}')
    for trial in { (t['kind'],t.get('expected_id','')) for t in plan if t['kind']!='enroll' }:
        kind, identity = trial
        code, patient, _ = request_json(args.api_url,'/api/patients/'+urllib.parse.quote(identity,safe=''),token)
        if kind=='known' and (code!=200 or patient.get('id')!=identity or not patient.get('embeddings')):
            raise ValueError(f'known ID {identity} must be an active patient with enrolled embeddings')
        if kind=='unknown' and code!=404:
            raise ValueError(f'unknown ID {identity} must be absent (HTTP 404); observed {code}')
    code, payload, _ = request_json(args.api_url, '/api/config/recognition', token)
    if code != 200:
        raise ValueError(f'config preflight failed: HTTP {code}')
    config = read_config(None)
    config.update(payload.get('data',payload))
    for key in ('t_match','t_reject','margin','frame_window','fas_vote_frames','fas_live_threshold'):
        if not isinstance(config.get(key),(float,int)) or not np.isfinite(config[key]):
            raise ValueError(f'invalid API config: {key}')
    config['frame_window'], config['fas_vote_frames'] = int(config['frame_window']), int(config['fas_vote_frames'])
    if config['frame_window']<1 or config['fas_vote_frames']<1:
        raise ValueError('frame_window and fas_vote_frames must be positive')
    prepare_output(args.out)
    extractor = Extractor(config,liveness=True)
    cv2 = extractor.cv2
    from liveness_fas import SilentLivenessGate
    camera = cv2.VideoCapture(args.camera)
    rows, frames = [], []
    observation_start = observation_end = None
    last_scan_start = None
    try:
        for index, trial in enumerate(plan):
            code, current, _ = request_json(args.api_url, '/api/config/recognition', token)
            if code!=200 or current.get('data',current) != payload.get('data',payload):
                raise ValueError('backend configuration changed; start a fresh run with a stable configuration')
            print(f'Trial {index+1}/{len(plan)}: {trial["kind"]}; expected={trial.get("expected_id","new enrollment")}')
            input('Position the intended participant, then press Enter. ')
            if trial['kind']!='enroll' and last_scan_start is not None:
                remaining = args.scan_interval - (time.perf_counter()-last_scan_start)
                if remaining>0:
                    print(f'Waiting {remaining:.1f}s to respect the 5/minute scan limit.')
                    time.sleep(remaining)
            gate = SilentLivenessGate(threshold=config['fas_live_threshold'],size=config['fas_vote_frames'])
            needed = args.enroll_min if trial['kind']=='enroll' else config['frame_window']
            vectors, qualities = [], []
            count = 0
            read_ms = analysis_ms = extract_ms = live_ms = 0.
            start = time.perf_counter()
            if trial['kind']!='enroll' and observation_start is None:
                observation_start=start
            deadline = start + args.deadline
            while time.perf_counter()<deadline:
                tick = time.perf_counter()
                ok, frame = camera.read()
                read_ms += (time.perf_counter()-tick)*1000
                if not ok:
                    frames.append(dict(trial=index+1,read_ok=False,usable=False,reason='camera_read_failed'))
                    time.sleep(0.02)
                    continue
                count += 1
                v, detail = extractor.frame(frame, f'trial_{index+1}_frame_{count}')
                detail['trial']=index+1
                frames.append(detail)
                analysis_ms += detail['analysis_ms']
                extract_ms += detail['extraction_ms'] or 0.
                live_ms += detail['liveness_ms'] or 0.
                if v is not None:
                    vectors.append(v)
                    qualities.append(detail['quality_score'])
                    gate.push((detail['live_score'],0.,0.))
                cv2.imshow('Patient evaluation - ESC aborts run',frame)
                if cv2.waitKey(1)&0xFF == 27:
                    raise KeyboardInterrupt
                if len(vectors)>=needed and gate.ready:
                    break
            acquired = len(vectors)>=needed
            acquisition_ms=(time.perf_counter()-start)*1000
            row = dict(trial=index+1, kind=trial['kind'], expected_id=trial.get('expected_id',''),
                       frames_captured=count, usable_frames=len(vectors), acquired=acquired,
                       status='not_acquired', predicted_id='', correct=False, link_checked=False, link_ok=False,
                       link_evaluation_enabled=True,
                       capture_ms=max(0.,acquisition_ms-analysis_ms-extract_ms-live_ms),
                       camera_read_ms=read_ms, analysis_ms=analysis_ms, extraction_ms=extract_ms,
                       liveness_ms=live_ms, acquisition_ms=acquisition_ms, system_ms=None,
                       patient_record_ms=None, matching_ms=None, decision_ms=None, backend_ms=None)
            if acquired:
                liveness=gate.verdict().verdict=='live'
                row['liveness_passed']=liveness
                if trial['kind']=='enroll':
                    row['enrolled']=False
                    if liveness:
                        patient=dict(trial['patient'])
                        patient.pop('embedding',None)
                        patient['embeddings']=[dict(vector=encoded(v),quality=q) for v,q in zip(vectors[-needed:],qualities[-needed:])]
                        code,response,_=request_json(args.api_url,'/api/patients',token,patient)
                        row.update(http_status=code,status='enrollment_failed')
                        if code==201 and response.get('id'):
                            new_id=str(response['id'])
                            code,saved,_=request_json(args.api_url,'/api/patients/'+urllib.parse.quote(new_id,safe=''),token)
                            row.update(predicted_id=new_id, enrollment_persisted=code==200 and saved.get('id')==new_id,
                                       enrolled=code==200 and saved.get('id')==new_id and len(saved.get('embeddings',[]))==needed,
                                       status='enrolled' if code==200 and saved.get('id')==new_id and len(saved.get('embeddings',[]))==needed else 'readback_failed')
                    else:
                        row['status']='liveness_failed'
                else:
                    v=aggregate(vectors[-needed:])
                    last_scan_start=time.perf_counter()
                    code,response,rtt=request_json(args.api_url,'/api/staff/scan',token,
                        dict(embedding=encoded(v),livenessPassed=liveness))
                    row.update(http_status=code,status=response.get('status','api_error') if code==200 else 'api_error',
                               scan_http_ms=rtt,backend_ms=response.get('processingTimeMs'),
                               matching_ms=response.get('matchingTimeMs'),decision_ms=response.get('decisionTimeMs'),
                               predicted_id=str(response.get('patientId','')) if code==200 and response.get('status')=='green' else '')
                    row['system_ms']=(time.perf_counter()-start)*1000
                    row['correct']=trial['kind']=='known' and row['status']=='green' and row['predicted_id']==trial['expected_id']
                    if row['status']=='green':
                        code,patient,rtt=request_json(args.api_url,'/api/patients/'+urllib.parse.quote(row['predicted_id'],safe=''),token)
                        row.update(link_http_status=code,record_http_ms=rtt)
                        row.update(verify_record(patient,trial['expected_id'],trial.get('expected_record_ids')))
                        if code!=200:
                            row.update(link_ok=False,emr_present=False)
                        row['patient_record_ms']=(time.perf_counter()-start)*1000
            row['session_wall_ms']=(time.perf_counter()-start)*1000
            rows.append(row)
            # Checkpoint after every session, without saving patient payloads.
            from patient_metrics import write_csv
            write_csv(args.out/'sessions.csv',rows)
            write_csv(args.out/'frames.csv',frames)
            if trial['kind']!='enroll':
                observation_end=time.perf_counter()
            print(f'  {row["status"]}; correct={row["correct"]}; link_ok={row["link_ok"]}')
            if row.get('http_status') in (401,403,429):
                raise ValueError(f'HTTP {row["http_status"]}; stop and resolve auth/rate-limit before continuing; partial session evidence saved')
    finally:
        camera.release()
        cv2.destroyAllWindows()
    # Enroll/search mixing makes the observed throughput window ambiguous.
    elapsed=(observation_end-observation_start) if observation_start is not None and observation_end is not None else 0.
    metrics=summarize_sessions(rows,elapsed)
    if any(r['kind']=='enroll' for r in rows) and any(r['kind']!='enroll' for r in rows):
        for m in metrics:
            if m.metric=='Q':
                m.value=None; m.status='NOT_MEASURED'; m.note='run a search-only plan to measure throughput'
    next(m for m in metrics if m.metric=='tau').value=config['t_match']
    next(m for m in metrics if m.metric=='tau').status='CONFIGURED'
    finish(args.out,metrics,dict(mode='live',config=config,plan_sha256=sha256(args.plan),
           source_revision=args.revision,model_load_ms=extractor.model_load_ms,camera=args.camera,
           runner_sha256=sha256(Path(__file__)),
           model_hashes={p.name:sha256(p) for p in (Path(__file__).resolve().parents[1]/'models').glob('*') if p.is_file()},
           observed_seconds=elapsed,deadline_seconds=args.deadline,scan_interval=args.scan_interval,
           emr_verification='actual API patient ID + record ownership; optional independent expected record set'),
           {'sessions.csv':rows,'frames.csv':frames})


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--api-url',default='http://localhost:3000')
    p.add_argument('--token-env',default='EMR_STAFF_TOKEN')
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--deadline',type=float,default=15.)
    p.add_argument('--scan-interval',type=float,default=12.1)
    p.add_argument('--enroll-min',type=int,default=5)
    p.add_argument('--allow-enroll',action='store_true',help='explicitly permit creating new test patients through POST /api/patients')
    p.add_argument('--revision',default='unspecified')
    args=p.parse_args()
    if args.deadline<=0 or args.scan_interval<12.1 or args.enroll_min<1:
        p.error('deadline>0, enroll-min>=1, scan-interval>=12.1 required')
    try:
        run(args)
    except (ValueError,OSError,urllib.error.URLError) as exc:
        raise SystemExit(f'Live evaluation stopped: {exc}') from exc
    except KeyboardInterrupt:
        raise SystemExit('Evaluation aborted. Completed sessions remain in the output folder.')


if __name__=='__main__':
    main()
