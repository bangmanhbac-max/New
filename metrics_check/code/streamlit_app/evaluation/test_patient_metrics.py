"""Deterministic arithmetic/contract tests; these are NOT model accuracy data."""
import argparse
import csv
import json
import sqlite3
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import patient_metrics as m
import patient_live as live


def basis(index):
    v = np.zeros(512); v[index] = 1
    return v


class MetricTests(unittest.TestCase):
    def test_pair_rates_known_counts(self):
        result, _ = m.pair_metrics([.1,.2,.4,.6], [.2,.5,.7,.8], .35)
        self.assertEqual(result[0].value,25)
        self.assertEqual(result[1].value,50)
        self.assertEqual(result[0].denominator,4)

    def test_threshold_ties_are_inclusive(self):
        result,_=m.pair_metrics([.35],[.35],.35)
        self.assertEqual(result[0].value,100)
        self.assertEqual(result[1].value,0)

    def test_eer_perfect_separation(self):
        result,roc=m.pair_metrics([.1,.2],[.8,.9],.35)
        self.assertEqual(next(x.value for x in result if x.metric=='EER'),0)
        self.assertEqual(roc[0]['FNMR_percent'],100)
        self.assertEqual(roc[-1]['FMR_percent'],100)

    def test_eer_nonzero_overlap(self):
        result,_=m.pair_metrics([.1,.7],[.2,.8],.35)
        self.assertEqual(next(x.value for x in result if x.metric=='EER'),50)

    def test_missing_class_not_zero(self):
        result,roc=m.pair_metrics([.1],[],.35)
        self.assertIsNone(result[0].value)
        self.assertIsNone(result[2].value)
        self.assertEqual(roc,[])

    def test_invalid_vector_rejected(self):
        for v in [np.zeros(512),np.ones(511),np.full(512,np.nan)]:
            with self.assertRaises(ValueError): m.vector(v)

    def test_backend_same_identity_runner_up_trap_is_preserved(self):
        a=basis(0)
        ranked=m.rank(a,[('P1',a),('P1',a),('P2',basis(1))])
        self.assertEqual(m.decide(ranked,m.DEFAULTS),'red')
        self.assertEqual(ranked[1][1],'P1')

    def test_backend_single_template_cannot_be_green(self):
        self.assertEqual(m.decide([(0.,'P1')],m.DEFAULTS),'red')

    def test_backend_decision_boundaries(self):
        self.assertEqual(m.decide([(.35,'P1'),(.45,'P2')],m.DEFAULTS),'green')
        self.assertEqual(m.decide([(.51,'P1'),(.9,'P2')],m.DEFAULTS),'gray')
        self.assertEqual(m.decide([],m.DEFAULTS),'gray')

    def test_wrong_identity_counts_as_fnir(self):
        row=m.identify(basis(0),'P1','known',[('P2',basis(0)),('P1',basis(1))],m.DEFAULTS,'probe')
        result=m.identification_metrics([row])
        self.assertEqual(result[0].value,100)
        self.assertEqual(row['status'],'green')

    def test_acquisition_failures_not_in_matcher_denominator(self):
        rows=[m.identify(None,'P1','known',[],m.DEFAULTS,'no_face'),
              m.identify(None,'U1','unknown',[],m.DEFAULTS,'no_face')]
        result=m.identification_metrics(rows)
        self.assertIsNone(result[0].value)
        self.assertIsNone(result[1].value)
        self.assertEqual(result[2].value,100)

    def test_verify_actual_patient_and_foreign_record(self):
        patient={'id':'P1','medicalRecords':[{'id':'R1','patientId':'P2'}]}
        self.assertFalse(live.verify_record(patient,'P1',None)['link_ok'])
        patient['medicalRecords'][0]['patientId']='P1'
        self.assertTrue(live.verify_record(patient,'P1',['R1'])['link_ok'])
        self.assertFalse(live.verify_record(patient,'P1',['R2'])['link_ok'])
        self.assertFalse(live.verify_record(patient,'P2',None)['link_ok'])

    def test_empty_emr_does_not_count_as_opened_record(self):
        result=live.verify_record({'id':'P1','medicalRecords':[]},'P1',[])
        self.assertTrue(result['link_ok'])
        self.assertFalse(result['emr_present'])

    def test_live_failure_rates(self):
        rows=[dict(kind='enroll',frames_captured=0,acquired=False,enrolled=False),
              dict(kind='enroll',frames_captured=4,acquired=False,enrolled=False),
              dict(kind='enroll',frames_captured=5,acquired=True,enrolled=True)]
        result={x.metric:x for x in live.summarize_sessions(rows,0)}
        self.assertAlmostEqual(result['FTC'].value,100/3)
        self.assertEqual(result['FTA'].value,50)
        self.assertAlmostEqual(result['FTE'].value,200/3)
        self.assertIsNone(result['Q'].value)

    def test_api_failure_is_not_fnir(self):
        rows=[dict(kind='known',expected_id='P1',status='api_error',correct=False,
                   frames_captured=5,acquired=True,http_status=500)]
        result={x.metric:x for x in live.summarize_sessions(rows,10)}
        self.assertIsNone(result['FNIR'].value)
        self.assertEqual(result['API_error_rate'].value,100)

    def test_plan_requires_explicit_enrollment_flag(self):
        with self.assertRaises(ValueError):
            live.validate_plan([dict(kind='enroll',patient={})],False)

    def test_live_api_path_and_record_link_end_to_end(self):
        class Camera:
            def read(self): return True, np.zeros((2,2,3),dtype=np.uint8)
            def release(self): pass
        class CV:
            def VideoCapture(self,_): return Camera()
            def imshow(self,*_): pass
            def waitKey(self,_): return 0
            def destroyAllWindows(self): pass
        class Extractor:
            model_load_ms=5
            cv2=CV()
            def __init__(self,*_,**__): pass
            def frame(self,frame,label):
                return basis(0),dict(sample=label,read_ok=True,usable=True,reason='',
                    analysis_ms=0.01,extraction_ms=0.01,liveness_ms=0.01,live_score=.99,quality_score=.9)
        class Gate:
            def __init__(self,threshold,size): self.size=size; self.n=0
            def push(self,_): self.n+=1
            @property
            def ready(self): return self.n>=self.size
            def verdict(self): return types.SimpleNamespace(verdict='live')
        calls=[]
        def api(base,path,token,payload=None):
            calls.append((path,payload))
            if path=='/api/auth/me': return 200,{},1
            if path=='/api/config/recognition': return 200,dict(data=dict(m.DEFAULTS)),1
            if path=='/api/patients/P1':
                return 200,dict(id='P1',embeddings=[{'id':'E1'}],medicalRecords=[dict(id='R1',patientId='P1')]),1
            if path=='/api/staff/scan':
                return 200,dict(status='green',patientId='P1',processingTimeMs=4,matchingTimeMs=2,decisionTimeMs=1),1
            raise AssertionError(path)
        with tempfile.TemporaryDirectory() as root:
            root=Path(root); plan=root/'plan.json'
            plan.write_text(json.dumps([dict(kind='known',expected_id='P1',expected_record_ids=['R1'])]))
            args=argparse.Namespace(plan=plan,allow_enroll=False,token_env='METRIC_TEST_TOKEN',
                api_url='http://localhost:3000',out=root/'out',camera=0,scan_interval=12.1,
                enroll_min=5,deadline=1,revision='fixture')
            with patch.object(live,'Extractor',Extractor), patch.object(live,'request_json',api), \
                    patch.dict(live.os.environ,{'METRIC_TEST_TOKEN':'fixture-only'}), \
                    patch.dict(live.sys.modules,{'liveness_fas':types.SimpleNamespace(SilentLivenessGate=Gate)}), \
                    patch('builtins.input',return_value=''):
                live.run(args)
            with (args.out/'sessions.csv').open(encoding='utf-8-sig') as f:
                row=next(csv.DictReader(f))
            self.assertEqual(row['correct'],'True')
            self.assertEqual(row['link_ok'],'True')
            self.assertEqual(row['matching_ms'],'2')
            self.assertEqual(row['frames_captured'],'5')
            scan=next(payload for path,payload in calls if path=='/api/staff/scan')
            self.assertTrue(scan['livenessPassed'])
            self.assertEqual(len(live.base64.b64decode(scan['embedding'])),2048)
            self.assertNotIn('fixture-only',(args.out/'run.json').read_text())

    def test_output_refuses_overwriting_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root); (path/'metrics.csv').write_text('evidence')
            with self.assertRaises(ValueError): m.prepare_output(path)

    def test_database_link_reads_predicted_id(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'emr.db'
            with sqlite3.connect(path) as db:
                db.executescript("CREATE TABLE patients(id TEXT,status TEXT); CREATE TABLE medical_records(id TEXT,patient_id TEXT); INSERT INTO patients VALUES('P1','active'),('P2','active'); INSERT INTO medical_records VALUES('R1','P1'),('R2','P2');")
            self.assertTrue(m.check_link(path,'P1','P1',['R1'])['link_ok'])
            self.assertFalse(m.check_link(path,'P2','P1',['R1'])['link_ok'])
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM medical_records').fetchone()[0],2)

    def test_reconcile_detects_markdown_discrepancy(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root); source=root/'old'; source.mkdir()
            m.write_csv(source/'probe_results_single_frame.csv',[
                dict(onnx_embed_ms=10,full_frame_ms=20,accepted='True',face_detected='True'),
                dict(onnx_embed_ms=14,full_frame_ms=30,accepted='False',face_detected='True')])
            report=root/'report.md'; report.write_text('ONNX embedding : mean 30.2 ms\nFull frame cost : mean 47.2 ms')
            args=argparse.Namespace(out=root/'out',results=source,report=report,revision='test')
            m.reconcile(args)
            with (args.out/'discrepancies.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]['recomputed_value'],'12.0')
            self.assertEqual(rows[0]['within_rounding'],'False')

    def test_image_benchmark_keeps_failed_window(self):
        """Exercise file layout -> strict rejection -> metrics/CSV without models."""
        class FakeExtractor:
            model_load_ms=0
            def __init__(self,config): pass
            def image(self,path):
                v=None if path.stem=='bad' else basis(0 if 'P1' in path.parts else 1)
                return v,dict(sample=path.name,read_ok=True,usable=v is not None,
                              analysis_ms=1,extraction_ms=2 if v is not None else None,offline_image_ms=3)
        with tempfile.TemporaryDirectory() as root:
            root=Path(root); data=root/'data'
            for identity in ('P1','P2'):
                for role,names in [('enroll',['e']),('probe',['a','b','bad','d','z'])]:
                    folder=data/'identities'/identity/role; folder.mkdir(parents=True)
                    for name in names: (folder/(name+'.jpg')).write_bytes((identity+role+name).encode())
            args=argparse.Namespace(out=root/'out',backend=None,dataset=data,gallery='dataset',
                enroll_min=1,expected_records=None,revision='test')
            with patch.object(m,'Extractor',FakeExtractor): m.run_images(args)
            with (args.out/'identification_aggregated.csv').open(encoding='utf-8-sig') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2)
            self.assertTrue(all(r['acquired']=='False' for r in rows))
            report=json.loads((args.out/'run.json').read_text())
            self.assertEqual(report['gallery_identities'],2)


if __name__=='__main__':
    unittest.main()
