"""Logic tests only; fixtures are not measurements of the face model."""
import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path

from stored_scores import csv_table, extract_scores, run_scores, score_analysis


class StoredScoreTests(unittest.TestCase):
    def test_threshold_counts_and_inclusive_boundary(self):
        rows=[dict(own_d1=.1,own_d2_impostor=.35),dict(own_d1=.4,own_d2_impostor=.8)]
        values={m.metric:m for m in score_analysis(rows,.35,'single')[0]}
        self.assertEqual(values['single_FMR_selected_scores'].value,50)
        self.assertEqual(values['single_FNMR_selected_scores'].value,50)
        self.assertEqual(values['single_FMR_selected_scores'].numerator,1)

    def test_no_face_is_excluded_not_a_false_nonmatch(self):
        g,i,detail=extract_scores([dict(own_d1=None,own_d2_impostor=None,face_detected=False),
                                  dict(own_d1=.1,own_d2_impostor=.9,face_detected=True)],.35)
        self.assertEqual(len(g),1)
        self.assertFalse(detail[0]['included'])
        self.assertEqual(i,[.9])

    def test_invalid_score_is_not_silently_dropped(self):
        for value in ['garbage','NaN','inf',True,-1,3]:
            with self.assertRaises(ValueError):
                extract_scores([dict(own_d1=value,own_d2_impostor=.8)],.35)

    def test_contradictory_face_flag_fails(self):
        with self.assertRaises(ValueError):
            extract_scores([dict(own_d1=.1,own_d2_impostor=.8,face_detected='False')],.35)

    def test_empty_scores_are_not_zero_error(self):
        values={m.metric:m for m in score_analysis([dict(own_d1='',own_d2_impostor='')],.35,'s')[0]}
        self.assertIsNone(values['s_FMR_selected_scores'].value)
        self.assertIsNone(values['s_EER_selected_scores'].value)
        self.assertEqual(values['s_rows_excluded'].value,1)

    def test_eer_discrete_gap_is_exposed(self):
        # Three paired rows supply equally sized score sets. This case still
        # need not contain an exact crossing at an achievable threshold.
        rows=[dict(own_d1=g,own_d2_impostor=i) for g,i in zip([.1,.1,.1],[.1,.2,.3])]
        values={m.metric:m for m in score_analysis(rows,.35,'s')[0]}
        self.assertGreater(values['s_EER_point_gap'].value,0)
        self.assertIn('discrete estimate',values['s_EER_selected_scores'].note)

    def test_summary_table_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'summary.csv'; path.write_text('metric,value\nTAR,95\n')
            with self.assertRaises(ValueError): csv_table(path)

    def test_csv_command_exports_reproducible_report(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            source=root/'probe_results_single_frame.csv'
            source.write_text('identity_id,own_d1,own_d2_impostor\nP1,0.1,0.8\nP2,0.2,0.9\n')
            args=argparse.Namespace(tau=.35,mode='single',xlsx=None,results=root,out=root/'output',revision='test')
            run_scores(args)
            self.assertTrue((args.out/'REPORT_FMR_FNMR_EER.md').is_file())
            self.assertTrue((args.out/'single_frame_roc.csv').is_file())
            meta=json.loads((args.out/'run.json').read_text())
            self.assertEqual(meta['mode'],'stored_scores')
            self.assertIn(source.name,meta['source_hashes'])
            with (args.out/'metrics.csv').open(encoding='utf-8-sig') as f:
                metrics={r['metric']:r for r in csv.DictReader(f)}
            self.assertEqual(metrics['single_frame_FMR_selected_scores']['value'],'0.0')

    def test_nonfinite_threshold_rejected(self):
        args=argparse.Namespace(tau=float('nan'))
        with self.assertRaises(ValueError): run_scores(args)


if __name__=='__main__':
    unittest.main()
