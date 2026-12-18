"""Public-safe research fixtures; no mail, checkpoints, service calls or inference."""
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src/models"))
sys.path.insert(0,str(ROOT/"benchmark_next"))

class Experiment43(unittest.TestCase):
    def test_public_confusions_and_seed_means(self):
        d=json.loads((ROOT/"benchmark_next/exp43_diagnostic_aggregates.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(set(d),{"arms","paired_effects","per_seed","scope"})
        ix={}
        for row in d["per_seed"]:
            tn,fp,fn,tp=[row[k] for k in ("tn","fp","fn","tp")]
            self.assertEqual((tn+fp,fn+tp),(41,35))
            self.assertAlmostEqual(row["f1"],2*tp/(2*tp+fp+fn))
            self.assertAlmostEqual(row["precision"],tp/(tp+fp))
            self.assertAlmostEqual(row["recall"],tp/(tp+fn))
            self.assertAlmostEqual(row["fpr"],fp/(tn+fp))
            ix[row["arm"],row["seed"]]=row
        self.assertEqual(len(ix),12)
        for arm,stats in d["arms"].items():
            self.assertEqual({s for model,s in ix if model==arm},{42,123,2026})
            for m in ("f1","precision","recall","fpr"):
                obs=[ix[arm,s][m] for s in (42,123,2026)]
                self.assertAlmostEqual(stats[m]["mean"],statistics.mean(obs))
                self.assertAlmostEqual(stats[m]["sample_sd"],statistics.stdev(obs))

class OfflineFixtureTests(unittest.TestCase):
    def test_frozen_prompt(self):
        from llm_detector import LLMConfig,LLMDetector,parse_output
        cfg_file=ROOT/"configs/llm_config_v1.json"
        cfg=LLMConfig.load(cfg_file)
        d=LLMDetector(cfg,root=ROOT)
        self.assertEqual(d.prompt_sha256,hashlib.sha256((ROOT/"configs/llm_prompt_v1.txt").read_bytes()).hexdigest())
        self.assertEqual(parse_output('{"label":"LEGITIMATE"}'),("LEGITIMATE","strict"))
        self.assertEqual(parse_output("unstructured"),(None,"invalid"))
    def test_inert_url_behavior(self):
        from url_features import message_features
        from run_common import validate_inert
        neutral="Schedule: https://calendar.invalid/agenda"
        validate_inert(neutral)
        self.assertEqual(message_features(neutral)[1],1)
        v,n=message_features("Schedule without a link.")
        self.assertEqual(n,0)
        self.assertTrue(all(a==0 for a in v))
    def test_spanish_aggregate_diagnostics(self):
        import run_spanish_mixed as m
        self.assertAlmostEqual(m.wilson(0,60)[0],0)
        self.assertLess(m.wilson(0,60)[1],.07)
        self.assertIsNone(m.wilson(0,0))
        prep=json.loads((ROOT/"benchmark_next/spanish_mixed_preparation_aggregates.json").read_text(encoding="utf-8"))
        self.assertEqual(prep["selected_by_label"],{"0":60,"1":60})
        self.assertFalse(prep["inference_run"])

if __name__=="__main__":
    unittest.main()
