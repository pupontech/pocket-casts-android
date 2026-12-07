import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent.parent))

from scripts.ad_classifier.schema import ManifestError, validate_jsonl, validate_record
from scripts.ad_classifier.utterances import group_utterances
from scripts.ad_classifier.splitter import split_corpus
from scripts.ad_classifier.metrics import evaluate
from scripts.ad_classifier.linear_model import train, export_package, LinearAdModel

FIXTURE = ROOT / "testdata" / "synthetic_corpus.jsonl"

class PipelineTests(unittest.TestCase):
    def setUp(self): self.records = validate_jsonl(FIXTURE)

    def test_manifest_rejects_bad_interval_and_label(self):
        row=json.loads(json.dumps(self.records[0])); row["segments"][0]["end_ms"]=row["segments"][0]["start_ms"]
        with self.assertRaises(ManifestError): validate_record(row)
        row=json.loads(json.dumps(self.records[0])); row["annotations"][0]["label"]="maybe"
        with self.assertRaises(ManifestError): validate_record(row)

    def test_utterance_pause_and_sentence_grouping(self):
        segments=[{"start_ms":0,"end_ms":1000,"text":"Hello."},{"start_ms":1500,"end_ms":2500,"text":"Still together"},
                  {"start_ms":3000,"end_ms":4000,"text":"After pause"},{"start_ms":7000,"end_ms":8000,"text":"Next"}]
        utterances=group_utterances(segments,[[4000,7000]])
        self.assertEqual([(u.start_ms,u.end_ms) for u in utterances],[(0,4000),(7000,8000)])

    def test_connected_component_split_isolation(self):
        records=json.loads(json.dumps(self.records))
        records[1]["show_id"]=records[0]["show_id"]
        splits=split_corpus(records)
        self.assertEqual(splits["assignments"][records[0]["episode_id"]],splits["assignments"][records[1]["episode_id"]])

    def test_metrics_and_baseline_shape(self):
        prediction={"synthetic-ep-1":[{"start_ms":1300,"end_ms":4000}]}
        baseline={"synthetic-ep-1":{"episode_id":"synthetic-ep-1","audio_sha256":self.records[0]["audio_sha256"],"intervals":[{"start_ms":1300,"end_ms":4000}]}}
        result=evaluate(self.records,prediction,baseline)
        self.assertGreater(result["ad_second_recall"],0)
        self.assertEqual(result["false_skipped_ms_on_ad_free_episodes"],0)
        self.assertIn("paired_per_show",result)
        self.assertIn("paired_per_show_comparison",result)

    def test_train_export_decode_roundtrip_and_golden(self):
        package=train(self.records,epochs=35)
        with self.subTest(package_hash=package["sha256"]):
            out=ROOT/".test-output"
            try:
                export_package(self.records,package,out)
                loaded=json.loads((out/"linear_model.json").read_text())
                vectors=json.loads((out/"golden_vectors.json").read_text())
                model=LinearAdModel(loaded)
                for case,rec in zip(vectors["cases"],self.records):
                    utterances,probs=model.probabilities(rec)
                    self.assertEqual(case["id"],rec["episode_id"])
                    for actual,expected in zip(probs,case["expected_utterance_probs"]):
                        for a,e in zip(actual,expected): self.assertAlmostEqual(a,e,delta=case["tolerance"])
                    self.assertEqual(model.predict(rec),case["expected_intervals"])
            finally:
                import shutil
                shutil.rmtree(out,ignore_errors=True)

if __name__ == "__main__": unittest.main()
