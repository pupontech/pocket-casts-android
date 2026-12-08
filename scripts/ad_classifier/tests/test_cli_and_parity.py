from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent.parent))

from scripts.ad_classifier import cli, parity_check


class CliAndParityTests(unittest.TestCase):
    def test_validate_manifest_dispatch(self):
        with patch("scripts.ad_classifier.cli.validate_jsonl", return_value=[{"episode_id": "ep"}]), \
             patch("scripts.ad_classifier.cli.corpus_digest", return_value="digest"), \
             patch("builtins.print") as output:
            cli.main(["validate-manifest", "corpus.jsonl"])
        self.assertEqual(json.loads(output.call_args.args[0]), {"valid_records": 1, "corpus_sha256": "digest"})

    def test_compare_dispatch(self):
        with tempfile.TemporaryDirectory() as temp:
            split = Path(temp) / "split.json"
            split.write_text('{"assignments":{}}', encoding="utf-8")
            with patch("scripts.ad_classifier.cli.replay_and_compare.compare", return_value="# report") as compare, \
                 patch("builtins.print") as output:
                cli.main(["compare", "corpus", str(split), "rules", "--target-split", "val"])
            self.assertEqual(compare.call_args.args[1], {"assignments": {}})
            output.assert_called_once_with("# report")

    def test_export_parity_cli_dispatch(self):
        with patch("scripts.ad_classifier.cli.parity_check.export_fixture", return_value={"verified": True}) as export, \
             patch("builtins.print") as output:
            cli.main(["export-parity-fixture", "out", "--epochs", "7"])
        self.assertEqual(export.call_args.args[0], "out")
        self.assertEqual(export.call_args.kwargs["epochs"], 7)
        self.assertEqual(json.loads(output.call_args.args[0]), {"verified": True})

    def test_parity_fixture_round_trip_and_external_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            result = parity_check.export_fixture(temp, epochs=25)
            self.assertTrue(result["verified"])
            model_path = Path(temp) / "linear_model.json"
            golden_path = Path(temp) / "golden_vectors.json"
            parity_check.verify_golden(model_path, golden_path)
            golden = json.loads(golden_path.read_text(encoding="utf-8"))
            actual = {"cases": [{"id": case["id"], "utterance_probs": case["expected_utterance_probs"],
                                 "intervals": case["expected_intervals"]} for case in golden["cases"]]}
            actual_path = Path(temp) / "actual.json"
            actual_path.write_text(json.dumps(actual), encoding="utf-8")
            parity_check.verify_external_predictions(golden_path, actual_path)
            actual["cases"][0]["utterance_probs"][0][0] += 0.1
            actual_path.write_text(json.dumps(actual), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                parity_check.verify_external_predictions(golden_path, actual_path)


if __name__ == "__main__":
    unittest.main()
