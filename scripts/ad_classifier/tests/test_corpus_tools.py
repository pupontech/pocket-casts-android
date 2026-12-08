import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent.parent))

from scripts.ad_classifier.corpus_builder import parse_srt, parse_vtt, read_pcas_gzip, write_pcas_gzip
from scripts.ad_classifier.label_helper import assert_holdout_is_human_only, merge_annotations
from scripts.ad_classifier.linear_model import train
from scripts.ad_classifier.replay_and_compare import compare
from scripts.ad_classifier.schema import ManifestError, validate_jsonl

FIXTURE = ROOT / "testdata" / "synthetic_corpus.jsonl"


class CorpusToolsTests(unittest.TestCase):
    def setUp(self):
        self.records = validate_jsonl(FIXTURE)

    def test_pcas_gzip_round_trip(self):
        value = {"segments": [{"start_ms": 0, "end_ms": 1234, "text": "NUL \x00 and café 😀"}],
                 "silence_ranges_ms": [[1234, 2000]]}
        self.assertEqual(read_pcas_gzip(write_pcas_gzip(value)), value)

    def test_parse_vtt_and_srt(self):
        vtt = "WEBVTT\n\n00:00:01.250 --> 00:00:02.500\nHello <b>world</b>\n"
        srt = "1\n00:00:03,000 --> 00:00:04,250\nSRT cue\n"
        self.assertEqual(parse_vtt(vtt), [{"start_ms": 1250, "end_ms": 2500, "text": "Hello world"}])
        self.assertEqual(parse_srt(srt), [{"start_ms": 3000, "end_ms": 4250, "text": "SRT cue"}])

    def test_holdout_guard_and_range_validation(self):
        manifest = {"assignments": {"synthetic-ep-1": "test", "synthetic-ep-2": "train"}}
        records = merge_annotations(self.records, [{"episode_id": "synthetic-ep-1",
            "annotations": [{"start_ms": 1000, "end_ms": 2000, "label": "paid_ad", "review": "teacher_proposal"}]}])
        with self.assertRaises(ManifestError): assert_holdout_is_human_only(records, manifest)
        with self.assertRaises(ManifestError): merge_annotations(self.records, [{"episode_id": "synthetic-ep-1",
            "reviewed_ranges": [[100, 10]]}])
        human = merge_annotations(self.records, [{"episode_id": "synthetic-ep-1", "annotations": [
            {"start_ms": 1000, "end_ms": 2000, "label": "paid_ad"}]}])
        assert_holdout_is_human_only(human, manifest)

    def test_replay_report_generation_on_synthetic_corpus(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = {"assignments": {row["episode_id"]: "test" for row in self.records}}
            rules = [{"episode_id": row["episode_id"], "audio_sha256": row["audio_sha256"], "intervals": []}
                     for row in self.records]
            (root / "rules.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rules))
            package = train(self.records, epochs=10)
            (root / "model.json").write_text(json.dumps(package))
            report_path = root / "report.md"
            report = compare(FIXTURE, manifest, root / "rules.jsonl", root / "model.json", "test", report_path=report_path)
            self.assertEqual(report, report_path.read_text())
            for metric in ("Paid ad seconds recovered", "Editorial seconds lost", "Ad-second recall", "Break precision",
                           "False skips", "Median boundary error", "P95 boundary error", "Paired show delta"):
                self.assertIn(metric, report)

    def test_parse_vtt_dedupes_rolling_captions_and_html_entities(self) -> None:
        vtt = (
            "WEBVTT\n\n"
            "00:00:01.000 --> 00:00:03.000\n"
            "&gt;&gt; investing in innovation, and buying GPUs,\n\n"
            "00:00:02.500 --> 00:00:05.000\n"
            "and buying GPUs, that&#39;s huge for the market.\n\n"
            "00:00:04.800 --> 00:00:06.000\n"
            "and buying GPUs, that&#39;s huge for the market.\n"
        )
        segments = parse_vtt(vtt)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0]["text"], ">> investing in innovation, and buying GPUs,")
        self.assertEqual(segments[1]["text"], "that's huge for the market.")


if __name__ == "__main__":
    unittest.main()
