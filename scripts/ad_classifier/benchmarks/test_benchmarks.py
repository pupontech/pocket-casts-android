import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.ad_classifier.benchmarks.pull_device_transcripts import ensure_private_output, parse_listing
from scripts.ad_classifier.benchmarks.benchmark_report import apk_report, parse_logcat, parse_meminfo, render_report


class BenchmarkTests(unittest.TestCase):
    def test_listing_extracts_gzip_basenames(self):
        listing = "/data/user/0/app/no_backup/ad-skip-v6/asr/asr-zipformer-v2-abc123.gz\nnoise.txt\n"
        self.assertEqual(parse_listing(listing), ["asr-zipformer-v2-abc123.gz"])

    def test_output_guard_blocks_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            output = root / "private"
            with self.assertRaises(ValueError):
                ensure_private_output(output, root=root)
            self.assertEqual(ensure_private_output(output, allow_in_repo=True, root=root), output.resolve())

    def test_logcat_metrics_and_meminfo(self):
        logs = "\n".join([
            "I AdSkipAnalysis: cold ASR duration=1200ms",
            "I AdSkipAnalysis: cached ASR duration=200ms",
            "I AdSkipAnalysis: transcript pre-pass took 50ms -> 1 interval(s): 100..200ms",
            "I AdSkipAnalysis: analyzed ep (42 words, 3 silences, asrCache=true, source=local) -> 2 interval(s): 10..20ms",
        ])
        parsed = parse_logcat(logs)
        self.assertEqual(parsed["latency"]["cold_asr"]["median_ms"], 1200)
        self.assertEqual(parsed["counts"]["words"], [42])
        self.assertEqual(parsed["counts"]["intervals"], [1, 2])
        self.assertEqual(parse_meminfo("TOTAL PSS: 1234 kB\nTOTAL RSS: 2345 kB"), 2345 * 1024)

    def test_per_abi_delta_and_markdown(self):
        with tempfile.TemporaryDirectory() as temp:
            baseline, candidate = Path(temp) / "base.apk", Path(temp) / "new.apk"
            for path, arm, x86 in ((baseline, b"a", b"bc"), (candidate, b"abcd", b"b")):
                with zipfile.ZipFile(path, "w") as apk:
                    apk.writestr("lib/arm64-v8a/libfoo.so", arm)
                    apk.writestr("lib/x86_64/libfoo.so", x86)
            report = apk_report(candidate, baseline)
            self.assertEqual(report["delta_bytes"], {"arm64-v8a": 3, "x86_64": -1})
            self.assertEqual(report["apk_delta_bytes"], candidate.stat().st_size - baseline.stat().st_size)
            md = render_report(parse_logcat(""), [], 9_000_000, [report])
            self.assertIn("10 MB", md)
            self.assertIn("arm64-v8a", md)
            self.assertIn("vs baseline", md)


if __name__ == "__main__":
    unittest.main()
