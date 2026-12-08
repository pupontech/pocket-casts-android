import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.ad_classifier.bert_trainer import build_context_text
from scripts.ad_classifier.onnx_validator import PackageValidationError, validate_package


class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            {"start_ms": 0, "end_ms": 1000, "text": "far left"},
            {"start_ms": 5000, "end_ms": 6000, "text": "near left"},
            {"start_ms": 10000, "end_ms": 12000, "text": "target words"},
            {"start_ms": 15000, "end_ms": 16000, "text": "near right"},
            {"start_ms": 30000, "end_ms": 31000, "text": "far right"},
        ]

    def test_injects_pause_and_limits_context_window(self):
        text = build_context_text(self.segments, 10000, 12000, context_window_ms=5000,
                                  silence_ranges_ms=[(9000, 10000), (12000, 12700)])
        self.assertIn("near left", text)
        self.assertIn("[PAUSE]", text)
        self.assertNotIn("far left", text)
        self.assertNotIn("far right", text)

    def test_trims_outer_context_first(self):
        text = build_context_text(self.segments, 10000, 12000, context_window_ms=25000, max_tokens=7)
        self.assertIn("target words", text)
        self.assertNotIn("far left", text)
        self.assertNotIn("far right", text)


class PackageValidatorTests(unittest.TestCase):
    def package(self, root, *, payload=b"model"):
        (root / "model_int8.onnx").write_bytes(payload)
        golden = json.dumps({"schema": 1, "vectors": [
            {"input": "sample", "probabilities": [0.1, 0.2, 0.7], "decoded_intervals": []}]})
        (root / "golden_vectors.json").write_text(golden, encoding="utf-8")
        metadata = {"schema": 1, "model_version": "1", "labels": ["editorial", "house_promo", "paid_ad"],
                    "paid_ad_index": 2, "decoder": {}, "sha256": {"model_int8.onnx": hashlib.sha256(payload).hexdigest(),
                    "golden_vectors.json": hashlib.sha256(golden.encode()).hexdigest()},
                    "license_notices": ["Apache-2.0"]}
        (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    def test_valid_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.package(Path(tmp))
            self.assertTrue(validate_package(tmp)["valid"])

    def test_hash_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.package(root); (root / "model_int8.onnx").write_bytes(b"changed")
            with self.assertRaisesRegex(PackageValidationError, "SHA-256 mismatch"):
                validate_package(root)

    def test_budget_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.package(Path(tmp), payload=b"12345")
            with self.assertRaisesRegex(PackageValidationError, "exceeds"):
                validate_package(tmp, max_bytes=4)

    def test_missing_metadata_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.package(root)
            metadata = json.loads((root / "metadata.json").read_text()); del metadata["decoder"]
            (root / "metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(PackageValidationError, "missing metadata fields"):
                validate_package(root)


class NotebookTests(unittest.TestCase):
    def test_colab_notebook_is_valid_and_has_expected_workflow(self):
        path = Path(__file__).parents[1] / "colab_train_ad_classifier.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        for text in ("drive.mount", "nvidia-smi --query-gpu=name,memory.total --format=csv", "validate-manifest",
                     "train-linear", "train-bert", "validate_package", "golden_vectors.json", "=="):
            self.assertIn(text, source)
        self.assertNotIn("OPENAI_API_KEY", source)


if __name__ == "__main__":
    unittest.main()
