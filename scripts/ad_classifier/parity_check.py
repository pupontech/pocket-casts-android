"""Generate and verify deterministic Python-to-Kotlin linear model fixtures."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .linear_model import LinearAdModel, export_package, train
from .schema import validate_jsonl

DEFAULT_CORPUS = Path(__file__).resolve().parent / "testdata" / "synthetic_corpus.jsonl"


def export_fixture(output_dir: str | Path, corpus_path: str | Path = DEFAULT_CORPUS,
                  *, epochs: int = 250, version: str = "1") -> dict[str, Any]:
    records = validate_jsonl(corpus_path)
    if not records:
        raise ValueError("parity corpus contains no records")
    package = train(records, model_version=version, epochs=epochs, seed=13)
    output = export_package(records, package, output_dir)
    verify_golden(output / "linear_model.json", output / "golden_vectors.json")
    return {"output": str(output), "records": len(records), "model_sha256": package["sha256"], "verified": True}


def verify_golden(model_path: str | Path, golden_path: str | Path) -> None:
    model = LinearAdModel(json.loads(Path(model_path).read_text(encoding="utf-8")))
    data = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    for case in data.get("cases", []):
        record = {"segments": case["segments"], "silence_ranges_ms": case.get("silence_ranges_ms", [])}
        _, probabilities = model.probabilities(record)
        _assert_close(probabilities, case["expected_utterance_probs"], case.get("tolerance", 1e-4), case["id"])
        if model.predict(record) != case["expected_intervals"]:
            raise ValueError(f"golden interval mismatch for {case['id']}")


def verify_external_predictions(golden_path: str | Path, actual_path: str | Path, tolerance: float = 1e-4) -> None:
    """Compare a Kotlin prediction JSON file against golden vectors.

    Actual JSON shape: {"cases":[{"id":..., "utterance_probs":[...], "intervals":[...]}]}.
    """
    expected = json.loads(Path(golden_path).read_text(encoding="utf-8"))
    actual = json.loads(Path(actual_path).read_text(encoding="utf-8"))
    actual_cases = {case["id"]: case for case in actual.get("cases", [])}
    for case in expected.get("cases", []):
        result = actual_cases.get(case["id"])
        if result is None:
            raise ValueError(f"external predictions missing case {case['id']}")
        _assert_close(result.get("utterance_probs"), case["expected_utterance_probs"], tolerance, case["id"])
        if result.get("intervals") != case["expected_intervals"]:
            raise ValueError(f"external interval mismatch for {case['id']}")
    extra = set(actual_cases) - {case["id"] for case in expected.get("cases", [])}
    if extra:
        raise ValueError(f"external predictions contain unexpected cases: {sorted(extra)}")


def _assert_close(actual: Any, expected: Any, tolerance: float, case_id: str, path: str = "probabilities") -> None:
    if not isinstance(actual, list) or not isinstance(expected, list) or len(actual) != len(expected):
        raise ValueError(f"{path} shape mismatch for {case_id}")
    for index, (a, e) in enumerate(zip(actual, expected)):
        if isinstance(a, list) and isinstance(e, list):
            _assert_close(a, e, tolerance, case_id, f"{path}[{index}]")
        elif not isinstance(a, (int, float)) or not math.isfinite(a) or abs(a - e) > tolerance:
            raise ValueError(f"{path}[{index}] mismatch for {case_id}: {a!r} != {e!r} (tol={tolerance})")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output"); parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--epochs", type=int, default=250); parser.add_argument("--version", default="1")
    args = parser.parse_args(argv)
    print(json.dumps(export_fixture(args.output, args.corpus, epochs=args.epochs, version=args.version)))


if __name__ == "__main__":
    main()
