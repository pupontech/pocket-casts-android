"""Evaluate rules and Tier-1 linear predictions on one frozen corpus split."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from .linear_model import LinearAdModel, train
from .metrics import evaluate, load_baseline_jsonl
from .schema import validate_jsonl


def _load_package(path: str | Path) -> dict[str, Any]:
    candidate = Path(path)
    if candidate.is_dir(): candidate = candidate / "linear_model.json"
    return json.loads(candidate.read_text(encoding="utf-8"))


def _paired_delta(records, model_predictions, baseline_predictions) -> float | None:
    model = evaluate(records, predictions=model_predictions)["paired_per_show"]
    baseline = evaluate(records, predictions=baseline_predictions)["paired_per_show"]
    deltas = []
    for show in sorted(set(model) | set(baseline)):
        model_row, base_row = model.get(show, {}), baseline.get(show, {})
        count = max(model_row.get("episode_count", 0), base_row.get("episode_count", 0), 1)
        deltas.append((model_row.get("paid_recovered_ms", 0) - base_row.get("paid_recovered_ms", 0)) / 1000 / count)
    return statistics.median(deltas) if deltas else None


def render_markdown_report(records: list[dict[str, Any]], baseline_predictions: dict[str, list[dict[str, int]]],
                           model_predictions: dict[str, list[dict[str, int]]], target_split: str = "test") -> str:
    baseline = evaluate(records, predictions=baseline_predictions)
    model = evaluate(records, predictions=model_predictions)
    model["paired_show_delta_seconds_per_episode"] = _paired_delta(records, model_predictions, baseline_predictions)
    baseline["paired_show_delta_seconds_per_episode"] = 0.0 if records else None
    rows = [
        ("Paid ad seconds recovered", "paid_ad_seconds_recovered", "{:.2f}"),
        ("Editorial seconds lost / listening hour", "editorial_seconds_lost_per_listening_hour", "{:.2f}"),
        ("Ad-second recall", "ad_second_recall", "{:.1%}"),
        ("Break precision", "break_precision", "{:.1%}"),
        ("False skips on ad-free shows (seconds)", "false_skipped_ms_on_ad_free_episodes", "{:.2f}", 1000),
        ("Median boundary error (start / end ms)", "boundary_median", "{}"),
        ("P95 boundary error (start / end ms)", "boundary_p95", "{}"),
        ("Paired show delta (recovered sec / episode)", "paired_show_delta_seconds_per_episode", "{:+.2f}"),
    ]
    def value(result, key, fmt, divisor=1):
        if key == "boundary_median":
            a, b = result["median_start_boundary_error_ms"], result["median_end_boundary_error_ms"]
            return f"{a:g} / {b:g}" if a is not None and b is not None else "n/a"
        if key == "boundary_p95":
            a, b = result["p95_start_boundary_error_ms"], result["p95_end_boundary_error_ms"]
            return f"{a:g} / {b:g}" if a is not None and b is not None else "n/a"
        item = result.get(key)
        return "n/a" if item is None else fmt.format(item / divisor)
    lines = [f"# Rules vs Tier 1 comparison ({target_split})", "", f"Episodes evaluated: {len(records)}", "",
             "| Metric | Rules | Tier 1 |", "|---|---:|---:|"]
    for row in rows:
        name, key, fmt, *rest = row
        divisor = rest[0] if rest else 1
        lines.append(f"| {name} | {value(baseline, key, fmt, divisor)} | {value(model, key, fmt, divisor)} |")
    lines.append("")
    return "\n".join(lines)


def compare(corpus_path: str | Path, split_manifest: dict[str, Any], rules_path: str | Path,
            model_package: str | Path | None = None, target_split: str = "test", train_if_missing: bool = False,
            report_path: str | Path | None = None) -> str:
    records = validate_jsonl(corpus_path)
    assignments = split_manifest.get("assignments", {})
    if target_split not in {"val", "test", "train"}: raise ValueError("target split must be train, val, or test")
    selected = [r for r in records if assignments.get(r["episode_id"]) == target_split]
    if not selected: raise ValueError(f"split {target_split!r} contains no corpus records")
    baseline_rows = load_baseline_jsonl(rules_path)
    baseline = {}
    for record in selected:
        item = baseline_rows.get(record["episode_id"])
        if item is None: raise ValueError(f"rules predictions missing episode {record['episode_id']}")
        if item.get("audio_sha256") != record["audio_sha256"]: raise ValueError(f"audio hash mismatch for {record['episode_id']}")
        baseline[record["episode_id"]] = item.get("intervals", [])
    if model_package:
        package = _load_package(model_package)
    elif train_if_missing:
        training = [r for r in records if assignments.get(r["episode_id"]) == "train"]
        if not training: raise ValueError("split manifest has no train rows")
        package = train(training)
    else:
        raise ValueError("provide a trained model package or enable train_if_missing")
    model = LinearAdModel(package)
    predictions = {record["episode_id"]: model.predict(record) for record in selected}
    report = render_markdown_report(selected, baseline, predictions, target_split)
    if report_path: Path(report_path).write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path); parser.add_argument("split_manifest", type=Path)
    parser.add_argument("rules_predictions", type=Path); parser.add_argument("--model-package", type=Path)
    parser.add_argument("--train-if-missing", action="store_true"); parser.add_argument("--target-split", choices=("val", "test"), default="test")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    print(compare(args.corpus, json.loads(args.split_manifest.read_text(encoding="utf-8")), args.rules_predictions,
                  args.model_package, args.target_split, args.train_if_missing, args.report))


if __name__ == "__main__": main()
