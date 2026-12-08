"""Interval metrics and paired per-show evaluation."""
from __future__ import annotations
import json
import statistics
from pathlib import Path
from typing import Any


def load_baseline_jsonl(path: str | Path) -> dict[str, dict[str, Any]]:
    out = {}
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip(): continue
        row = json.loads(line)
        if not isinstance(row.get("episode_id"), str) or not isinstance(row.get("audio_sha256"), str):
            raise ValueError(f"line {line_no}: missing episode_id/audio_sha256")
        out[row["episode_id"]] = row
    return out


def _intersection(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))

def _merge(intervals):
    result = []
    for s, e in sorted(intervals):
        if result and s <= result[-1][1]: result[-1] = (result[-1][0], max(e, result[-1][1]))
        else: result.append((s, e))
    return result

def evaluate(records: list[dict[str, Any]], predictions: dict[str, list[dict[str, int]]] | None = None,
             baseline: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    predictions, baseline = predictions or {}, baseline or {}
    total_paid = total_editorial = listening_ms = recovered = lost = 0
    tp = pred_seconds = false_adfree = 0
    matched_breaks = total_gold_breaks = total_pred_breaks = 0
    start_errors = []; end_errors = []; break_ious = []; paired = {}
    for row in records:
        eid = row["episode_id"]; duration = row["duration_ms"]; listening_ms += duration
        gold = _merge([(a["start_ms"], a["end_ms"]) for a in row["annotations"] if a["label"] == "paid_ad"])
        editorial = _merge([(a["start_ms"], a["end_ms"]) for a in row["annotations"] if a["label"] == "editorial"])
        reviewed = row.get("reviewed_ranges", [])
        # Reviewed unmarked spans are editorial by contract.
        covered = _merge([(a["start_ms"], a["end_ms"]) for a in row["annotations"]])
        for rs, re in reviewed:
            cursor = rs
            for cs, ce in covered:
                if ce <= cursor or cs >= re: continue
                if cs > cursor: editorial.append((cursor, min(cs, re)))
                cursor = max(cursor, ce)
            if cursor < re: editorial.append((cursor, re))
        editorial = _merge(editorial)
        pred_raw = predictions.get(eid)
        if pred_raw is None and eid in baseline:
            if baseline[eid].get("audio_sha256") != row["audio_sha256"]: raise ValueError(f"audio hash mismatch for {eid}")
            pred_raw = baseline[eid].get("intervals", [])
        pred = _merge([(max(0, x["start_ms"]), min(duration, x["end_ms"])) for x in (pred_raw or []) if x["end_ms"] > x["start_ms"]])
        paid_ms = sum(e-s for s,e in gold); total_paid += paid_ms
        total_editorial += sum(e-s for s,e in editorial)
        pred_ms = sum(e-s for s,e in pred); pred_seconds += pred_ms
        rec = sum(_intersection(p,g) for p in pred for g in gold)
        recovered += rec
        if not gold and not any(a["label"] == "uncertain" for a in row["annotations"]): false_adfree += pred_ms
        lost += sum(_intersection(p,g) for p in pred for g in editorial)
        for gs, ge in gold:
            if pred:
                nearest = min(pred, key=lambda p: abs(p[0]-gs)+abs(p[1]-ge))
                start_errors.append(abs(nearest[0]-gs)); end_errors.append(abs(nearest[1]-ge))
                overlap = _intersection(nearest, (gs,ge))
                union_ms = (ge-gs) + (nearest[1]-nearest[0]) - overlap
                break_ious.append(overlap / union_ms if union_ms else 0.0)
        # True 1-to-1 greedy IoU>=0.3 break matching (distinct from duration-weighted break_precision)
        total_gold_breaks += len(gold)
        total_pred_breaks += len(pred)
        candidates = []
        for gi, g in enumerate(gold):
            for pi, p in enumerate(pred):
                ov = _intersection(p, g)
                if ov > 0:
                    uni = (g[1] - g[0]) + (p[1] - p[0]) - ov
                    iou = ov / uni if uni else 0.0
                    if iou >= 0.3:
                        candidates.append((iou, gi, pi))
        used_g = set(); used_p = set()
        for _, gi, pi in sorted(candidates, reverse=True):
            if gi not in used_g and pi not in used_p:
                used_g.add(gi); used_p.add(pi); matched_breaks += 1
        paired[row["show_id"]] = paired.get(row["show_id"], {"episode_count":0,"paid_recovered_ms":0,"editorial_lost_ms":0})
        paired[row["show_id"]]["episode_count"] += 1
        paired[row["show_id"]]["paid_recovered_ms"] += rec
        paired[row["show_id"]]["editorial_lost_ms"] += sum(_intersection(p,g) for p in pred for g in editorial)
    def pct(values, p):
        if not values: return None
        values = sorted(values); return values[min(len(values)-1, round((len(values)-1)*p))]
    result = {"paid_ad_seconds_recovered": recovered / 1000,
            "editorial_seconds_lost_per_listening_hour": lost / max(listening_ms, 1) * 3_600,
            "ad_second_recall": recovered / total_paid if total_paid else None,
            "break_precision": recovered / pred_seconds if pred_seconds else None,
            "one_to_one_break_precision": matched_breaks / total_pred_breaks if total_pred_breaks else None,
            "one_to_one_break_recall": matched_breaks / total_gold_breaks if total_gold_breaks else None,
            "mean_break_iou": statistics.mean(break_ious) if break_ious else None,
            "false_skipped_ms_on_ad_free_episodes": false_adfree,
            "median_start_boundary_error_ms": statistics.median(start_errors) if start_errors else None,
            "p95_start_boundary_error_ms": pct(start_errors, .95),
            "median_end_boundary_error_ms": statistics.median(end_errors) if end_errors else None,
            "p95_end_boundary_error_ms": pct(end_errors, .95), "paired_per_show": paired}
    if baseline:
        baseline_predictions = {}
        for row in records:
            item = baseline.get(row["episode_id"])
            if item is not None:
                if item.get("audio_sha256") != row["audio_sha256"]:
                    raise ValueError(f"audio hash mismatch for {row['episode_id']}")
                baseline_predictions[row["episode_id"]] = item.get("intervals", [])
        base = evaluate(records, predictions=baseline_predictions)
        result["baseline"] = {k: base[k] for k in ("paid_ad_seconds_recovered", "editorial_seconds_lost_per_listening_hour",
                            "ad_second_recall", "break_precision", "paired_per_show")}
        result["paired_per_show_comparison"] = {
            show: {"model_paid_recovered_ms": values["paid_recovered_ms"],
                   "baseline_paid_recovered_ms": base["paired_per_show"].get(show, {}).get("paid_recovered_ms", 0),
                   "model_editorial_lost_ms": values["editorial_lost_ms"],
                   "baseline_editorial_lost_ms": base["paired_per_show"].get(show, {}).get("editorial_lost_ms", 0)}
            for show, values in paired.items()}
    return result
