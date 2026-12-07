"""Merge human-reviewed labels onto existing corpus JSONL records."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from .schema import ManifestError, validate_jsonl, validate_record


def _load_annotations(source: str | Path | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(source, list): return source
    text = Path(source).read_text(encoding="utf-8")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list): return parsed
        if isinstance(parsed, dict) and isinstance(parsed.get("records"), list): return parsed["records"]
        if isinstance(parsed, dict): return [parsed]
    except json.JSONDecodeError:
        pass
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def merge_annotations(records: list[dict[str, Any]], annotations: str | Path | list[dict[str, Any]],
                      teacher_proposals: str | Path | list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Merge entries keyed by episode_id with reviewed_ranges and/or annotations."""
    updates = _load_annotations(annotations)
    if teacher_proposals is not None:
        proposals = _load_annotations(teacher_proposals)
        for proposal_row in proposals:
            proposal_row = copy.deepcopy(proposal_row)
            proposal_row["annotations"] = [dict(annotation, review="teacher_proposal")
                                           for annotation in proposal_row.get("annotations", [])]
            updates.append(proposal_row)
    by_id: dict[str, dict[str, Any]] = {}
    for update in updates:
        episode_id = update.get("episode_id")
        if not isinstance(episode_id, str):
            raise ManifestError("annotation updates require episode_id values")
        if episode_id in by_id:
            existing = by_id[episode_id]
            if "reviewed_ranges" in update and "reviewed_ranges" in existing:
                raise ManifestError(f"duplicate reviewed_ranges updates for {episode_id}")
            if "reviewed_ranges" in update: existing["reviewed_ranges"] = update["reviewed_ranges"]
            existing["annotations"] = [*existing.get("annotations", []), *update.get("annotations", [])]
        else:
            by_id[episode_id] = copy.deepcopy(update)
    merged = []
    known = {row["episode_id"] for row in records}
    unknown = set(by_id) - known
    if unknown: raise ManifestError(f"annotation updates reference unknown episodes: {sorted(unknown)}")
    for original in records:
        row = copy.deepcopy(original)
        update = by_id.get(row["episode_id"])
        if update:
            if "reviewed_ranges" in update: row["reviewed_ranges"] = update["reviewed_ranges"]
            if "annotations" in update:
                additions = copy.deepcopy(update["annotations"])
                for annotation in additions:
                    if annotation.get("review") not in ("human", "teacher_proposal"):
                        annotation["review"] = "human"
                row["annotations"] = [*row["annotations"], *additions]
        merged.append(validate_record(row))
    return merged


def assert_holdout_is_human_only(records: list[dict[str, Any]], split_manifest: dict[str, Any]) -> None:
    assignments = split_manifest.get("assignments")
    if not isinstance(assignments, dict): raise ManifestError("split manifest is missing assignments")
    for row in records:
        if assignments.get(row["episode_id"]) not in {"val", "test"}: continue
        for index, annotation in enumerate(row["annotations"]):
            if annotation.get("review") != "human":
                raise ManifestError(f"holdout episode {row['episode_id']} annotation {index} is not human-reviewed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path); parser.add_argument("annotations", type=Path); parser.add_argument("output", type=Path)
    parser.add_argument("--split-manifest", type=Path, help="enforce human-only val/test annotations")
    parser.add_argument("--teacher-proposals", type=Path, help="optional proposal JSON/JSONL; always marked teacher_proposal")
    args = parser.parse_args()
    records = merge_annotations(validate_jsonl(args.corpus), args.annotations, args.teacher_proposals)
    if args.split_manifest:
        assert_holdout_is_human_only(records, json.loads(args.split_manifest.read_text(encoding="utf-8")))
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records), encoding="utf-8")


if __name__ == "__main__": main()
