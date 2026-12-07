"""Strict validation for the private, versioned ad-classifier corpus format."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

LABELS = {"paid_ad", "house_promo", "editorial", "uncertain"}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(ValueError):
    """A corpus record violates the manifest contract."""


def _interval(value: Any, duration: int, where: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ManifestError(f"{where}: expected [start_ms, end_ms]")
    start, end = value
    if type(start) is not int or type(end) is not int:
        raise ManifestError(f"{where}: interval values must be integers")
    if start < 0 or end <= start or end > duration:
        raise ManifestError(f"{where}: invalid half-open interval [{start}, {end})")
    return start, end


def validate_record(record: Any, line: int | None = None) -> dict[str, Any]:
    prefix = f"line {line}: " if line is not None else ""
    def fail(message: str) -> None:
        raise ManifestError(prefix + message)
    if not isinstance(record, dict):
        fail("record must be a JSON object")
    required = ("schema", "show_id", "episode_id", "audio_sha256", "duration_ms", "language",
                "audio_ref", "rights_ref", "transcript_source", "segments", "silence_ranges_ms",
                "reviewed_ranges", "annotations")
    missing = [key for key in required if key not in record]
    if missing:
        fail("missing fields: " + ", ".join(missing))
    if type(record["schema"]) is not int or record["schema"] != 1:
        fail("schema must be integer 1")
    for field in ("show_id", "episode_id", "language", "audio_ref", "rights_ref", "transcript_source"):
        if not isinstance(record[field], str) or not record[field].strip():
            fail(f"{field} must be a non-empty string")
    if not isinstance(record["audio_sha256"], str) or not _SHA256.fullmatch(record["audio_sha256"]):
        fail("audio_sha256 must be a lowercase 64-character SHA-256 hex digest")
    duration = record["duration_ms"]
    if type(duration) is not int or duration <= 0:
        fail("duration_ms must be a positive integer")
    for field in ("segments", "silence_ranges_ms", "reviewed_ranges", "annotations"):
        if not isinstance(record[field], list):
            fail(f"{field} must be a list")
    for idx, seg in enumerate(record["segments"]):
        if not isinstance(seg, dict) or not isinstance(seg.get("text"), str):
            fail(f"segments[{idx}] must contain text")
        try:
            _interval([seg.get("start_ms"), seg.get("end_ms")], duration, f"segments[{idx}]")
        except ManifestError as exc:
            fail(str(exc))
    for field in ("silence_ranges_ms", "reviewed_ranges"):
        for idx, item in enumerate(record[field]):
            try:
                _interval(item, duration, f"{field}[{idx}]")
            except ManifestError as exc:
                fail(str(exc))
    for idx, ann in enumerate(record["annotations"]):
        if not isinstance(ann, dict):
            fail(f"annotations[{idx}] must be an object")
        if ann.get("label") not in LABELS:
            fail(f"annotations[{idx}].label must be one of {sorted(LABELS)}")
        for field in ("campaign_group", "review"):
            if field in ann and (not isinstance(ann[field], str) or not ann[field].strip()):
                fail(f"annotations[{idx}].{field} must be a non-empty string when present")
        try:
            _interval([ann.get("start_ms"), ann.get("end_ms")], duration, f"annotations[{idx}]")
        except ManifestError as exc:
            fail(str(exc))
    return record


def validate_jsonl(source: str | Path | Iterable[str]) -> list[dict[str, Any]]:
    """Validate all JSONL rows, returning parsed records; accepts a path or lines."""
    if isinstance(source, (str, Path)):
        lines = Path(source).read_text(encoding="utf-8").splitlines()
    else:
        lines = list(source)
    records = []
    for number, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"line {number}: invalid JSON: {exc.msg}") from exc
        records.append(validate_record(record, number))
    return records


def corpus_digest(records: Iterable[dict[str, Any]]) -> str:
    payload = "\n".join(json.dumps(row, sort_keys=True, separators=(",", ":")) for row in records)
    return hashlib.sha256(payload.encode()).hexdigest()
