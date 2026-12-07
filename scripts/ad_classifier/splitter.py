"""Leak-free connected-component corpus splitting."""
from __future__ import annotations
import hashlib
import json
from collections import defaultdict
from typing import Any


class SplitError(ValueError):
    pass


def split_corpus(records: list[dict[str, Any]], ratios: dict[str, float] | None = None,
                 seed: int = 17, ubiquitous_fraction: float = 0.5) -> dict[str, Any]:
    ratios = ratios or {"train": .8, "val": .1, "test": .1}
    if set(ratios) != {"train", "val", "test"} or any(v <= 0 for v in ratios.values()):
        raise SplitError("ratios must contain positive train, val, and test values")
    if abs(sum(ratios.values()) - 1.0) > 1e-8:
        raise SplitError("split ratios must sum to 1")
    n = len(records)
    parent = list(range(n))
    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a: int, b: int) -> None:
        ra, rb = root(a), root(b)
        if ra != rb: parent[rb] = ra
    owners: dict[tuple[str, str], int] = {}
    campaign_shows: dict[str, set[str]] = defaultdict(set)
    campaigns: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(records):
        for key in (("show", row["show_id"]), ("audio", row["audio_sha256"])):
            if key in owners: union(i, owners[key])
            else: owners[key] = i
        for ann in row.get("annotations", []):
            camp = ann.get("campaign_group")
            if camp:
                campaigns[camp].append(i); campaign_shows[camp].add(row["show_id"])
    ubiquitous = sorted(c for c, shows in campaign_shows.items() if n and len(shows) / max(1, len({r['show_id'] for r in records})) >= ubiquitous_fraction)
    ubiquitous_set = set(ubiquitous)
    for camp, ids in campaigns.items():
        if camp not in ubiquitous_set:
            for i in ids[1:]: union(ids[0], i)
    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n): comps[root(i)].append(i)
    # Stable seeded greedy assignment by component size; ubiquitous creative rows are excluded from holdouts.
    rank = lambda component: hashlib.sha256((f"{seed}:" + ",".join(sorted(records[i]["episode_id"] for i in component))).encode()).hexdigest()
    groups = sorted(comps.values(), key=lambda c: (-len(c), rank(c)))
    targets = {k: ratios[k] * n for k in ratios}
    counts = {k: 0 for k in ratios}; assignments = {}
    for group in groups:
        candidate = max(ratios, key=lambda k: (targets[k] - counts[k], ratios[k]))
        for i in group: assignments[records[i]["episode_id"]] = candidate
        counts[candidate] += len(group)
    excluded = []
    if ubiquitous_set:
        for row in records:
            if any(a.get("campaign_group") in ubiquitous_set for a in row.get("annotations", [])):
                assignments[row["episode_id"]] = "excluded_ubiquitous_creative"
                excluded.append(row["episode_id"])
    corpus_hash = hashlib.sha256("\n".join(json.dumps(r,sort_keys=True,separators=(",",":")) for r in records).encode()).hexdigest()
    result = {"schema": 1, "seed": seed, "ratios": ratios, "assignments": assignments,
            "ubiquitous_campaign_groups": ubiquitous, "excluded_episode_ids": sorted(set(excluded)),
            "component_count": len(comps), "corpus_sha256": corpus_hash}
    result["split_sha256"] = hashlib.sha256(json.dumps(result,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return result


def write_split_manifest(result: dict[str, Any], path: str) -> None:
    from pathlib import Path
    Path(path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
