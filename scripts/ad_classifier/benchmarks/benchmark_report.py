"""Parse AdSkipAnalysis benchmark logs and APK footprints into a ship-gate report."""
from __future__ import annotations

import argparse
import re
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

GATE_BYTES = 10_000_000
ABI_RE = re.compile(r"^lib/([^/]+)/[^/]+\.so$")
INTERVAL_RE = re.compile(r"(-?\d+)\.\.(-?\d+)ms")


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def parse_logcat(text: str) -> dict:
    latency = defaultdict(list)
    counts = {"words": [], "silences": [], "intervals": [], "transcript_prepass_intervals": []}
    audio_hours = []
    for line in text.splitlines():
        lower = line.lower()
        if "adskipanalysis" not in lower:
            continue
        # Accept explicit benchmark timing fields as well as common phase labels.
        for label, pattern in (("cold_asr", r"cold\s+asr"), ("cached_asr", r"cached\s+asr"),
                               ("transcript_prepass", r"transcript\s+pre-pass|transcript\s+prepass")):
            if re.search(pattern, lower):
                match = re.search(r"(?:latency|duration|took|time)\s*[=: ]\s*(\d+(?:\.\d+)?)\s*(ms|s|sec)?", lower)
                if match:
                    val = float(match.group(1))
                    latency[label].append(val * (1000 if match.group(2) in ("s", "sec") else 1))
        # Generic tagged timings: `coldAsrMs=123`, `cached_asr=...`, etc.
        for label, key in (("cold_asr", "cold[_ ]?asr"), ("cached_asr", "cached[_ ]?asr"),
                           ("transcript_prepass", "transcript[_ ]?prepass")):
            match = re.search(key + r"(?:Latency|Duration|Ms)\s*[=:]\s*(\d+(?:\.\d+)?)", line, re.I)
            if match:
                latency[label].append(float(match.group(1)))
        for key, pattern in (("words", r"\((\d+) words"), ("silences", r"(\d+) silences"),
                             ("intervals", r"->\s*(\d+) interval\(s\)")):
            match = re.search(pattern, line, re.I)
            if match:
                counts[key].append(int(match.group(1)))
        if "transcript pre-pass" in lower:
            match = re.search(r"->\s*(\d+) interval\(s\)", line, re.I)
            if match:
                counts["transcript_prepass_intervals"].append(int(match.group(1)))
        match = re.search(r"audio(?:Duration|_duration)Ms\s*[=:]\s*(\d+)", line, re.I)
        if match:
            audio_hours.append(int(match.group(1)) / 3_600_000)
    timing = {}
    for label, values in latency.items():
        timing[label] = {"samples": len(values), "median_ms": statistics.median(values), "p95_ms": percentile(values, .95)}
    return {"latency": timing, "counts": counts,
            "scan_minutes_per_audio_hour": (statistics.mean(sum(latency.values()) / 60000 / h
                                                               for h in audio_hours if h) if audio_hours and latency else None)}


def parse_meminfo(text: str) -> int | None:
    values = []
    for line in text.splitlines():
        match = re.search(r"TOTAL\s+(?:PSS|RSS):\s*(\d+)", line, re.I)
        if match:
            values.append(int(match.group(1)) * 1024)
    return max(values) if values else None


def apk_abi_sizes(path: Path) -> dict[str, int]:
    sizes = defaultdict(int)
    with zipfile.ZipFile(path) as apk:
        for info in apk.infolist():
            match = ABI_RE.match(info.filename)
            if match:
                sizes[match.group(1)] += info.file_size
    return dict(sorted(sizes.items()))


def apk_report(apk: Path, baseline: Path | None = None) -> dict:
    sizes = apk_abi_sizes(apk)
    baseline_sizes = apk_abi_sizes(baseline) if baseline else {}
    abis = sorted(set(sizes) | set(baseline_sizes))
    return {"apk": str(apk), "apk_bytes": apk.stat().st_size,
            "apk_delta_bytes": apk.stat().st_size - baseline.stat().st_size if baseline else None,
            "abi_bytes": sizes, "delta_bytes": {
                abi: sizes.get(abi, 0) - baseline_sizes.get(abi, 0) for abi in abis} if baseline else {}}


def render_report(log_data: dict, meminfo: list[str], classifier_download_bytes: int | None,
                  apk_data: list[dict]) -> str:
    peak_values = [value for value in (parse_meminfo(item) for item in meminfo) if value is not None]
    peak = max(peak_values) if peak_values else None
    within = classifier_download_bytes is not None and classifier_download_bytes <= GATE_BYTES
    lines = ["# Ad classifier ship-gate benchmark", "", "## Phone performance", "",
             "| Measurement | Result |", "|---|---:|"]
    for label in ("cold_asr", "cached_asr", "transcript_prepass"):
        item = log_data["latency"].get(label)
        if item:
            lines.append(f"| {label.replace('_', ' ')} median / p95 | {item['median_ms']:.0f} / {item['p95_ms']:.0f} ms ({item['samples']} samples) |")
    scan = log_data.get("scan_minutes_per_audio_hour")
    lines.append(f"| Scan minutes per audio hour | {scan:.2f} |" if scan is not None else "| Scan minutes per audio hour | unavailable |")
    lines.append(f"| Peak process memory | {peak / 1024 / 1024:.1f} MiB |" if peak is not None else "| Peak process memory | unavailable |")
    lines.extend(["", "## Footprint", ""])
    if classifier_download_bytes is None:
        lines.append("Classifier download size: **not supplied** (gate not evaluated).")
    else:
        lines.append(f"Classifier download: **{classifier_download_bytes:,} bytes**; gate ≤ 10 MB: **{'PASS' if within else 'FAIL'}**.")
    for item in apk_data:
        delta = item["apk_delta_bytes"]
        delta_text = f"{delta:+,} bytes vs baseline" if delta is not None else "baseline not supplied"
        lines.append(f"\n### {Path(item['apk']).name}: {item['apk_bytes']:,} bytes ({delta_text})\n")
        lines.extend(["| ABI | APK bytes | Delta vs baseline |", "|---|---:|---:|"])
        for abi in sorted(set(item["abi_bytes"]) | set(item["delta_bytes"])):
            delta = item["delta_bytes"].get(abi)
            lines.append(f"| {abi} | {item['abi_bytes'].get(abi, 0):,} | {delta:+,} |" if delta is not None else f"| {abi} | {item['abi_bytes'].get(abi, 0):,} | n/a |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logcat", type=Path)
    parser.add_argument("--meminfo", type=Path, action="append", default=[])
    parser.add_argument("--classifier-download-bytes", type=int)
    parser.add_argument("--apk", type=Path, action="append", default=[])
    parser.add_argument("--baseline-apk", type=Path)
    args = parser.parse_args()
    apks = [apk_report(p, args.baseline_apk) for p in args.apk]
    print(render_report(parse_logcat(args.logcat.read_text(errors="replace")),
                        [p.read_text(errors="replace") for p in args.meminfo],
                        args.classifier_download_bytes, apks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
