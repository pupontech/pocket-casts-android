"""Replay local podcast transcripts with fixed scoring and desktop ORT settings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ad_classifier.bert_trainer import build_context_text
from scripts.ad_classifier.linear_model import _softmax_sparse, _vectorize_sparse, decode
from scripts.ad_classifier.utterances import NumberedUtterance, group_utterances

BODY = 1022
STRIDES = (512, 768)
STUDENTS = (
    "sponsorsieve-d1080-7l-v4",
    "sponsorsieve-d1080-7l-v5-r128",
    "sponsorsieve-d1080-6l-v3",
)
TEACHER = "sponsorsieve-int8"
RULES = "rules"
LINEAR = "tier1-linear-v1"
BERT = "tier2-bert-tiny-v2"
ACC_FIELDS = (
    "token_f1", "editorial_s_per_hr", "ad_second_recall", "break_precision", "break_recall",
    "overlap_precision", "overlap_recall", "start_mae_s", "end_mae_s", "ad_free_episode_rate",
)
Interval = tuple[int, int]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def file_info(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def merge(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if hi <= lo:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(hi, merged[-1][1])
        else:
            merged.append((lo, hi))
    return merged


def intersection(left, right):
    return max(0, min(left[1], right[1]) - max(left[0], right[0]))


def intersect_sets(left, right):
    return merge((max(a, c), min(b, d)) for a, b in left for c, d in right)


def total(intervals):
    return sum(hi - lo for lo, hi in intervals)


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def pairs(predicted, truth, min_iou):
    # Both interval lists are sorted and internally disjoint. Positive-overlap matches
    # preserve temporal order, so the optimal assignment is an ordered dynamic program.
    empty = (0, 0.0, ())
    previous = [empty] * (len(truth) + 1)
    for pred in predicted:
        current = [empty]
        for j, ref in enumerate(truth, 1):
            overlap = intersection(pred, ref)
            iou = overlap / (total((pred, ref)) - overlap)
            best = max(previous[j], current[-1])
            if overlap and iou >= min_iou:
                count, weight, matched = previous[j - 1]
                best = max(best, (count + 1, weight + iou, matched + ((pred, ref),)))
            current.append(best)
        previous = current
    return previous[-1][2]


@dataclass
class Labels:
    ads: list[Interval]
    editorial: list[Interval]
    verified_negative: list[Interval]
    full: bool = False
    chapter_proxy: bool = False


def review_labels(items):
    by_label = defaultdict(list)
    for row in items:
        by_label[row["human_label"]].append((row["start_ms"], row["end_ms"]))
    ads = merge(by_label["paid_ad"])
    editorial = merge(by_label["editorial"])
    return Labels(ads, editorial, merge(editorial + by_label["house_promo"]))


def truth_stamp(stamp):
    seconds = 0.0
    for part in stamp.strip().split(":"):
        seconds = 60 * seconds + float(part)
    return round(seconds * 1000)


def load_corpora(corpus, scratch):
    inputs = {
        "primary": corpus / "corpus_transcripts.jsonl",
        "diverse": corpus / "corpus_diverse_v4.jsonl",
        "split": corpus / "split_manifest.json",
        "review": corpus / "holdout_review.json",
        "proxy": corpus / "corpus_cleaned_v2.jsonl",
        "rules": corpus / "rules_baseline.jsonl",
        "independent_transcripts": scratch / "minuspod_replay_in.jsonl",
    }
    assignments = read_json(inputs["split"])["assignments"]
    primary = {r["episode_id"]: r for r in read_jsonl(inputs["primary"])}
    proxies = {r["episode_id"]: r for r in read_jsonl(inputs["proxy"])}
    reviews = defaultdict(list)
    for review in read_json(inputs["review"]):
        if review["human_label"] in {"paid_ad", "editorial", "house_promo"}:
            reviews[review["episode_id"]].append(review)
    rules = {r["episode_id"]: r for r in read_jsonl(inputs["rules"])}
    episodes, cohorts = {}, defaultdict(dict)
    for ident, review in reviews.items():
        episodes[ident] = primary[ident]
        cohorts["targeted-human-review"][ident] = review_labels(review)
    for ident, split in assignments.items():
        if split not in ("test", "val"):
            continue
        rec, proxy, baseline = primary[ident], proxies[ident], rules[ident]
        assert rec["audio_sha256"] == proxy["audio_sha256"] == baseline["audio_sha256"], ident
        # Evaluate proxy labels separately. Their inferred editorial complement is weak ground truth.
        ads = merge((r["start_ms"], r["end_ms"]) for r in proxy["annotations"] if r["label"] == "paid_ad")
        marked = merge((r["start_ms"], r["end_ms"]) for r in proxy["annotations"])
        editorial = complement(marked, rec["duration_ms"])
        negative = complement(ads, rec["duration_ms"])
        cohorts[f"manifest-{split}-proxy"][ident] = Labels(ads, editorial, negative, full=True)
        episodes[ident] = rec
    for rec in read_jsonl(inputs["diverse"]):
        if rec["sponsor_chapters_ms"]:
            ident = rec["episode_id"]
            assert ident not in episodes
            episodes[ident] = rec
            cohorts["diverse-chapter-proxy"][ident] = Labels(
                merge(rec["sponsor_chapters_ms"]), [], [], chapter_proxy=True,
            )
    truth_root = scratch / "minuspod-corpus"
    for rec in read_jsonl(inputs["independent_transcripts"]):
        ident = rec["episode_id"]
        assert ident not in episodes
        truth_dir = truth_root / ident
        metadata = (truth_dir / "metadata.toml").read_text(encoding="utf-8")
        truth_file = truth_dir / "truth.txt"
        truth_text = truth_file.read_text(encoding="utf-8")
        truth = merge(
            (truth_stamp(a), truth_stamp(b))
            for a, b in re.findall(r"^start:\s*([^\r\n]+)\r?\nend:\s*([^\r\n]+)", truth_text, re.M)
        )
        if not truth and "# Verified: no ads in this episode." not in truth_text.splitlines():
            raise ValueError(f"No verified labels for {ident}")
        rec["show_id"] = re.search(r'^podcast_slug = "([^"]+)"', metadata, re.M)[1]
        rec["duration_ms"] = round(float(re.search(r"^duration = (\d+(?:\.\d+)?)", metadata, re.M)[1]) * 1000)
        editorial = complement(truth, rec["duration_ms"])
        episodes[ident] = rec
        cohorts["independent-minusPod"][ident] = Labels(truth, editorial, editorial, full=True)
        inputs[f"truth/{ident}"] = truth_file
    order = ("independent-minusPod", "targeted-human-review", "manifest-test-proxy", "manifest-val-proxy", "diverse-chapter-proxy")
    return episodes, {name: cohorts[name] for name in order}, rules, inputs


def complement(intervals, duration):
    return [
        (start, end)
        for start, end in zip([0] + [b for _, b in intervals], [a for a, _ in intervals] + [duration])
        if start < end
    ]


def token_marks(times, spans):
    found = np.zeros(len(times), dtype=bool)
    for start, end in spans:
        found |= (times >= start) & (times < end)
    return found


def score(cohort_name, cohort, episodes, results):
    counts = Counter()
    errors = [[], []]
    coverage = next(iter(cohort.values()))
    for ident, labels in cohort.items():
        rec, item = episodes[ident], results[ident]
        duration = rec["duration_ms"]
        pred = merge((max(0, a), min(duration, b)) for a, b in item["intervals"])
        scored = pred if labels.full else [
            p for p in pred if any(intersection(p, ref) for ref in labels.ads + labels.verified_negative)
        ]
        iou_pairs = pairs(scored, labels.ads, .3)
        counts["matched_iou"] += len(iou_pairs)
        counts["matched_overlap"] += len(pairs(scored, labels.ads, 0.0))
        counts["breaks_predicted"] += len(scored)
        counts["breaks_ref"] += len(labels.ads)
        counts["duration_ms"] += duration
        counts["ad_ms"] += total(labels.ads)
        counts["recovered_ad_ms"] += total(intersect_sets(pred, labels.ads))
        counts["predicted_skip_ms"] += total(pred)
        counts["editorial_ms"] += total(labels.editorial)
        counts["skipped_editorial_ms"] += total(intersect_sets(pred, labels.editorial))
        if labels.full and not labels.ads:
            counts["ad_free_eps"] += 1
            counts["ad_free_eps_skipped"] += bool(pred)
        for prediction, reference in iou_pairs:
            for index in (0, 1):
                errors[index].append(abs(prediction[index] - reference[index]) / 1000)
        if "token_counts" in item:
            counts.update(item["token_counts"].get(cohort_name, ()))
    tp, fp, fn = (counts[f"token_{key}"] for key in ("tp", "fp", "fn"))
    return {
        **counts,
        "episodes": len(cohort),
        "shows": len({episodes[ident]["show_id"] for ident in cohort}),
        "listening_hours": counts["duration_ms"] / 3_600_000,
        "token_f1": fraction(2 * tp, 2 * tp + fp + fn),
        "editorial_s_per_hr": None if coverage.chapter_proxy else fraction(
            counts["skipped_editorial_ms"] * 3600, counts["duration_ms"],
        ),
        "editorial_s_per_reviewed_editorial_hr": fraction(counts["skipped_editorial_ms"] * 3600, counts["editorial_ms"]),
        "ad_second_recall": fraction(counts["recovered_ad_ms"], counts["ad_ms"]),
        "break_precision": None if coverage.chapter_proxy else fraction(counts["matched_iou"], counts["breaks_predicted"]),
        "break_recall": fraction(counts["matched_iou"], counts["breaks_ref"]),
        "overlap_precision": None if coverage.chapter_proxy else fraction(counts["matched_overlap"], counts["breaks_predicted"]),
        "overlap_recall": fraction(counts["matched_overlap"], counts["breaks_ref"]),
        "start_mae_s": float(np.mean(errors[0])) if errors[0] else None,
        "end_mae_s": float(np.mean(errors[1])) if errors[1] else None,
        "ad_free_episode_rate": fraction(counts["ad_free_eps_skipped"], counts["ad_free_eps"]),
    }


def or_session(path, threads, xnnpack=False):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1 if xnnpack else threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    cpu = "CPUExecutionProvider"
    providers = [("XnnpackExecutionProvider", {"intra_op_num_threads": str(threads)}), cpu] if xnnpack else [cpu]
    session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    if xnnpack and "XnnpackExecutionProvider" not in session.get_providers():
        raise RuntimeError("XNNPACK session creation fell back to CPU")
    return session


def rules_replay(episodes, baseline, work):
    gradle_home = Path(os.environ.get("GRADLE_USER_HOME") or Path.home() / ".gradle")
    jars = gradle_home / "caches" / "modules-2" / "files-2.1"

    def jar(group, module, version):
        return next((jars / group / module / version).glob(f"*/{module}-{version}.jar"))

    kotlin = max(
        (jars / "org.jetbrains.kotlin" / "kotlin-compiler-embeddable").iterdir(),
        key=lambda path: tuple(int(x) for x in path.name.split(".")),
    ).name
    stdlib = jar("org.jetbrains.kotlin", "kotlin-stdlib", kotlin)
    deps = [
        stdlib, jar("org.jetbrains", "annotations", "23.0.0"), jar("com.squareup.moshi", "moshi", "1.15.2"),
        jar("com.squareup.okio", "okio-jvm", "3.7.0"),
    ]
    compiler = [
        jar("org.jetbrains.kotlin", "kotlin-compiler-embeddable", kotlin),
        jar("org.jetbrains.kotlin", "kotlin-script-runtime", kotlin),
        jar("org.jetbrains.kotlinx", "kotlinx-coroutines-core-jvm", "1.10.2"),
        *deps,
    ]
    java = Path(os.environ["JAVA_HOME"]) / "bin" / "java.exe"
    source = ROOT / "modules/services/repositories/src/main/java/au/com/shiftyjelly/pocketcasts/repositories/adskipping"
    sources = [source / "AdDetector.kt", source / "AdClassifierTypes.kt", Path(__file__).with_name("BenchmarkRules.kt")]
    output = work / "rules.jar"
    classpath = os.pathsep.join(map(str, deps))
    subprocess.run(
        [str(java), "-cp", os.pathsep.join(map(str, compiler)), "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
         "-no-stdlib", "-no-reflect", "-cp", classpath, "-d", str(output), *map(str, sources)],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    rows = [
        {k: rec[k] for k in ("episode_id", "segments", "silence_ranges_ms") if k in rec}
        for rec in episodes.values()
    ]
    result = subprocess.run(
        [str(java), "-Dfile.encoding=UTF-8", "-cp", os.pathsep.join((str(output), classpath)),
         "au.com.shiftyjelly.pocketcasts.repositories.adskipping.BenchmarkRulesKt"],
        input="\n".join(map(json.dumps, rows)) + "\n", capture_output=True, text=True, encoding="utf-8", check=True,
    )
    replay = {row["episode_id"]: row for row in map(json.loads, result.stdout.splitlines())}
    checked = set(replay) & set(baseline)
    mismatches = []
    for ident in sorted(checked):
        live = replay[ident]["intervals"]
        cached = [[p["start_ms"], p["end_ms"]] for p in baseline[ident]["intervals"]]
        if live != cached:
            mismatches.append(ident)
    return {
        ident: {"intervals": row["intervals"], "elapsed_s": row["elapsed_ns"] / 1e9, "windows": 1}
        for ident, row in replay.items()
    }, {"cached_episodes_checked": len(checked), "mismatched_episodes": mismatches,
        "detector_sha256": file_info(sources[0])["sha256"]}


def linear_episode(rec, model):
    start = time.perf_counter()
    silences = rec.get("silence_ranges_ms", [])
    utts = group_utterances(rec["segments"], silences)
    probs = [
        _softmax_sparse(
            model["weights"], model["bias"],
            _vectorize_sparse(utts, idx, silences, model["vocabulary"], model["idf"],
                              model["context_window_ms"], model["pause_gap_ms"]),
        )
        for idx in range(len(utts))
    ]
    pred = decode(utts, probs, dict(model["decoder"], _silences=silences))
    return {
        "intervals": [(item["start_ms"], item["end_ms"]) for item in pred],
        "elapsed_s": time.perf_counter() - start,
        "windows": len(utts),
    }


BERT_DECODER = {
    "start_threshold": .5, "continue_threshold": .35, "max_gap_ms": 8000, "min_duration_ms": 5000,
    "max_duration_ms": 300000, "silence_snap_window_ms": 3000,
}


def bert_episodes(episodes, directory):
    session = or_session(directory / "model_int8.onnx", 2)
    names = {i.name for i in session.get_inputs()}
    tok = Tokenizer.from_file(str(directory / "bert_fp32" / "tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.enable_padding(length=128)
    metadata = read_json(directory / "training_metadata.json")
    by_id = {}
    for ident, rec in episodes.items():
        begin = time.perf_counter()
        segments = rec["segments"]
        silences = rec.get("silence_ranges_ms", [])
        utts = group_utterances(segments, silences)
        ordered = sorted(segments, key=lambda s: s["start_ms"])
        starts = [s["start_ms"] for s in ordered]
        encoded = tok.encode_batch([
            build_context_text(
                ordered[:bisect_right(starts, u.end_ms + metadata["context_window_ms"])][
                    bisect_right(starts, u.start_ms - metadata["context_window_ms"] - 30_001):
                ],
                u.start_ms, u.end_ms, silence_ranges_ms=silences,
                context_window_ms=metadata["context_window_ms"], use_pause=metadata["use_pause"],
            )
            for u in utts
        ])
        probabilities = []
        runtime = 0.0
        for item in encoded:
            feed = {k: np.asarray([v], dtype=np.int64) for k, v in (
                ("input_ids", item.ids), ("attention_mask", item.attention_mask), ("token_type_ids", item.type_ids),
            ) if k in names}
            tick = time.perf_counter()
            logits = session.run(None, feed)[0].reshape(-1)
            runtime += time.perf_counter() - tick
            exp = np.exp(logits - logits.max())
            probabilities.append(exp / exp.sum())
        pred = decode(utts, probabilities, dict(BERT_DECODER, _silences=silences))
        by_id[ident] = {
            "intervals": [(p["start_ms"], p["end_ms"]) for p in pred],
            "elapsed_s": runtime, "pipeline_elapsed_s": time.perf_counter() - begin, "windows": len(utts),
        }
    return by_id


def bounds(units):
    return np.asarray([(u.start_ms, u.end_ms) for u in units], dtype=np.int64)


def phrase_units(segments, silences):
    """Mirror the Dimensity phrase builder, preserving coarse source cues."""
    if not segments:
        return []
    if np.median([s["end_ms"] - s["start_ms"] for s in segments]) >= 2500:
        return [NumberedUtterance(i, s["start_ms"], s["end_ms"], s["text"].strip()) for i, s in enumerate(segments)]
    silences = sorted((a, b) for a, b in silences if b - a >= 500)
    units, phrase = [], []
    word_count = silence_index = start = end = 0
    for seg in segments:
        text = seg["text"].strip()
        words = len(text.split())
        a, b = seg["start_ms"], seg["end_ms"]
        while silence_index < len(silences) and silences[silence_index][1] < end:
            silence_index += 1
        pause = a - end >= 500 or (a >= end and silence_index < len(silences) and silences[silence_index][0] <= a)
        exceeds_limits = max(end, b) - start > 2000 or word_count + words > 8
        if phrase and (pause or phrase[-1].endswith((".", "?", "!")) or exceeds_limits):
            units.append(NumberedUtterance(len(units), start, end, " ".join(phrase)))
            phrase, word_count = [], 0
        start, end = (start, max(end, b)) if phrase else (a, b)
        phrase.append(text)
        word_count += words
    units.append(NumberedUtterance(len(units), start, end, " ".join(phrase)))
    return units


def tokenize_units(segments, units, tok):
    all_ids, all_times, all_owners = [], [], []
    cursor = 0
    # Map tokens to ASR words or interpolated positions inside source cues.
    for index, (utterance, encoded) in enumerate(zip(units, tok.encode_batch(
        [" " + u.text for u in units], add_special_tokens=False,
    ))):
        char_start, char_end, start_times, durations = [], [], [], []
        position = 1
        while position <= len(utterance.text):
            seg = segments[cursor]
            text = seg["text"].strip()
            assert utterance.text[position - 1:position - 1 + len(text)] == text
            char_start.append(position)
            char_end.append(position + len(text))
            start_times.append(seg["start_ms"])
            durations.append(seg["end_ms"] - seg["start_ms"])
            cursor += 1
            position += len(text) + 1
        for lo, hi in encoded.offsets:
            midpoint = (lo + hi) / 2
            idx = min(len(char_end) - 1, bisect_right(char_end, midpoint))
            weight = min(1.0, max(0.0, (midpoint - char_start[idx]) / (char_end[idx] - char_start[idx])))
            all_times.append(round(start_times[idx] + weight * durations[idx]))
        all_ids.extend(encoded.ids)
        all_owners.extend([index] * len(encoded.ids))
    assert cursor == len(segments), (cursor, len(segments))
    return np.array(all_ids, dtype=np.int64), np.array(all_times), np.array(all_owners), bounds(units)


def prepare_tokens(rec, tok, fine=False):
    return prepare_episode(rec, tok, (fine,))[fine]


def prepare_episode(rec, tok, modes):
    silences = rec.get("silence_ranges_ms", [])
    segments = sorted(
        (s for s in rec["segments"] if s["start_ms"] >= 0 and s["end_ms"] > s["start_ms"] and s["text"].strip()),
        key=lambda s: (s["start_ms"], s["end_ms"]),
    )
    tokenized = {
        fine: tokenize_units(
            segments, phrase_units(segments, silences) if fine else group_utterances(segments, silences), tok,
        )
        for fine in modes
    }
    if not silences:
        silences = [
            (a["end_ms"], b["start_ms"]) for a, b in zip(segments, segments[1:])
            if b["start_ms"] - a["end_ms"] >= 700
        ]
    return {fine: data + (silences,) for fine, data in tokenized.items()}


def window_starts(n, stride):
    return [*range(0, max(0, n - BODY), stride), max(0, n - BODY)] if n >= 80 else []


def label_probs(logits):
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def ad_probs(logits):
    return label_probs(logits)[..., 1]


def window_feed(ids, cls, sep, mask):
    x = np.concatenate(([cls], ids, [sep]))[None, :]
    return {"input_ids": x, "attention_mask": np.ones_like(x)} if mask else {"input_ids": x}


def snap_pair(start, end, prev_end, next_start, silences, min_len):
    start_candidates = [b for _, b in silences if prev_end <= b < end and abs(start - b) <= 3000]
    left = min(start_candidates, key=lambda b: abs(b - start), default=start)
    end_candidates = [a for a, _ in silences if left < a <= next_start and abs(end - a) <= 3000]
    right = min(end_candidates, key=lambda a: abs(a - end), default=end)
    return (left, right) if right - left >= min_len else (start, end)


def sponsor_decode(units, owners, p_token, silences, duration, threshold, fine, snap_silence):
    if not len(units) or not len(p_token):
        return []
    count = np.bincount(owners, minlength=len(units))
    p_unit = np.bincount(owners, weights=p_token[:, 1], minlength=len(units)) / np.maximum(1, count)
    if fine:
        starts, ends = units.T
        center = (starts + ends) // 2
        order = np.argsort(center, kind="stable")
        ordered_centers = center[order]
        prefix = np.r_[0.0, np.cumsum(p_unit[order])]
        lo = np.searchsorted(ordered_centers, center - 1750)
        hi = np.searchsorted(ordered_centers, center + 1750, side="right")
        smooth = (prefix[hi] - prefix[lo]) / (hi - lo)
        promo = np.bincount(owners, weights=p_token[:, 2], minlength=len(units)) / np.maximum(1, count)
    else:
        smooth = (p_unit + np.r_[0, p_unit[:-1]][:len(p_unit)] + np.r_[p_unit[1:], 0][:len(p_unit)])
        smooth /= np.ones(len(p_unit)) + (np.arange(len(p_unit)) > 0) + (np.arange(len(p_unit)) < len(p_unit) - 1)
    flagged = (smooth >= threshold) | ((p_unit >= threshold) & (smooth >= threshold * .75))
    spans = []
    for i in np.flatnonzero(flagged):
        start, end = units[i]
        if spans and start - spans[-1][1] <= 8000:
            spans[-1][1] = max(end, spans[-1][1]) if fine else end
            spans[-1][3] = i
        else:
            spans.append([start, end, i, i])
    eligible = []
    for start, end, first, last in spans:
        length = end - start
        min_len = 10_000 if fine and p_unit[first:last + 1].mean() >= .75 else 20_000
        if length >= min_len:
            eligible.append((start, end, first, last, min_len))
    intervals = []
    for i, (start, end, first, last, minimum) in enumerate(eligible):
        prev_end = intervals[-1][1] if intervals else 0
        next_start = eligible[i + 1][0] if i + 1 < len(eligible) else duration
        # The app can attach a single immediately adjacent self-promo phrase to either side.
        if fine and first > 0 and promo[first - 1] >= .75:
            a, b = units[first - 1]
            if a >= prev_end and 0 <= start - b <= 500 and start - a <= 2000:
                start = a
        if fine and last + 1 < len(units) and promo[last + 1] >= .75:
            a, b = units[last + 1]
            if b <= next_start and 0 <= a - end <= 500 and b - end <= 2000:
                end = b
        if snap_silence:
            start, end = snap_pair(start, end, prev_end, next_start, silences, minimum)
        intervals.append((int(start), int(end)))
    return intervals


def measure_samples(model, feeds, threads, xnnpack=False):
    session = or_session(model, threads, xnnpack)
    for feed in feeds[:3]:
        session.run(None, feed)
    elapsed, samples = [], []
    for feed in feeds:
        tick = time.perf_counter()
        logits = session.run(None, feed)[0]
        elapsed.append(time.perf_counter() - tick)
        samples.append(ad_probs(logits))
    return {
        "sample_windows": len(elapsed), "mean_ms": float(np.mean(elapsed) * 1000),
        "p50_ms": float(np.median(elapsed) * 1000),
    }, samples


def sample_latency(model, feeds, reference, threads, xnnpack=False):
    result, samples = measure_samples(model, feeds, threads, xnnpack)
    result["max_delta_paid_probability"] = max(
        float(np.abs(sample - ref).max()) for sample, ref in zip(samples, reference, strict=True)
    )
    return result


def sponsorsieve_episodes(episodes, cohorts, directory, teacher, accuracy_threads, checkpoint):
    path = directory / "model_int8.onnx"
    cfg = read_json(directory / "config.json")
    cls, sep = cfg["cls_token_id"], cfg["sep_token_id"]
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    session = or_session(path, accuracy_threads)
    needs_mask = "attention_mask" in {i.name for i in session.get_inputs()}
    keys = [(stride, fine, .6, True) for stride in STRIDES for fine in (False, True)]
    if teacher:
        keys.extend((stride, fine, .5, False) for stride in STRIDES for fine in (False, True))
    variants = {key: {} for key in keys}
    by_episode = defaultdict(list)
    for cohort_name, cohort in cohorts.items():
        for ident, labels in cohort.items():
            by_episode[ident].append((cohort_name, labels))
    feeds, refs = [], []
    warmed = False
    equal_streams = 0
    timings = {}
    independent_count = len(cohorts["independent-minusPod"])
    for index, (ident, rec) in enumerate(episodes.items()):
        tokenized = prepare_episode(rec, tok, (False, True))
        shared = np.array_equal(tokenized[False][0], tokenized[True][0])
        equal_streams += int(shared)
        batch_cache = {False: {}, True: {}}
        duration = rec["duration_ms"]
        for use_fine, (ids, times, owners, units, silences) in tokenized.items():
            starts = {stride: window_starts(len(ids), stride) for stride in STRIDES}
            cache = batch_cache[False if shared else use_fine]
            for start in sorted(set(starts[512]) | set(starts[768])):
                if start in cache:
                    continue
                x = window_feed(ids[start:start + BODY], cls, sep, needs_mask)
                if not warmed:
                    for _ in range(3):
                        session.run(None, x)
                    warmed = True
                tick = time.perf_counter()
                logits = session.run(None, x)[0]
                elapsed = time.perf_counter() - tick
                p = label_probs(logits)[0]
                cache[start] = p[1:-1], elapsed
                # Same full-length inputs distributed over the independent set for thread sweeps.
                if not use_fine and index < independent_count and x["input_ids"].shape[1] == 1024 and start in starts[512][:2]:
                    feeds.append(x)
                    refs.append(p[None, :, 1])
            for stride in STRIDES:
                accum = np.zeros((len(ids), 3))
                count = np.zeros(len(ids))
                elapsed_s = 0.0
                for start in starts[stride]:
                    p, runtime = cache[start]
                    accum[start:start + len(p)] += p
                    count[start:start + len(p)] += 1
                    elapsed_s += runtime
                token_p = accum / np.maximum(1, count[:, None])
                for key in (k for k in keys if (k[0], k[1]) == (stride, use_fine)):
                    _, _, threshold, snap_silence = key
                    pred = sponsor_decode(
                        units, owners, token_p if starts[stride] else np.empty((0, 3)),
                        silences, duration, threshold, use_fine, snap_silence,
                    )
                    token_counts = {}
                    for cohort_name, labels in by_episode[ident]:
                        if labels.chapter_proxy:
                            continue
                        pos = token_marks(times, labels.ads)
                        neg = token_marks(times, labels.verified_negative) & ~pos
                        predicted = token_p[:, 1] >= threshold
                        token_counts[cohort_name] = {
                            "token_tp": int(np.count_nonzero(predicted & pos)),
                            "token_fp": int(np.count_nonzero(predicted & neg)),
                            "token_fn": int(np.count_nonzero(~predicted & pos)),
                        }
                    variants[key][ident] = {
                        "intervals": pred, "elapsed_s": elapsed_s, "windows": len(starts[stride]),
                        "token_counts": token_counts,
                    }
        if (index + 1) % 5 == 0 or index + 1 == len(episodes):
            print(f"  {directory.name}: {index + 1}/{len(episodes)} episodes", flush=True)
        if index + 1 == independent_count:
            timings = {"CPU 1t": sample_latency(path, feeds, refs, 1), "CPU 2t": sample_latency(path, feeds, refs, 2)}
            if "XnnpackExecutionProvider" in ort.get_available_providers():
                timings["XNNPACK 2t"] = sample_latency(path, feeds, refs, 2, xnnpack=True)
            if max(timings[name]["max_delta_paid_probability"] for name in ("CPU 1t", "CPU 2t")) > 1e-5:
                raise RuntimeError("CPU thread counts changed the sampled paid-ad probabilities")
            checkpoint(variants, timings, equal_streams)
    return variants, timings, equal_streams


def model_files(engine, directory):
    if engine == RULES:
        return []
    if engine == LINEAR:
        return [directory / "linear_model.json"]
    if engine == BERT:
        return [directory / "model_int8.onnx", directory / "bert_fp32" / "tokenizer.json",
                directory / "bert_fp32" / "config.json"]
    return [directory / name for name in ("model_int8.onnx", "tokenizer.json", "config.json")]


def retime_sponsorsieve(model, directory, episodes, independent):
    path = directory / "model_int8.onnx"
    cfg = read_json(directory / "config.json")
    tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    mask = model["engine"] == TEACHER
    feeds = []
    for ident in independent:
        ids, *_ = prepare_tokens(episodes[ident], tok)
        for start in window_starts(len(ids), 512)[:2]:
            if len(ids) - start >= BODY:
                feeds.append(window_feed(ids[start:start + BODY], cfg["cls_token_id"], cfg["sep_token_id"], mask))
    two_thread, references = measure_samples(path, feeds, 2)
    two_thread["max_delta_paid_probability"] = 0.0
    model["sampled_ep_latency"] = {
        "CPU 1t": sample_latency(path, feeds, references, 1), "CPU 2t": two_thread,
    }
    if "XnnpackExecutionProvider" in ort.get_available_providers():
        model["sampled_ep_latency"]["XNNPACK 2t"] = sample_latency(path, feeds, references, 2, xnnpack=True)
    for row in model["variants"]:
        for metric in row["cohorts"].values():
            if "accuracy_scan_seconds" not in metric:
                metric["accuracy_scan_seconds"] = metric.pop("measured_s")
                metric["accuracy_scan_ms_per_window"] = metric["cpu2_ms_per_window"]
            metric["cpu2_latency_basis"] = "matched_sample"
            metric["cpu2_ms_per_window"] = two_thread["mean_ms"]
            metric["cpu2_s_per_audio_hr"] = fraction(
                two_thread["mean_ms"] * metric["windows"] / 1000, metric["listening_hours"],
            )
    return model


def cohort_latency(records, metrics):
    windows = sum(row["windows"] for row in records)
    seconds = sum(row["elapsed_s"] for row in records)
    return {
        "windows": windows, "measured_s": seconds, "cpu2_ms_per_window": fraction(1000 * seconds, windows),
        "cpu2_s_per_audio_hr": fraction(seconds, metrics["listening_hours"]),
    }


def evaluate_engine(engine, directory, episodes, cohorts, rules, work, accuracy_threads):
    files = {p.name: file_info(p) for p in model_files(engine, directory)}
    artifact = files.get("model_int8.onnx") or files.get("linear_model.json") or {"bytes": 0}
    stats = {
        "engine": engine,
        "model_mib": artifact["bytes"] / 2 ** 20,
        "total_artifact_mib": sum(item["bytes"] for item in files.values()) / 2 ** 20,
        "files": files,
    }

    def result(variants, selected_cohorts):
        rows = []
        for (stride, fine, threshold, snap_silence), pred in variants.items():
            measurements = {}
            for name, cohort in selected_cohorts.items():
                metrics = score(name, cohort, episodes, pred)
                latency = cohort_latency([pred[e] for e in cohort], metrics)
                if "sampled_ep_latency" in stats:
                    latency["accuracy_scan_ms_per_window"] = latency["cpu2_ms_per_window"]
                    latency["accuracy_scan_seconds"] = latency.pop("measured_s")
                    sample_ms = stats["sampled_ep_latency"]["CPU 2t"]["mean_ms"]
                    latency["cpu2_ms_per_window"] = sample_ms
                    latency["cpu2_s_per_audio_hr"] = fraction(sample_ms * latency["windows"] / 1000, metrics["listening_hours"])
                    latency["cpu2_latency_basis"] = "matched_sample"
                measurements[name] = metrics | latency
            rows.append({
                "stride": stride, "decoder": "fine" if fine else "coarse" if stride else "native",
                "threshold": threshold, "silence_snap": snap_silence, "cohorts": measurements, "episodes": pred,
            })
        return stats | {"variants": rows}

    if engine == RULES:
        output, stats["rules_parity"] = rules_replay(episodes, rules, work)
        variants = {(None, False, None, False): output}
    elif engine == LINEAR:
        model = read_json(directory / "linear_model.json")
        variants = {(None, False, None, False): {e: linear_episode(r, model) for e, r in episodes.items()}}
        stats["decoder"] = model["decoder"]
    elif engine == BERT:
        variants = {(None, False, None, False): bert_episodes(episodes, directory)}
        stats["decoder"] = BERT_DECODER
    else:
        stats["accuracy_scan_threads"] = accuracy_threads

        def checkpoint(variants, timings, equal_streams):
            stats["sampled_ep_latency"] = timings
            stats["identical_token_stream_episodes"] = equal_streams
            independent = {"independent-minusPod": cohorts["independent-minusPod"]}
            write_json(work / f"{engine}.independent.json", result(variants, independent))
            print(f"  {engine}: independent checkpoint saved", flush=True)

        variants, stats["sampled_ep_latency"], stats["identical_token_stream_episodes"] = sponsorsieve_episodes(
            episodes, cohorts, directory, engine == TEACHER, accuracy_threads, checkpoint,
        )
    return result(variants, cohorts)


def select_recommendation(models, cohort, candidate_verified):
    if any(name not in models for name in (TEACHER, *STUDENTS)):
        return []
    configs = []
    for engine in (TEACHER, *STUDENTS):
        for row in models[engine]["variants"]:
            if row["threshold"] == .6:
                configs.append((engine, row, row["cohorts"][cohort]))
    # Near-equivalence margin predeclared in the report. Rank only configurations that keep
    # at least 95% of the incumbent recall, with no new ad-free false skips and little added loss.
    incumbent = next(m for m in configs if m[0] == STUDENTS[0] and m[1]["stride"] == 768 and m[1]["decoder"] == "coarse")
    ref = incumbent[2]
    eligible = [
        item for item in configs
        if (item[0] != STUDENTS[1] or candidate_verified)
        and item[2]["ad_second_recall"] >= ref["ad_second_recall"] * .95
        and item[2]["break_recall"] >= ref["break_recall"] - .05
        and item[2]["break_precision"] >= ref["break_precision"] - .05
        and item[2]["editorial_s_per_hr"] <= ref["editorial_s_per_hr"] + 2.0
        and item[2]["ad_free_eps_skipped"] <= ref["ad_free_eps_skipped"]
    ]
    winner = min(
        eligible,
        key=lambda m: (models[m[0]]["model_mib"], m[2]["editorial_s_per_hr"], -m[2]["ad_second_recall"],
                       m[2]["cpu2_s_per_audio_hr"]),
    )
    engine, row, metric = winner
    description = f"`{engine}`, {row['decoder']} decoding, stride {row['stride']}, CPU EP"
    incumbent_size = models[STUDENTS[0]]["model_mib"]
    candidate_size = models[STUDENTS[1]]["model_mib"]
    return [
        f"**Candidate for deployment** — {description}. On the independent replay it recovered "
        f"{metric['ad_second_recall']:.1%} of paid-ad seconds, skipped {metric['editorial_s_per_hr']:.2f} "
        f"editorial seconds per listening hour and projected {metric['cpu2_s_per_audio_hr']:.2f} CPU seconds "
        f"per listening hour at two threads.",
        "",
        f"The rank-128 graph is {1 - candidate_size / incumbent_size:.1%} smaller than the current 7L graph. "
        "For this benchmark, a smaller model qualifies if it keeps at least 95% of incumbent ad-second recall, "
        "stays within five points of its break precision and recall, adds at most 2 editorial seconds/hour "
        "and causes no additional ad-free episode false skips. The reference is 7L-v4, coarse, stride 768. "
        "Choose the smallest qualifying model, then lower editorial loss, higher ad recall and lower runtime.",
        "",
        "Scores use one independent corpus to compare multiple configurations. Confirm the selected "
        "configuration on another fully labelled corpus and time it on the target handset.",
        "",
    ]


def format_cell(value, percent=False):
    if value is None:
        return "—"
    return f"{value:.1%}" if percent else f"{value:.2f}"


def cpu_name():
    if sys.platform == "win32":
        from winreg import HKEY_LOCAL_MACHINE, OpenKey, QueryValueEx

        with OpenKey(HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def report(payload):
    models = payload["models"]
    lines = [
        "# Podcast ad-skipping engine comparison · 2026-12-08",
        "",
        f"Measurements ran on {payload['cpu']} with Python {payload['python']} and "
        f"ONNX Runtime {payload['onnxruntime']}. This build exposes {', '.join(payload['providers'])}.",
        "",
    ]
    if "XnnpackExecutionProvider" not in payload["providers"]:
        lines += ["XNNPACK is unavailable in this environment. The provider was excluded from timing and accuracy runs.", ""]
    if payload.get("candidate_validation"):
        v = payload["candidate_validation"]
        lines += [
            f"The rank-128 export {'passed' if v['passed'] else 'failed'} equivalence verification over "
            f"{v['windows']} real transcript windows. "
            f"PyTorch vs FP32 ONNX maximum absolute logit delta was {v['fp32_max_logit_delta']:.3g}. "
            f"INT8 vs FP32 token argmax agreement was {v['int8_argmax_agreement']:.2%}. "
            f"At the 0.60 threshold, paid-ad decisions agreed {v['int8_threshold_0_6_agreement']:.2%} of the time. "
            f"Paid-ad probability MAE was {v['int8_paid_probability_mae']:.4f}.",
            "",
        ]
    lines += select_recommendation(
        models, "independent-minusPod", payload.get("candidate_validation", {}).get("passed", False),
    )
    lines += [
        "## Corpus and scoring",
        "",
        "- Independent MinusPod uses the same saved word-timed transcript per episode for all engines. "
        "The human-reviewed truth files supply whole-episode ad spans and two explicit ad-free markers. "
        "These episodes and named shows are outside the v4/v5 training cache. The upstream teacher's original training set is unverified.",
        "- Targeted review scores known ranges from `holdout_review.json`. Uncertain ranges are omitted. "
        "House promos count as negatives for paid-ad token/break scoring, and are excluded from editorial loss. "
        "Confirmed editorial skip seconds divided by whole-episode hours is a lower bound. "
        "Break precision is scoped to predictions touching known ranges. Raw predicted boundaries are used for IoU and MAE.",
        "- The manifest test and validation groups have no annotations in the raw transcript file. "
        "`corpus_cleaned_v2.jsonl` supplies weak proxy labels and presumed editorial complements. "
        "All 24 paid-ad proxy ranges exactly match ranges from the frozen rules baseline. This makes rules accuracy "
        "circular on these groups. Their ad-free rates mean episodes with no proxy paid-ad intervals.",
        "- The diverse RSS corpus has no show/episode ID overlap with the split manifest. Its 29 chapter-labelled "
        "episodes form a separate positive-only replay. The other 222 episodes have no reliable labels. "
        "The chapter cohort supports recall and matched boundary errors. Other requested accuracy metrics have no ground truth there.",
        "- The v4/v5 cache includes 418 episodes, including every reviewed human candidate and every diverse RSS episode. "
        "Twelve manifest-test episodes and all 18 manifest-validation episodes also fall in the cache's training shows. "
        "The other six manifest-test episodes fall in the distillation validation shows. "
        "These replay sources measure agreement and provide no independent estimate for the students.",
        "- Rank-128 distillation reuses the exact v4 cache and logged command settings on the RTX 5060 Ti. "
        "Training uses six main epochs, two QAT epochs, batches of eight with two-step accumulation, "
        "learning rate 5e-5, seed 42, ASR augmentation 0.25, negative ratio 2 and hard-negative limit 800. "
        "The existing rank-specific path adds embedding-output alignment and applies a 2.5× learning-rate multiplier "
        "to the embedding parameters. Both 7L runs export the fast block-attention graph.",
        "- Exact current Kotlin `AdDetector` runs on each transcript. For parity, the report counts matching intervals "
        "against the frozen baseline on the overlapping episodes. Tier 1 uses the package decoder and sparse Python reference. "
        "Tier 2 uses fixed 128-token ONNX input, the trained 15 s context and an explicit 0.50/0.35 start/continue "
        "threshold, 8 s gap, 5–300 s span and 3 s silence snap. The saved BERT model has no deployed decoder specification.",
        "- SponsorSieve uses 1,024-token windows with edge specials, an anchored final window, and mean class "
        "probability over overlapping windows. The coarse decoder averages neighboring utterances. "
        "The fine decoder mirrors the Kotlin phrase builder and post-processing. It groups approximately 2 s "
        "phrases on word-timed input, preserves coarse source cues, averages unit midpoints in a centered 3.5 s window "
        "and accepts 10–20 s spans at a mean confidence of at least 0.75 across all units in the span. "
        "It can attach one short adjacent high-confidence self-promo phrase per edge. Both decoders allow an 8 s gap "
        "and a 20 s standard minimum. Matched settings use 0.60 and directional 3 s silence snap. "
        "Extra teacher rows use the upstream 0.50 threshold without silence snapping. "
        "Publisher chapter edges are withheld from decoders.",
        "- Paid-ad token F1 uses token midpoint and the row's probability threshold, prior to span decoding. "
        "Break matching maximizes one-to-one matches then total IoU, with IoU ≥0.30 and any positive overlap scored separately. "
        "Boundary MAE uses matched IoU ≥0.30 pairs. Ad-free false-skip rate is the fraction with any proposed skip.",
        "- Times are warmed desktop CPU calls, with one inter-op thread and spinning disabled. SponsorSieve and BERT "
        "time ORT calls. Rules time a Kotlin episode, and Tier 1 times the Python utterance pipeline. "
        "Projected seconds/audio hour multiply mean call cost by the actual calls/listening-hour for the cohort. "
        "For SponsorSieve, the CPU-2t table uses a separately timed matched sample and the full replay's "
        "actual call density. The thread sweep measures the same real 1,024-token "
        "windows for all SponsorSieve engines. These results exclude ASR, model load and handset runtime.",
        "",
        "## Model sizes",
        "",
        "| Engine | Graph or linear package (MiB) | With tokenizer and config (MiB) |",
        "|---|---:|---:|",
    ]
    for name, model in models.items():
        lines.append(f"| {name} | {model['model_mib']:.3f} | {model['total_artifact_mib']:.3f} |")
    if RULES in models:
        parity = models[RULES]["rules_parity"]
        mismatch = len(parity["mismatched_episodes"])
        lines += ["", f"Rules parity matched {parity['cached_episodes_checked'] - mismatch}/"
                  f"{parity['cached_episodes_checked']} frozen episode outputs. Kotlin detector SHA-256 "
                  f"`{parity['detector_sha256']}`."]
    for cohort, summary in payload["cohorts"].items():
        lines += [
            "", f"## {cohort}", "",
            f"{summary['episodes']} episodes · {summary['shows']} shows · {summary['hours']:.2f} hours · "
            f"{summary['labelled_ads']} paid-ad breaks · {summary['labelled_editorial_minutes']:.2f} labelled editorial minutes",
            "",
            "| Engine | Decoder | Stride | P(ad) | Token F1 | Editorial s/h | Ad-sec R | IoU P | IoU R | "
            "Overlap P | Overlap R | Start MAE s | End MAE s | Ad-free FP | CPU 2t ms/call | CPU s/h |",
            "|" + "---|" * 16,
        ]
        percentages = {"token_f1", "ad_second_recall", "break_precision", "break_recall", "overlap_precision",
                       "overlap_recall", "ad_free_episode_rate"}
        for name, model in models.items():
            for row in model["variants"]:
                result = row["cohorts"][cohort]
                cells = [format_cell(result[field], field in percentages) for field in ACC_FIELDS]
                if result.get("ad_free_eps"):
                    cells[-1] += f" ({result.get('ad_free_eps_skipped', 0)}/{result['ad_free_eps']})"
                prefix = [name, row["decoder"], str(row["stride"] or "—"), format_cell(row["threshold"])]
                cells += [format_cell(result["cpu2_ms_per_window"]), format_cell(result["cpu2_s_per_audio_hr"])]
                lines.append("| " + " | ".join(prefix + cells) + " |")
    lines += [
        "", "## SponsorSieve provider and thread sweep", "",
        "The table uses matched real windows and the independent cohort's call density.",
        "",
        "| Engine | EP | Stride | Sample windows | Mean ms/window | P50 ms/window | Projected CPU s/h | Max delta in P(ad) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, model in models.items():
        for ep, sample in model.get("sampled_ep_latency", {}).items():
            for stride in STRIDES:
                variant = next(r for r in model["variants"] if r["stride"] == stride)
                cohort = variant["cohorts"]["independent-minusPod"]
                projected = sample["mean_ms"] * cohort["windows"] / (1000 * cohort["listening_hours"])
                lines.append(f"| {name} | {ep} | {stride} | {sample['sample_windows']} | {sample['mean_ms']:.2f} | "
                             f"{sample['p50_ms']:.2f} | {projected:.2f} | {sample['max_delta_paid_probability']:.3g} |")
    if STUDENTS[1] in models:
        lines += ["", "## Rank-128 export hashes", "", "| File | Bytes | SHA-256 |", "|---|---:|---|"]
        for name, info in models[STUDENTS[1]]["files"].items():
            lines.append(f"| `{name}` | {info['bytes']:,} | `{info['sha256']}` |")
    if payload["missing"]:
        lines += ["", "Pending models: " + ", ".join(payload["missing"]) + "."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path.home() / "pocket-casts-ad-corpus")
    parser.add_argument("--scratch", type=Path, default=Path.home() / ".t3" / "scratch")
    parser.add_argument("--engines", nargs="+", default=[RULES, LINEAR, BERT, *STUDENTS, TEACHER])
    parser.add_argument("--accuracy-threads", type=int, choices=(2, 4, 8), default=2)
    parser.add_argument("--skip-report", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--retime", action="store_true", help="Re-time completed SponsorSieve runs on identical windows")
    args = parser.parse_args()
    work = args.corpus / "benchmark_comparison_20261208_work"
    work.mkdir(exist_ok=True)
    episodes, cohorts, rules, inputs = load_corpora(args.corpus, args.scratch)
    independent = cohorts["independent-minusPod"]
    episodes = {e: episodes[e] for e in list(independent) + [e for e in episodes if e not in independent]}
    all_engines = [RULES, LINEAR, BERT, TEACHER, *STUDENTS]
    for engine in args.engines if not args.render_only else []:
        if engine not in all_engines:
            parser.error(f"Unknown engine {engine!r}")
        directory = args.corpus / "models" / engine
        if engine == TEACHER:
            directory = ROOT / "modules/services/repositories/build/generated/sponsorsieve-assets" / engine
        output = work / f"{engine}.json"
        if any(not p.is_file() for p in model_files(engine, directory)):
            print(f"  {engine}: model inputs missing", flush=True)
            continue
        if args.retime and engine in (TEACHER, *STUDENTS):
            print(f"Timing {engine}", flush=True)
            write_json(output, retime_sponsorsieve(read_json(output), directory, episodes, independent))
            continue
        print(f"Running {engine}", flush=True)
        try:
            result = evaluate_engine(engine, directory, episodes, cohorts, rules, work, args.accuracy_threads)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(exc.stderr) from exc
        write_json(output, result)
    if args.skip_report:
        return
    payload = {
        "python": platform.python_version(),
        "cpu": cpu_name(),
        "onnxruntime": ort.__version__,
        "providers": ort.get_available_providers(),
        "inputs": {key: file_info(path) for key, path in inputs.items()},
        "cohorts": {
            name: {
                "episodes": len(cohort), "shows": len({episodes[e]["show_id"] for e in cohort}),
                "hours": sum(episodes[e]["duration_ms"] for e in cohort) / 3_600_000,
                "labelled_ads": sum(len(label.ads) for label in cohort.values()),
                "labelled_editorial_minutes": sum(total(label.editorial) for label in cohort.values()) / 60_000,
            }
            for name, cohort in cohorts.items()
        },
        "models": {e: read_json(work / f"{e}.json") for e in all_engines if (work / f"{e}.json").is_file()},
    }
    payload["missing"] = [e for e in all_engines if e not in payload["models"]]
    verification = args.corpus / "models" / STUDENTS[1] / "onnx_equivalence.json"
    if verification.is_file():
        payload["candidate_validation"] = read_json(verification)
    write_json(args.corpus / "benchmark_comparison_20261208.json", payload)
    (args.corpus / "benchmark_comparison_20261208.md").write_text(report(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
