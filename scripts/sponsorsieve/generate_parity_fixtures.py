"""Generate upstream reference parity fixtures for SponsorSieve INT8 tests."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


def window_starts(n: int, size: int, stride: int) -> list[int]:
    if n <= size:
        return [0]
    starts = list(range(0, n - size, stride))
    starts.append(n - size)
    return starts


def segments_to_spans(
    segments: list[dict],
    probs: list[float],
    threshold: float = 0.5,
    max_gap: float = 8.0,
    min_length: float = 20.0,
    smooth: int = 1,
) -> list[dict]:
    n = len(probs)
    if smooth > 0:
        sm = [
            sum(probs[max(0, i - smooth) : min(n, i + smooth + 1)])
            / (min(n, i + smooth + 1) - max(0, i - smooth))
            for i in range(n)
        ]
    else:
        sm = list(probs)
    flags = [(sm[i] >= threshold) or (probs[i] >= threshold and sm[i] >= threshold * 0.75) for i in range(n)]
    spans: list[list] = []
    for seg, p, f in zip(segments, probs, flags):
        if not f:
            continue
        if spans and seg["start"] - spans[-1][1] <= max_gap:
            spans[-1][1] = seg["end"]
            spans[-1][2].append(p)
        else:
            spans.append([seg["start"], seg["end"], [p]])
    return [
        {"start": s, "end": e, "score": round(sum(ps) / len(ps), 6)}
        for s, e, ps in spans
        if e - s >= min_length
    ]


def main():
    weights_dir = Path(sys.argv[1])
    repo = Path(__file__).resolve().parents[2]
    out_dir = repo / "modules/services/repositories/src/test/resources/sponsorsieve"
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(weights_dir / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()

    tokenizer_samples = [
        " Welcome back to the show, everyone.",
        " This episode is brought to you by BetterHelp! Visit betterhelp.com/podcast for 10% off your first month.",
        " Don't you hate it when you're trying to sleep and you can't stop thinking?",
        " Use promo code PODCAST2026 at checkout—that's P-O-D-C-A-S-T-2-0-2-6.",
        "   multiple   spaces     and\ttabs\nnewlines",
        " Café naïve résumé — “smart quotes” ‘single’ … $99.99 €42.50 🚀",
        " 100,000+ listeners already switched. Call 1-800-555-0199 today!",
        " Check [CLS] or |||EMAIL_ADDRESS||| edge cases.",
        "",
        " ",
    ]
    tokenizer_cases = [
        {"text": s, "ids": tok.encode(s, add_special_tokens=False).ids}
        for s in tokenizer_samples
    ]
    (out_dir / "tokenizer_cases.json").write_text(json.dumps(tokenizer_cases, indent=2), encoding="utf-8")

    span_cases = []
    rng = np.random.default_rng(42)
    # Deterministic edge cases: gap merging, smoothing single stray hit, isolated spike rejection, min_length drop
    edge_segments = [
        {"start": i * 6.0, "end": (i + 1) * 6.0, "text": f"seg {i}"}
        for i in range(12)
    ]
    edge_probs_list = [
        [0.05, 0.05, 0.85, 0.88, 0.90, 0.85, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],  # 24s ad
        [0.05, 0.05, 0.95, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],  # isolated spike -> rejected
        [0.05, 0.80, 0.82, 0.10, 0.85, 0.88, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],  # 6s gap <= 8s -> merged
        [0.05, 0.80, 0.82, 0.05, 0.05, 0.85, 0.88, 0.05, 0.05, 0.05, 0.05, 0.05],  # 12s gap > 8s -> split & both < 20s dropped
        [0.05, 0.80, 0.82, 0.84, 0.86, 0.05, 0.05, 0.85, 0.88, 0.90, 0.87, 0.05],  # two separate >= 20s ads
    ]
    for probs in edge_probs_list:
        span_cases.append(
            {
                "segments": edge_segments,
                "probs": probs,
                "expected": segments_to_spans(edge_segments, probs),
            }
        )
    for _ in range(10):
        n = int(rng.integers(10, 35))
        t = 0.0
        segs = []
        for i in range(n):
            dur = float(rng.uniform(3.0, 9.0))
            gap = float(rng.choice([0.0, 0.0, 0.5, 2.0, 9.0]))
            segs.append({"start": round(t, 2), "end": round(t + dur, 2), "text": f"s{i}"})
            t += dur + gap
        probs = [round(float(x), 4) for x in rng.uniform(0.0, 1.0, size=n)]
        span_cases.append({"segments": segs, "probs": probs, "expected": segments_to_spans(segs, probs)})
    (out_dir / "span_cases.json").write_text(json.dumps(span_cases, indent=2), encoding="utf-8")

    # End-to-end ONNX fixture on a realistic short podcast transcript containing an embedded sponsor read
    episode_segments = [
        {"start": 0.0, "end": 7.0, "text": "Welcome back to Tech Weekly, the podcast where we unpack distributed systems and mobile engineering."},
        {"start": 7.0, "end": 15.0, "text": "Today we are talking about SQLite write-ahead logging, query planners, and how databases handle crash recovery."},
        {"start": 15.0, "end": 23.0, "text": "In our last benchmark, switching from rollback journals to WAL mode cut p99 write latency by more than sixty percent."},
        {"start": 23.0, "end": 31.0, "text": "Readers never block writers in WAL mode, which makes background sync threads much easier to reason about on Android."},
        {"start": 31.0, "end": 39.0, "text": "Before we dive into the rest of the benchmark results, let's take a quick break to thank today's sponsor."},
        {"start": 39.0, "end": 47.0, "text": "This episode is brought to you by BetterHelp. If you've been feeling overwhelmed or burned out lately, therapy can help."},
        {"start": 47.0, "end": 55.0, "text": "BetterHelp connects you with a licensed therapist online so you can get support from the comfort of your home."},
        {"start": 55.0, "end": 63.0, "text": "Visit betterhelp.com/techweekly today to get ten percent off your first month. That is betterhelp.com/techweekly."},
        {"start": 63.0, "end": 71.0, "text": "Thanks again to BetterHelp for supporting the show. Now let's get back to our conversation about storage engines."},
        {"start": 71.0, "end": 79.0, "text": "When we profiled our mobile database on Android devices, checkpointing took less than four milliseconds per commit."},
        {"start": 79.0, "end": 87.0, "text": "The biggest win came from batching write transactions and keeping index pages warm in the page cache."},
    ]
    sess = ort.InferenceSession(str(weights_dir / "model_int8.onnx"), providers=["CPUExecutionProvider"])
    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    cls_id, sep_id = cfg["cls_token_id"], cfg["sep_token_id"]

    ids, owner = [], []
    for i, seg in enumerate(episode_segments):
        t_ids = tok.encode(" " + seg["text"].strip(), add_special_tokens=False).ids
        ids.extend(t_ids)
        owner.extend([i] * len(t_ids))

    body = 1022
    sums = np.zeros((len(ids), 3), dtype=np.float64)
    counts = np.zeros(len(ids), dtype=np.float64)
    for s in window_starts(len(ids), body, 512):
        w = [cls_id] + ids[s : s + body] + [sep_id]
        feed = {
            "input_ids": np.array([w], dtype=np.int64),
            "attention_mask": np.ones((1, len(w)), dtype=np.int64),
        }
        logits = sess.run(None, feed)[0][0][1:-1].astype(np.float64)
        e = np.exp(logits - logits.max(-1, keepdims=True))
        sums[s : s + len(e)] += e / e.sum(-1, keepdims=True)
        counts[s : s + len(e)] += 1
    tok_probs = sums / counts[:, None]
    seg_sums = np.zeros((len(episode_segments), 3), dtype=np.float64)
    seg_counts = np.zeros(len(episode_segments), dtype=np.int64)
    for seg_idx, p in zip(owner, tok_probs):
        seg_sums[seg_idx] += p
        seg_counts[seg_idx] += 1
    seg_probs = [
        (seg_sums[i] / seg_counts[i]).tolist() if seg_counts[i] else [1.0, 0.0, 0.0]
        for i in range(len(episode_segments))
    ]
    ad_probs = [p[1] for p in seg_probs]
    expected_spans = segments_to_spans(episode_segments, ad_probs)
    e2e = {
        "segments": episode_segments,
        "token_ids": ids,
        "segment_ad_probs": [round(p, 6) for p in ad_probs],
        "expected_spans": expected_spans,
    }
    (out_dir / "e2e_episode.json").write_text(json.dumps(e2e, indent=2), encoding="utf-8")
    print(f"Generated {len(tokenizer_cases)} tokenizer cases, {len(span_cases)} span cases, and e2e fixture ({len(expected_spans)} ad span(s): {expected_spans})")


if __name__ == "__main__":
    main()
