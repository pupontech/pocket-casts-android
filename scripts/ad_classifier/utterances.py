"""Python port of LlmAdClassifier.groupUtterances."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

TARGET_UTTERANCE_MS = 8_000
MIN_PAUSE_SPLIT_UTTERANCE_MS = 2_000
PAUSE_SPLIT_GAP_MS = 700
SENTENCE_SPLIT_UTTERANCE_MS = 5_000
MAX_UTTERANCE_WORDS = 40


@dataclass(frozen=True)
class NumberedUtterance:
    index: int
    start_ms: int
    end_ms: int
    text: str


def group_utterances(segments: Iterable[dict[str, Any]], silence_ranges_ms: Iterable[Iterable[int]] = ()) -> list[NumberedUtterance]:
    ordered = sorted((s for s in segments if type(s.get("start_ms")) is int and
                      type(s.get("end_ms")) is int and s["start_ms"] >= 0 and
                      s["end_ms"] > s["start_ms"] and isinstance(s.get("text"), str) and s["text"].strip()),
                     key=lambda s: (s["start_ms"], s["end_ms"]))
    silences = sorted((int(a), int(b)) for a, b in silence_ranges_ms if b - a >= PAUSE_SPLIT_GAP_MS)
    result: list[NumberedUtterance] = []
    words: list[str] = []
    start = end = 0
    for seg in ordered:
        text = seg["text"].strip()
        if words:
            elapsed = seg["start_ms"] - start
            gap = seg["start_ms"] - end
            has_silence = gap >= PAUSE_SPLIT_GAP_MS or any(a <= seg["start_ms"] and b >= end for a, b in silences)
            finalize = (elapsed >= TARGET_UTTERANCE_MS or len(words) >= MAX_UTTERANCE_WORDS or
                        (has_silence and elapsed >= MIN_PAUSE_SPLIT_UTTERANCE_MS) or
                        (words[-1].endswith((".", "?", "!")) and elapsed >= SENTENCE_SPLIT_UTTERANCE_MS))
            if finalize:
                result.append(NumberedUtterance(len(result), start, end, " ".join(words)))
                start, end, words = seg["start_ms"], seg["end_ms"], []
        else:
            start, end = seg["start_ms"], seg["end_ms"]
        words.append(text)
        end = max(end, seg["end_ms"])
    if words:
        result.append(NumberedUtterance(len(result), start, end, " ".join(words)))
    return result
