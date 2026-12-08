"""Build schema-1 corpus rows from cached ASR, WebVTT, and SubRip transcripts."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import re
import struct
from pathlib import Path
from typing import Any

from .schema import validate_record

MAGIC = 0x50434153
VERSION = 1
_TIMESTAMP = re.compile(r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})")


def _read_utf(data: bytes, offset: int) -> tuple[str, int]:
    if offset + 2 > len(data):
        raise ValueError("truncated modified UTF length")
    size = struct.unpack_from(">H", data, offset)[0]
    offset += 2
    end = offset + size
    if end > len(data):
        raise ValueError("truncated modified UTF payload")
    raw = data[offset:end]
    chars: list[int] = []
    i = 0
    while i < len(raw):
        first = raw[i]
        if first & 0x80 == 0:
            if first == 0:
                raise ValueError("invalid NUL in modified UTF payload")
            chars.append(first); i += 1
        elif first & 0xE0 == 0xC0 and i + 1 < len(raw):
            chars.append(((first & 0x1F) << 6) | (raw[i + 1] & 0x3F)); i += 2
        elif first & 0xF0 == 0xE0 and i + 2 < len(raw):
            chars.append(((first & 0x0F) << 12) | ((raw[i + 1] & 0x3F) << 6) | (raw[i + 2] & 0x3F)); i += 3
        else:
            raise ValueError("invalid modified UTF sequence")
    encoded = b"".join(struct.pack(">H", char) for char in chars)
    return encoded.decode("utf-16-be", errors="surrogatepass"), end


def _pack_utf(text: str) -> bytes:
    payload = bytearray()
    for char in text.encode("utf-16-be", errors="surrogatepass"):
        pass
    units = struct.unpack(f">{len(text.encode('utf-16-be', errors='surrogatepass')) // 2}H", text.encode("utf-16-be", errors="surrogatepass")) if text else ()
    for unit in units:
        if 1 <= unit <= 0x7F: payload.append(unit)
        elif unit <= 0x7FF: payload.extend((0xC0 | (unit >> 6), 0x80 | (unit & 0x3F)))
        else: payload.extend((0xE0 | (unit >> 12), 0x80 | ((unit >> 6) & 0x3F), 0x80 | (unit & 0x3F)))
    if len(payload) > 65535: raise ValueError("Java writeUTF payload exceeds 65535 bytes")
    return struct.pack(">H", len(payload)) + payload


def read_pcas_gzip(source: str | Path | bytes) -> dict[str, Any]:
    compressed = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
    data = gzip.decompress(compressed)
    if len(data) < 12: raise ValueError("PCAS payload is too short")
    magic, version, count = struct.unpack_from(">III", data)
    if magic != MAGIC or version != VERSION: raise ValueError("unsupported PCAS magic or version")
    if count > 250_000: raise ValueError("PCAS segment count exceeds limit")
    offset = 12; segments = []
    for _ in range(count):
        if offset + 16 > len(data): raise ValueError("truncated PCAS segment")
        start, end = struct.unpack_from(">qq", data, offset); offset += 16
        text, offset = _read_utf(data, offset)
        segments.append({"start_ms": start, "end_ms": end, "text": text})
    if offset + 4 > len(data): raise ValueError("truncated PCAS silence count")
    silence_count = struct.unpack_from(">I", data, offset)[0]; offset += 4
    if silence_count > 100_000: raise ValueError("PCAS silence count exceeds limit")
    silences = []
    for _ in range(silence_count):
        if offset + 16 > len(data): raise ValueError("truncated PCAS silence range")
        silences.append(list(struct.unpack_from(">qq", data, offset))); offset += 16
    if offset != len(data): raise ValueError("unexpected trailing bytes in PCAS payload")
    return {"segments": segments, "silence_ranges_ms": silences}


def write_pcas_gzip(transcript: dict[str, Any]) -> bytes:
    segments = transcript["segments"]; silences = transcript.get("silence_ranges_ms", [])
    data = bytearray(struct.pack(">III", MAGIC, VERSION, len(segments)))
    for segment in segments:
        data.extend(struct.pack(">qq", segment["start_ms"], segment["end_ms"]))
        data.extend(_pack_utf(segment["text"]))
    data.extend(struct.pack(">I", len(silences)))
    for start, end in silences: data.extend(struct.pack(">qq", start, end))
    return gzip.compress(bytes(data))


def _timestamp_ms(value: str) -> int:
    match = _TIMESTAMP.fullmatch(value.strip())
    if not match: raise ValueError(f"invalid transcript timestamp: {value}")
    hours, minutes, seconds, millis = match.groups()
    return (((int(hours or 0) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis))


def _dedupe_rolling_prefix(prev_text: str, curr_text: str) -> str:
    prev_words = prev_text.split()
    curr_words = curr_text.split()
    if not prev_words or not curr_words:
        return curr_text
    if curr_text.lower() == prev_text.lower():
        return ""
    max_overlap = min(len(prev_words), len(curr_words))
    prev_lower = [w.lower() for w in prev_words]
    curr_lower = [w.lower() for w in curr_words]
    for k in range(max_overlap, 0, -1):
        if prev_lower[-k:] == curr_lower[:k]:
            return " ".join(curr_words[k:])
    return curr_text


def parse_vtt(text: str) -> list[dict[str, Any]]:
    segments = []
    prev_raw = ""
    prev_end = -1
    for block in re.split(r"\r?\n\s*\r?\n", text.lstrip("\ufeff")):
        lines = block.strip().splitlines()
        timing = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing is None: continue
        left, right = (part.strip().split()[0] for part in lines[timing].split("-->", 1))
        start, end = _timestamp_ms(left), _timestamp_ms(right)
        if end <= start: continue
        body = " ".join(line.strip() for line in lines[timing + 1:] if line.strip())
        body = re.sub(r"<[^>]*>", "", body)
        body = html.unescape(body)
        body = re.sub(r"\s+", " ", body).strip()
        raw_body = body
        if body and prev_raw and start <= prev_end + 500:
            body = _dedupe_rolling_prefix(prev_raw, body)
        if raw_body:
            prev_raw = raw_body
            prev_end = end
        if body: segments.append({"start_ms": start, "end_ms": end, "text": body})
    return segments


def parse_srt(text: str) -> list[dict[str, Any]]:
    # SRT cues use the same timestamp grammar and block structure as VTT.
    return parse_vtt(text)


def build_record(*, show_id: str, episode_id: str, audio_sha256: str, duration_ms: int,
                 language: str, audio_ref: str, rights_ref: str, transcript_source: str,
                 segments: list[dict[str, Any]], silence_ranges_ms: list[list[int]] | None = None) -> dict[str, Any]:
    record = {"schema": 1, "show_id": show_id, "episode_id": episode_id, "audio_sha256": audio_sha256,
              "duration_ms": duration_ms, "language": language, "audio_ref": audio_ref, "rights_ref": rights_ref,
              "transcript_source": transcript_source, "segments": segments,
              "silence_ranges_ms": silence_ranges_ms or [], "reviewed_ranges": [], "annotations": []}
    return validate_record(record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path); parser.add_argument("metadata", type=Path, help="JSON metadata for required corpus fields")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    if args.transcript.suffix.lower() == ".gz": parsed = read_pcas_gzip(args.transcript)
    else:
        content = args.transcript.read_text(encoding="utf-8-sig")
        segments = parse_vtt(content) if args.transcript.suffix.lower() == ".vtt" else parse_srt(content)
        parsed = {"segments": segments, "silence_ranges_ms": []}
    row = build_record(**metadata, **parsed)
    args.output.write_text(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__": main()
