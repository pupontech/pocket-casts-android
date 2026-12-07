"""Ingest one episode per podcast from a Pocket Casts OPML export into a private corpus directory."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .corpus_builder import parse_srt, parse_vtt
from .schema import validate_record

USER_AGENT = "PocketCastsAdClassifierCorpus/1.0 (+private-research)"
_PODCAST_NS = "https://podcastindex.org/namespace/1.0"
_ITUNES_NS = "http://www.itunes.com/dtds/podcast-1.0.dtd"
_TRANSCRIPT_PRIORITY = {
    "text/vtt": 0,
    "application/x-subrip": 1,
    "text/srt": 1,
    "application/srt": 1,
    "application/json": 2,
}


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return cleaned[:48] or "show"


def _strip_query(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _is_inside_repo(path: Path) -> bool:
    repo_root = Path(__file__).resolve().parents[2]
    try:
        path.resolve().relative_to(repo_root)
        return True
    except ValueError:
        return False


def _parse_duration_ms(raw: str | None) -> int:
    if not raw:
        return 0
    text = raw.strip()
    if text.isdigit():
        return int(text) * 1000
    parts = text.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return 0
    if len(nums) == 3:
        sec = nums[0] * 3600 + nums[1] * 60 + nums[2]
    elif len(nums) == 2:
        sec = nums[0] * 60 + nums[1]
    elif len(nums) == 1:
        sec = nums[0]
    else:
        return 0
    return max(0, int(round(sec * 1000)))


def _fetch_bytes(url: str, timeout: float = 15.0, max_bytes: int = 12 * 1024 * 1024) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"response exceeds {max_bytes} bytes")
        return data


def parse_opml(opml_path: str | Path) -> list[dict[str, str]]:
    tree = ET.parse(opml_path)
    feeds: list[dict[str, str]] = []
    seen: set[str] = set()
    for outline in tree.findall(".//outline"):
        url = (outline.attrib.get("xmlUrl") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        title = (outline.attrib.get("text") or outline.attrib.get("title") or url).strip()
        feeds.append({"title": title, "xml_url": url})
    return feeds


def _extract_transcripts(item: ET.Element) -> list[tuple[int, str, str]]:
    found: list[tuple[int, str, str]] = []
    for child in item:
        tag = child.tag.lower()
        if tag.endswith("}transcript") or tag == "transcript":
            url = (child.attrib.get("url") or "").strip()
            mime = (child.attrib.get("type") or "").split(";")[0].strip().lower()
            if not url:
                continue
            prio = _TRANSCRIPT_PRIORITY.get(mime)
            if prio is None:
                lower_url = url.lower().split("?", 1)[0]
                if lower_url.endswith(".vtt"):
                    mime, prio = "text/vtt", 0
                elif lower_url.endswith(".srt"):
                    mime, prio = "application/x-subrip", 1
                elif lower_url.endswith(".json"):
                    mime, prio = "application/json", 2
            if prio is not None:
                found.append((prio, mime, url))
    found.sort(key=lambda t: t[0])
    return found


def _parse_json_transcript(text: str) -> list[dict[str, Any]]:
    payload = json.loads(text)
    raw_segments = payload.get("segments") if isinstance(payload, dict) else payload
    if not isinstance(raw_segments, list):
        return []
    segments: list[dict[str, Any]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            continue
        body = str(seg.get("body") or seg.get("text") or "").strip()
        if not body:
            continue
        if "start_ms" in seg and "end_ms" in seg:
            start_ms, end_ms = int(seg["start_ms"]), int(seg["end_ms"])
        elif "startTime" in seg and "endTime" in seg:
            start_ms = int(round(float(seg["startTime"]) * 1000))
            end_ms = int(round(float(seg["endTime"]) * 1000))
        else:
            continue
        if start_ms >= 0 and end_ms > start_ms:
            segments.append({"start_ms": start_ms, "end_ms": end_ms, "text": body})
    return segments


def _parse_transcript_payload(mime: str, raw: bytes) -> list[dict[str, Any]]:
    text = raw.decode("utf-8", errors="replace")
    if mime == "application/json":
        return _parse_json_transcript(text)
    if mime in ("application/x-subrip", "text/srt", "application/srt"):
        return parse_srt(text)
    return parse_vtt(text)


def _select_episodes_from_rss(
    feed: dict[str, str],
    max_transcript_episodes: int = 12,
    max_asr_episodes: int = 3,
    timeout: float = 15.0,
) -> dict[str, Any]:
    show_title = feed["title"]
    xml_url = feed["xml_url"]
    show_hash = hashlib.sha256(_strip_query(xml_url).encode("utf-8")).hexdigest()[:8]
    show_id = f"{_slug(show_title)}-{show_hash}"
    try:
        raw_xml = _fetch_bytes(xml_url, timeout=timeout, max_bytes=25 * 1024 * 1024)
        root = ET.fromstring(raw_xml)
    except Exception as exc:
        return {
            "status": "feed_error",
            "show_id": show_id,
            "show_title": show_title,
            "error": str(exc),
            "records": [],
            "needs_asr": [],
        }

    items = root.findall(".//channel/item")
    if not items:
        return {
            "status": "empty_feed",
            "show_id": show_id,
            "show_title": show_title,
            "records": [],
            "needs_asr": [],
        }

    language = (root.findtext(".//channel/language") or "en").strip().split("-")[0].lower() or "en"
    records: list[dict[str, Any]] = []
    asr_entries: list[dict[str, Any]] = []
    scan_limit = max(max_transcript_episodes * 2, max_asr_episodes * 2, 20)

    for item in items[:scan_limit]:
        if len(records) >= max_transcript_episodes:
            break
        enclosure = item.find("enclosure")
        audio_url = (enclosure.attrib.get("url") or "").strip() if enclosure is not None else ""
        transcripts = _extract_transcripts(item)
        if not transcripts and not audio_url:
            continue

        ep_title = (item.findtext("title") or "Untitled").strip()
        guid = (item.findtext("guid") or audio_url or ep_title).strip()
        ep_id = f"{show_id}-{hashlib.sha256(guid.encode('utf-8')).hexdigest()[:10]}"
        duration_ms = _parse_duration_ms(item.findtext(f"{{{_ITUNES_NS}}}duration"))
        pub_date = (item.findtext("pubDate") or "").strip()

        if transcripts:
            _, mime, t_url = transcripts[0]
            try:
                raw_t = _fetch_bytes(t_url, timeout=timeout)
                segments = _parse_transcript_payload(mime, raw_t)
                if segments:
                    max_end = max(s["end_ms"] for s in segments)
                    final_duration = max(duration_ms, max_end)
                    synthetic_sha = hashlib.sha256((audio_url or t_url).encode("utf-8")).hexdigest()
                    record = {
                        "schema": 1,
                        "show_id": show_id,
                        "episode_id": ep_id,
                        "audio_sha256": synthetic_sha,
                        "duration_ms": final_duration,
                        "language": language,
                        "audio_ref": _strip_query(audio_url or t_url),
                        "rights_ref": "private-personal-opml",
                        "transcript_source": f"publisher-{mime.split('/')[-1]}",
                        "segments": segments,
                        "silence_ranges_ms": [],
                        "reviewed_ranges": [],
                        "annotations": [],
                    }
                    validate_record(record)
                    records.append(record)
                    continue
            except Exception:
                pass

        if audio_url and not records and len(asr_entries) < max_asr_episodes:
            asr_entries.append(
                {
                    "show_id": show_id,
                    "show_title": show_title,
                    "episode_id": ep_id,
                    "episode_title": ep_title,
                    "pub_date": pub_date,
                    "language": language,
                    "duration_ms": duration_ms,
                    "audio_url": audio_url,
                    "audio_ref": _strip_query(audio_url),
                }
            )

    if records:
        status = "transcript_ready"
        asr_entries = []
    elif asr_entries:
        status = "needs_asr"
    else:
        status = "no_enclosure"

    return {
        "status": status,
        "show_id": show_id,
        "show_title": show_title,
        "language": language,
        "transcript_episodes": len(records),
        "asr_episodes": len(asr_entries),
        "records": records,
        "needs_asr": asr_entries,
    }


def ingest_opml(
    opml_path: str | Path,
    output_dir: str | Path,
    max_workers: int = 12,
    timeout: float = 15.0,
    allow_in_repo: bool = False,
    max_transcript_episodes: int = 12,
    max_asr_episodes: int = 3,
) -> dict[str, Any]:
    out = Path(output_dir)
    if not allow_in_repo and _is_inside_repo(out):
        raise ValueError(f"refusing to write private corpus inside git repo: {out}")
    out.mkdir(parents=True, exist_ok=True)

    feeds = parse_opml(opml_path)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_select_episodes_from_rss, feed, max_transcript_episodes, max_asr_episodes, timeout)
            for feed in feeds
        ]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: r["show_title"].lower())
    transcript_records: list[dict[str, Any]] = []
    needs_asr: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    shows_with_transcripts = 0
    shows_needing_asr = 0

    for item in results:
        recs = item.pop("records", [])
        asrs = item.pop("needs_asr", [])
        manifest_rows.append(item)
        if recs:
            shows_with_transcripts += 1
            transcript_records.extend(recs)
        elif asrs:
            shows_needing_asr += 1
            needs_asr.extend(asrs)
        else:
            errors.append(item)

    (out / "feeds_manifest.json").write_text(
        json.dumps(manifest_rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out / "corpus_transcripts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in transcript_records),
        encoding="utf-8",
    )
    (out / "needs_asr_manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in needs_asr),
        encoding="utf-8",
    )

    total_hours = round(sum(r["duration_ms"] for r in transcript_records) / 3_600_000.0, 2)
    summary = {
        "total_podcasts": len(feeds),
        "shows_with_transcripts": shows_with_transcripts,
        "transcript_episodes": len(transcript_records),
        "transcript_hours": total_hours,
        "shows_needing_asr": shows_needing_asr,
        "needs_asr_episodes": len(needs_asr),
        "errors": len(errors),
        "output_dir": str(out.resolve()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest episodes per podcast from Pocket Casts OPML.")
    parser.add_argument("opml", help="Path to PocketCasts.opml")
    parser.add_argument("output_dir", help="Private output directory outside the git repo")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--max-transcript-episodes", type=int, default=12)
    parser.add_argument("--max-asr-episodes", type=int, default=3)
    parser.add_argument("--allow-in-repo", action="store_true")
    args = parser.parse_args(argv)
    summary = ingest_opml(
        args.opml,
        args.output_dir,
        args.workers,
        args.timeout,
        args.allow_in_repo,
        args.max_transcript_episodes,
        args.max_asr_episodes,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
