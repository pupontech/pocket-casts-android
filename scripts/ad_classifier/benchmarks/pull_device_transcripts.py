"""Pull private ASR transcript cache files from a debuggable Pocket Casts install."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CACHE_DIRS = ("no_backup/ad-skip-v6/asr", "no_backup/ad-skip-v7/asr")
NAME_RE = re.compile(r"^asr-(?P<version>.+?)-(?P<fingerprint>[A-Za-z0-9_-]+)\.gz$")


def _run(adb: str, *args: str, text: bool = True) -> str | bytes:
    result = subprocess.run([adb, *args], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return result.stdout.decode("utf-8", errors="replace") if text else result.stdout


def parse_listing(output: str) -> list[str]:
    """Parse find/ls output, keeping only cache gzip basenames."""
    names = set()
    for line in output.splitlines():
        candidate = line.strip().split()[-1] if line.strip() else ""
        name = candidate.rsplit("/", 1)[-1]
        if NAME_RE.fullmatch(name):
            names.add(name)
    return sorted(names)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def ensure_private_output(output: Path, allow_in_repo: bool = False, root: Path | None = None) -> Path:
    output = output.expanduser().resolve()
    root = (root or repo_root()).resolve()
    if not allow_in_repo and output.is_relative_to(root):
        raise ValueError(f"Refusing output inside repository: {output} (pass --allow-in-repo to override)")
    output.mkdir(parents=True, exist_ok=True)
    return output


def pull(package: str, output: Path, adb: str = "adb", allow_in_repo: bool = False) -> dict:
    destination = ensure_private_output(output, allow_in_repo)
    serial = str(_run(adb, "get-serialno")).strip()
    if not serial or serial == "unknown":
        raise RuntimeError("No connected Android device")
    rows = []
    for relative in CACHE_DIRS:
        remote_dir = f"/data/data/{package}/{relative}"
        try:
            listing = str(_run(adb, "shell", "run-as", package, "find", remote_dir, "-type", "f", "-name", "asr-*.gz"))
        except subprocess.CalledProcessError:
            continue
        for remote in sorted(line.strip() for line in listing.splitlines() if line.strip()):
            filename = remote.rsplit("/", 1)[-1]
            match = NAME_RE.fullmatch(filename)
            if not match:
                continue
            content = _run(adb, "exec-out", "run-as", package, "cat", remote, text=False)
            assert isinstance(content, bytes)
            target = destination / filename
            if target.exists():
                # v6 and v7 may have identical cache basenames; preserve both without overwriting.
                target = destination / f"{relative.split('/')[1]}-{filename}"
            target.write_bytes(content)
            rows.append({"source": remote, "filename": target.name, "size_bytes": len(content),
                         "sha256": hashlib.sha256(content).hexdigest(), "asr_preset": match.group("version")})
    manifest = {"schema": 1, "package": package, "device_serial": serial,
                "pulled_at": datetime.now(timezone.utc).isoformat(), "files": rows}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="private local output directory")
    parser.add_argument("--package", default="au.com.shiftyjelly.pocketcasts")
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--allow-in-repo", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = pull(args.package, args.output, args.adb, args.allow_in_repo)
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(f"Pulled {len(manifest['files'])} transcript cache files into {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
