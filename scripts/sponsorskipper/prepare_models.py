"""Prepare the pinned SponsorSkipperNet v1.1 bundle for -PsponsorSkipperV11=true."""

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

COMMIT = "9ebce614b76eeadc807f4f6a499fcfb85d7d7c4c"
FILES = {
    "sensevoice_encoder.onnx": "c9e6e4eee9361bc2c1c03cd583c47e1380f4a17307ff7cb59f68a2c2f802b339",
    "sponsor_head.onnx": "84e585a8db24ff0dd588b953c66d3312619a9d9f54b1c6307ba0505854aa924f",
    "sensevoice_cmvn.json": "206ceba4aea86c3be877cb970350007146bc0e7b034fc6bdd77b7815e746e6ab",
    "sponsor_head_meta.json": "a4b90fd277534b158f1e0a41f570e3d7ad9ffdd6e9d7a4e5d7ace190cb2548b9",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Optional verified upstream weights checkout")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    target = repo / "modules/services/repositories/build/generated/sponsorskipper-assets/sponsorskipper-v1.1"
    target.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, expected in FILES.items():
        dest = target / name
        if not dest.is_file() or hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
            staged = dest.with_suffix(dest.suffix + ".part")
            try:
                if args.source_dir:
                    shutil.copyfile(args.source_dir / name, staged)
                else:
                    url = f"https://raw.githubusercontent.com/std-microblock/SponsorSkipperNet/{COMMIT}/weights/{name}"
                    with urllib.request.urlopen(url, timeout=120) as response, staged.open("wb") as output:
                        shutil.copyfileobj(response, output)
                if hashlib.sha256(staged.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch: {name}")
                staged.replace(dest)
            finally:
                staged.unlink(missing_ok=True)
        total += dest.stat().st_size
        print(f"Verified {name}: {dest.stat().st_size:,} bytes")
    print(f"Complete: {total:,} bytes ({total / 1024**2:.2f} MiB), SHA-256 verified")


if __name__ == "__main__":
    main()
