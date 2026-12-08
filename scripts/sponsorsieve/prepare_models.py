"""Prepare the pinned SponsorSieve INT8 bundle for -PsponsorSieveInt8=true or -PsponsorSieveD1080=true."""

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

COMMIT = "9be56f23d866e4a542977495476d9829dbcb81dc"
VARIANTS = {
    "base": (
        "modules/services/repositories/build/generated/sponsorsieve-assets/sponsorsieve-int8",
        {
            "model_int8.onnx": "521f995d537798f5db05648414453e2c94aca9118c1c288712dfec9d94f59956",
            "tokenizer.json": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
            "config.json": "49f624f2fa1ce8a713268d0ab5deba2d720ca5abc031446ced0e370b0cd45f78",
        },
    ),
    "d1080": (
        "modules/services/repositories/build/generated/sponsorsieve-d1080-assets/sponsorsieve-d1080-7l",
        {
            "model_int8.onnx": "4d9e40c4e3378fc6dfd82deab4d1c393e946867bc7e34ebb9d5d73aaf3d4b986",
            "tokenizer.json": "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
            "config.json": "919f06a5424f6a5aaef587155f71333a2accd4f7ae6ac57f0c4971ff7a08688a",
        },
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=list(VARIANTS.keys()), default="base")
    parser.add_argument("--source-dir", type=Path, help="Local directory containing the verified model files")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    rel_target, files = VARIANTS[args.variant]
    target = repo / rel_target
    # Clean stale sibling variant directories (e.g. old 10l bundle) so Gradle only packages the active model.
    if target.parent.is_dir():
        for sibling in target.parent.iterdir():
            if sibling.is_dir() and sibling != target:
                shutil.rmtree(sibling)
    target.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, expected in files.items():
        dest = target / name
        if not dest.is_file() or sha256_file(dest) != expected:
            staged = dest.with_suffix(dest.suffix + ".part")
            try:
                if args.source_dir:
                    shutil.copyfile(args.source_dir / name, staged)
                elif args.variant == "base":
                    url = f"https://huggingface.co/Boazcohen/sponsorsieve/resolve/{COMMIT}/{name}"
                    with urllib.request.urlopen(url, timeout=300) as response, staged.open("wb") as output:
                        shutil.copyfileobj(response, output)
                else:
                    raise FileNotFoundError(f"Pass --source-dir for local distilled variant '{args.variant}'")
                if sha256_file(staged) != expected:
                    raise ValueError(f"Checksum mismatch: {name}")
                staged.replace(dest)
            finally:
                staged.unlink(missing_ok=True)
        total += dest.stat().st_size
        print(f"Verified {name}: {dest.stat().st_size:,} bytes")
    print(f"Complete ({args.variant}): {total:,} bytes ({total / 1024**2:.2f} MiB), SHA-256 verified")


if __name__ == "__main__":
    main()
