"""Set build-only versions; the workflow restores version.properties before pushing."""

import argparse
from pathlib import Path


def version(upstream_code, upstream_name, run_number):
    # Keep separate fork builds upgradeable within an upstream version as well as across releases.
    if not 0 < run_number < 10000:
        raise ValueError("Workflow run number must be between 1 and 9999")
    code = upstream_code * 10000 + run_number
    if not 0 < code <= 2100000000:
        raise ValueError("Fork versionCode exceeds Android's supported range")
    return code, f"{upstream_name}-fork.{run_number}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-number", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = Path("version.properties")
    properties = dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    code, name = version(int(properties["versionCode"]), properties["versionName"], args.run_number)
    path.write_text(f"versionName={name}\nversionCode={code}\n", encoding="utf-8")
    with args.output.open("a", encoding="utf-8") as output:
        output.write(f"version_code={code}\nversion_name={name}\n")
    print(f"APK version: {name}, versionCode: {code}")


if __name__ == "__main__":
    main()
