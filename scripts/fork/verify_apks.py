"""Verify release completeness, Android metadata, and packaged native ABIs."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path


def verify_release(release):
    assets = {asset["name"]: asset["size"] for asset in release["assets"]}
    if (release["draft"] or release["prerelease"] or
            not any(name.endswith("arm64-v8a.apk") and size > 0 for name, size in assets.items()) or
            not any(name.endswith("universal.apk") and size > 0 for name, size in assets.items()) or
            assets.get("SHA256SUMS", 0) <= 0):
        raise ValueError("Existing release is incomplete; repair it or choose a new manual release tag")


def native_abis(path):
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt APK entry: {bad}")
        return {name.split("/")[1] for name in archive.namelist() if name.startswith("lib/") and name.endswith(".so")}


def verify_apks(directory, version_code):
    tools = sorted((Path(os.environ["ANDROID_HOME"]) / "build-tools").iterdir(),
                   key=lambda path: [int(part) for part in path.name.split(".") if part.isdigit()])[-1]
    aapt = tools / ("aapt.exe" if os.name == "nt" else "aapt")
    apksigner = tools / ("apksigner.bat" if os.name == "nt" else "apksigner")
    keystore = os.environ.get("FORK_KEYSTORE_PATH") or "debug.keystore"
    alias = os.environ.get("FORK_KEY_ALIAS") or "debugkey"
    password_env = "FORK_KEYSTORE_PASSWORD"
    if keystore == "debug.keystore":
        password_env = "FORK_DEBUG_STORE_PASSWORD"
        os.environ[password_env] = "debugkey"
    keytool = Path(os.environ["JAVA_HOME"]) / "bin" / ("keytool.exe" if os.name == "nt" else "keytool")
    certificate = subprocess.check_output([str(keytool), "-exportcert", "-keystore", keystore,
                                           "-alias", alias, "-storepass:env", password_env])
    expected_signer = hashlib.sha256(certificate).hexdigest()
    pinned_signer = os.environ.get("EXPECTED_SIGNER_SHA256", "").lower()
    if pinned_signer and expected_signer != pinned_signer:
        raise ValueError("Configured signing key differs from the pinned existing APK signer")
    apks = list(directory.glob("*.apk"))
    if len(apks) != 2:
        raise ValueError("Expected exactly one arm64 APK and one universal APK")
    for path in apks:
        signature = subprocess.check_output([str(apksigner), "verify", "--print-certs", str(path)], text=True)
        signers = re.findall(r"certificate SHA-256 digest: ([a-fA-F0-9]+)", signature)
        if {signer.lower() for signer in signers} != {expected_signer}:
            raise ValueError(f"Unexpected APK signing certificate: {path.name}")
        abis = native_abis(path)
        if path.name.endswith("arm64-v8a.apk"):
            if abis != {"arm64-v8a"}:
                raise ValueError(f"Unexpected arm64 APK ABIs: {abis}")
        elif path.name.endswith("universal.apk"):
            if not {"arm64-v8a", "armeabi-v7a", "x86_64"}.issubset(abis):
                raise ValueError(f"Missing universal APK ABIs: {abis}")
        else:
            raise ValueError(f"Unexpected APK name: {path.name}")
        metadata = subprocess.check_output([str(aapt), "dump", "badging", str(path)], encoding="utf-8")
        package = re.search(r"package: name='([^']+)' versionCode='(\d+)'", metadata)
        if not package or package.groups() != ("au.com.shiftyjelly.pocketcasts.debug", str(version_code)):
            raise ValueError(f"Unexpected Android package or versionCode: {path.name}")
        print(f"Verified {path.name}: {path.stat().st_size} bytes; ABIs {sorted(abis)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--version-code", type=int)
    parser.add_argument("--release-json", type=Path)
    args = parser.parse_args()
    if args.release_json:
        verify_release(json.loads(args.release_json.read_text(encoding="utf-8")))
    else:
        verify_apks(args.directory, args.version_code)


if __name__ == "__main__":
    main()
