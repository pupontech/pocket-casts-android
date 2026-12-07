"""Validate the on-disk contract of a downloadable linear or ONNX classifier package."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MAX_PACKAGE_BYTES = 10 * 1024 * 1024
REQUIRED_METADATA = ("schema", "model_version", "labels", "paid_ad_index", "decoder", "sha256", "license_notices")


class PackageValidationError(ValueError):
    """An inference package does not satisfy the package contract."""


def validate_golden_vectors(value: Any) -> None:
    if not isinstance(value, dict) or value.get("schema") != 1:
        raise PackageValidationError("golden_vectors.json must contain schema=1")
    vectors = value.get("vectors", value.get("cases"))
    if not isinstance(vectors, list):
        raise PackageValidationError("golden_vectors.json must contain vectors or cases list")
    for i, vector in enumerate(vectors):
        if not isinstance(vector, dict):
            raise PackageValidationError(f"golden vector {i} must be an object")
        if "cases" in value:  # Existing Tier 1 exporter shape.
            required = ("segments", "expected_utterance_probs", "expected_intervals")
            if not all(k in vector for k in required):
                raise PackageValidationError(f"golden case {i} is missing required fields")
            if not isinstance(vector["expected_utterance_probs"], list) or not isinstance(vector["expected_intervals"], list):
                raise PackageValidationError(f"golden case {i} has invalid output fields")
        else:
            if not all(k in vector for k in ("input", "probabilities", "decoded_intervals")):
                raise PackageValidationError(f"golden vector {i} is missing required fields")
            if not isinstance(vector["probabilities"], list) or not isinstance(vector["decoded_intervals"], list):
                raise PackageValidationError(f"golden vector {i} has invalid output fields")


def validate_package(package_dir: str | Path, *, max_bytes: int = MAX_PACKAGE_BYTES) -> dict[str, Any]:
    root = Path(package_dir)
    metadata_path = root / "metadata.json"
    legacy_linear = False
    if not metadata_path.is_file() and (root / "linear_model.json").is_file():
        metadata_path = root / "linear_model.json"
        legacy_linear = True
    if not metadata_path.is_file():
        raise PackageValidationError("missing metadata.json (or linear_model.json for Tier 1)")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackageValidationError(f"invalid metadata.json: {exc}") from exc
    if not isinstance(metadata, dict):
        raise PackageValidationError("metadata.json must be an object")
    missing = [field for field in REQUIRED_METADATA if field not in metadata]
    if missing:
        raise PackageValidationError("missing metadata fields: " + ", ".join(missing))
    if metadata["schema"] != 1 or not isinstance(metadata["model_version"], str) or not metadata["model_version"]:
        raise PackageValidationError("schema must be 1 and model_version must be a non-empty string")
    if not isinstance(metadata["labels"], list) or not metadata["labels"] or type(metadata["paid_ad_index"]) is not int or not 0 <= metadata["paid_ad_index"] < len(metadata["labels"]):
        raise PackageValidationError("labels or paid_ad_index is invalid")
    if not isinstance(metadata["decoder"], dict) or not isinstance(metadata["license_notices"], list):
        raise PackageValidationError("decoder must be an object and license_notices must be a list")
    if legacy_linear:
        # Tier 1's existing exporter stores a canonical model-content digest in the model file.
        supplied = metadata["sha256"]
        canonical = {k: v for k, v in metadata.items() if k != "sha256"}
        computed = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        if supplied != computed:
            raise PackageValidationError("linear model SHA-256 mismatch")
        hashes = {"linear_model.json": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
                  "golden_vectors.json": hashlib.sha256((root / "golden_vectors.json").read_bytes()).hexdigest()
                  if (root / "golden_vectors.json").is_file() else ""}
    else:
        hashes = metadata["sha256"]
    if not isinstance(hashes, dict) or not hashes:
        raise PackageValidationError("sha256 must map bundled relative paths to digests")
    hashed_paths = set()
    for relative, expected in hashes.items():
        rel = Path(relative)
        file = (root / rel).resolve()
        if rel.is_absolute() or root.resolve() not in file.parents:
            raise PackageValidationError(f"unsafe bundled path: {relative}")
        if not file.is_file():
            raise PackageValidationError(f"missing bundled file: {relative}")
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise PackageValidationError(f"invalid SHA-256 digest for {relative}")
        actual = hashlib.sha256(file.read_bytes()).hexdigest()
        if actual != expected:
            raise PackageValidationError(f"SHA-256 mismatch: {relative}")
        hashed_paths.add(file.resolve())
    # Every package payload except the self-referential metadata must be pinned.
    bundled = {p.resolve() for p in root.rglob("*") if p.is_file() and p.name != "metadata.json"}
    unpinned = bundled - hashed_paths
    if unpinned:
        raise PackageValidationError("unhashed bundled files: " + ", ".join(str(p.relative_to(root.resolve())) for p in sorted(unpinned)))
    total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    if total > max_bytes:
        raise PackageValidationError(f"package exceeds {max_bytes} byte budget ({total} bytes)")
    golden = root / "golden_vectors.json"
    if not golden.is_file():
        raise PackageValidationError("missing golden_vectors.json")
    try:
        validate_golden_vectors(json.loads(golden.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackageValidationError(f"invalid golden_vectors.json: {exc}") from exc
    return {"valid": True, "model_version": metadata["model_version"], "bundled_bytes": total, "sha256_files": len(hashes)}
