"""Reading and validating model-stage artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def load_manifest(path: Path, schema: str, stage: str) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"{stage} manifest not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid {stage} manifest JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{stage} manifest must be an object")
    if payload.get("schema") != schema or payload.get("schema_version") != "1.0":
        raise RuntimeError(f"expected {schema}@1.0")
    return payload


def backend_metadata(manifest: dict[str, Any], stage: str) -> dict[str, str]:
    backend = manifest.get("backend")
    required = ("name", "model", "checkpoint", "device")
    if not isinstance(backend, dict) or any(
        not isinstance(backend.get(key), str) or not backend[key].strip()
        for key in required
    ):
        raise RuntimeError(
            f"{stage} backend requires name, model, checkpoint, and device"
        )
    return {key: backend[key] for key in required}


def load_numeric_array(
    manifest_path: Path,
    artifacts: dict[str, Any],
    key: str,
    dtype: Any,
) -> NDArray[Any]:
    path = safe_artifact(manifest_path.parent, artifacts.get(key), key)
    array = np.load(path, allow_pickle=False)
    if not np.issubdtype(array.dtype, np.number):
        raise RuntimeError(f"{key} must be numeric")
    return np.asarray(array, dtype=dtype)


def load_integer_array(
    manifest_path: Path, artifacts: dict[str, Any], key: str
) -> NDArray[np.int64]:
    path = safe_artifact(manifest_path.parent, artifacts.get(key), key)
    array = np.load(path, allow_pickle=False)
    if not np.issubdtype(array.dtype, np.integer):
        raise RuntimeError(f"{key} must use an integer dtype")
    return np.asarray(array, dtype=np.int64)


def safe_artifact(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"missing {label} artifact path")
    relative = Path(value)
    if relative.is_absolute():
        raise RuntimeError(f"{label} path must be relative")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise RuntimeError(f"invalid {label} artifact path")
    return resolved


def require_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"{label} must be an integer")
    return value


def require_confidence(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{label} must be numeric")
    result = float(value)
    if not 0 <= result <= 1:
        raise RuntimeError(f"{label} must be in [0, 1]")
    return result


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
