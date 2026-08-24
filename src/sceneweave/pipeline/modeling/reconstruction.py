"""Reconstruction artifact validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import (
    backend_metadata,
    load_integer_array,
    load_manifest,
    load_numeric_array,
    require_int,
)
from .contracts import ReconstructionData


def load_reconstruction(
    manifest_path: Path,
    frames: list[np.ndarray],
    *,
    require_metric: bool,
) -> ReconstructionData:
    manifest = load_manifest(
        manifest_path, "sceneweave-reconstruction", "reconstruction"
    )
    backend = backend_metadata(manifest, "reconstruction")
    metric = manifest.get("metric")
    if not isinstance(metric, bool):
        raise RuntimeError("reconstruction metric flag must be boolean")
    if require_metric and not metric:
        raise RuntimeError("metric reconstruction required")
    coordinate_system = manifest.get("coordinate_system")
    if not isinstance(coordinate_system, str) or not coordinate_system.strip():
        raise RuntimeError("missing reconstruction coordinate system")
    keyframe_index = require_int(manifest.get("keyframe_index"), "keyframe_index")
    if not 0 <= keyframe_index < len(frames):
        raise RuntimeError("keyframe index outside loaded frames")

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise RuntimeError("missing reconstruction artifacts")
    return _validated_data(
        manifest_path,
        artifacts,
        frames,
        keyframe_index=keyframe_index,
        backend=backend,
        metric=metric,
        coordinate_system=coordinate_system,
    )


def _validated_data(
    manifest_path: Path,
    artifacts: dict[str, Any],
    frames: list[np.ndarray],
    *,
    keyframe_index: int,
    backend: dict[str, str],
    metric: bool,
    coordinate_system: str,
) -> ReconstructionData:
    points = load_numeric_array(manifest_path, artifacts, "points", np.float64)
    colors = load_numeric_array(manifest_path, artifacts, "colors", np.float64)
    point_indices = load_integer_array(
        manifest_path, artifacts, "observation_point_indices"
    )
    frame_indices = load_integer_array(
        manifest_path, artifacts, "observation_frame_indices"
    )
    pixel_xy = load_integer_array(manifest_path, artifacts, "observation_pixel_xy")

    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise RuntimeError("points must have shape [N, 3], N > 0")
    if not np.isfinite(points).all():
        raise RuntimeError("points contain non-finite values")
    if colors.shape != points.shape:
        raise RuntimeError("colors must have shape [N, 3]")
    if not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 255)):
        raise RuntimeError("colors must be in [0, 255]")
    if point_indices.ndim != 1 or frame_indices.ndim != 1:
        raise RuntimeError("observation indices must be one-dimensional")
    if pixel_xy.ndim != 2 or pixel_xy.shape[1] != 2:
        raise RuntimeError("observation pixels must have shape [M, 2]")
    if not (len(point_indices) == len(frame_indices) == len(pixel_xy)):
        raise RuntimeError("observation arrays have different lengths")
    if not len(point_indices):
        raise RuntimeError("no point observations")
    if np.any((point_indices < 0) | (point_indices >= len(points))):
        raise RuntimeError("point observation index out of range")
    if np.any((frame_indices < 0) | (frame_indices >= len(frames))):
        raise RuntimeError("frame observation index out of range")
    _validate_pixels(pixel_xy, frame_indices, frames)

    return ReconstructionData(
        points=np.asarray(points, dtype=np.float64),
        colors=np.rint(colors).astype(np.uint8),
        observation_point_indices=point_indices,
        observation_frame_indices=frame_indices,
        observation_pixel_xy=pixel_xy,
        keyframe_index=keyframe_index,
        backend=backend,
        metric=metric,
        coordinate_system=coordinate_system,
    )


def _validate_pixels(
    pixel_xy: np.ndarray, frame_indices: np.ndarray, frames: list[np.ndarray]
) -> None:
    for frame_index, frame in enumerate(frames):
        selected = pixel_xy[frame_indices == frame_index]
        if not len(selected):
            continue
        height, width = frame.shape[:2]
        outside = (
            (selected[:, 0] < 0)
            | (selected[:, 0] >= width)
            | (selected[:, 1] < 0)
            | (selected[:, 1] >= height)
        )
        if outside.any():
            raise RuntimeError(f"pixel observation outside frame {frame_index}")
