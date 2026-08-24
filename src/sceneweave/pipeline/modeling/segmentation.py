"""Instance-mask validation and 3D fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analysis import ObjectRegion, SceneAnalysis
from .artifacts import (
    backend_metadata,
    load_manifest,
    require_confidence,
    require_int,
    safe_artifact,
)
from .contracts import ReconstructionData


@dataclass(slots=True)
class _Track:
    track_id: str
    label_hint: str
    score: float
    masks: list[tuple[int, NDArray[np.bool_]]]
    point_ids: set[int]


def load_segmentation(
    manifest_path: Path,
    reconstruction: ReconstructionData,
    frames: list[np.ndarray],
    *,
    min_object_points: int,
) -> tuple[SceneAnalysis, dict[str, str]]:
    manifest = load_manifest(
        manifest_path, "sceneweave-instance-segmentation", "segmentation"
    )
    backend = backend_metadata(manifest, "segmentation")
    tracks = _read_tracks(manifest, manifest_path, reconstruction, frames)
    objects = _build_objects(
        tracks,
        reconstruction,
        frames,
        backend,
        min_object_points=min_object_points,
    )
    if not objects:
        raise RuntimeError(
            "no object track has enough reconstructed points; check model alignment "
            "or min_object_points"
        )
    return _build_analysis(objects, reconstruction, frames, backend), backend


def _read_tracks(
    manifest: dict[str, Any],
    manifest_path: Path,
    reconstruction: ReconstructionData,
    frames: list[np.ndarray],
) -> list[_Track]:
    raw_tracks = manifest.get("tracks")
    if not isinstance(raw_tracks, list) or not raw_tracks:
        raise RuntimeError("segmentation contains no tracks")
    tracks = []
    seen_ids: set[str] = set()
    for raw in raw_tracks:
        if not isinstance(raw, dict):
            raise RuntimeError("track entry must be an object")
        track_id = str(raw.get("track_id", "")).strip()
        if not track_id or track_id in seen_ids:
            raise RuntimeError("track IDs must be non-empty and unique")
        seen_ids.add(track_id)
        observations = raw.get("observations")
        if not isinstance(observations, list) or not observations:
            raise RuntimeError(f"track {track_id} has no observations")
        masks, point_ids = _read_observations(
            track_id,
            observations,
            manifest_path,
            reconstruction,
            frames,
        )
        tracks.append(
            _Track(
                track_id=track_id,
                label_hint=str(raw.get("label_hint", "")).strip(),
                score=require_confidence(raw.get("score"), f"track {track_id} score"),
                masks=masks,
                point_ids=point_ids,
            )
        )
    return tracks


def _read_observations(
    track_id: str,
    observations: list[Any],
    manifest_path: Path,
    reconstruction: ReconstructionData,
    frames: list[np.ndarray],
) -> tuple[list[tuple[int, NDArray[np.bool_]]], set[int]]:
    masks = []
    point_ids: set[int] = set()
    for observation in observations:
        if not isinstance(observation, dict):
            raise RuntimeError(f"invalid observation for track {track_id}")
        frame_index = require_int(
            observation.get("frame_index"), f"track {track_id} frame_index"
        )
        if not 0 <= frame_index < len(frames):
            raise RuntimeError(f"unknown frame in track {track_id}")
        path = safe_artifact(
            manifest_path.parent, observation.get("mask"), "segmentation mask"
        )
        raw_mask = np.load(path, allow_pickle=False)
        if raw_mask.ndim != 2 or raw_mask.shape != frames[frame_index].shape[:2]:
            raise RuntimeError(f"mask shape mismatch in track {track_id}")
        mask = np.asarray(raw_mask, dtype=bool)
        if not mask.any():
            raise RuntimeError(f"empty mask in track {track_id}")
        masks.append((frame_index, mask))
        point_ids.update(_points_inside_mask(reconstruction, frame_index, mask))
    return masks, point_ids


def _points_inside_mask(
    reconstruction: ReconstructionData,
    frame_index: int,
    mask: NDArray[np.bool_],
) -> set[int]:
    rows = reconstruction.observation_frame_indices == frame_index
    xy = reconstruction.observation_pixel_xy[rows]
    point_ids = reconstruction.observation_point_indices[rows]
    inside = mask[xy[:, 1], xy[:, 0]]
    return {int(item) for item in point_ids[inside]}


def _build_objects(
    tracks: list[_Track],
    reconstruction: ReconstructionData,
    frames: list[np.ndarray],
    backend: dict[str, str],
    *,
    min_object_points: int,
) -> tuple[ObjectRegion, ...]:
    claimed_points: set[int] = set()
    objects = []
    for track in sorted(tracks, key=lambda item: (-item.score, item.track_id)):
        point_ids = sorted(track.point_ids - claimed_points)
        if len(point_ids) < min_object_points:
            continue
        claimed_points.update(point_ids)
        frame_index, mask = _select_mask(track.masks, reconstruction.keyframe_index)
        bbox = _mask_bbox(mask)
        point_indices = np.asarray(point_ids, dtype=np.int64)
        object_points = reconstruction.points[point_indices]
        centroid = object_points.mean(axis=0)
        extent = np.ptp(object_points, axis=0)
        pixels = frames[frame_index][mask]
        objects.append(
            ObjectRegion(
                id=len(objects),
                label=track.label_hint or f"track_{track.track_id}",
                description=f"Track {track.track_id}",
                point_indices=point_indices,
                feature=np.asarray(
                    [track.score, *centroid.tolist(), *extent.tolist()],
                    dtype=np.float32,
                ),
                metadata={
                    "bbox_xyxy": bbox,
                    "mean_rgb": pixels.mean(axis=0).round(2).tolist(),
                    "sampled_point_count": len(point_ids),
                    "region_type": "instance_track",
                    "track_id": track.track_id,
                    "label_hint": track.label_hint,
                    "segmentation_confidence": track.score,
                    "evidence_frame_indices": sorted({item[0] for item in track.masks}),
                    "crop_frame_index": frame_index,
                    "segmentation_backend": backend,
                },
                masked_crop=_masked_crop(frames[frame_index], mask, bbox),
            )
        )
    return tuple(objects)


def _build_analysis(
    objects: tuple[ObjectRegion, ...],
    reconstruction: ReconstructionData,
    frames: list[np.ndarray],
    backend: dict[str, str],
) -> SceneAnalysis:
    keyframe_rows = (
        reconstruction.observation_frame_indices == reconstruction.keyframe_index
    )
    keyframe_point_ids = reconstruction.observation_point_indices[keyframe_rows]
    point_to_object = {
        int(point_id): obj.id for obj in objects for point_id in obj.point_indices
    }
    object_ids = np.asarray(
        [point_to_object.get(int(point_id), -1) for point_id in keyframe_point_ids],
        dtype=np.int32,
    )
    return SceneAnalysis(
        keyframe=np.asarray(frames[reconstruction.keyframe_index], dtype=np.uint8),
        points=reconstruction.points,
        point_colors=reconstruction.colors,
        keyframe_pixel_xy=reconstruction.observation_pixel_xy[keyframe_rows],
        keyframe_object_ids=object_ids,
        objects=objects,
        metadata={
            "analysis_backend": "external_models",
            "geometry_type": "multi_view_reconstruction",
            "metric_geometry": reconstruction.metric,
            "coordinate_system": reconstruction.coordinate_system,
            "reconstruction_backend": reconstruction.backend,
            "segmentation_backend": backend,
            "preview_pixel_size": 1,
        },
    )


def _select_mask(
    masks: list[tuple[int, NDArray[np.bool_]]], keyframe_index: int
) -> tuple[int, NDArray[np.bool_]]:
    keyframe_masks = [item for item in masks if item[0] == keyframe_index]
    return max(keyframe_masks or masks, key=lambda item: int(item[1].sum()))


def _mask_bbox(mask: NDArray[np.bool_]) -> list[int]:
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _masked_crop(
    frame: np.ndarray, mask: NDArray[np.bool_], bbox: list[int]
) -> NDArray[np.uint8]:
    x_min, y_min, x_max, y_max = bbox
    crop = np.asarray(frame[y_min : y_max + 1, x_min : x_max + 1]).copy()
    crop_mask = mask[y_min : y_max + 1, x_min : x_max + 1]
    crop[~crop_mask] = 127
    return crop.astype(np.uint8, copy=False)
