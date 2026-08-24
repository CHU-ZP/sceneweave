"""Strict adapters for heavyweight reconstruction and instance models.

Heavy model environments stay outside the lightweight SceneWeave environment.
Each stage is invoked as an argument vector (never through a shell) and must emit
the versioned artifacts documented in ``docs/model_contract.md``.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .config import ExternalCommandConfig, ScenePipelineConfig
from .inputs import select_keyframe
from .regions import AppearanceRegionExtractor, Region, RegionAnalysis


@dataclass(frozen=True, slots=True)
class SceneAnalysisResult:
    analysis: RegionAnalysis
    keyframe_index: int
    provenance: dict[str, Any]
    artifacts: dict[str, str]
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Reconstruction:
    points: NDArray[np.float64]
    colors: NDArray[np.uint8]
    observation_point_indices: NDArray[np.int64]
    observation_frame_indices: NDArray[np.int64]
    observation_pixel_xy: NDArray[np.int64]
    keyframe_index: int
    backend: dict[str, str]
    metric: bool
    coordinate_system: str


class DemoSceneAnalyzer:
    """Explicit non-model analyzer used only by ``--demo`` and unit tests."""

    def analyze(
        self,
        frames: list[np.ndarray],
        output_dir: Path,
        config: ScenePipelineConfig,
    ) -> SceneAnalysisResult:
        del output_dir
        keyframe_index = select_keyframe(frames)
        analysis = AppearanceRegionExtractor().extract(frames[keyframe_index], config)
        return SceneAnalysisResult(
            analysis=analysis,
            keyframe_index=keyframe_index,
            provenance={
                "reconstruction": {"backend": "appearance-demo"},
                "segmentation": {"backend": "appearance-demo"},
            },
            artifacts={},
            limitations=(
                "Demo geometry is a luminance-derived 2.5D proxy.",
                "Demo regions are RGB-position clusters, not model instances.",
            ),
        )


class ExternalModelSceneAnalyzer:
    """Run configured model commands and fuse tracked masks with 3D observations."""

    def analyze(
        self,
        frames: list[np.ndarray],
        output_dir: Path,
        config: ScenePipelineConfig,
    ) -> SceneAnalysisResult:
        model_root = output_dir / "model_stages"
        input_dir = model_root / "input"
        reconstruction_dir = model_root / "reconstruction"
        segmentation_dir = model_root / "segmentation"
        input_dir.mkdir(parents=True, exist_ok=True)
        frame_records = _export_frames(frames, input_dir)

        reconstruction_request = model_root / "reconstruction_request.json"
        _write_json(
            reconstruction_request,
            {
                "schema": "sceneweave-reconstruction-request",
                "schema_version": "1.0",
                "frames": frame_records,
                "requirements": {
                    "metric_geometry": config.require_metric_geometry,
                    "multi_view_observations": True,
                },
            },
        )
        _run_stage(
            "reconstruction",
            config.reconstruction,
            reconstruction_request,
            reconstruction_dir,
        )
        reconstruction_manifest = reconstruction_dir / "manifest.json"
        reconstruction = _load_reconstruction(
            reconstruction_manifest,
            frames,
            require_metric=config.require_metric_geometry,
        )

        segmentation_request = model_root / "segmentation_request.json"
        _write_json(
            segmentation_request,
            {
                "schema": "sceneweave-segmentation-request",
                "schema_version": "1.0",
                "frames": frame_records,
                "reconstruction_manifest": str(reconstruction_manifest.resolve()),
                "requirements": {
                    "instance_masks": True,
                    "cross_frame_tracking": len(frames) > 1,
                },
            },
        )
        _run_stage(
            "segmentation",
            config.segmentation,
            segmentation_request,
            segmentation_dir,
        )
        segmentation_manifest = segmentation_dir / "manifest.json"
        analysis, segmentation_backend = _load_and_fuse_segmentation(
            segmentation_manifest,
            reconstruction,
            frames,
            min_object_points=config.min_object_points,
        )
        return SceneAnalysisResult(
            analysis=analysis,
            keyframe_index=reconstruction.keyframe_index,
            provenance={
                "reconstruction": {
                    **reconstruction.backend,
                    "metric": reconstruction.metric,
                    "coordinate_system": reconstruction.coordinate_system,
                },
                "segmentation": segmentation_backend,
            },
            artifacts={"model_stages": "model_stages"},
            limitations=(
                "Geometry and masks are model estimates and must be calibrated for "
                "the target capture setup.",
            ),
        )


def _export_frames(frames: list[np.ndarray], input_dir: Path) -> list[dict[str, Any]]:
    records = []
    for index, frame in enumerate(frames):
        frame_path = input_dir / f"frame_{index:06d}.png"
        Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(frame_path)
        height, width = frame.shape[:2]
        records.append(
            {
                "index": index,
                "path": str(frame_path.resolve()),
                "width": int(width),
                "height": int(height),
            }
        )
    return records


def _run_stage(
    stage: str,
    settings: ExternalCommandConfig,
    request_path: Path,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    arguments = [
        token.replace("{request}", str(request_path.resolve())).replace(
            "{output}", str(output_dir.resolve())
        )
        for token in settings.command
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "SCENEWEAVE_STAGE": stage,
            "SCENEWEAVE_REQUEST": str(request_path.resolve()),
            "SCENEWEAVE_OUTPUT": str(output_dir.resolve()),
        }
    )
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            capture_output=True,
            text=True,
            timeout=settings.timeout_seconds,
            env=environment,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"{stage} executable was not found: {arguments[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"{stage} model exceeded {settings.timeout_seconds:g} seconds"
        ) from exc
    (output_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (output_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"{stage} model exited with code {completed.returncode}; see "
            f"{output_dir / 'stderr.log'}"
        )
    manifest = output_dir / "manifest.json"
    if not manifest.is_file():
        raise RuntimeError(
            f"{stage} model completed without the required manifest: {manifest}"
        )


def _load_reconstruction(
    manifest_path: Path,
    frames: list[np.ndarray],
    *,
    require_metric: bool,
) -> _Reconstruction:
    manifest = _load_manifest(
        manifest_path, "sceneweave-reconstruction", "reconstruction"
    )
    backend = _backend_metadata(manifest, "reconstruction")
    metric = manifest.get("metric")
    if not isinstance(metric, bool):
        raise RuntimeError("reconstruction manifest metric must be a boolean")
    if require_metric and not metric:
        raise RuntimeError(
            "reconstruction is non-metric but pipeline.require_metric_geometry=true"
        )
    coordinate_system = manifest.get("coordinate_system")
    if not isinstance(coordinate_system, str) or not coordinate_system.strip():
        raise RuntimeError("reconstruction coordinate_system must be documented")
    keyframe_index = _integer(manifest.get("keyframe_index"), "keyframe_index")
    if not 0 <= keyframe_index < len(frames):
        raise RuntimeError("reconstruction keyframe_index is outside loaded frames")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise RuntimeError("reconstruction manifest requires an artifacts object")

    points = _numeric_array(manifest_path, artifacts, "points", np.float64)
    colors_raw = _numeric_array(manifest_path, artifacts, "colors", np.float64)
    point_indices = _integer_array(
        manifest_path, artifacts, "observation_point_indices"
    )
    frame_indices = _integer_array(
        manifest_path, artifacts, "observation_frame_indices"
    )
    pixel_xy = _integer_array(manifest_path, artifacts, "observation_pixel_xy")
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise RuntimeError("reconstruction points must have shape [N, 3] with N > 0")
    if not np.isfinite(points).all():
        raise RuntimeError("reconstruction points contain non-finite values")
    if colors_raw.shape != points.shape:
        raise RuntimeError("reconstruction colors must have shape [N, 3]")
    if not np.isfinite(colors_raw).all() or np.any(
        (colors_raw < 0) | (colors_raw > 255)
    ):
        raise RuntimeError("reconstruction colors must be finite values in [0, 255]")
    if point_indices.ndim != 1 or frame_indices.ndim != 1:
        raise RuntimeError("reconstruction observation indices must be 1D")
    if pixel_xy.ndim != 2 or pixel_xy.shape[1] != 2:
        raise RuntimeError("reconstruction observation_pixel_xy must have shape [M, 2]")
    if not (len(point_indices) == len(frame_indices) == len(pixel_xy)):
        raise RuntimeError("reconstruction observation arrays must have equal length")
    if not len(point_indices):
        raise RuntimeError("reconstruction must expose at least one point observation")
    if np.any((point_indices < 0) | (point_indices >= len(points))):
        raise RuntimeError("reconstruction observation_point_indices are out of range")
    if np.any((frame_indices < 0) | (frame_indices >= len(frames))):
        raise RuntimeError("reconstruction observation_frame_indices are out of range")
    for frame_index, frame in enumerate(frames):
        selected = pixel_xy[frame_indices == frame_index]
        if not len(selected):
            continue
        height, width = frame.shape[:2]
        if np.any(
            (selected[:, 0] < 0)
            | (selected[:, 0] >= width)
            | (selected[:, 1] < 0)
            | (selected[:, 1] >= height)
        ):
            raise RuntimeError(
                f"reconstruction pixel observations exceed frame {frame_index} bounds"
            )
    return _Reconstruction(
        points=points,
        colors=np.rint(colors_raw).astype(np.uint8),
        observation_point_indices=point_indices,
        observation_frame_indices=frame_indices,
        observation_pixel_xy=pixel_xy,
        keyframe_index=keyframe_index,
        backend=backend,
        metric=metric,
        coordinate_system=coordinate_system,
    )


def _load_and_fuse_segmentation(
    manifest_path: Path,
    reconstruction: _Reconstruction,
    frames: list[np.ndarray],
    *,
    min_object_points: int,
) -> tuple[RegionAnalysis, dict[str, str]]:
    manifest = _load_manifest(
        manifest_path, "sceneweave-instance-segmentation", "segmentation"
    )
    backend = _backend_metadata(manifest, "segmentation")
    tracks = manifest.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        raise RuntimeError("segmentation manifest must contain at least one track")

    candidates: list[dict[str, Any]] = []
    seen_track_ids: set[str] = set()
    for track in tracks:
        if not isinstance(track, dict):
            raise RuntimeError("each segmentation track must be an object")
        track_id = str(track.get("track_id", "")).strip()
        if not track_id or track_id in seen_track_ids:
            raise RuntimeError(
                "segmentation track_id values must be non-empty and unique"
            )
        seen_track_ids.add(track_id)
        score = _confidence(track.get("score"), f"track {track_id} score")
        observations = track.get("observations")
        if not isinstance(observations, list) or not observations:
            raise RuntimeError(f"segmentation track {track_id} has no observations")
        point_ids: set[int] = set()
        masks: list[tuple[int, NDArray[np.bool_]]] = []
        for observation in observations:
            if not isinstance(observation, dict):
                raise RuntimeError(f"track {track_id} observation must be an object")
            frame_index = _integer(
                observation.get("frame_index"), f"track {track_id} frame_index"
            )
            if not 0 <= frame_index < len(frames):
                raise RuntimeError(f"track {track_id} references an unknown frame")
            mask_path = _safe_artifact(
                manifest_path.parent, observation.get("mask"), "segmentation mask"
            )
            mask_raw = np.load(mask_path, allow_pickle=False)
            if mask_raw.ndim != 2 or mask_raw.shape != frames[frame_index].shape[:2]:
                raise RuntimeError(
                    f"track {track_id} mask shape does not match frame {frame_index}"
                )
            mask = np.asarray(mask_raw, dtype=bool)
            if not mask.any():
                raise RuntimeError(f"track {track_id} contains an empty mask")
            masks.append((frame_index, mask))
            observation_rows = reconstruction.observation_frame_indices == frame_index
            xy = reconstruction.observation_pixel_xy[observation_rows]
            observed_points = reconstruction.observation_point_indices[observation_rows]
            inside = mask[xy[:, 1], xy[:, 0]]
            point_ids.update(int(item) for item in observed_points[inside])
        candidates.append(
            {
                "track_id": track_id,
                "label_hint": str(track.get("label_hint", "")).strip(),
                "score": score,
                "masks": masks,
                "point_ids": point_ids,
            }
        )

    claimed_points: set[int] = set()
    regions: list[Region] = []
    for candidate in sorted(
        candidates, key=lambda item: (-item["score"], item["track_id"])
    ):
        point_ids = sorted(candidate["point_ids"] - claimed_points)
        if len(point_ids) < min_object_points:
            continue
        claimed_points.update(point_ids)
        region_id = len(regions)
        selected_frame, selected_mask = _select_semantic_mask(
            candidate["masks"], reconstruction.keyframe_index
        )
        bbox = _mask_bbox(selected_mask)
        crop = _masked_crop(frames[selected_frame], selected_mask, bbox)
        object_pixels = frames[selected_frame][selected_mask]
        mean_rgb = object_pixels.mean(axis=0)
        point_array = np.asarray(point_ids, dtype=np.int64)
        object_points = reconstruction.points[point_array]
        centroid = object_points.mean(axis=0)
        extent = np.ptp(object_points, axis=0)
        feature = np.asarray(
            [candidate["score"], *centroid.tolist(), *extent.tolist()],
            dtype=np.float32,
        )
        evidence_frames = sorted({item[0] for item in candidate["masks"]})
        hint = candidate["label_hint"] or f"tracked_object_{candidate['track_id']}"
        regions.append(
            Region(
                id=region_id,
                label=hint,
                description=(
                    f"Model instance track {candidate['track_id']} observed in "
                    f"{len(evidence_frames)} frame(s)."
                ),
                point_indices=point_array,
                feature=feature,
                metadata={
                    "bbox_xyxy": bbox,
                    "mean_rgb": mean_rgb.round(2).tolist(),
                    "sampled_point_count": len(point_ids),
                    "region_type": "model_instance_track",
                    "track_id": candidate["track_id"],
                    "label_hint": candidate["label_hint"],
                    "segmentation_confidence": candidate["score"],
                    "evidence_frame_indices": evidence_frames,
                    "crop_frame_index": selected_frame,
                    "segmentation_backend": backend,
                },
                semantic_crop=crop,
            )
        )
    if not regions:
        raise RuntimeError(
            "no segmented track retained enough reconstructed points; lower "
            "pipeline.min_object_points only after checking model alignment"
        )

    keyframe_rows = (
        reconstruction.observation_frame_indices == reconstruction.keyframe_index
    )
    keyframe_point_ids = reconstruction.observation_point_indices[keyframe_rows]
    labels = np.full(len(keyframe_point_ids), -1, dtype=np.int32)
    point_to_region: dict[int, int] = {}
    for region in regions:
        point_to_region.update(
            {int(point_id): region.id for point_id in region.point_indices}
        )
    for row, point_id in enumerate(keyframe_point_ids):
        labels[row] = point_to_region.get(int(point_id), -1)
    analysis = RegionAnalysis(
        frame=np.asarray(frames[reconstruction.keyframe_index], dtype=np.uint8),
        sampled_colors=reconstruction.colors,
        pixel_xy=reconstruction.observation_pixel_xy[keyframe_rows],
        points=reconstruction.points,
        labels=labels,
        regions=tuple(regions),
        metadata={
            "analysis_backend": "external-models",
            "geometry_type": "multi_view_reconstruction",
            "metric_geometry": reconstruction.metric,
            "coordinate_system": reconstruction.coordinate_system,
            "reconstruction_backend": reconstruction.backend,
            "segmentation_backend": backend,
            "preview_pixel_size": 1,
            "candidate_track_count": len(candidates),
            "retained_track_count": len(regions),
        },
    )
    return analysis, backend


def _select_semantic_mask(
    masks: list[tuple[int, NDArray[np.bool_]]], keyframe_index: int
) -> tuple[int, NDArray[np.bool_]]:
    keyframe_masks = [item for item in masks if item[0] == keyframe_index]
    candidates = keyframe_masks or masks
    return max(candidates, key=lambda item: int(item[1].sum()))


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


def _load_manifest(path: Path, schema: str, stage: str) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"{stage} manifest does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{stage} manifest is invalid JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"{stage} manifest must be a JSON object")
    if payload.get("schema") != schema or payload.get("schema_version") != "1.0":
        raise RuntimeError(f"{stage} manifest must use {schema}@1.0")
    return payload


def _backend_metadata(manifest: dict[str, Any], stage: str) -> dict[str, str]:
    backend = manifest.get("backend")
    required = ("name", "model", "checkpoint", "device")
    if not isinstance(backend, dict) or any(
        not isinstance(backend.get(key), str) or not backend[key].strip()
        for key in required
    ):
        raise RuntimeError(
            f"{stage} backend must record non-empty name/model/checkpoint/device"
        )
    return {key: backend[key] for key in required}


def _numeric_array(
    manifest_path: Path,
    artifacts: dict[str, Any],
    key: str,
    dtype: type[np.float64],
) -> NDArray[np.float64]:
    path = _safe_artifact(manifest_path.parent, artifacts.get(key), key)
    array = np.load(path, allow_pickle=False)
    if not np.issubdtype(array.dtype, np.number):
        raise RuntimeError(f"{key} must be a numeric NumPy array")
    return np.asarray(array, dtype=dtype)


def _integer_array(
    manifest_path: Path, artifacts: dict[str, Any], key: str
) -> NDArray[np.int64]:
    path = _safe_artifact(manifest_path.parent, artifacts.get(key), key)
    array = np.load(path, allow_pickle=False)
    if not np.issubdtype(array.dtype, np.integer):
        raise RuntimeError(f"{key} must use an integer NumPy dtype")
    return np.asarray(array, dtype=np.int64)


def _safe_artifact(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{label} artifact path must be a non-empty string")
    relative = Path(value)
    if relative.is_absolute():
        raise RuntimeError(f"{label} artifact path must be relative to its manifest")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise RuntimeError(
            f"{label} artifact is missing or escapes its stage directory"
        )
    return resolved


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"{label} must be an integer")
    return value


def _confidence(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{label} must be a number")
    result = float(value)
    if not 0 <= result <= 1:
        raise RuntimeError(f"{label} must be in [0, 1]")
    return result


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
