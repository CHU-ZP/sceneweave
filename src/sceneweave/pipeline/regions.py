"""Deterministic appearance regions and monocular 2.5D proxy geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import ScenePipelineConfig


@dataclass(frozen=True, slots=True)
class Region:
    id: int
    label: str
    description: str
    point_indices: NDArray[np.int64]
    feature: NDArray[np.float32]
    metadata: dict[str, Any]
    semantic_crop: NDArray[np.uint8] | None = None


@dataclass(frozen=True, slots=True)
class RegionAnalysis:
    frame: NDArray[np.uint8]
    sampled_colors: NDArray[np.uint8]
    pixel_xy: NDArray[np.int64]
    points: NDArray[np.float64]
    labels: NDArray[np.int32]
    regions: tuple[Region, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


def _kmeans(features: NDArray[np.float32], k: int, seed: int) -> NDArray[np.int32]:
    """Small k-means with deterministic farthest-point seeding."""

    if len(features) == 0:
        raise ValueError("Cannot cluster an empty feature array")
    rng = np.random.default_rng(seed)
    centers = [features[int(rng.integers(0, len(features)))]]
    min_distances = np.sum((features - centers[0]) ** 2, axis=1)
    for _ in range(1, k):
        centers.append(features[int(np.argmax(min_distances))])
        distances = np.sum((features - centers[-1]) ** 2, axis=1)
        min_distances = np.minimum(min_distances, distances)
    center_array = np.asarray(centers, dtype=np.float32)

    labels = np.full(len(features), -1, dtype=np.int32)
    for _ in range(30):
        distances = np.sum(
            (features[:, None, :] - center_array[None, :, :]) ** 2,
            axis=2,
        )
        updated = distances.argmin(axis=1).astype(np.int32)
        if np.array_equal(labels, updated):
            break
        labels = updated
        for cluster_id in range(k):
            members = features[labels == cluster_id]
            if len(members):
                center_array[cluster_id] = members.mean(axis=0)
    return labels


def _sample_frame(
    frame: NDArray[np.uint8], config: ScenePipelineConfig
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[np.float32]]:
    height, width = frame.shape[:2]
    ys = np.arange(0, height, config.sample_stride)
    xs = np.arange(0, width, config.sample_stride)
    grid_x, grid_y = np.meshgrid(xs, ys)
    colors = frame[grid_y, grid_x].reshape(-1, 3)
    pixel_xy = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=1)

    normalized_color = colors.astype(np.float32) / 255.0
    spatial = np.stack(
        [
            pixel_xy[:, 0] / max(width - 1, 1),
            pixel_xy[:, 1] / max(height - 1, 1),
        ],
        axis=1,
    ).astype(np.float32)
    features = np.concatenate(
        [normalized_color, spatial * config.spatial_weight], axis=1
    )
    return colors, pixel_xy, features


def _compact_regions(
    features: NDArray[np.float32],
    labels: NDArray[np.int32],
    config: ScenePipelineConfig,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    cluster_count = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=cluster_count)
    minimum = max(1, math.ceil(config.min_region_fraction * len(labels)))
    retained = np.flatnonzero(counts >= minimum)
    if len(retained) < min(2, cluster_count):
        retained = np.argsort(counts)[-min(2, cluster_count) :]
    centers = np.asarray(
        [features[labels == cluster_id].mean(axis=0) for cluster_id in retained],
        dtype=np.float32,
    )
    distances = np.sum((features[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return distances.argmin(axis=1).astype(np.int32), centers


def _proxy_geometry(
    frame: NDArray[np.uint8],
    colors: NDArray[np.uint8],
    pixel_xy: NDArray[np.int64],
) -> NDArray[np.float64]:
    height, width = frame.shape[:2]
    luminance = (
        colors[:, 0] * 0.2126 + colors[:, 1] * 0.7152 + colors[:, 2] * 0.0722
    ) / 255.0
    depth = 1.0 + 0.45 * (1.0 - luminance)
    focal = 0.9 * max(width, height)
    x = (pixel_xy[:, 0] - (width - 1) / 2) / focal * depth
    z = -((pixel_xy[:, 1] - (height - 1) / 2) / focal * depth)
    return np.stack([x, depth, z], axis=1).astype(np.float64)


def _tone_name(rgb: NDArray[np.float64]) -> str:
    maximum = float(rgb.max())
    minimum = float(rgb.min())
    luminance = float(rgb.mean())
    saturation = (maximum - minimum) / max(maximum, 1.0)
    if luminance < 65:
        return "dark"
    if luminance > 215 and saturation < 0.2:
        return "bright"
    if saturation < 0.16:
        return "neutral"
    return ("red", "green", "blue")[int(np.argmax(rgb))]


def _position_name(xy: NDArray[np.float64], width: int, height: int) -> str:
    x, y = xy
    horizontal = "left" if x < width / 3 else "right" if x > 2 * width / 3 else "center"
    vertical = (
        "upper" if y < height / 3 else "lower" if y > 2 * height / 3 else "middle"
    )
    return f"{vertical}_{horizontal}"


def _describe_regions(
    colors: NDArray[np.uint8],
    pixel_xy: NDArray[np.int64],
    labels: NDArray[np.int32],
    centers: NDArray[np.float32],
    frame_shape: tuple[int, ...],
) -> tuple[Region, ...]:
    height, width = frame_shape[:2]
    used_labels: dict[str, int] = {}
    regions: list[Region] = []
    for region_id in range(int(labels.max()) + 1):
        point_indices = np.flatnonzero(labels == region_id).astype(np.int64)
        mean_rgb = colors[point_indices].mean(axis=0)
        mean_xy = pixel_xy[point_indices].mean(axis=0)
        tone = _tone_name(mean_rgb)
        position = _position_name(mean_xy, width, height)
        base_label = f"{tone}_{position}_region"
        used_labels[base_label] = used_labels.get(base_label, 0) + 1
        duplicate = used_labels[base_label]
        label = base_label if duplicate == 1 else f"{base_label}_{duplicate}"
        region_pixels = pixel_xy[point_indices]
        bbox = [
            int(region_pixels[:, 0].min()),
            int(region_pixels[:, 1].min()),
            int(region_pixels[:, 0].max()),
            int(region_pixels[:, 1].max()),
        ]
        regions.append(
            Region(
                id=region_id,
                label=label,
                description=(
                    f"Appearance region with mean RGB ({mean_rgb[0]:.0f}, "
                    f"{mean_rgb[1]:.0f}, {mean_rgb[2]:.0f}) near the "
                    f"{position.replace('_', ' ')} of the keyframe."
                ),
                point_indices=point_indices,
                feature=centers[region_id],
                metadata={
                    "bbox_xyxy": bbox,
                    "mean_rgb": mean_rgb.round(2).tolist(),
                    "sampled_point_count": int(len(point_indices)),
                    "region_type": "appearance_baseline",
                },
            )
        )
    return tuple(regions)


class AppearanceRegionExtractor:
    """Extract RGB-position regions grounded in a shallow depth proxy."""

    def extract(self, frame: np.ndarray, config: ScenePipelineConfig) -> RegionAnalysis:
        array = np.asarray(frame)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("frame must have RGB shape (H, W, 3)")
        if array.shape[0] < 2 or array.shape[1] < 2:
            raise ValueError("frame is too small")
        frame_rgb = array.astype(np.uint8, copy=False)
        colors, pixel_xy, features = _sample_frame(frame_rgb, config)
        raw_labels = _kmeans(features, min(config.segments, len(features)), config.seed)
        labels, centers = _compact_regions(features, raw_labels, config)
        points = _proxy_geometry(frame_rgb, colors, pixel_xy)
        regions = _describe_regions(colors, pixel_xy, labels, centers, frame_rgb.shape)
        return RegionAnalysis(
            frame=frame_rgb,
            sampled_colors=colors,
            pixel_xy=pixel_xy,
            points=points,
            labels=labels,
            regions=regions,
            metadata={
                "analysis_backend": "appearance-demo",
                "geometry_type": "monocular_2.5d_demo_proxy",
                "metric_geometry": False,
                "preview_pixel_size": config.sample_stride,
            },
        )
