"""Data shared by scene-analysis backends and graph construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class ObjectRegion:
    id: int
    label: str
    description: str
    point_indices: NDArray[np.int64]
    feature: NDArray[np.float32]
    metadata: dict[str, Any]
    masked_crop: NDArray[np.uint8] | None = None


@dataclass(frozen=True, slots=True)
class SceneAnalysis:
    keyframe: NDArray[np.uint8]
    points: NDArray[np.float64]
    point_colors: NDArray[np.uint8]
    keyframe_pixel_xy: NDArray[np.int64]
    keyframe_object_ids: NDArray[np.int32]
    objects: tuple[ObjectRegion, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
