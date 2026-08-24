"""Model-stage result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analysis import SceneAnalysis


@dataclass(frozen=True, slots=True)
class SceneAnalysisOutput:
    analysis: SceneAnalysis
    keyframe_index: int
    provenance: dict[str, Any]
    artifacts: dict[str, str]
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReconstructionData:
    points: NDArray[np.float64]
    colors: NDArray[np.uint8]
    observation_point_indices: NDArray[np.int64]
    observation_frame_indices: NDArray[np.int64]
    observation_pixel_xy: NDArray[np.int64]
    keyframe_index: int
    backend: dict[str, str]
    metric: bool
    coordinate_system: str
