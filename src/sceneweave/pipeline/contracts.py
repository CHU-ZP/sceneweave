"""Replaceable stage contracts for the scene-hypergraph pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from ..core import SceneHypergraph
from ..semantics import HyperedgePlan, SceneSemantics, SemanticProvider
from .config import ScenePipelineConfig
from .model_backend import SceneAnalysisResult
from .regions import RegionAnalysis


class FrameSource(Protocol):
    def load(
        self, input_path: str | Path, config: ScenePipelineConfig
    ) -> list[np.ndarray]: ...


class RegionExtractor(Protocol):
    def extract(
        self, frame: np.ndarray, config: ScenePipelineConfig
    ) -> RegionAnalysis: ...


class SceneAnalysisStage(Protocol):
    def analyze(
        self,
        frames: list[np.ndarray],
        output_dir: Path,
        config: ScenePipelineConfig,
    ) -> SceneAnalysisResult: ...


class SemanticEnrichmentStage(Protocol):
    def enrich(
        self,
        frames: list[np.ndarray],
        analysis: RegionAnalysis,
        keyframe_index: int,
        config: ScenePipelineConfig,
        provider: SemanticProvider,
    ) -> SceneSemantics: ...


class HyperedgePlanningStage(Protocol):
    def plan(
        self,
        semantics: SceneSemantics,
        frames: list[np.ndarray],
        config: ScenePipelineConfig,
        provider: SemanticProvider,
    ) -> HyperedgePlan: ...


class GraphAssembler(Protocol):
    def build(
        self,
        analysis: RegionAnalysis,
        semantics: SceneSemantics,
        hyperedge_plan: HyperedgePlan,
        output_dir: Path,
        *,
        frames_loaded: int,
        keyframe_index: int,
    ) -> tuple[SceneHypergraph, dict[str, int]]: ...
