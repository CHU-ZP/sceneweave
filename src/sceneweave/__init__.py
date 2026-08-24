"""Public API for the SceneWeave scene-hypergraph package."""

from importlib.metadata import PackageNotFoundError, version

from .core import Constituent, Edge, HyperEdge, Node, PointCloud, SceneHypergraph
from .pipeline import (
    ModelCommand,
    ScenePipeline,
    ScenePipelineConfig,
    ScenePipelineResult,
    SemanticConfig,
    build_scene_hypergraph,
)

try:
    __version__ = version("sceneweave")
except PackageNotFoundError:
    __version__ = "0.4.0"

__all__ = [
    "Constituent",
    "Edge",
    "HyperEdge",
    "Node",
    "ModelCommand",
    "ScenePipelineConfig",
    "ScenePipelineResult",
    "SemanticConfig",
    "PointCloud",
    "SceneHypergraph",
    "ScenePipeline",
    "build_scene_hypergraph",
]
