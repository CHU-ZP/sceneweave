"""Public API for the SceneWeave scene-hypergraph package."""

from importlib.metadata import PackageNotFoundError, version

from .core import Constituent, Edge, HyperEdge, Node, PointCloud, SceneHypergraph
from .pipeline import (
    DemoSceneAnalyzer,
    ExternalCommandConfig,
    ExternalModelSceneAnalyzer,
    SceneAnalysisResult,
    ScenePipeline,
    ScenePipelineConfig,
    ScenePipelineResult,
    build_scene_hypergraph,
)
from .semantics import (
    HeuristicSemanticProvider,
    OpenAICompatibleSemanticProvider,
    SemanticProvider,
)

try:
    __version__ = version("sceneweave")
except PackageNotFoundError:
    __version__ = "0.3.0"

__all__ = [
    "Constituent",
    "DemoSceneAnalyzer",
    "Edge",
    "ExternalCommandConfig",
    "ExternalModelSceneAnalyzer",
    "HyperEdge",
    "HeuristicSemanticProvider",
    "Node",
    "OpenAICompatibleSemanticProvider",
    "SceneAnalysisResult",
    "ScenePipelineConfig",
    "ScenePipelineResult",
    "PointCloud",
    "SceneHypergraph",
    "ScenePipeline",
    "SemanticProvider",
    "build_scene_hypergraph",
]
