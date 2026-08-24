"""Orchestration for the composable SceneWeave pipeline."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core import SceneHypergraph
from ..semantics import (
    HeuristicSemanticProvider,
    OpenAICompatibleSemanticProvider,
    SceneSemanticEnricher,
    SemanticHyperedgePlanner,
    SemanticProvider,
)
from .assembly import SceneGraphAssembler
from .config import ScenePipelineConfig
from .contracts import (
    FrameSource,
    GraphAssembler,
    HyperedgePlanningStage,
    SceneAnalysisStage,
    SemanticEnrichmentStage,
)
from .inputs import MediaFrameSource
from .model_backend import DemoSceneAnalyzer, ExternalModelSceneAnalyzer
from .preview import save_previews


@dataclass(frozen=True, slots=True)
class ScenePipelineResult:
    graph: SceneHypergraph
    output_dir: Path
    summary: dict[str, Any]


def _prepare_output(output_dir: str | Path, overwrite: bool) -> Path:
    output = Path(output_dir).expanduser().resolve()
    if output in {Path("/"), Path.home().resolve()}:
        raise ValueError("Refusing to use a broad filesystem location as output")
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {output}. Use overwrite=True "
                "or CLI --overwrite to replace it."
            )
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    return output


@dataclass(slots=True)
class ScenePipeline:
    """Dependency-injected pipeline whose stages can be replaced independently."""

    frame_source: FrameSource = field(default_factory=MediaFrameSource)
    scene_analyzer: SceneAnalysisStage | None = None
    semantic_enricher: SemanticEnrichmentStage = field(
        default_factory=SceneSemanticEnricher
    )
    hyperedge_planner: HyperedgePlanningStage = field(
        default_factory=SemanticHyperedgePlanner
    )
    graph_assembler: GraphAssembler = field(default_factory=SceneGraphAssembler)
    semantic_provider: SemanticProvider | None = None

    def run(
        self,
        input_path: str | Path,
        output_dir: str | Path,
        config: ScenePipelineConfig | None = None,
        *,
        overwrite: bool = False,
    ) -> ScenePipelineResult:
        settings = config or ScenePipelineConfig()
        settings.validate()
        output = _prepare_output(output_dir, overwrite)

        frames = self.frame_source.load(input_path, settings)
        analyzer = self.scene_analyzer or _build_scene_analyzer(settings)
        analysis_result = analyzer.analyze(frames, output, settings)
        analysis = analysis_result.analysis
        keyframe_index = analysis_result.keyframe_index
        if settings.mode == "model":
            _validate_model_analysis(analysis_result, settings)
        provider = self.semantic_provider or _build_semantic_provider(settings)
        if settings.mode == "model" and provider.name == "heuristic":
            raise RuntimeError("model mode refuses the heuristic semantic provider")
        semantics = self.semantic_enricher.enrich(
            frames, analysis, keyframe_index, settings, provider
        )
        hyperedge_plan = self.hyperedge_planner.plan(
            semantics, frames, settings, provider
        )
        graph, hyperedge_counts = self.graph_assembler.build(
            analysis,
            semantics,
            hyperedge_plan,
            output,
            frames_loaded=len(frames),
            keyframe_index=keyframe_index,
        )
        keyframe_path, segmentation_path = save_previews(
            analysis,
            output,
            int(analysis.metadata.get("preview_pixel_size", settings.sample_stride)),
        )
        graph_path = graph.save(output / "graph.json")

        object_nodes = [node for node in graph.nodes.values() if node.kind == "object"]
        summary: dict[str, Any] = {
            "schema": "scene-hypergraph-run",
            "schema_version": "1.2",
            "mode": settings.mode,
            "input": str(Path(input_path).expanduser().resolve()),
            "frames_loaded": len(frames),
            "keyframe_index": keyframe_index,
            "sampled_points": int(len(analysis.points)),
            "graph": graph.stats(),
            "objects": [
                {
                    "node_id": node.id,
                    "semantic_class": node.label,
                    "function": node.metadata["function"],
                    "description": node.description,
                    "confidence": node.metadata["semantic_confidence"],
                    "evidence_frame_indices": node.metadata["evidence_frame_indices"],
                }
                for node in object_nodes
            ],
            "semantics": {
                "provider": semantics.provider,
                "scene_label": semantics.label,
                "scene_description": semantics.description,
                "identified_classes": [
                    item.to_dict() for item in semantics.identified_classes
                ],
            },
            "models": analysis_result.provenance,
            "hyperedges": hyperedge_counts,
            "semantic_warnings": list(hyperedge_plan.warnings),
            "config": settings.to_dict(),
            "limitations": [
                *analysis_result.limitations,
                (
                    "Demo semantics are low-confidence structural proxies."
                    if settings.mode == "demo"
                    else "VLM semantics are structurally validated model inferences, "
                    "not ground-truth annotations."
                ),
            ],
            "artifacts": {
                "graph": graph_path.relative_to(output).as_posix(),
                "keyframe": keyframe_path.relative_to(output).as_posix(),
                "segmentation": segmentation_path.relative_to(output).as_posix(),
                "pointclouds": "assets/pointclouds",
                **analysis_result.artifacts,
            },
        }
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return ScenePipelineResult(graph=graph, output_dir=output, summary=summary)


def _build_semantic_provider(config: ScenePipelineConfig) -> SemanticProvider:
    if config.semantic_provider == "heuristic":
        return HeuristicSemanticProvider()
    return OpenAICompatibleSemanticProvider(
        base_url=config.vlm_base_url,
        model=config.vlm_model,
        api_key_env=config.vlm_api_key_env,
        timeout_seconds=config.vlm_timeout_seconds,
        strict_schema=config.vlm_strict_schema,
    )


def _build_scene_analyzer(config: ScenePipelineConfig) -> SceneAnalysisStage:
    if config.mode == "demo":
        return DemoSceneAnalyzer()
    return ExternalModelSceneAnalyzer()


def _validate_model_analysis(result: Any, config: ScenePipelineConfig) -> None:
    analysis = result.analysis
    if analysis.metadata.get("analysis_backend") == "appearance-demo":
        raise RuntimeError("model mode refuses the appearance demo analyzer")
    if config.require_metric_geometry and not analysis.metadata.get(
        "metric_geometry", False
    ):
        raise RuntimeError("model analysis did not provide required metric geometry")
    if not analysis.regions:
        raise RuntimeError("model analysis produced no grounded object instances")
    if any(region.semantic_crop is None for region in analysis.regions):
        raise RuntimeError("model instances must include segmentation-masked crops")


def build_scene_hypergraph(
    input_path: str | Path,
    output_dir: str | Path,
    config: ScenePipelineConfig | None = None,
    *,
    overwrite: bool = False,
) -> ScenePipelineResult:
    return ScenePipeline().run(
        input_path,
        output_dir,
        config,
        overwrite=overwrite,
    )
