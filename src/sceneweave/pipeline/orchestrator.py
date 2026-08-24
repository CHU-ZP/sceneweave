"""Pipeline orchestration."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core import SceneHypergraph
from ..semantics import (
    DemoSemanticProvider,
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
from .modeling import DemoSceneAnalyzer, ExternalModelSceneAnalyzer, SceneAnalysisOutput
from .preview import save_previews
from .reporting import write_run_summary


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
        if settings.mode == "model" and provider.name == "demo":
            raise RuntimeError("model mode cannot use the demo semantic provider")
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

        summary = write_run_summary(
            output,
            input_path=input_path,
            config=settings,
            graph=graph,
            analysis_result=analysis_result,
            semantics=semantics,
            hyperedge_plan=hyperedge_plan,
            hyperedge_counts=hyperedge_counts,
            frames_loaded=len(frames),
            graph_path=graph_path,
            keyframe_path=keyframe_path,
            segmentation_path=segmentation_path,
        )
        return ScenePipelineResult(graph=graph, output_dir=output, summary=summary)


def _build_semantic_provider(config: ScenePipelineConfig) -> SemanticProvider:
    if config.semantics.provider == "demo":
        return DemoSemanticProvider()
    return OpenAICompatibleSemanticProvider(
        base_url=config.semantics.base_url,
        model=config.semantics.model,
        api_key_env=config.semantics.api_key_env,
        timeout_seconds=config.semantics.timeout_seconds,
        strict_schema=config.semantics.strict_schema,
    )


def _build_scene_analyzer(config: ScenePipelineConfig) -> SceneAnalysisStage:
    if config.mode == "demo":
        return DemoSceneAnalyzer()
    return ExternalModelSceneAnalyzer()


def _validate_model_analysis(
    result: SceneAnalysisOutput, config: ScenePipelineConfig
) -> None:
    analysis = result.analysis
    if analysis.metadata.get("analysis_backend") == "demo":
        raise RuntimeError("model mode cannot use the demo analyzer")
    if config.require_metric_geometry and not analysis.metadata.get(
        "metric_geometry", False
    ):
        raise RuntimeError("model analysis did not provide required metric geometry")
    if not analysis.objects:
        raise RuntimeError("model analysis produced no grounded object instances")
    if any(obj.masked_crop is None for obj in analysis.objects):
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
