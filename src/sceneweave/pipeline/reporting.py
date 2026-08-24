"""Run summary serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..core import SceneHypergraph
from ..semantics import HyperedgePlan, SceneSemantics
from .config import ScenePipelineConfig
from .modeling.contracts import SceneAnalysisOutput


def write_run_summary(
    output_dir: Path,
    *,
    input_path: str | Path,
    config: ScenePipelineConfig,
    graph: SceneHypergraph,
    analysis_result: SceneAnalysisOutput,
    semantics: SceneSemantics,
    hyperedge_plan: HyperedgePlan,
    hyperedge_counts: dict[str, int],
    frames_loaded: int,
    graph_path: Path,
    keyframe_path: Path,
    segmentation_path: Path,
) -> dict[str, Any]:
    analysis = analysis_result.analysis
    summary: dict[str, Any] = {
        "schema": "scene-hypergraph-run",
        "schema_version": "1.3",
        "mode": config.mode,
        "input": str(Path(input_path).expanduser().resolve()),
        "frames_loaded": frames_loaded,
        "keyframe_index": analysis_result.keyframe_index,
        "sampled_points": int(len(analysis.points)),
        "graph": graph.stats(),
        "objects": _objects(graph),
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
        "config": config.to_dict(),
        "limitations": list(analysis_result.limitations),
        "artifacts": {
            "graph": graph_path.relative_to(output_dir).as_posix(),
            "keyframe": keyframe_path.relative_to(output_dir).as_posix(),
            "segmentation": segmentation_path.relative_to(output_dir).as_posix(),
            "pointclouds": "assets/pointclouds",
            **analysis_result.artifacts,
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _objects(graph: SceneHypergraph) -> list[dict[str, Any]]:
    return [
        {
            "node_id": node.id,
            "semantic_class": node.label,
            "function": node.metadata["function"],
            "description": node.description,
            "confidence": node.metadata["semantic_confidence"],
            "evidence_frame_indices": node.metadata["evidence_frame_indices"],
        }
        for node in graph.nodes.values()
        if node.kind == "object"
    ]
