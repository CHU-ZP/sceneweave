"""Build graph nodes and write point-cloud assets."""

from __future__ import annotations

from pathlib import Path

from ..core import PointCloud, SceneHypergraph, write_ply
from ..semantics import HyperedgePlan, SceneSemantics
from .analysis import SceneAnalysis
from .hyperedges import add_hyperedges


class SceneGraphAssembler:
    def build(
        self,
        analysis: SceneAnalysis,
        semantics: SceneSemantics,
        hyperedge_plan: HyperedgePlan,
        output_dir: Path,
        *,
        frames_loaded: int,
        keyframe_index: int,
    ) -> tuple[SceneHypergraph, dict[str, int]]:
        cloud_dir = output_dir / "assets" / "pointclouds"
        scene_path = cloud_dir / "scene.ply"
        write_ply(
            scene_path,
            PointCloud(points=analysis.points, colors=analysis.point_colors),
        )

        graph = SceneHypergraph()
        scene = graph.add_node(
            kind="scene",
            label=semantics.label,
            parent_id=graph.root.id,
            description=semantics.description,
            assets={"pointcloud": scene_path.relative_to(output_dir).as_posix()},
            metadata=_scene_metadata(
                analysis,
                semantics,
                frames_loaded=frames_loaded,
                keyframe_index=keyframe_index,
            ),
        )

        region_to_node: dict[int, int] = {}
        positions: dict[int, tuple[float, float, float]] = {}
        for region in analysis.objects:
            object_semantics = semantics.object_for_region(region.id)
            cloud = PointCloud(
                points=analysis.points[region.point_indices],
                colors=analysis.point_colors[region.point_indices],
            )
            object_path = cloud_dir / f"object_{region.id:03d}.ply"
            write_ply(object_path, cloud)
            node = graph.add_node(
                kind="object",
                label=object_semantics.semantic_class,
                parent_id=scene.id,
                description=object_semantics.description,
                position=cloud.centroid,
                assets={"pointcloud": object_path.relative_to(output_dir).as_posix()},
                metadata={
                    **region.metadata,
                    "source_label": region.label,
                    "function": object_semantics.function,
                    "semantic_confidence": object_semantics.confidence,
                    "semantic_source": object_semantics.source,
                    "evidence_frame_indices": list(
                        object_semantics.evidence_frame_indices
                    ),
                    "keyframe_index": keyframe_index,
                },
                feature=region.feature.astype(float).round(6).tolist(),
            )
            region_to_node[region.id] = node.id
            positions[node.id] = node.position

        counts = add_hyperedges(
            graph,
            hyperedge_plan,
            region_to_node,
            positions,
            coordinate_system=str(
                analysis.metadata.get("coordinate_system", "unspecified")
            ),
        )
        graph.validate()
        return graph, counts


def _scene_metadata(
    analysis: SceneAnalysis,
    semantics: SceneSemantics,
    *,
    frames_loaded: int,
    keyframe_index: int,
) -> dict[str, object]:
    return {
        "geometry_type": analysis.metadata.get("geometry_type", "unspecified"),
        "metric_geometry": analysis.metadata.get("metric_geometry", False),
        "coordinate_system": analysis.metadata.get("coordinate_system", "unspecified"),
        "analysis_backend": analysis.metadata.get("analysis_backend", "unspecified"),
        "frames_loaded": frames_loaded,
        "keyframe_index": keyframe_index,
        "semantic_provider": semantics.provider,
    }
