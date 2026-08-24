"""Graph assembly and hyperedge construction for grounded region analyses."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core import Constituent, PointCloud, SceneHypergraph, write_ply
from ..semantics import FunctionalUnitProposal, HyperedgePlan, SceneSemantics
from .regions import RegionAnalysis


def _minimum_spanning_pairs(
    positions: dict[int, tuple[float, float, float]],
) -> list[tuple[float, int, int]]:
    """Return a deterministic Euclidean minimum spanning tree."""

    node_ids = sorted(positions)
    if len(node_ids) < 2:
        return []
    parent = {node_id: node_id for node_id in node_ids}

    def find(node_id: int) -> int:
        while parent[node_id] != node_id:
            parent[node_id] = parent[parent[node_id]]
            node_id = parent[node_id]
        return node_id

    candidates: list[tuple[float, int, int]] = []
    for index, node_a in enumerate(node_ids):
        point_a = np.asarray(positions[node_a])
        for node_b in node_ids[index + 1 :]:
            distance = float(np.linalg.norm(point_a - np.asarray(positions[node_b])))
            candidates.append((distance, node_a, node_b))

    selected: list[tuple[float, int, int]] = []
    for distance, node_a, node_b in sorted(candidates):
        root_a, root_b = find(node_a), find(node_b)
        if root_a == root_b:
            continue
        parent[root_b] = root_a
        selected.append((distance, node_a, node_b))
        if len(selected) == len(node_ids) - 1:
            break
    return selected


class SceneGraphAssembler:
    """Persist region point clouds and assemble the scene hypergraph."""

    def build(
        self,
        analysis: RegionAnalysis,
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
            PointCloud(points=analysis.points, colors=analysis.sampled_colors),
        )

        graph = SceneHypergraph()
        scene = graph.add_node(
            kind="scene",
            label=semantics.label,
            parent_id=graph.root.id,
            description=semantics.description,
            assets={"pointcloud": scene_path.relative_to(output_dir).as_posix()},
            metadata={
                "geometry_type": analysis.metadata.get("geometry_type", "unspecified"),
                "metric_geometry": analysis.metadata.get("metric_geometry", False),
                "coordinate_system": analysis.metadata.get(
                    "coordinate_system", "unspecified"
                ),
                "analysis_backend": analysis.metadata.get(
                    "analysis_backend", "unspecified"
                ),
                "frames_loaded": frames_loaded,
                "keyframe_index": keyframe_index,
                "semantic_provider": semantics.provider,
            },
        )

        region_to_node: dict[int, int] = {}
        positions: dict[int, tuple[float, float, float]] = {}
        for region in analysis.regions:
            object_semantics = semantics.object_for_region(region.id)
            cloud = PointCloud(
                points=analysis.points[region.point_indices],
                colors=analysis.sampled_colors[region.point_indices],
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
                    "appearance_label": region.label,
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

        counts = {
            "relations": 0,
            "spatial_relations": 0,
            "functional_relations": 0,
            "kits": 0,
            "units": 0,
            "basic_units": 0,
            "high_level_units": 0,
        }
        for distance, node_a, node_b in _minimum_spanning_pairs(positions):
            graph.add_hyperedge(
                kind="relation",
                label="spatially_near",
                description="Geometric proximity between reconstructed object clouds.",
                constituents=[
                    Constituent(kind="node", ref_id=node_a, role="neighbor"),
                    Constituent(kind="node", ref_id=node_b, role="neighbor"),
                ],
                metadata={
                    "barycenter_distance": round(distance, 8),
                    "coordinate_system": analysis.metadata.get(
                        "coordinate_system", "unspecified"
                    ),
                },
            )
            counts["relations"] += 1
            counts["spatial_relations"] += 1

        relation_edge_ids: dict[str, int] = {}
        relation_roles = {
            "co_functional_with": ("co_functional", "co_functional"),
            "enables": ("enabler", "enabled"),
            "acts_on": ("instrument", "target"),
        }
        for relation in hyperedge_plan.relations:
            role_a, role_b = relation_roles[relation.relation_type]
            edge = graph.add_hyperedge(
                kind="relation",
                label=relation.relation_type,
                description=relation.description,
                constituents=[
                    Constituent(
                        kind="node",
                        ref_id=region_to_node[relation.region_a],
                        role=role_a,
                    ),
                    Constituent(
                        kind="node",
                        ref_id=region_to_node[relation.region_b],
                        role=role_b,
                    ),
                ],
                metadata={
                    "relation_key": relation.key,
                    "confidence": relation.confidence,
                    "source": relation.source,
                    "semantic_relation": True,
                },
            )
            relation_edge_ids[relation.key] = edge.id
            counts["relations"] += 1
            counts["functional_relations"] += 1

        kit_edge_ids: dict[str, int] = {}
        for kit_proposal in hyperedge_plan.kits:
            kit = graph.add_hyperedge(
                kind="kit",
                label=kit_proposal.label,
                description=kit_proposal.description,
                constituents=[
                    Constituent(
                        kind="node",
                        ref_id=region_to_node[region_id],
                        role="kit_member",
                    )
                    for region_id in kit_proposal.member_region_ids
                ],
                metadata={"kit_key": kit_proposal.key, "source": kit_proposal.source},
            )
            kit_edge_ids[kit_proposal.key] = kit.id
            counts["kits"] += 1

        unit_edge_ids: dict[str, int] = {}
        for unit in hyperedge_plan.basic_units:
            edge = graph.add_hyperedge(
                kind="unit",
                label=unit.label,
                description=unit.description,
                constituents=self._unit_constituents(
                    unit,
                    region_to_node,
                    relation_edge_ids,
                    kit_edge_ids,
                    unit_edge_ids,
                ),
                metadata={
                    "unit_key": unit.key,
                    "level": unit.level,
                    "source": unit.source,
                },
            )
            unit_edge_ids[unit.key] = edge.id
            counts["units"] += 1
            counts["basic_units"] += 1

        for unit in hyperedge_plan.high_level_units:
            edge = graph.add_hyperedge(
                kind="unit",
                label=unit.label,
                description=unit.description,
                constituents=self._unit_constituents(
                    unit,
                    region_to_node,
                    relation_edge_ids,
                    kit_edge_ids,
                    unit_edge_ids,
                ),
                metadata={
                    "unit_key": unit.key,
                    "level": unit.level,
                    "source": unit.source,
                },
            )
            unit_edge_ids[unit.key] = edge.id
            counts["units"] += 1
            counts["high_level_units"] += 1
        graph.validate()
        return graph, counts

    @staticmethod
    def _unit_constituents(
        unit: FunctionalUnitProposal,
        region_to_node: dict[int, int],
        relation_edge_ids: dict[str, int],
        kit_edge_ids: dict[str, int],
        unit_edge_ids: dict[str, int],
    ) -> list[Constituent]:
        constituents = [
            Constituent(
                kind="node",
                ref_id=region_to_node[region_id],
                role=unit.roles.get(region_id, "functional_member"),
            )
            for region_id in unit.member_region_ids
        ]
        constituents.extend(
            Constituent(
                kind="hyperedge",
                ref_id=relation_edge_ids[key],
                role="supporting_relation",
            )
            for key in unit.relation_keys
        )
        constituents.extend(
            Constituent(
                kind="hyperedge",
                ref_id=kit_edge_ids[key],
                role="object_kit",
            )
            for key in unit.kit_keys
        )
        constituents.extend(
            Constituent(
                kind="hyperedge",
                ref_id=unit_edge_ids[key],
                role="subunit",
            )
            for key in unit.child_unit_keys
        )
        return constituents
