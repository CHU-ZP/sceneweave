"""Add spatial and semantic hyperedges to a scene graph."""

from __future__ import annotations

import numpy as np

from ..core import Constituent, SceneHypergraph
from ..semantics import FunctionalUnitProposal, HyperedgePlan


def add_hyperedges(
    graph: SceneHypergraph,
    plan: HyperedgePlan,
    region_to_node: dict[int, int],
    positions: dict[int, tuple[float, float, float]],
    *,
    coordinate_system: str,
) -> dict[str, int]:
    counts = {
        "relations": 0,
        "spatial_relations": 0,
        "functional_relations": 0,
        "kits": 0,
        "units": 0,
        "basic_units": 0,
        "high_level_units": 0,
    }
    _add_spatial_relations(graph, positions, coordinate_system, counts)
    relation_ids = _add_functional_relations(graph, plan, region_to_node, counts)
    kit_ids = _add_kits(graph, plan, region_to_node, counts)
    unit_ids: dict[str, int] = {}
    _add_units(
        graph,
        plan.basic_units,
        region_to_node,
        relation_ids,
        kit_ids,
        unit_ids,
        counts,
    )
    _add_units(
        graph,
        plan.high_level_units,
        region_to_node,
        relation_ids,
        kit_ids,
        unit_ids,
        counts,
    )
    return counts


def _add_spatial_relations(
    graph: SceneHypergraph,
    positions: dict[int, tuple[float, float, float]],
    coordinate_system: str,
    counts: dict[str, int],
) -> None:
    for distance, node_a, node_b in _minimum_spanning_pairs(positions):
        graph.add_hyperedge(
            kind="relation",
            label="spatially_near",
            description="Geometric proximity between object point clouds.",
            constituents=[
                Constituent(kind="node", ref_id=node_a, role="neighbor"),
                Constituent(kind="node", ref_id=node_b, role="neighbor"),
            ],
            metadata={
                "barycenter_distance": round(distance, 8),
                "coordinate_system": coordinate_system,
            },
        )
        counts["relations"] += 1
        counts["spatial_relations"] += 1


def _add_functional_relations(
    graph: SceneHypergraph,
    plan: HyperedgePlan,
    region_to_node: dict[int, int],
    counts: dict[str, int],
) -> dict[str, int]:
    roles = {
        "co_functional_with": ("co_functional", "co_functional"),
        "enables": ("enabler", "enabled"),
        "acts_on": ("instrument", "target"),
    }
    edge_ids = {}
    for relation in plan.relations:
        role_a, role_b = roles[relation.relation_type]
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
        edge_ids[relation.key] = edge.id
        counts["relations"] += 1
        counts["functional_relations"] += 1
    return edge_ids


def _add_kits(
    graph: SceneHypergraph,
    plan: HyperedgePlan,
    region_to_node: dict[int, int],
    counts: dict[str, int],
) -> dict[str, int]:
    edge_ids = {}
    for proposal in plan.kits:
        edge = graph.add_hyperedge(
            kind="kit",
            label=proposal.label,
            description=proposal.description,
            constituents=[
                Constituent(
                    kind="node",
                    ref_id=region_to_node[region_id],
                    role="kit_member",
                )
                for region_id in proposal.member_region_ids
            ],
            metadata={"kit_key": proposal.key, "source": proposal.source},
        )
        edge_ids[proposal.key] = edge.id
        counts["kits"] += 1
    return edge_ids


def _add_units(
    graph: SceneHypergraph,
    units: tuple[FunctionalUnitProposal, ...],
    region_to_node: dict[int, int],
    relation_ids: dict[str, int],
    kit_ids: dict[str, int],
    unit_ids: dict[str, int],
    counts: dict[str, int],
) -> None:
    for unit in units:
        edge = graph.add_hyperedge(
            kind="unit",
            label=unit.label,
            description=unit.description,
            constituents=_unit_constituents(
                unit, region_to_node, relation_ids, kit_ids, unit_ids
            ),
            metadata={
                "unit_key": unit.key,
                "level": unit.level,
                "source": unit.source,
            },
        )
        unit_ids[unit.key] = edge.id
        counts["units"] += 1
        count_key = "basic_units" if unit.level == "basic" else "high_level_units"
        counts[count_key] += 1


def _unit_constituents(
    unit: FunctionalUnitProposal,
    region_to_node: dict[int, int],
    relation_ids: dict[str, int],
    kit_ids: dict[str, int],
    unit_ids: dict[str, int],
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
            ref_id=relation_ids[key],
            role="supporting_relation",
        )
        for key in unit.relation_keys
    )
    constituents.extend(
        Constituent(kind="hyperedge", ref_id=kit_ids[key], role="object_kit")
        for key in unit.kit_keys
    )
    constituents.extend(
        Constituent(kind="hyperedge", ref_id=unit_ids[key], role="subunit")
        for key in unit.child_unit_keys
    )
    return constituents


def _minimum_spanning_pairs(
    positions: dict[int, tuple[float, float, float]],
) -> list[tuple[float, int, int]]:
    node_ids = sorted(positions)
    if len(node_ids) < 2:
        return []
    parent = {node_id: node_id for node_id in node_ids}

    def find(node_id: int) -> int:
        while parent[node_id] != node_id:
            parent[node_id] = parent[parent[node_id]]
            node_id = parent[node_id]
        return node_id

    candidates = []
    for index, node_a in enumerate(node_ids):
        point_a = np.asarray(positions[node_a])
        for node_b in node_ids[index + 1 :]:
            distance = float(np.linalg.norm(point_a - np.asarray(positions[node_b])))
            candidates.append((distance, node_a, node_b))

    selected = []
    for distance, node_a, node_b in sorted(candidates):
        root_a, root_b = find(node_a), find(node_b)
        if root_a == root_b:
            continue
        parent[root_b] = root_a
        selected.append((distance, node_a, node_b))
        if len(selected) == len(node_ids) - 1:
            break
    return selected
