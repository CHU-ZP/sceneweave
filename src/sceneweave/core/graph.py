"""Small, explicit data model for geometry-grounded scene hypergraphs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

NodeKind = Literal["world", "scene", "object"]
HyperEdgeKind = Literal["relation", "kit", "unit"]
ConstituentKind = Literal["node", "hyperedge"]


def _json_safe(value: Any, field_name: str) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain JSON-safe values") from exc


@dataclass(slots=True)
class Node:
    """A world, scene, or grounded object-region node."""

    id: int
    kind: NodeKind
    label: str
    description: str = ""
    parent_id: int | None = None
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    assets: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    feature: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "description": self.description,
            "parent_id": self.parent_id,
            "position": list(self.position),
            "assets": self.assets,
            "metadata": self.metadata,
            "feature": self.feature,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Node:
        position = payload.get("position", [0.0, 0.0, 0.0])
        if len(position) != 3:
            raise ValueError("Node position must have three values")
        kind = payload.get("kind")
        if kind not in {"world", "scene", "object"}:
            raise ValueError(f"Unsupported node kind {kind!r}")
        parent_id = payload.get("parent_id")
        return cls(
            id=int(payload["id"]),
            kind=kind,
            label=str(payload["label"]),
            description=str(payload.get("description", "")),
            parent_id=int(parent_id) if parent_id is not None else None,
            position=tuple(float(value) for value in position),
            assets={
                str(key): str(value) for key, value in payload.get("assets", {}).items()
            },
            metadata=dict(payload.get("metadata", {})),
            feature=(
                [float(value) for value in payload["feature"]]
                if payload.get("feature") is not None
                else None
            ),
        )


@dataclass(frozen=True, slots=True)
class Edge:
    """A directed hierarchical edge."""

    source: int
    target: int
    kind: Literal["contains"] = "contains"

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "target": self.target, "kind": self.kind}


@dataclass(frozen=True, slots=True)
class Constituent:
    """A role-bearing node or nested hyperedge reference."""

    kind: ConstituentKind
    ref_id: int
    role: str

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "ref_id": self.ref_id, "role": self.role}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Constituent:
        kind = payload.get("kind")
        if kind not in {"node", "hyperedge"}:
            raise ValueError(f"Unsupported constituent kind {kind!r}")
        return cls(
            kind=kind,
            ref_id=int(payload["ref_id"]),
            role=str(payload["role"]),
        )


@dataclass(slots=True)
class HyperEdge:
    """A relation, kit, or compositional unit over graph constituents."""

    id: int
    kind: HyperEdgeKind
    label: str
    constituents: list[Constituent]
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "description": self.description,
            "constituents": [item.to_dict() for item in self.constituents],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HyperEdge:
        kind = payload.get("kind")
        if kind not in {"relation", "kit", "unit"}:
            raise ValueError(f"Unsupported hyperedge kind {kind!r}")
        return cls(
            id=int(payload["id"]),
            kind=kind,
            label=str(payload["label"]),
            description=str(payload.get("description", "")),
            constituents=[
                Constituent.from_dict(item) for item in payload.get("constituents", [])
            ],
            metadata=dict(payload.get("metadata", {})),
        )


class SceneHypergraph:
    """Validated `World -> Scene -> Object` hierarchy plus semantic hyperedges."""

    schema_name = "scene-hypergraph"
    schema_version = "1.0"

    def __init__(self) -> None:
        self.nodes: dict[int, Node] = {
            0: Node(id=0, kind="world", label="world", description="Graph root")
        }
        self.hyperedges: dict[int, HyperEdge] = {}
        self._next_node_id = 1
        self._next_hyperedge_id = 0

    @property
    def root(self) -> Node:
        return self.nodes[0]

    @property
    def edges(self) -> list[Edge]:
        return [
            Edge(source=node.parent_id, target=node.id)
            for node in self.nodes.values()
            if node.parent_id is not None
        ]

    def children(self, node_id: int) -> list[Node]:
        self._require_node(node_id)
        return [node for node in self.nodes.values() if node.parent_id == node_id]

    def add_node(
        self,
        *,
        kind: NodeKind,
        label: str,
        parent_id: int,
        description: str = "",
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        assets: dict[str, str] | None = None,
        metadata: dict[str, Any] | None = None,
        feature: list[float] | None = None,
    ) -> Node:
        """Add a hierarchy node while enforcing the supported depth order."""

        parent = self._require_node(parent_id)
        allowed_parent = {"scene": "world", "object": "scene"}
        if kind == "world" or allowed_parent.get(kind) != parent.kind:
            raise ValueError(f"Cannot add {kind!r} below {parent.kind!r}")
        if not label.strip():
            raise ValueError("Node label cannot be empty")
        if len(position) != 3:
            raise ValueError("Node position must have three values")

        node = Node(
            id=self._next_node_id,
            kind=kind,
            label=label,
            description=description,
            parent_id=parent_id,
            position=tuple(float(value) for value in position),
            assets=dict(assets or {}),
            metadata=dict(metadata or {}),
            feature=list(feature) if feature is not None else None,
        )
        _json_safe(node.to_dict(), "node")
        self.nodes[node.id] = node
        self._next_node_id += 1
        return node

    def add_hyperedge(
        self,
        *,
        kind: HyperEdgeKind,
        label: str,
        constituents: list[Constituent],
        description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> HyperEdge:
        """Add a validated relation, kit, or compositional unit."""

        if kind not in {"relation", "kit", "unit"}:
            raise ValueError(f"Unsupported hyperedge kind {kind!r}")
        if not label.strip():
            raise ValueError("Hyperedge label cannot be empty")
        if len(constituents) < 2:
            raise ValueError("A hyperedge requires at least two constituents")
        for constituent in constituents:
            self._require_constituent(constituent)

        hyperedge = HyperEdge(
            id=self._next_hyperedge_id,
            kind=kind,
            label=label,
            constituents=list(constituents),
            description=description,
            metadata=dict(metadata or {}),
        )
        _json_safe(hyperedge.to_dict(), "hyperedge")
        self.hyperedges[hyperedge.id] = hyperedge
        self._next_hyperedge_id += 1
        return hyperedge

    def validate(self) -> None:
        """Validate hierarchy, references, IDs, and JSON serialisability."""

        if (
            0 not in self.nodes
            or self.root.kind != "world"
            or self.root.parent_id is not None
        ):
            raise ValueError("Graph must have a parentless world node with ID 0")
        for node_id, node in self.nodes.items():
            if node.id != node_id:
                raise ValueError(f"Node key/ID mismatch for {node_id}")
            if node.kind != "world":
                if node.parent_id is None:
                    raise ValueError(f"Node {node_id} has no parent")
                parent = self._require_node(node.parent_id)
                expected = {"scene": "world", "object": "scene"}[node.kind]
                if parent.kind != expected:
                    raise ValueError(f"Invalid parent kind for node {node_id}")
            _json_safe(node.to_dict(), f"node {node_id}")
        for hyperedge_id, hyperedge in self.hyperedges.items():
            if hyperedge.id != hyperedge_id:
                raise ValueError(f"Hyperedge key/ID mismatch for {hyperedge_id}")
            if len(hyperedge.constituents) < 2:
                raise ValueError(f"Hyperedge {hyperedge_id} has too few constituents")
            for constituent in hyperedge.constituents:
                self._require_constituent(constituent)
            _json_safe(hyperedge.to_dict(), f"hyperedge {hyperedge_id}")

    def stats(self) -> dict[str, Any]:
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "hyperedges": len(self.hyperedges),
            "node_kinds": {
                kind: sum(node.kind == kind for node in self.nodes.values())
                for kind in ("world", "scene", "object")
            },
            "hyperedge_kinds": {
                kind: sum(edge.kind == kind for edge in self.hyperedges.values())
                for kind in ("relation", "kit", "unit")
            },
        }

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema": self.schema_name,
            "schema_version": self.schema_version,
            "coordinate_system": {
                "handedness": "right",
                "up_axis": "+Z",
                "depth_axis": "+Y",
                "units": "relative",
            },
            "nodes": [self.nodes[node_id].to_dict() for node_id in sorted(self.nodes)],
            "edges": [edge.to_dict() for edge in self.edges],
            "hyperedges": [
                self.hyperedges[edge_id].to_dict()
                for edge_id in sorted(self.hyperedges)
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SceneHypergraph:
        if (
            payload.get("schema") != cls.schema_name
            or payload.get("schema_version") != cls.schema_version
        ):
            raise ValueError(
                "Unsupported graph schema "
                f"{payload.get('schema')!r}@{payload.get('schema_version')!r}; "
                f"expected {cls.schema_name!r}@{cls.schema_version!r}"
            )
        graph = cls()
        nodes = [Node.from_dict(item) for item in payload.get("nodes", [])]
        graph.nodes = {node.id: node for node in nodes}
        if len(graph.nodes) != len(nodes):
            raise ValueError("Duplicate node IDs")
        hyperedges = [
            HyperEdge.from_dict(item) for item in payload.get("hyperedges", [])
        ]
        graph.hyperedges = {edge.id: edge for edge in hyperedges}
        if len(graph.hyperedges) != len(hyperedges):
            raise ValueError("Duplicate hyperedge IDs")
        graph._next_node_id = max(graph.nodes, default=-1) + 1
        graph._next_hyperedge_id = max(graph.hyperedges, default=-1) + 1
        graph.validate()

        expected_edges = {(edge.source, edge.target) for edge in graph.edges}
        supplied_edges = {
            (int(edge["source"]), int(edge["target"]))
            for edge in payload.get("edges", [])
        }
        if supplied_edges and supplied_edges != expected_edges:
            raise ValueError("Serialized hierarchy edges do not match node parents")
        return graph

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> SceneHypergraph:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Graph JSON root must be an object")
        return cls.from_dict(payload)

    def _require_node(self, node_id: int) -> Node:
        try:
            return self.nodes[node_id]
        except KeyError as exc:
            raise ValueError(f"Unknown node ID {node_id}") from exc

    def _require_constituent(self, constituent: Constituent) -> None:
        if not constituent.role.strip():
            raise ValueError("Constituent role cannot be empty")
        if constituent.kind not in {"node", "hyperedge"}:
            raise ValueError(f"Unsupported constituent kind {constituent.kind!r}")
        collection = self.nodes if constituent.kind == "node" else self.hyperedges
        if constituent.ref_id not in collection:
            raise ValueError(
                f"Unknown {constituent.kind} constituent ID {constituent.ref_id}"
            )
