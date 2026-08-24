"""Nodes and hyperedges stored in a scene graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

NodeKind = Literal["world", "scene", "object"]
HyperEdgeKind = Literal["relation", "kit", "unit"]
ConstituentKind = Literal["node", "hyperedge"]


@dataclass(slots=True)
class Node:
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
    source: int
    target: int
    kind: Literal["contains"] = "contains"

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "target": self.target, "kind": self.kind}


@dataclass(frozen=True, slots=True)
class Constituent:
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
        return cls(kind=kind, ref_id=int(payload["ref_id"]), role=str(payload["role"]))


@dataclass(slots=True)
class HyperEdge:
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
