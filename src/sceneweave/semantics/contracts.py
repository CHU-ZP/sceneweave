"""Typed contracts shared by semantic providers and graph construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np

RelationType = Literal["co_functional_with", "enables", "acts_on"]


@dataclass(frozen=True, slots=True)
class IdentifiedClass:
    label: str
    frame_count: int
    mean_rank: float
    score: float
    frame_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "frame_count": self.frame_count,
            "mean_rank": round(self.mean_rank, 6),
            "score": round(self.score, 6),
            "frame_indices": list(self.frame_indices),
        }


@dataclass(frozen=True, slots=True)
class ObjectSemantics:
    region_id: int
    semantic_class: str
    function: str
    description: str
    position: tuple[float, float, float]
    confidence: float
    evidence_frame_indices: tuple[int, ...]
    source: str

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "semantic_class": self.semantic_class,
            "function": self.function,
            "description": self.description,
            "position": [round(value, 6) for value in self.position],
        }


@dataclass(frozen=True, slots=True)
class SceneSemantics:
    label: str
    description: str
    identified_classes: tuple[IdentifiedClass, ...]
    objects: tuple[ObjectSemantics, ...]
    provider: str

    def object_for_region(self, region_id: int) -> ObjectSemantics:
        for item in self.objects:
            if item.region_id == region_id:
                return item
        raise ValueError(f"No semantics for region ID {region_id}")


@dataclass(frozen=True, slots=True)
class RelationProposal:
    key: str
    relation_type: RelationType
    region_a: int
    region_b: int
    description: str
    confidence: float
    source: str


@dataclass(frozen=True, slots=True)
class KitProposal:
    key: str
    label: str
    member_region_ids: tuple[int, ...]
    description: str
    source: str


@dataclass(frozen=True, slots=True)
class FunctionalUnitProposal:
    key: str
    label: str
    member_region_ids: tuple[int, ...]
    description: str
    roles: dict[int, str] = field(default_factory=dict)
    relation_keys: tuple[str, ...] = ()
    kit_keys: tuple[str, ...] = ()
    child_unit_keys: tuple[str, ...] = ()
    level: Literal["basic", "high"] = "basic"
    source: str = ""


@dataclass(frozen=True, slots=True)
class HyperedgePlan:
    relations: tuple[RelationProposal, ...] = ()
    kits: tuple[KitProposal, ...] = ()
    basic_units: tuple[FunctionalUnitProposal, ...] = ()
    high_level_units: tuple[FunctionalUnitProposal, ...] = ()
    warnings: tuple[str, ...] = ()


class SemanticProvider(Protocol):
    """Model-independent semantic operations used by the pipeline."""

    name: str

    def identify_objects(self, frame: np.ndarray) -> list[str]: ...

    def canonicalize_classes(self, classes: list[str]) -> dict[str, str]: ...

    def describe_scene(self, frames: list[np.ndarray]) -> dict[str, Any]: ...

    def describe_region(
        self,
        crop: np.ndarray,
        candidate_classes: list[str],
        context: dict[str, Any],
    ) -> dict[str, Any]: ...

    def propose_hyperedges(
        self,
        objects: list[dict[str, Any]],
        frames: list[np.ndarray],
    ) -> dict[str, Any]: ...

    def validate_unit(
        self,
        unit: dict[str, Any],
        objects: list[dict[str, Any]],
    ) -> dict[str, Any]: ...
