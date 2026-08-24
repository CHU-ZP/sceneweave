"""Validation boundary for provider-generated semantic hyperedges."""

from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np

from ..pipeline.config import ScenePipelineConfig
from .contracts import (
    FunctionalUnitProposal,
    HyperedgePlan,
    KitProposal,
    RelationProposal,
    SceneSemantics,
    SemanticProvider,
)

RELATION_TYPES = {"co_functional_with", "enables", "acts_on"}


def _slug(value: Any, fallback: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    return text or fallback


def _items(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _member_ids(value: Any, valid_ids: set[int]) -> tuple[int, ...]:
    result = []
    for item in _items(value):
        if isinstance(item, bool):
            continue
        try:
            region_id = int(item)
        except (TypeError, ValueError):
            continue
        if region_id in valid_ids and region_id not in result:
            result.append(region_id)
    return tuple(result)


class SemanticHyperedgePlanner:
    """Convert untrusted provider output into graph-safe proposals."""

    def plan(
        self,
        semantics: SceneSemantics,
        frames: list[np.ndarray],
        config: ScenePipelineConfig,
        provider: SemanticProvider,
    ) -> HyperedgePlan:
        objects = [item.to_prompt_dict() for item in semantics.objects]
        raw = provider.propose_hyperedges(objects, frames)
        if not isinstance(raw, dict):
            raise ValueError("Semantic provider hyperedge output must be an object")
        valid_ids = {item.region_id for item in semantics.objects}
        warnings: list[str] = []

        relations = self._relations(
            raw.get("relations"), valid_ids, provider.name, warnings
        )
        kits = self._kits(raw.get("kits"), valid_ids, provider.name, warnings)
        basic_units = self._units(
            raw.get("basic_units"),
            level="basic",
            valid_ids=valid_ids,
            relations=relations,
            kits=kits,
            child_keys=set(),
            objects=objects,
            provider=provider,
            warnings=warnings,
        )
        if config.mode == "demo" and not basic_units and len(valid_ids) >= 2:
            basic_units = (
                FunctionalUnitProposal(
                    key="observed_scene_unit",
                    label="observed_scene_unit",
                    member_region_ids=tuple(sorted(valid_ids)),
                    description=(
                        "Fallback composition added because the semantic provider "
                        "returned no valid functional unit."
                    ),
                    roles={region_id: "scene_member" for region_id in valid_ids},
                    level="basic",
                    source="structural_fallback",
                ),
            )
            warnings.append("No valid basic unit; added observed_scene_unit fallback")

        high_units = self._units(
            raw.get("high_level_units"),
            level="high",
            valid_ids=valid_ids,
            relations=relations,
            kits=kits,
            child_keys={item.key for item in basic_units},
            objects=objects,
            provider=provider,
            warnings=warnings,
        )
        return HyperedgePlan(
            relations=relations,
            kits=kits,
            basic_units=basic_units,
            high_level_units=high_units,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _relations(
        raw_relations: Any,
        valid_ids: set[int],
        source: str,
        warnings: list[str],
    ) -> tuple[RelationProposal, ...]:
        proposals = []
        seen_keys: set[str] = set()
        seen_relations: set[tuple[str, int, int]] = set()
        for index, raw in enumerate(_items(raw_relations)):
            if not isinstance(raw, dict):
                warnings.append(f"Dropped non-object relation at index {index}")
                continue
            relation_type = str(raw.get("relation_type", ""))
            members = _member_ids(raw.get("region_ids"), valid_ids)
            if relation_type not in RELATION_TYPES or len(members) != 2:
                warnings.append(f"Dropped invalid relation at index {index}")
                continue
            region_a, region_b = members
            if region_a == region_b:
                warnings.append(f"Dropped self relation at index {index}")
                continue
            if relation_type == "co_functional_with" and region_a > region_b:
                region_a, region_b = region_b, region_a
            signature = (relation_type, region_a, region_b)
            if signature in seen_relations:
                warnings.append(f"Dropped duplicate relation at index {index}")
                continue
            key = _slug(raw.get("key"), f"relation_{index}")
            if key in seen_keys:
                key = f"{key}_{index}"
            try:
                confidence = float(raw.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
            seen_keys.add(key)
            seen_relations.add(signature)
            proposals.append(
                RelationProposal(
                    key=key,
                    relation_type=relation_type,
                    region_a=region_a,
                    region_b=region_b,
                    description=str(raw.get("description", "")).strip()
                    or f"{relation_type} semantic relation",
                    confidence=min(1.0, max(0.0, confidence)),
                    source=source,
                )
            )
        return tuple(proposals)

    @staticmethod
    def _kits(
        raw_kits: Any,
        valid_ids: set[int],
        source: str,
        warnings: list[str],
    ) -> tuple[KitProposal, ...]:
        proposals = []
        seen_keys: set[str] = set()
        seen_members: set[tuple[int, ...]] = set()
        for index, raw in enumerate(_items(raw_kits)):
            if not isinstance(raw, dict):
                warnings.append(f"Dropped non-object kit at index {index}")
                continue
            members = tuple(
                sorted(_member_ids(raw.get("member_region_ids"), valid_ids))
            )
            if len(members) < 2 or members in seen_members:
                warnings.append(f"Dropped invalid or duplicate kit at index {index}")
                continue
            key = _slug(raw.get("key"), f"kit_{index}")
            if key in seen_keys:
                key = f"{key}_{index}"
            seen_keys.add(key)
            seen_members.add(members)
            proposals.append(
                KitProposal(
                    key=key,
                    label=_slug(raw.get("label"), key),
                    member_region_ids=members,
                    description=str(raw.get("description", "")).strip()
                    or "Semantic object kit",
                    source=source,
                )
            )
        return tuple(proposals)

    def _units(
        self,
        raw_units: Any,
        *,
        level: Literal["basic", "high"],
        valid_ids: set[int],
        relations: tuple[RelationProposal, ...],
        kits: tuple[KitProposal, ...],
        child_keys: set[str],
        objects: list[dict[str, Any]],
        provider: SemanticProvider,
        warnings: list[str],
    ) -> tuple[FunctionalUnitProposal, ...]:
        proposals = []
        seen_keys: set[str] = set()
        relation_by_key = {item.key: item for item in relations}
        kit_by_key = {item.key: item for item in kits}
        for index, raw in enumerate(_items(raw_units)):
            if not isinstance(raw, dict):
                warnings.append(f"Dropped non-object {level} unit at index {index}")
                continue
            members = _member_ids(raw.get("member_region_ids"), valid_ids)
            children = tuple(
                key
                for key in (
                    _slug(item, "") for item in _items(raw.get("child_unit_keys"))
                )
                if key and key in child_keys
            )
            if level == "basic" and len(members) < 2:
                warnings.append(
                    f"Dropped basic unit with fewer than two members at {index}"
                )
                continue
            if level == "high" and len(members) + len(children) < 2:
                warnings.append(
                    f"Dropped high unit with too few constituents at {index}"
                )
                continue

            key = _slug(raw.get("key"), f"{level}_unit_{index}")
            if key in seen_keys or key in child_keys:
                key = f"{key}_{index}"
            roles = self._roles(raw.get("roles"), set(members))
            relation_keys = tuple(
                item
                for item in (
                    _slug(value, "") for value in _items(raw.get("relation_keys"))
                )
                if item in relation_by_key
                and {
                    relation_by_key[item].region_a,
                    relation_by_key[item].region_b,
                }.issubset(members)
            )
            kit_keys = tuple(
                item
                for item in (_slug(value, "") for value in _items(raw.get("kit_keys")))
                if item in kit_by_key
                and set(kit_by_key[item].member_region_ids).issubset(members)
            )
            candidate = {
                "key": key,
                "label": _slug(raw.get("label"), key),
                "member_region_ids": list(members),
                "description": str(raw.get("description", "")).strip(),
                "roles": roles,
                "relation_keys": list(relation_keys),
                "kit_keys": list(kit_keys),
                "child_unit_keys": list(children),
                "level": level,
            }
            validation = provider.validate_unit(candidate, objects)
            if not isinstance(validation, dict) or not validation.get(
                "is_valid", False
            ):
                reason = (
                    str(validation.get("rejection_reason", "provider rejected unit"))
                    if isinstance(validation, dict)
                    else "invalid validation response"
                )
                warnings.append(f"Dropped {level} unit {key!r}: {reason}")
                continue
            seen_keys.add(key)
            proposals.append(
                FunctionalUnitProposal(
                    key=key,
                    label=candidate["label"],
                    member_region_ids=members,
                    description=candidate["description"] or "Functional scene unit",
                    roles=roles,
                    relation_keys=relation_keys,
                    kit_keys=kit_keys,
                    child_unit_keys=children,
                    level=level,
                    source=provider.name,
                )
            )
        return tuple(proposals)

    @staticmethod
    def _roles(raw_roles: Any, members: set[int]) -> dict[int, str]:
        roles = {}
        for item in _items(raw_roles):
            if not isinstance(item, dict):
                continue
            try:
                region_id = int(item.get("region_id"))
            except (TypeError, ValueError):
                continue
            role = _slug(item.get("role"), "member")
            if region_id in members:
                roles[region_id] = role
        return roles
