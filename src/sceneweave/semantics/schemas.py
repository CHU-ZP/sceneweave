"""JSON schemas used by the VLM provider."""

from __future__ import annotations

from typing import Any


def _object(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def object_classes() -> dict[str, Any]:
    return _object(
        {"classes": {"type": "array", "items": {"type": "string"}}},
        ["classes"],
    )


def class_aliases() -> dict[str, Any]:
    alias = _object(
        {"source": {"type": "string"}, "canonical": {"type": "string"}},
        ["source", "canonical"],
    )
    return _object({"aliases": {"type": "array", "items": alias}}, ["aliases"])


def scene_description() -> dict[str, Any]:
    return _object(
        {"label": {"type": "string"}, "description": {"type": "string"}},
        ["label", "description"],
    )


def object_description() -> dict[str, Any]:
    return _object(
        {
            "semantic_class": {"type": "string"},
            "function": {"type": "string"},
            "description": {"type": "string"},
            "confidence": {"type": "number"},
        },
        ["semantic_class", "function", "description", "confidence"],
    )


def hypergraph() -> dict[str, Any]:
    integer_array = {"type": "array", "items": {"type": "integer"}}
    string_array = {"type": "array", "items": {"type": "string"}}
    relation = _object(
        {
            "key": {"type": "string"},
            "relation_type": {
                "type": "string",
                "enum": ["co_functional_with", "enables", "acts_on"],
            },
            "region_ids": integer_array,
            "description": {"type": "string"},
            "confidence": {"type": "number"},
        },
        ["key", "relation_type", "region_ids", "description", "confidence"],
    )
    kit = _object(
        {
            "key": {"type": "string"},
            "label": {"type": "string"},
            "member_region_ids": integer_array,
            "description": {"type": "string"},
        },
        ["key", "label", "member_region_ids", "description"],
    )
    role = _object(
        {"region_id": {"type": "integer"}, "role": {"type": "string"}},
        ["region_id", "role"],
    )
    unit = _object(
        {
            "key": {"type": "string"},
            "label": {"type": "string"},
            "member_region_ids": integer_array,
            "description": {"type": "string"},
            "roles": {"type": "array", "items": role},
            "relation_keys": string_array,
            "kit_keys": string_array,
            "child_unit_keys": string_array,
        },
        [
            "key",
            "label",
            "member_region_ids",
            "description",
            "roles",
            "relation_keys",
            "kit_keys",
            "child_unit_keys",
        ],
    )
    return _object(
        {
            "relations": {"type": "array", "items": relation},
            "kits": {"type": "array", "items": kit},
            "basic_units": {"type": "array", "items": unit},
            "high_level_units": {"type": "array", "items": unit},
        },
        ["relations", "kits", "basic_units", "high_level_units"],
    )


def unit_validation() -> dict[str, Any]:
    return _object(
        {
            "is_valid": {"type": "boolean"},
            "rejection_reason": {"type": "string"},
        },
        ["is_valid", "rejection_reason"],
    )
