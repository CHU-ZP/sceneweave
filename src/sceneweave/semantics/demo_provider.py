"""Semantic provider for the demo command."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .text import normalize_label


def _tone(rgb: np.ndarray) -> str:
    values = np.asarray(rgb, dtype=np.float64)
    maximum = float(values.max())
    minimum = float(values.min())
    luminance = float(values.mean())
    saturation = (maximum - minimum) / max(maximum, 1.0)
    if luminance < 65:
        return "dark"
    if luminance > 215 and saturation < 0.2:
        return "bright"
    if saturation < 0.16:
        return "neutral"
    return ("red", "green", "blue")[int(np.argmax(values))]


def _spanning_pairs(objects: list[dict[str, Any]]) -> list[tuple[int, int]]:
    positions = {
        int(item["region_id"]): np.asarray(item["position"], dtype=np.float64)
        for item in objects
    }
    ids = sorted(positions)
    if len(ids) < 2:
        return []
    parent = {item: item for item in ids}

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    candidates = []
    for index, left in enumerate(ids):
        for right in ids[index + 1 :]:
            distance = float(np.linalg.norm(positions[left] - positions[right]))
            candidates.append((distance, left, right))
    pairs = []
    for _, left, right in sorted(candidates):
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            continue
        parent[right_root] = left_root
        pairs.append((left, right))
        if len(pairs) == len(ids) - 1:
            break
    return pairs


class DemoSemanticProvider:
    name = "demo"

    def identify_objects(self, frame: np.ndarray) -> list[str]:
        array = np.asarray(frame, dtype=np.uint8)
        height, width = array.shape[:2]
        step_y = max(1, height // 24)
        step_x = max(1, width // 24)
        counts: dict[str, int] = defaultdict(int)
        for rgb in array[::step_y, ::step_x].reshape(-1, 3):
            counts[f"{_tone(rgb)}_group"] += 1
        return [name for name, _ in sorted(counts.items(), key=lambda item: -item[1])]

    def canonicalize_classes(self, classes: list[str]) -> dict[str, str]:
        return {item: normalize_label(item, "group") for item in classes}

    def describe_scene(self, frames: list[np.ndarray]) -> dict[str, Any]:
        brightness = float(np.mean([np.asarray(frame).mean() for frame in frames]))
        lighting = "bright" if brightness >= 150 else "dim"
        return {
            "label": "demo_scene",
            "description": f"Demo scene, {lighting}, {len(frames)} frame(s).",
        }

    def describe_region(
        self,
        crop: np.ndarray,
        candidate_classes: list[str],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        tone = _tone(np.asarray(crop).reshape(-1, 3).mean(axis=0))
        semantic_class = next(
            (item for item in candidate_classes if item.startswith(tone)),
            normalize_label(context.get("source_label"), "group"),
        )
        return {
            "semantic_class": semantic_class,
            "function": "demo_group",
            "description": f"Demo {tone} group.",
            "confidence": 0.25,
        }

    def propose_hyperedges(
        self,
        objects: list[dict[str, Any]],
        frames: list[np.ndarray],
    ) -> dict[str, Any]:
        del frames
        relations = [
            {
                "key": f"demo_relation_{index}",
                "relation_type": "co_functional_with",
                "region_ids": [left, right],
                "description": "Demo relation.",
                "confidence": 0.2,
            }
            for index, (left, right) in enumerate(_spanning_pairs(objects))
        ]
        kits = self._kits(objects)
        units = self._units(objects)
        high_level = (
            [
                {
                    "key": "demo_scene_unit",
                    "label": "demo_scene_unit",
                    "member_region_ids": [],
                    "description": "Demo unit group.",
                    "roles": [],
                    "relation_keys": [],
                    "kit_keys": [],
                    "child_unit_keys": [item["key"] for item in units],
                }
            ]
            if len(units) >= 2
            else []
        )
        return {
            "relations": relations,
            "kits": kits,
            "basic_units": units,
            "high_level_units": high_level,
        }

    @staticmethod
    def _kits(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_class: dict[str, list[int]] = defaultdict(list)
        for item in objects:
            by_class[str(item["semantic_class"])].append(int(item["region_id"]))
        return [
            {
                "key": f"demo_kit_{normalize_label(label, 'group')}",
                "label": f"{normalize_label(label, 'group')}_kit",
                "member_region_ids": members,
                "description": "Demo class group.",
            }
            for label, members in sorted(by_class.items())
            if len(members) >= 2
        ]

    @staticmethod
    def _units(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ordered = sorted(
            objects, key=lambda item: (item["position"][0], item["region_id"])
        )
        if len(ordered) >= 4:
            midpoint = len(ordered) // 2
            groups = (ordered[:midpoint], ordered[midpoint:])
        else:
            groups = (ordered,)
        units = []
        for index, group in enumerate(groups):
            if len(group) < 2:
                continue
            member_ids = [int(item["region_id"]) for item in group]
            units.append(
                {
                    "key": f"demo_unit_{index}",
                    "label": f"demo_unit_{index}",
                    "member_region_ids": member_ids,
                    "description": "Demo object group.",
                    "roles": [
                        {"region_id": item, "role": "member"} for item in member_ids
                    ],
                    "relation_keys": [],
                    "kit_keys": [],
                    "child_unit_keys": [],
                }
            )
        return units

    def validate_unit(
        self,
        unit: dict[str, Any],
        objects: list[dict[str, Any]],
    ) -> dict[str, Any]:
        valid_ids = {int(item["region_id"]) for item in objects}
        members = {int(item) for item in unit.get("member_region_ids", [])}
        child_units = unit.get("child_unit_keys", [])
        valid = members.issubset(valid_ids) and len(members) + len(child_units) >= 2
        return {
            "is_valid": valid,
            "rejection_reason": "" if valid else "invalid unit members",
        }
