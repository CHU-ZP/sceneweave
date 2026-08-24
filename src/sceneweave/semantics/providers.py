"""Built-in semantic providers with no heavyweight runtime dependency."""

from __future__ import annotations

import base64
import json
import os
import re
from collections import defaultdict
from io import BytesIO
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image


def _slug(value: Any, fallback: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    return text or fallback


def _tone_name(rgb: np.ndarray) -> str:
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


def _minimum_spanning_pairs(
    objects: list[dict[str, Any]],
) -> list[tuple[int, int]]:
    ids = [int(item["region_id"]) for item in objects]
    if len(ids) < 2:
        return []
    positions = {
        int(item["region_id"]): np.asarray(item["position"], dtype=np.float64)
        for item in objects
    }
    parent = {region_id: region_id for region_id in ids}

    def find(region_id: int) -> int:
        while parent[region_id] != region_id:
            parent[region_id] = parent[parent[region_id]]
            region_id = parent[region_id]
        return region_id

    candidates = []
    for index, region_a in enumerate(ids):
        for region_b in ids[index + 1 :]:
            distance = float(np.linalg.norm(positions[region_a] - positions[region_b]))
            candidates.append(
                (distance, min(region_a, region_b), max(region_a, region_b))
            )

    selected = []
    for _, region_a, region_b in sorted(candidates):
        root_a, root_b = find(region_a), find(region_b)
        if root_a == root_b:
            continue
        parent[root_b] = root_a
        selected.append((region_a, region_b))
        if len(selected) == len(ids) - 1:
            break
    return selected


class HeuristicSemanticProvider:
    """Deterministic fallback that exercises the full semantic pipeline offline."""

    name = "heuristic"

    _ALIASES = {
        "couch": "sofa",
        "sofas": "sofa",
        "chairs": "chair",
        "monitors": "monitor",
        "screens": "monitor",
        "keyboards": "keyboard",
        "lamps": "lamp",
        "light_fixture": "lamp",
        "trash_bin": "trash_can",
        "waste_basket": "trash_can",
    }

    def identify_objects(self, frame: np.ndarray) -> list[str]:
        array = np.asarray(frame, dtype=np.uint8)
        height, width = array.shape[:2]
        step_y = max(1, height // 24)
        step_x = max(1, width // 24)
        counts: dict[str, int] = defaultdict(int)
        for rgb in array[::step_y, ::step_x].reshape(-1, 3):
            counts[f"{_tone_name(rgb)}_region"] += 1
        return [label for label, _ in sorted(counts.items(), key=lambda item: -item[1])]

    def canonicalize_classes(self, classes: list[str]) -> dict[str, str]:
        return {
            item: self._ALIASES.get(
                _slug(item, "unknown_object"), _slug(item, "unknown_object")
            )
            for item in classes
        }

    def describe_scene(self, frames: list[np.ndarray]) -> dict[str, Any]:
        brightness = float(np.mean([np.asarray(frame).mean() for frame in frames]))
        lighting = "bright" if brightness >= 150 else "dim"
        return {
            "label": "observed_visual_scene",
            "description": (
                f"A {lighting} scene represented by {len(frames)} visual observation(s). "
                "Semantic labels are deterministic appearance proxies."
            ),
        }

    def describe_region(
        self,
        crop: np.ndarray,
        candidate_classes: list[str],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        tone = _tone_name(np.asarray(crop).reshape(-1, 3).mean(axis=0))
        matching = next(
            (label for label in candidate_classes if label.startswith(f"{tone}_")),
            None,
        )
        semantic_class = matching or _slug(context.get("appearance_label"), "region")
        return {
            "semantic_class": semantic_class,
            "function": "visual_component",
            "description": (
                f"A {tone} visual component near the "
                f"{str(context.get('position', 'unknown')).replace('_', ' ')}."
            ),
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
                "key": f"functional_relation_{index}",
                "relation_type": "co_functional_with",
                "region_ids": [region_a, region_b],
                "description": (
                    "Low-confidence functional candidate inferred from spatial "
                    "cohesion by the offline fallback."
                ),
                "confidence": 0.2,
            }
            for index, (region_a, region_b) in enumerate(
                _minimum_spanning_pairs(objects)
            )
        ]

        by_class: dict[str, list[int]] = defaultdict(list)
        for item in objects:
            by_class[str(item["semantic_class"])].append(int(item["region_id"]))
        kits = [
            {
                "key": f"kit_{_slug(label, 'group')}",
                "label": f"{_slug(label, 'group')}_kit",
                "member_region_ids": members,
                "description": f"Regions sharing the canonical class {label!r}.",
            }
            for label, members in sorted(by_class.items())
            if len(members) >= 2
        ]

        ordered = sorted(
            objects, key=lambda item: (item["position"][0], item["region_id"])
        )
        groups: list[list[dict[str, Any]]]
        if len(ordered) >= 4:
            midpoint = len(ordered) // 2
            groups = [ordered[:midpoint], ordered[midpoint:]]
        else:
            groups = [ordered]

        basic_units = []
        for index, group in enumerate(groups):
            if len(group) < 2:
                continue
            key = f"visual_unit_{index}"
            member_ids = [int(item["region_id"]) for item in group]
            basic_units.append(
                {
                    "key": key,
                    "label": key,
                    "member_region_ids": member_ids,
                    "description": (
                        "Offline fallback grouping based on spatial cohesion; "
                        "requires VLM validation for a functional interpretation."
                    ),
                    "roles": [
                        {"region_id": region_id, "role": "visual_member"}
                        for region_id in member_ids
                    ],
                    "relation_keys": [],
                    "kit_keys": [],
                    "child_unit_keys": [],
                }
            )

        high_level_units = []
        if len(basic_units) >= 2:
            high_level_units.append(
                {
                    "key": "observed_scene_composition",
                    "label": "observed_scene_composition",
                    "member_region_ids": [],
                    "description": "Composition of the fallback visual subgroups.",
                    "roles": [],
                    "relation_keys": [],
                    "kit_keys": [],
                    "child_unit_keys": [unit["key"] for unit in basic_units],
                }
            )

        return {
            "relations": relations,
            "kits": kits,
            "basic_units": basic_units,
            "high_level_units": high_level_units,
        }

    def validate_unit(
        self,
        unit: dict[str, Any],
        objects: list[dict[str, Any]],
    ) -> dict[str, Any]:
        valid_ids = {int(item["region_id"]) for item in objects}
        members = {int(item) for item in unit.get("member_region_ids", [])}
        child_units = unit.get("child_unit_keys", [])
        is_valid = members.issubset(valid_ids) and len(members) + len(child_units) >= 2
        return {
            "is_valid": is_valid,
            "rejection_reason": ""
            if is_valid
            else "unit has invalid or too few members",
        }


class OpenAICompatibleSemanticProvider:
    """Vision-language provider using an OpenAI-compatible chat endpoint."""

    name = "openai-compatible"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str,
        timeout_seconds: float,
        strict_schema: bool,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_seconds = timeout_seconds
        self.strict_schema = strict_schema

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    @staticmethod
    def _image_data_uri(frame: np.ndarray) -> str:
        buffer = BytesIO()
        Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(buffer, format="PNG")
        payload = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{payload}"

    def _complete(
        self,
        *,
        task: str,
        prompt: str,
        schema: dict[str, Any],
        images: list[np.ndarray] | None = None,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend(
            {
                "type": "image_url",
                "image_url": {"url": self._image_data_uri(image), "detail": "low"},
            }
            for image in images or []
        )
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return only grounded data matching the supplied schema.",
                },
                {"role": "user", "content": content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": _slug(task, "sceneweave_task")[:64],
                    "strict": self.strict_schema,
                    "schema": schema,
                },
            },
        }
        headers = {"Content-Type": "application/json"}
        api_key = os.getenv(self.api_key_env) if self.api_key_env else None
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"VLM endpoint returned HTTP {exc.code}: {detail}"
            ) from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach VLM endpoint: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError("VLM endpoint returned invalid JSON") from exc

        try:
            message_content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("VLM response has no assistant message content") from exc
        if isinstance(message_content, list):
            message_content = "".join(
                str(item.get("text", ""))
                for item in message_content
                if isinstance(item, dict)
            )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(message_content).strip())
        try:
            result = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise RuntimeError("VLM assistant content is not valid JSON") from exc
        if not isinstance(result, dict):
            raise RuntimeError("VLM structured response must be a JSON object")
        return result

    def identify_objects(self, frame: np.ndarray) -> list[str]:
        schema = _object_schema(
            {"classes": {"type": "array", "items": {"type": "string"}}},
            ["classes"],
        )
        result = self._complete(
            task="identify_objects",
            prompt=(
                "List every visible physical object class in ranked order. Use "
                "lowercase singular nouns, omit object parts and vague words."
            ),
            schema=schema,
            images=[frame],
        )
        return [str(item) for item in result.get("classes", [])]

    def canonicalize_classes(self, classes: list[str]) -> dict[str, str]:
        alias_item = _object_schema(
            {"source": {"type": "string"}, "canonical": {"type": "string"}},
            ["source", "canonical"],
        )
        schema = _object_schema(
            {"aliases": {"type": "array", "items": alias_item}}, ["aliases"]
        )
        result = self._complete(
            task="canonicalize_classes",
            prompt=(
                "Map every input class to a lowercase singular canonical noun. Merge "
                "only true synonyms and preserve different physical objects. Classes: "
                + json.dumps(classes, ensure_ascii=False)
            ),
            schema=schema,
        )
        aliases = result.get("aliases", [])
        return {
            str(item["source"]): str(item["canonical"])
            for item in aliases
            if isinstance(item, dict) and "source" in item and "canonical" in item
        }

    def describe_scene(self, frames: list[np.ndarray]) -> dict[str, Any]:
        schema = _object_schema(
            {"label": {"type": "string"}, "description": {"type": "string"}},
            ["label", "description"],
        )
        return self._complete(
            task="describe_scene",
            prompt="Assign a concise scene label and a grounded two-sentence description.",
            schema=schema,
            images=frames,
        )

    def describe_region(
        self,
        crop: np.ndarray,
        candidate_classes: list[str],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        schema = _object_schema(
            {
                "semantic_class": {"type": "string"},
                "function": {"type": "string"},
                "description": {"type": "string"},
                "confidence": {"type": "number"},
            },
            ["semantic_class", "function", "description", "confidence"],
        )
        return self._complete(
            task="describe_region",
            prompt=(
                "Identify the object or region in this crop. Prefer one of the candidate "
                "classes when visually justified; otherwise use a precise new noun. Give "
                "its function, grounded description, and confidence from 0 to 1. "
                f"Candidates: {json.dumps(candidate_classes)}. Context: "
                f"{json.dumps(context, ensure_ascii=False)}"
            ),
            schema=schema,
            images=[crop],
        )

    def propose_hyperedges(
        self,
        objects: list[dict[str, Any]],
        frames: list[np.ndarray],
    ) -> dict[str, Any]:
        relation = _object_schema(
            {
                "key": {"type": "string"},
                "relation_type": {
                    "type": "string",
                    "enum": ["co_functional_with", "enables", "acts_on"],
                },
                "region_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "description": {"type": "string"},
                "confidence": {"type": "number"},
            },
            ["key", "relation_type", "region_ids", "description", "confidence"],
        )
        kit = _object_schema(
            {
                "key": {"type": "string"},
                "label": {"type": "string"},
                "member_region_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "description": {"type": "string"},
            },
            ["key", "label", "member_region_ids", "description"],
        )
        role = _object_schema(
            {"region_id": {"type": "integer"}, "role": {"type": "string"}},
            ["region_id", "role"],
        )
        unit = _object_schema(
            {
                "key": {"type": "string"},
                "label": {"type": "string"},
                "member_region_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                },
                "description": {"type": "string"},
                "roles": {"type": "array", "items": role},
                "relation_keys": {"type": "array", "items": {"type": "string"}},
                "kit_keys": {"type": "array", "items": {"type": "string"}},
                "child_unit_keys": {
                    "type": "array",
                    "items": {"type": "string"},
                },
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
        schema = _object_schema(
            {
                "relations": {"type": "array", "items": relation},
                "kits": {"type": "array", "items": kit},
                "basic_units": {"type": "array", "items": unit},
                "high_level_units": {"type": "array", "items": unit},
            },
            ["relations", "kits", "basic_units", "high_level_units"],
        )
        return self._complete(
            task="propose_semantic_hyperedges",
            prompt=(
                "Build a sparse functional hypergraph over the supplied region IDs. "
                "Relations may only be co_functional_with, enables, or acts_on. Kits "
                "group same-kind interchangeable objects. Basic units contain at least "
                "two different object kinds serving one activity. High-level units must "
                "combine at least two basic units through child_unit_keys. Never invent "
                "IDs or keys. Objects: " + json.dumps(objects, ensure_ascii=False)
            ),
            schema=schema,
            images=frames,
        )

    def validate_unit(
        self,
        unit: dict[str, Any],
        objects: list[dict[str, Any]],
    ) -> dict[str, Any]:
        schema = _object_schema(
            {
                "is_valid": {"type": "boolean"},
                "rejection_reason": {"type": "string"},
            },
            ["is_valid", "rejection_reason"],
        )
        return self._complete(
            task="validate_functional_unit",
            prompt=(
                "Validate that this candidate is grounded, contains at least two "
                "members, and represents one coherent real-world function. Candidate: "
                f"{json.dumps(unit, ensure_ascii=False)}. Objects: "
                f"{json.dumps(objects, ensure_ascii=False)}"
            ),
            schema=schema,
        )


def _object_schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
