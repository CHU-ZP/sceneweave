"""OpenAI-compatible semantic provider."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import schemas
from .openai_client import OpenAIChatClient


class OpenAICompatibleSemanticProvider:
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
        self.client = OpenAIChatClient(
            base_url=base_url,
            model=model,
            api_key_env=api_key_env,
            timeout_seconds=timeout_seconds,
            strict_schema=strict_schema,
        )

    def identify_objects(self, frame: np.ndarray) -> list[str]:
        result = self.client.complete(
            task="identify_objects",
            prompt=(
                "List visible physical object classes by salience. Use lowercase "
                "singular nouns. Exclude parts and vague categories."
            ),
            schema=schemas.object_classes(),
            images=[frame],
        )
        return [str(item) for item in result.get("classes", [])]

    def canonicalize_classes(self, classes: list[str]) -> dict[str, str]:
        result = self.client.complete(
            task="canonicalize_classes",
            prompt=(
                "Map each class to a lowercase singular noun. Merge synonyms only. "
                f"Classes: {json.dumps(classes, ensure_ascii=False)}"
            ),
            schema=schemas.class_aliases(),
        )
        return {
            str(item["source"]): str(item["canonical"])
            for item in result.get("aliases", [])
            if isinstance(item, dict) and "source" in item and "canonical" in item
        }

    def describe_scene(self, frames: list[np.ndarray]) -> dict[str, Any]:
        return self.client.complete(
            task="describe_scene",
            prompt="Return a short scene label and a factual description.",
            schema=schemas.scene_description(),
            images=frames,
        )

    def describe_region(
        self,
        crop: np.ndarray,
        candidate_classes: list[str],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        prompt = {
            "instruction": (
                "Identify the masked object. Return its class, function, description, "
                "and confidence in [0, 1]."
            ),
            "candidate_classes": candidate_classes,
            "context": context,
        }
        return self.client.complete(
            task="describe_region",
            prompt=json.dumps(prompt, ensure_ascii=False),
            schema=schemas.object_description(),
            images=[crop],
        )

    def propose_hyperedges(
        self,
        objects: list[dict[str, Any]],
        frames: list[np.ndarray],
    ) -> dict[str, Any]:
        prompt = {
            "instruction": (
                "Build a sparse functional hypergraph. Allowed relations: "
                "co_functional_with, enables, acts_on. Kits group interchangeable "
                "objects. Basic units represent one activity. High-level units refer "
                "to basic units. Use only the given IDs and keys."
            ),
            "objects": objects,
        }
        return self.client.complete(
            task="propose_semantic_hyperedges",
            prompt=json.dumps(prompt, ensure_ascii=False),
            schema=schemas.hypergraph(),
            images=frames,
        )

    def validate_unit(
        self,
        unit: dict[str, Any],
        objects: list[dict[str, Any]],
    ) -> dict[str, Any]:
        prompt = {
            "instruction": "Check whether the unit is grounded and functionally coherent.",
            "unit": unit,
            "objects": objects,
        }
        return self.client.complete(
            task="validate_functional_unit",
            prompt=json.dumps(prompt, ensure_ascii=False),
            schema=schemas.unit_validation(),
        )
