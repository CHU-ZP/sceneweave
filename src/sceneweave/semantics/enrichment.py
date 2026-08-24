"""Multi-frame class aggregation and per-region semantic enrichment."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

import numpy as np

from ..pipeline.config import ScenePipelineConfig
from ..pipeline.regions import Region, RegionAnalysis
from .contracts import (
    IdentifiedClass,
    ObjectSemantics,
    SceneSemantics,
    SemanticProvider,
)


def _canonical_label(value: Any, fallback: str) -> str:
    label = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    return label or fallback


def _unique_labels(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        label = _canonical_label(value, "")
        if label and label not in seen:
            seen.add(label)
            result.append(label)
    return result


def _region_position(label: str) -> str:
    parts = label.split("_")
    return "_".join(parts[1:-1]) if len(parts) > 2 else "unknown"


def _crop_region(frame: np.ndarray, region: Region) -> np.ndarray:
    if region.semantic_crop is not None:
        return region.semantic_crop
    height, width = frame.shape[:2]
    x_min, y_min, x_max, y_max = region.metadata["bbox_xyxy"]
    padding = max(2, round(0.05 * max(x_max - x_min + 1, y_max - y_min + 1)))
    left = max(0, x_min - padding)
    top = max(0, y_min - padding)
    right = min(width, x_max + padding + 1)
    bottom = min(height, y_max + padding + 1)
    return frame[top:bottom, left:right]


class SceneSemanticEnricher:
    """Enrich appearance regions using all frames and a pluggable provider."""

    def enrich(
        self,
        frames: list[np.ndarray],
        analysis: RegionAnalysis,
        keyframe_index: int,
        config: ScenePipelineConfig,
        provider: SemanticProvider,
    ) -> SceneSemantics:
        classes_per_frame = [
            _unique_labels(provider.identify_objects(frame)) for frame in frames
        ]
        raw_classes = sorted(
            {label for frame_classes in classes_per_frame for label in frame_classes}
        )
        alias_response = provider.canonicalize_classes(raw_classes)
        alias_map = {
            label: _canonical_label(alias_response.get(label, label), label)
            for label in raw_classes
        }
        canonical_per_frame = [
            _unique_labels([alias_map.get(label, label) for label in frame_classes])
            for frame_classes in classes_per_frame
        ]
        identified = self._aggregate_classes(canonical_per_frame, config)
        if config.mode == "model" and not identified:
            raise RuntimeError(
                "VLM returned no object classes that survived multi-frame filtering"
            )
        candidate_classes = [item.label for item in identified]
        candidate_classes = _unique_labels(
            candidate_classes
            + [
                str(region.metadata.get("label_hint", ""))
                for region in analysis.regions
            ]
        )

        scene_response = provider.describe_scene(frames)
        scene_label = _canonical_label(
            scene_response.get("label"), "observed_visual_scene"
        )
        scene_description = str(scene_response.get("description", "")).strip()
        if config.mode == "model" and (
            not str(scene_response.get("label", "")).strip() or not scene_description
        ):
            raise RuntimeError("VLM scene response is missing a label or description")
        if not scene_description:
            scene_description = "A scene derived from the supplied visual observations."

        objects = []
        evidence_by_class = {item.label: item.frame_indices for item in identified}
        for region in analysis.regions:
            position = _region_position(region.label)
            crop_frame_index = int(
                region.metadata.get("crop_frame_index", keyframe_index)
            )
            context = {
                "region_id": region.id,
                "track_id": region.metadata.get("track_id"),
                "appearance_label": region.label,
                "position": position,
                "mean_rgb": region.metadata["mean_rgb"],
                "bbox_xyxy": region.metadata["bbox_xyxy"],
                "crop_frame_index": crop_frame_index,
                "segmentation_confidence": region.metadata.get(
                    "segmentation_confidence"
                ),
            }
            response = provider.describe_region(
                _crop_region(frames[crop_frame_index], region),
                candidate_classes,
                context,
            )
            if config.mode == "model" and any(
                not str(response.get(key, "")).strip()
                for key in ("semantic_class", "function", "description")
            ):
                raise RuntimeError(
                    f"VLM region response is incomplete for region {region.id}"
                )
            semantic_class = _canonical_label(
                response.get("semantic_class"), region.label
            )
            function = _canonical_label(response.get("function"), "unspecified")
            description = str(response.get("description", "")).strip()
            if not description:
                description = region.description
            try:
                confidence = float(response.get("confidence", 0.0))
            except (TypeError, ValueError):
                if config.mode == "model":
                    raise RuntimeError(
                        f"VLM confidence is invalid for region {region.id}"
                    ) from None
                confidence = 0.0
            if config.mode == "model" and not 0 <= confidence <= 1:
                raise RuntimeError(
                    f"VLM confidence is outside [0, 1] for region {region.id}"
                )
            confidence = min(1.0, max(0.0, confidence))
            points = analysis.points[region.point_indices]
            position_3d = tuple(float(value) for value in points.mean(axis=0))
            objects.append(
                ObjectSemantics(
                    region_id=region.id,
                    semantic_class=semantic_class,
                    function=function,
                    description=description,
                    position=position_3d,
                    confidence=confidence,
                    evidence_frame_indices=evidence_by_class.get(
                        semantic_class,
                        tuple(
                            int(item)
                            for item in region.metadata.get(
                                "evidence_frame_indices", (crop_frame_index,)
                            )
                        ),
                    ),
                    source=provider.name,
                )
            )

        return SceneSemantics(
            label=scene_label,
            description=scene_description,
            identified_classes=identified,
            objects=tuple(objects),
            provider=provider.name,
        )

    @staticmethod
    def _aggregate_classes(
        classes_per_frame: list[list[str]], config: ScenePipelineConfig
    ) -> tuple[IdentifiedClass, ...]:
        stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"count": 0, "rank_sum": 0.0, "frames": []}
        )
        for frame_index, ranked in enumerate(classes_per_frame):
            denominator = max(len(ranked) - 1, 1)
            for rank, label in enumerate(ranked):
                stats[label]["count"] += 1
                stats[label]["rank_sum"] += rank / denominator
                stats[label]["frames"].append(frame_index)

        minimum_count = min(config.min_class_frame_count, len(classes_per_frame))
        candidates = []
        for label, values in stats.items():
            count = int(values["count"])
            if count < minimum_count:
                continue
            mean_rank = float(values["rank_sum"]) / count
            score = math.log1p(count) + 0.75 * (1.0 - mean_rank)
            candidates.append(
                IdentifiedClass(
                    label=label,
                    frame_count=count,
                    mean_rank=mean_rank,
                    score=score,
                    frame_indices=tuple(int(item) for item in values["frames"]),
                )
            )
        candidates.sort(
            key=lambda item: (
                -item.score,
                -item.frame_count,
                item.mean_rank,
                item.label,
            )
        )
        return tuple(candidates[: config.max_classes])
