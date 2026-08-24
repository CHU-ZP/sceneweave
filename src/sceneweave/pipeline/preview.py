"""Image artifacts that make pipeline runs inspectable without a GUI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .analysis import SceneAnalysis

PALETTE = np.asarray(
    [
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
        [240, 50, 230],
        [210, 245, 60],
    ],
    dtype=np.uint8,
)


def save_previews(
    analysis: SceneAnalysis, output_dir: Path, sample_stride: int
) -> tuple[Path, Path]:
    keyframe_path = output_dir / "keyframe.png"
    segmentation_path = output_dir / "segmentation.png"
    Image.fromarray(analysis.keyframe).save(keyframe_path)

    overlay = analysis.keyframe.copy()
    height, width = analysis.keyframe.shape[:2]
    for (x, y), label in zip(
        analysis.keyframe_pixel_xy, analysis.keyframe_object_ids, strict=True
    ):
        if label < 0:
            continue
        overlay[
            y : min(y + sample_stride, height), x : min(x + sample_stride, width)
        ] = PALETTE[label % len(PALETTE)]
    blended = (0.52 * analysis.keyframe + 0.48 * overlay).astype(np.uint8)
    Image.fromarray(blended).save(segmentation_path)
    return keyframe_path, segmentation_path
