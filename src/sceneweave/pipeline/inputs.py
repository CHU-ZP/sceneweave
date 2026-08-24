"""Image, image-sequence, and optional video input stage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .config import ScenePipelineConfig

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _resize_rgb(image: Image.Image, max_size: int) -> np.ndarray:
    image = image.convert("RGB")
    width, height = image.size
    scale = min(1.0, max_size / max(width, height))
    if scale < 1.0:
        image = image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.LANCZOS,
        )
    return np.asarray(image, dtype=np.uint8)


def _read_image(path: Path, max_size: int) -> np.ndarray:
    with Image.open(path) as image:
        return _resize_rgb(image, max_size)


def _evenly_spaced(items: list[Path], limit: int) -> list[Path]:
    if len(items) <= limit:
        return items
    indices = np.linspace(0, len(items) - 1, limit, dtype=int)
    return [items[index] for index in indices]


class MediaFrameSource:
    """Load image or video observations without eager optional imports."""

    def load(
        self, input_path: str | Path, config: ScenePipelineConfig
    ) -> list[np.ndarray]:
        path = Path(input_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Input does not exist: {path}")

        if path.is_dir():
            image_dir = path / "images" if (path / "images").is_dir() else path
            candidates = sorted(
                item
                for item in image_dir.iterdir()
                if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
            )
            if not candidates:
                raise ValueError(f"No supported images found in {image_dir}")
            return [
                _read_image(candidate, config.max_image_size)
                for candidate in _evenly_spaced(candidates, config.max_frames)
            ]

        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            return [_read_image(path, config.max_image_size)]
        if suffix not in VIDEO_SUFFIXES:
            raise ValueError(f"Unsupported input type: {suffix or '<none>'}")
        return self._load_video(path, config)

    @staticmethod
    def _load_video(path: Path, config: ScenePipelineConfig) -> list[np.ndarray]:
        try:
            import imageio.v3 as iio
        except ImportError as exc:
            raise RuntimeError(
                "Video input requires `uv sync --extra video`; images work with "
                "the default installation."
            ) from exc

        candidates: list[np.ndarray] = []
        scan_limit = max(config.max_frames, 4 * config.max_frames)
        for frame in iio.imiter(path):
            candidates.append(
                _resize_rgb(Image.fromarray(np.asarray(frame)), config.max_image_size)
            )
            if len(candidates) >= scan_limit:
                break
        if not candidates:
            raise ValueError(f"No frames could be decoded from {path}")
        if len(candidates) <= config.max_frames:
            return candidates
        indices = np.linspace(0, len(candidates) - 1, config.max_frames, dtype=int)
        return [candidates[index] for index in indices]


def select_keyframe(frames: list[np.ndarray]) -> int:
    if not frames:
        raise ValueError("At least one frame is required")
    scores = [float(frame.astype(np.float32).mean(axis=2).var()) for frame in frames]
    return int(np.argmax(scores))
