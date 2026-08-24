"""Deterministic synthetic scene used by the CLI and smoke tests."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def create_demo_input(directory: str | Path) -> Path:
    image_dir = Path(directory).expanduser().resolve() / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for frame_id in range(3):
        image = Image.new("RGB", (420, 280), (228, 220, 198))
        draw = ImageDraw.Draw(image)
        shift = frame_id * 5
        draw.rectangle((22 + shift, 150, 398 + shift // 2, 265), fill=(112, 72, 44))
        draw.rectangle((55 + shift, 55, 185 + shift, 165), fill=(28, 92, 155))
        draw.ellipse((230 - shift, 75, 330 - shift, 175), fill=(192, 52, 48))
        draw.rectangle((255 - shift, 175, 290 - shift, 240), fill=(48, 142, 72))
        draw.polygon([(340, 45), (390, 130), (315, 130)], fill=(245, 205, 55))
        image.save(image_dir / f"frame_{frame_id:03d}.png")
    return image_dir.parent
