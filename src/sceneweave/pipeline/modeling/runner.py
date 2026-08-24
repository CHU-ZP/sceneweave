"""External model process execution."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..config import ModelCommand


def export_frames(frames: list[np.ndarray], directory: Path) -> list[dict[str, Any]]:
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for index, frame in enumerate(frames):
        path = directory / f"frame_{index:06d}.png"
        Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(path)
        height, width = frame.shape[:2]
        records.append(
            {
                "index": index,
                "path": str(path.resolve()),
                "width": int(width),
                "height": int(height),
            }
        )
    return records


def run_stage(
    stage: str,
    settings: ModelCommand,
    request_path: Path,
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    arguments = [
        token.replace("{request}", str(request_path.resolve())).replace(
            "{output}", str(output_dir.resolve())
        )
        for token in settings.command
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "SCENEWEAVE_STAGE": stage,
            "SCENEWEAVE_REQUEST": str(request_path.resolve()),
            "SCENEWEAVE_OUTPUT": str(output_dir.resolve()),
        }
    )
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            capture_output=True,
            text=True,
            timeout=settings.timeout_seconds,
            env=environment,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"{stage} executable not found: {arguments[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"{stage} exceeded {settings.timeout_seconds:g} seconds"
        ) from exc

    (output_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (output_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(
            f"{stage} exited with code {completed.returncode}; "
            f"see {output_dir / 'stderr.log'}"
        )
    manifest = output_dir / "manifest.json"
    if not manifest.is_file():
        raise RuntimeError(f"{stage} did not create {manifest}")
    return manifest
