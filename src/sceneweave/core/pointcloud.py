"""Dependency-light point-cloud validation and ASCII PLY storage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class PointCloud:
    points: NDArray[np.float64]
    colors: NDArray[np.uint8]

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=np.float64)
        colors = np.asarray(self.colors)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        if colors.shape != points.shape:
            raise ValueError("colors must have the same (N, 3) shape as points")
        if not np.isfinite(points).all():
            raise ValueError("points must contain only finite values")
        if not np.issubdtype(colors.dtype, np.integer):
            raise ValueError("colors must contain integer RGB values")
        if len(colors) and (colors.min() < 0 or colors.max() > 255):
            raise ValueError("colors must be in the range [0, 255]")
        self.points = points
        self.colors = colors.astype(np.uint8, copy=False)

    @property
    def centroid(self) -> tuple[float, float, float]:
        if not len(self.points):
            return (0.0, 0.0, 0.0)
        return tuple(float(value) for value in self.points.mean(axis=0))


def write_ply(path: str | Path, cloud: PointCloud) -> Path:
    """Write a point cloud as a portable ASCII PLY file."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(cloud.points)}\n"
        "property double x\n"
        "property double y\n"
        "property double z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with destination.open("w", encoding="ascii", newline="\n") as handle:
        handle.write(header)
        for point, color in zip(cloud.points, cloud.colors, strict=True):
            handle.write(
                f"{point[0]:.9g} {point[1]:.9g} {point[2]:.9g} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )
    return destination


def read_ply(path: str | Path) -> PointCloud:
    """Read ASCII PLY files emitted by :func:`write_ply`."""

    source = Path(path)
    with source.open("r", encoding="ascii") as handle:
        if handle.readline().strip() != "ply":
            raise ValueError("Not a PLY file")
        if handle.readline().strip() != "format ascii 1.0":
            raise ValueError("Only ASCII PLY 1.0 is supported")

        vertex_count: int | None = None
        properties: list[str] = []
        in_vertex_element = False
        for line in handle:
            stripped = line.strip()
            if stripped.startswith("element "):
                parts = stripped.split()
                in_vertex_element = parts[1] == "vertex"
                if in_vertex_element:
                    vertex_count = int(parts[2])
            elif stripped.startswith("property ") and in_vertex_element:
                properties.append(stripped.split()[-1])
            elif stripped == "end_header":
                break
        else:
            raise ValueError("PLY header has no end_header")

        if vertex_count is None:
            raise ValueError("PLY has no vertex element")
        required = ["x", "y", "z", "red", "green", "blue"]
        if any(name not in properties for name in required):
            raise ValueError("PLY must contain XYZ and RGB vertex properties")
        indices = [properties.index(name) for name in required]

        rows: list[list[float]] = []
        for _ in range(vertex_count):
            line = handle.readline()
            if not line:
                raise ValueError("PLY ended before all vertices were read")
            values = [float(value) for value in line.split()]
            if len(values) < len(properties):
                raise ValueError("PLY vertex row has too few values")
            rows.append([values[index] for index in indices])

    if not rows:
        return PointCloud(
            points=np.empty((0, 3), dtype=np.float64),
            colors=np.empty((0, 3), dtype=np.uint8),
        )
    array = np.asarray(rows, dtype=np.float64)
    return PointCloud(points=array[:, :3], colors=array[:, 3:].astype(np.uint8))
