import numpy as np
import pytest

from sceneweave import PointCloud
from sceneweave.core import read_ply, write_ply


def test_ascii_ply_round_trip(tmp_path):
    cloud = PointCloud(
        points=np.asarray([[0, 1, 2], [3.5, 4.5, 5.5]], dtype=np.float64),
        colors=np.asarray([[10, 20, 30], [250, 240, 230]], dtype=np.uint8),
    )
    path = write_ply(tmp_path / "cloud.ply", cloud)

    restored = read_ply(path)

    np.testing.assert_allclose(restored.points, cloud.points)
    np.testing.assert_array_equal(restored.colors, cloud.colors)
    assert cloud.centroid == (1.75, 2.75, 3.75)


def test_empty_cloud_round_trip(tmp_path):
    cloud = PointCloud(
        points=np.empty((0, 3), dtype=np.float64),
        colors=np.empty((0, 3), dtype=np.uint8),
    )
    restored = read_ply(write_ply(tmp_path / "empty.ply", cloud))
    assert restored.points.shape == (0, 3)
    assert restored.centroid == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("points", "colors", "message"),
    [
        (np.zeros((2, 2)), np.zeros((2, 2), dtype=int), "points"),
        (np.zeros((2, 3)), np.zeros((1, 3), dtype=int), "same"),
        (np.asarray([[np.nan, 0, 0]]), np.zeros((1, 3), dtype=int), "finite"),
        (np.zeros((1, 3)), np.ones((1, 3), dtype=float), "integer"),
        (np.zeros((1, 3)), np.asarray([[0, 0, 256]]), "range"),
    ],
)
def test_pointcloud_validation(points, colors, message):
    with pytest.raises(ValueError, match=message):
        PointCloud(points=points, colors=colors)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not-ply\n", "Not a PLY"),
        ("ply\nformat binary_little_endian 1.0\n", "ASCII"),
        ("ply\nformat ascii 1.0\n", "end_header"),
        (
            "ply\nformat ascii 1.0\nelement face 0\nend_header\n",
            "vertex element",
        ),
    ],
)
def test_malformed_ply_is_rejected(tmp_path, content, message):
    path = tmp_path / "bad.ply"
    path.write_text(content, encoding="ascii")
    with pytest.raises(ValueError, match=message):
        read_ply(path)
