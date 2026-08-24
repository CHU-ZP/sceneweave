import numpy as np
import pytest

from sceneweave.pipeline.config import ScenePipelineConfig
from sceneweave.pipeline.regions import AppearanceRegionExtractor


def quadrant_image(size: int = 48) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    half = size // 2
    image[:half, :half] = (220, 30, 30)
    image[:half, half:] = (30, 180, 40)
    image[half:, :half] = (30, 60, 220)
    image[half:, half:] = (225, 225, 225)
    return image


def test_region_extraction_is_deterministic_and_grounded():
    extractor = AppearanceRegionExtractor()
    config = ScenePipelineConfig(segments=4, sample_stride=4, seed=3)

    first = extractor.extract(quadrant_image(), config)
    second = extractor.extract(quadrant_image(), config)

    np.testing.assert_array_equal(first.labels, second.labels)
    np.testing.assert_allclose(first.points, second.points)
    assert len(first.regions) == 4
    assert first.points.shape == first.sampled_colors.shape
    assert {region.label.split("_", 1)[0] for region in first.regions} == {
        "red",
        "green",
        "blue",
        "bright",
    }
    assert sum(len(region.point_indices) for region in first.regions) == len(
        first.points
    )
    assert all(region.metadata["bbox_xyxy"] for region in first.regions)


def test_small_regions_are_compacted():
    image = np.full((40, 40, 3), 100, dtype=np.uint8)
    image[0, 0] = (255, 0, 0)
    analysis = AppearanceRegionExtractor().extract(
        image,
        ScenePipelineConfig(segments=6, sample_stride=2, min_region_fraction=0.3),
    )
    assert 1 <= len(analysis.regions) <= 2


@pytest.mark.parametrize(
    "frame",
    [np.zeros((10, 10)), np.zeros((10, 10, 4)), np.zeros((1, 10, 3))],
)
def test_invalid_frames_are_rejected(frame):
    with pytest.raises(ValueError):
        AppearanceRegionExtractor().extract(frame, ScenePipelineConfig())
