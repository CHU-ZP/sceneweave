import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sceneweave.pipeline.config import ModelCommand, ScenePipelineConfig, SemanticConfig
from sceneweave.pipeline.inputs import MediaFrameSource, select_keyframe


def save_image(path: Path, color: tuple[int, int, int], size=(80, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)


def test_load_single_image_and_resize(tmp_path):
    path = tmp_path / "large.png"
    save_image(path, (10, 20, 30), size=(160, 80))

    frames = MediaFrameSource().load(path, ScenePipelineConfig(max_image_size=64))

    assert len(frames) == 1
    assert frames[0].shape == (32, 64, 3)
    assert frames[0].dtype == np.uint8


def test_load_evenly_spaced_images_subdirectory(tmp_path):
    for index in range(5):
        save_image(
            tmp_path / "images" / f"frame_{index}.png",
            (index * 20, 0, 0),
        )

    frames = MediaFrameSource().load(tmp_path, ScenePipelineConfig(max_frames=3))

    assert [int(frame[0, 0, 0]) for frame in frames] == [0, 40, 80]


def test_input_errors_are_clear(tmp_path):
    source = MediaFrameSource()
    with pytest.raises(FileNotFoundError):
        source.load(tmp_path / "missing", ScenePipelineConfig())
    with pytest.raises(ValueError, match="No supported"):
        source.load(tmp_path, ScenePipelineConfig())
    unsupported = tmp_path / "scene.txt"
    unsupported.write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        source.load(unsupported, ScenePipelineConfig())


def test_keyframe_uses_highest_variance():
    flat = np.full((8, 8, 3), 30, dtype=np.uint8)
    detailed = flat.copy()
    detailed[::2] = 250
    assert select_keyframe([flat, detailed]) == 1
    with pytest.raises(ValueError, match="At least one"):
        select_keyframe([])


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_frames": 0},
        {"max_image_size": 31},
        {"sample_stride": 0},
        {"segments": 1},
        {"spatial_weight": -1},
        {"min_region_fraction": -0.1},
        {"min_region_fraction": 1.0},
    ],
)
def test_config_validation(overrides):
    with pytest.raises(ValueError):
        ScenePipelineConfig.demo(**overrides).validate()


def test_config_serializes():
    config = ScenePipelineConfig.demo(seed=42)
    config.validate()
    assert config.to_dict()["seed"] == 42
    assert config.to_dict()["semantics"]["provider"] == "demo"


def test_model_config_requires_commands_and_model_semantics():
    with pytest.raises(ValueError, match="reconstruction.command"):
        ScenePipelineConfig().validate()
    command = ModelCommand(
        command=(sys.executable, "adapter.py", "{request}", "{output}")
    )
    with pytest.raises(ValueError, match="openai-compatible"):
        ScenePipelineConfig(
            reconstruction=command,
            segmentation=command,
            semantics=SemanticConfig(provider="demo"),
        ).validate()


@pytest.mark.parametrize(
    "semantics",
    [
        SemanticConfig(provider="demo", max_classes=0),
        SemanticConfig(provider="demo", min_class_frame_count=0),
        SemanticConfig(provider="demo", timeout_seconds=0),
    ],
)
def test_semantic_config_validation(semantics):
    with pytest.raises(ValueError):
        ScenePipelineConfig.demo(semantics=semantics).validate()


def test_model_config_loads_from_toml_and_checks_executables(tmp_path):
    config_path = tmp_path / "model.toml"
    config_path.write_text(
        f'''\
[pipeline]
mode = "model"
min_object_points = 24

[reconstruction]
command = ["{sys.executable}", "reconstruct.py", "--request", "{{request}}", "--output", "{{output}}"]
timeout_seconds = 30

[segmentation]
command = ["{sys.executable}", "segment.py", "--request", "{{request}}", "--output", "{{output}}"]

[semantics]
provider = "openai-compatible"
base_url = "http://localhost:8000/v1"
model = "local-vision-model"
''',
        encoding="utf-8",
    )

    config = ScenePipelineConfig.from_toml(config_path)

    assert config.mode == "model"
    assert config.min_object_points == 24
    assert config.reconstruction.timeout_seconds == 30
    assert config.semantics.model == "local-vision-model"
    assert config.readiness_errors() == ()
