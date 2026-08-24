import json
import sys
from pathlib import Path

import pytest

from sceneweave import SceneHypergraph, ScenePipelineConfig, build_scene_hypergraph
from sceneweave.pipeline.cli import main
from sceneweave.pipeline.demo import create_demo_input


def test_end_to_end_pipeline_and_portable_artifacts(tmp_path):
    input_path = create_demo_input(tmp_path / "input")
    output = tmp_path / "run"

    result = build_scene_hypergraph(
        input_path,
        output,
        ScenePipelineConfig.demo(
            max_frames=3,
            max_image_size=240,
            sample_stride=6,
            segments=5,
            seed=3,
        ),
    )

    restored = SceneHypergraph.load(output / "graph.json")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    object_count = restored.stats()["node_kinds"]["object"]

    assert result.graph.to_dict() == restored.to_dict()
    assert summary["schema"] == "scene-hypergraph-run"
    assert summary["schema_version"] == "1.2"
    assert summary["mode"] == "demo"
    assert summary["graph"] == restored.stats()
    assert summary["limitations"]
    assert not Path(summary["artifacts"]["graph"]).is_absolute()
    assert (output / "keyframe.png").is_file()
    assert (output / "segmentation.png").is_file()
    assert len(list((output / "assets" / "pointclouds").glob("*.ply"))) == (
        object_count + 1
    )
    assert summary["semantics"]["provider"] == "heuristic"
    assert summary["models"]["reconstruction"]["backend"] == "appearance-demo"
    assert summary["semantics"]["identified_classes"]
    assert summary["hyperedges"]["spatial_relations"] == object_count - 1
    assert summary["hyperedges"]["functional_relations"] == object_count - 1
    assert restored.stats()["hyperedge_kinds"]["unit"] >= 1


def test_output_is_protected_unless_overwrite_is_explicit(tmp_path):
    input_path = create_demo_input(tmp_path / "input")
    output = tmp_path / "run"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="overwrite"):
        build_scene_hypergraph(input_path, output, ScenePipelineConfig.demo())
    assert marker.is_file()

    result = build_scene_hypergraph(
        input_path, output, ScenePipelineConfig.demo(), overwrite=True
    )
    assert result.output_dir == output
    assert not marker.exists()

    output_file = tmp_path / "output-file"
    output_file.write_text("not a directory", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not a directory"):
        build_scene_hypergraph(input_path, output_file, ScenePipelineConfig.demo())


def test_default_model_mode_fails_before_creating_substitute_output(tmp_path):
    input_path = create_demo_input(tmp_path / "input")
    output = tmp_path / "must-not-exist"

    with pytest.raises(ValueError, match="reconstruction.command"):
        build_scene_hypergraph(input_path, output)

    assert not output.exists()


def test_cli_demo_and_error_handling(tmp_path, capsys):
    output = tmp_path / "cli-run"

    assert main(["--demo", "--output", str(output)]) == 0
    stdout = capsys.readouterr().out
    assert "SceneWeave completed" in stdout
    assert "objects=" in stdout

    with pytest.raises(SystemExit) as error:
        main(["--input", str(tmp_path / "missing"), "--output", str(tmp_path / "x")])
    assert error.value.code == 2


def test_cli_checks_model_config_without_loading_models(tmp_path, capsys):
    config_path = tmp_path / "model.toml"
    command = f'["{sys.executable}", "adapter.py", "{{request}}", "{{output}}"]'
    config_path.write_text(
        f"""\
[pipeline]
mode = "model"
[reconstruction]
command = {command}
[segmentation]
command = {command}
[semantics]
base_url = "http://localhost:8000/v1"
model = "vision-model"
""",
        encoding="utf-8",
    )

    assert main(["--check-config", "--config", str(config_path)]) == 0
    stdout = capsys.readouterr().out
    assert "structurally ready" in stdout
    assert "No model was loaded" in stdout


def test_cli_writes_config_template_without_overwriting(tmp_path):
    target = tmp_path / "config" / "model.toml"

    assert main(["--write-config", str(target)]) == 0
    assert 'mode = "model"' in target.read_text(encoding="utf-8")
    assert "{request}" in target.read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["--write-config", str(target)])
    assert error.value.code == 2


def test_broad_output_location_is_rejected(tmp_path, monkeypatch):
    input_path = create_demo_input(tmp_path / "input")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path.resolve()))
    with pytest.raises(ValueError, match="broad"):
        build_scene_hypergraph(input_path, tmp_path, ScenePipelineConfig.demo())
