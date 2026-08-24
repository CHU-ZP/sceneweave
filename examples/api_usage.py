"""Explicit demo-mode API example; production loads configs/model.toml."""

from pathlib import Path

from sceneweave import ScenePipelineConfig, build_scene_hypergraph
from sceneweave.pipeline.demo import create_demo_input

workspace = Path("runs/api_example")
input_path = create_demo_input(workspace.parent / "example_input")
result = build_scene_hypergraph(
    input_path,
    workspace,
    ScenePipelineConfig.demo(
        segments=5,
        max_classes=40,
        min_class_frame_count=2,
    ),
    overwrite=True,
)
print(result.graph.stats())
print(result.summary["semantics"])
