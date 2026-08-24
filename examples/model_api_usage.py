"""Production API entry point after model adapters have been configured."""

from sceneweave import ScenePipelineConfig, build_scene_hypergraph

config = ScenePipelineConfig.from_toml("configs/model.toml")
result = build_scene_hypergraph(
    input_path="/path/to/images-or-video",
    output_dir="runs/model_scene",
    config=config,
)
print(result.graph.stats())
print(result.summary["models"])
