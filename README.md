# SceneWeave

## Example

| Input video | SceneWeave output |
|:---:|:---:|
| [![Art room input](asset/art_room_preview.jpg)](asset/art_room.mp4) | [![SceneWeave output](asset/example_output_preview.jpg)](asset/example_output.mp4) |
| [Watch input](asset/art_room.mp4) | [Watch output](asset/example_output.mp4) |

## Installation

```bash
uv venv --python 3.11
source .venv/bin/activate
uv sync --extra video
```

## Model configuration

Generate a configuration file:

```bash
uv run sceneweave --write-config configs/model.toml
```

Edit `configs/model.toml` and set:

- the 3D reconstruction command;
- the instance segmentation and tracking command;
- the VLM endpoint and model name.

See [`docs/model_contract.md`](docs/model_contract.md) for the model adapter
interface.

If the VLM endpoint requires an API key:

```bash
export SCENEWEAVE_VLM_API_KEY="..."
```

Validate the configuration:

```bash
uv run sceneweave --check-config --config configs/model.toml
```

## Run

```bash
uv run sceneweave \
  --input /path/to/images-or-video \
  --config configs/model.toml \
  --output runs/my_scene
```

Replace an existing output directory:

```bash
uv run sceneweave \
  --input /path/to/images-or-video \
  --config configs/model.toml \
  --output runs/my_scene \
  --overwrite
```

## Demo

The demo does not require model adapters or a VLM endpoint:

```bash
uv run sceneweave --demo --output runs/demo
```

## Python API

```python
from sceneweave import ScenePipelineConfig, build_scene_hypergraph

config = ScenePipelineConfig.from_toml("configs/model.toml")
result = build_scene_hypergraph(
    input_path="/path/to/images-or-video",
    output_dir="runs/my_scene",
    config=config,
)
print(result.graph.stats())
```
