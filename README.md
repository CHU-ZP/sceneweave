# SceneWeave

SceneWeave turns an image, image sequence, or video into a model-grounded
semantic hypergraph:

```text
observations
    -> multi-view 3D reconstruction model
    -> instance segmentation and cross-frame tracking model
    -> mask-to-3D fusion
    -> multi-frame VLM object identification and synonym canonicalization
    -> per-instance class, function, and description
    -> spatial + functional relations
    -> kits + basic functional units + high-level units
    -> portable graph, point clouds, previews, manifests, and model provenance
```

Version 0.3 makes `model` the production mode. It does not silently replace a
missing model with color clustering, proxy depth, or heuristic semantics. A
missing command, checkpoint output, metric reconstruction, instance mask, or VLM
field stops the run with a specific error and keeps the model logs for diagnosis.

## Model boundary

Heavy model environments are deliberately external to the lightweight
SceneWeave package. Reconstruction and segmentation are configured as argument
arrays and can each use a different Python, CUDA, PyTorch version, repository,
and checkpoint. This avoids dependency conflicts and does not force model
downloads during installation.

SceneWeave owns the complete orchestration and validation boundary:

- frame extraction and normalized model requests;
- shell-free command execution with timeouts and logs;
- versioned reconstruction and segmentation manifests;
- strict NumPy array, shape, range, coordinate, and path validation;
- multi-frame pixel-observation to 3D point fusion;
- tracked object point-cloud construction;
- OpenAI-compatible multimodal VLM calls with JSON Schema responses;
- hallucinated-ID, duplicate-relation, and invalid-unit rejection;
- graph assembly and portable artifacts.

Your model adapters own inference and must emit the documented contract. See
[the heavy model contract](docs/model_contract.md).

## Install

```bash
uv venv --python 3.11
source .venv/bin/activate
uv sync --extra dev --extra video
```

This installs SceneWeave and video decoding support. It does not download model
weights or install reconstruction/segmentation frameworks.

## Configure a full model run

Generate a template (the repository also contains `configs/model.example.toml`):

```bash
uv run sceneweave --write-config configs/model.toml
```

Then configure three real model backends in `configs/model.toml`:

1. a reconstruction adapter command that emits dense 3D points plus
   frame/pixel observations;
2. an instance segmentation and tracking adapter command that emits per-frame
   masks for persistent object tracks;
3. an OpenAI-compatible vision-language endpoint, which may be a local model
   server or a remote service.

The two command templates receive `{request}` and `{output}`. They are executed
as argument vectors without a shell. Model identity, checkpoint, and device must
be recorded in every output manifest.

If the VLM server requires a key, set only the configured environment variable:

```bash
export SCENEWEAVE_VLM_API_KEY="..."
```

The key value is never written to `summary.json`.

Check local structure and executable availability without loading a model:

```bash
uv run sceneweave --check-config --config configs/model.toml
```

Run the full pipeline:

```bash
uv run sceneweave \
  --input /path/to/images-or-video \
  --config configs/model.toml \
  --output runs/my_scene
```

Model mode has no fallback. If one required backend is not ready, the command
fails instead of producing substitute semantic or geometric results.

## Explicit demo mode

The small deterministic backend still exists only for packaging tests,
serialization development, and CI:

```bash
uv run sceneweave --demo --output runs/demo
```

Demo output is labeled `mode=demo`; its geometry and regions are not presented
as model inference. `ScenePipelineConfig()` defaults to strict model mode, while
demo use must be explicit through `ScenePipelineConfig.demo()`.

## Python API

```python
from sceneweave import ScenePipelineConfig, build_scene_hypergraph

config = ScenePipelineConfig.from_toml("configs/model.toml")
result = build_scene_hypergraph(
    input_path="/path/to/capture",
    output_dir="runs/my_scene",
    config=config,
)
print(result.graph.stats())
print(result.summary["models"])
```

## Output

```text
runs/my_scene/
├── graph.json
├── summary.json
├── keyframe.png
├── segmentation.png
├── assets/
│   └── pointclouds/
│       ├── scene.ply
│       └── object_*.ply
└── model_stages/
    ├── input/
    ├── reconstruction/
    │   ├── manifest.json
    │   ├── stdout.log
    │   └── stderr.log
    └── segmentation/
        ├── manifest.json
        ├── stdout.log
        └── stderr.log
```

`graph.json` uses `scene-hypergraph@1.0`. Its scene metadata records whether
geometry is metric, its coordinate convention, and the analysis backend.
Object nodes carry track IDs, segmentation confidence, frame evidence, semantic
confidence, functions, descriptions, and portable object point clouds.

`summary.json` uses `scene-hypergraph-run@1.2` and records:

- reconstruction and segmentation model/checkpoint/device provenance;
- VLM provider and cross-frame class evidence;
- object semantics and structural warnings;
- relation, Kit, basic Unit, and high-level Unit counts;
- artifact paths and known inference limitations.

## Architecture

```text
src/sceneweave/
├── core/
│   ├── graph.py             # validated hypergraph and persistence
│   └── pointcloud.py        # portable ASCII PLY storage
├── semantics/
│   ├── contracts.py         # provider-independent semantic contracts
│   ├── enrichment.py        # strict multi-frame and per-instance semantics
│   ├── providers.py         # demo and compatible multimodal VLM providers
│   └── reasoning.py         # relation/Kit/Unit validation and planning
└── pipeline/
    ├── config.py            # TOML model configuration and readiness checks
    ├── model_backend.py     # commands, manifests, validation, 3D-mask fusion
    ├── inputs.py            # image, image-directory, and video input
    ├── regions.py           # shared grounded object representation
    ├── assembly.py          # graph and nested hyperedge construction
    ├── orchestrator.py      # strict end-to-end execution
    └── cli.py               # model, doctor, and explicit demo entry points
```

CAD processing, physical-property prediction, dynamic Gaussian scenes, and
service-specific infrastructure remain outside this focused core.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest --cov=sceneweave
uv run deptry .
uv build
```
