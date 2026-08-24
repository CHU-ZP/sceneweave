# SceneWeave

## 安装

```bash
uv venv --python 3.11
source .venv/bin/activate
uv sync --extra video
```

## 配置模型

生成配置文件：

```bash
uv run sceneweave --write-config configs/model.toml
```

编辑 `configs/model.toml`，填写：

- 3D 重建模型命令；
- 实例分割与跟踪模型命令；
- VLM 地址和模型名称。

模型适配器的输入输出格式见
[`docs/model_contract.md`](docs/model_contract.md)。

如果 VLM 需要 API Key：

```bash
export SCENEWEAVE_VLM_API_KEY="..."
```

检查配置：

```bash
uv run sceneweave --check-config --config configs/model.toml
```

## 运行

```bash
uv run sceneweave \
  --input /path/to/images-or-video \
  --config configs/model.toml \
  --output runs/my_scene
```

覆盖已有输出：

```bash
uv run sceneweave \
  --input /path/to/images-or-video \
  --config configs/model.toml \
  --output runs/my_scene \
  --overwrite
```

## Demo

Demo 不需要模型：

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
