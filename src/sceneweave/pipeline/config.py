"""Configuration for strict model runs and the explicit demo pipeline."""

from __future__ import annotations

import shutil
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

MODEL_CONFIG_TEMPLATE = """\
# Replace every /ABSOLUTE/PATH value before running a model pipeline.
[pipeline]
mode = "model"
max_frames = 32
max_image_size = 1280
min_object_points = 64
require_metric_geometry = true

[reconstruction]
command = [
  "uv", "run", "--project", "/ABSOLUTE/PATH/TO/RECONSTRUCTION_ENV",
  "python", "/ABSOLUTE/PATH/TO/reconstruction_adapter.py",
  "--request", "{request}", "--output", "{output}",
]
timeout_seconds = 7200

[segmentation]
command = [
  "uv", "run", "--project", "/ABSOLUTE/PATH/TO/SEGMENTATION_ENV",
  "python", "/ABSOLUTE/PATH/TO/segmentation_adapter.py",
  "--request", "{request}", "--output", "{output}",
]
timeout_seconds = 3600

[semantics]
provider = "openai-compatible"
base_url = "http://127.0.0.1:8000/v1"
model = "your-local-or-remote-vision-model"
api_key_env = "SCENEWEAVE_VLM_API_KEY"
timeout_seconds = 180
strict_schema = true
max_classes = 40
min_class_frame_count = 2
"""


@dataclass(frozen=True, slots=True)
class ExternalCommandConfig:
    """A shell-free command that implements one heavyweight model stage."""

    command: tuple[str, ...] = ()
    timeout_seconds: float = 3600.0

    def validate(self, stage: str, *, required: bool) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError(f"{stage}.timeout_seconds must be positive")
        if not self.command:
            if required:
                raise ValueError(
                    f"{stage}.command is required in model mode; see "
                    "configs/model.example.toml or run sceneweave --write-config"
                )
            return
        if any(not isinstance(token, str) or not token for token in self.command):
            raise ValueError(f"{stage}.command must contain non-empty strings")
        joined = " ".join(self.command)
        for placeholder in ("{request}", "{output}"):
            if placeholder not in joined:
                raise ValueError(
                    f"{stage}.command must contain the {placeholder} placeholder"
                )

    def executable_problem(self, stage: str) -> str | None:
        if not self.command:
            return f"{stage}: command is not configured"
        executable = self.command[0]
        candidate = Path(executable).expanduser()
        if candidate.is_absolute():
            if not candidate.is_file():
                return f"{stage}: executable does not exist: {executable}"
        elif shutil.which(executable) is None:
            return f"{stage}: executable is not on PATH: {executable}"
        return None


@dataclass(frozen=True, slots=True)
class ScenePipelineConfig:
    """Complete pipeline configuration.

    ``model`` is the production mode and never falls back to synthetic geometry,
    appearance clustering, or heuristic semantics. ``demo`` is an explicit smoke
    test that exercises serialization without claiming model inference.
    """

    mode: Literal["model", "demo"] = "model"
    max_frames: int = 32
    max_image_size: int = 1280
    sample_stride: int = 4
    segments: int = 6
    spatial_weight: float = 0.75
    min_region_fraction: float = 0.015
    min_object_points: int = 16
    seed: int = 7
    reconstruction: ExternalCommandConfig = field(default_factory=ExternalCommandConfig)
    segmentation: ExternalCommandConfig = field(default_factory=ExternalCommandConfig)
    require_metric_geometry: bool = True
    semantic_provider: Literal["heuristic", "openai-compatible"] = "openai-compatible"
    max_classes: int = 40
    min_class_frame_count: int = 2
    vlm_base_url: str = ""
    vlm_model: str = ""
    vlm_api_key_env: str = "SCENEWEAVE_VLM_API_KEY"
    vlm_timeout_seconds: float = 120.0
    vlm_strict_schema: bool = True

    @classmethod
    def demo(cls, **overrides: Any) -> ScenePipelineConfig:
        """Build an explicitly non-model configuration for tests and smoke runs."""

        values: dict[str, Any] = {
            "mode": "demo",
            "max_frames": 8,
            "max_image_size": 384,
            "semantic_provider": "heuristic",
            "require_metric_geometry": False,
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def from_toml(cls, path: str | Path) -> ScenePipelineConfig:
        """Load the documented sectioned configuration without extra packages."""

        config_path = Path(path).expanduser().resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"Configuration does not exist: {config_path}")
        with config_path.open("rb") as handle:
            document = tomllib.load(handle)
        allowed_sections = {"pipeline", "reconstruction", "segmentation", "semantics"}
        unknown_sections = set(document) - allowed_sections
        if unknown_sections:
            names = ", ".join(sorted(unknown_sections))
            raise ValueError(f"Unknown configuration section(s): {names}")

        pipeline = _section(document, "pipeline")
        reconstruction = _command_section(document, "reconstruction")
        segmentation = _command_section(document, "segmentation")
        semantics = _section(document, "semantics")
        allowed_pipeline = {
            "mode",
            "max_frames",
            "max_image_size",
            "sample_stride",
            "segments",
            "spatial_weight",
            "min_region_fraction",
            "min_object_points",
            "seed",
            "require_metric_geometry",
        }
        allowed_semantics = {
            "provider",
            "max_classes",
            "min_class_frame_count",
            "base_url",
            "model",
            "api_key_env",
            "timeout_seconds",
            "strict_schema",
        }
        _reject_unknown(pipeline, allowed_pipeline, "pipeline")
        _reject_unknown(semantics, allowed_semantics, "semantics")
        values = dict(pipeline)
        values.update(
            {
                "reconstruction": reconstruction,
                "segmentation": segmentation,
                "semantic_provider": semantics.get("provider", "openai-compatible"),
                "max_classes": semantics.get("max_classes", 40),
                "min_class_frame_count": semantics.get("min_class_frame_count", 2),
                "vlm_base_url": semantics.get("base_url", ""),
                "vlm_model": semantics.get("model", ""),
                "vlm_api_key_env": semantics.get(
                    "api_key_env", "SCENEWEAVE_VLM_API_KEY"
                ),
                "vlm_timeout_seconds": semantics.get("timeout_seconds", 120.0),
                "vlm_strict_schema": semantics.get("strict_schema", True),
            }
        )
        config = cls(**values)
        config.validate()
        return config

    @staticmethod
    def write_template(path: str | Path) -> Path:
        """Write a model configuration template without overwriting user data."""

        target = Path(path).expanduser().resolve()
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing config: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(MODEL_CONFIG_TEMPLATE, encoding="utf-8")
        return target

    def validate(self) -> None:
        if self.mode not in {"model", "demo"}:
            raise ValueError("Unsupported pipeline mode")
        if self.max_frames < 1:
            raise ValueError("max_frames must be positive")
        if self.max_image_size < 32:
            raise ValueError("max_image_size must be at least 32")
        if self.sample_stride < 1:
            raise ValueError("sample_stride must be positive")
        if self.segments < 2:
            raise ValueError("segments must be at least 2")
        if self.spatial_weight < 0:
            raise ValueError("spatial_weight cannot be negative")
        if not 0 <= self.min_region_fraction < 1:
            raise ValueError("min_region_fraction must be in [0, 1)")
        if self.min_object_points < 1:
            raise ValueError("min_object_points must be positive")
        self.reconstruction.validate("reconstruction", required=self.mode == "model")
        self.segmentation.validate("segmentation", required=self.mode == "model")
        if self.semantic_provider not in {"heuristic", "openai-compatible"}:
            raise ValueError("Unsupported semantic_provider")
        if self.max_classes < 1:
            raise ValueError("max_classes must be positive")
        if self.min_class_frame_count < 1:
            raise ValueError("min_class_frame_count must be positive")
        if self.vlm_timeout_seconds <= 0:
            raise ValueError("vlm_timeout_seconds must be positive")
        if self.mode == "model" and self.semantic_provider != "openai-compatible":
            raise ValueError(
                "model mode requires semantic_provider='openai-compatible'; "
                "heuristic semantics are only available in demo mode"
            )
        if self.mode == "demo" and self.semantic_provider != "heuristic":
            raise ValueError("demo mode requires semantic_provider='heuristic'")
        if self.semantic_provider == "openai-compatible":
            if not self.vlm_base_url.strip():
                raise ValueError(
                    "semantics.base_url is required for the openai-compatible provider"
                )
            if not self.vlm_model.strip():
                raise ValueError(
                    "semantics.model is required for the openai-compatible provider"
                )

    def readiness_problems(self) -> tuple[str, ...]:
        """Return local configuration problems without starting a model."""

        try:
            self.validate()
        except (TypeError, ValueError) as exc:
            return (str(exc),)
        if self.mode == "demo":
            return ()
        problems = [
            item
            for item in (
                self.reconstruction.executable_problem("reconstruction"),
                self.segmentation.executable_problem("segmentation"),
            )
            if item is not None
        ]
        return tuple(problems)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _section(document: dict[str, Any], name: str) -> dict[str, Any]:
    section = document.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"[{name}] must be a TOML table")
    return section


def _command_section(document: dict[str, Any], name: str) -> ExternalCommandConfig:
    section = _section(document, name)
    _reject_unknown(section, {"command", "timeout_seconds"}, name)
    raw_command = section.get("command", [])
    if not isinstance(raw_command, list) or any(
        not isinstance(item, str) for item in raw_command
    ):
        raise ValueError(f"{name}.command must be an array of strings")
    return ExternalCommandConfig(
        command=tuple(raw_command),
        timeout_seconds=section.get("timeout_seconds", 3600.0),
    )


def _reject_unknown(
    section: dict[str, Any], allowed: set[str], section_name: str
) -> None:
    unknown = set(section) - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown key(s) in [{section_name}]: {names}")
