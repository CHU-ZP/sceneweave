"""Pipeline configuration."""

from __future__ import annotations

import shutil
import tomllib
from dataclasses import asdict, dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class ModelCommand:
    command: tuple[str, ...] = ()
    timeout_seconds: float = 3600.0

    def validate(self, name: str, *, required: bool) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError(f"{name}.timeout_seconds must be positive")
        if not self.command:
            if required:
                raise ValueError(
                    f"{name}.command is required; run sceneweave --write-config"
                )
            return
        if any(not isinstance(token, str) or not token for token in self.command):
            raise ValueError(f"{name}.command contains an empty token")
        joined = " ".join(self.command)
        for placeholder in ("{request}", "{output}"):
            if placeholder not in joined:
                raise ValueError(f"{name}.command is missing {placeholder}")

    def executable_error(self, name: str) -> str | None:
        if not self.command:
            return f"{name}: command not configured"
        executable = Path(self.command[0]).expanduser()
        if executable.is_absolute():
            if not executable.is_file():
                return f"{name}: executable not found: {executable}"
        elif shutil.which(self.command[0]) is None:
            return f"{name}: executable not on PATH: {self.command[0]}"
        return None


@dataclass(frozen=True, slots=True)
class SemanticConfig:
    provider: Literal["demo", "openai-compatible"] = "openai-compatible"
    max_classes: int = 40
    min_class_frame_count: int = 2
    base_url: str = ""
    model: str = ""
    api_key_env: str = "SCENEWEAVE_VLM_API_KEY"
    timeout_seconds: float = 120.0
    strict_schema: bool = True

    def validate(self, mode: str) -> None:
        if self.provider not in {"demo", "openai-compatible"}:
            raise ValueError(f"unsupported semantic provider: {self.provider}")
        if self.max_classes < 1:
            raise ValueError("semantics.max_classes must be positive")
        if self.min_class_frame_count < 1:
            raise ValueError("semantics.min_class_frame_count must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("semantics.timeout_seconds must be positive")
        expected = "demo" if mode == "demo" else "openai-compatible"
        if self.provider != expected:
            raise ValueError(f"{mode} mode requires semantics.provider={expected!r}")
        if self.provider == "openai-compatible":
            if not self.base_url.strip():
                raise ValueError("semantics.base_url is required")
            if not self.model.strip():
                raise ValueError("semantics.model is required")


@dataclass(frozen=True, slots=True)
class ScenePipelineConfig:
    mode: Literal["model", "demo"] = "model"
    max_frames: int = 32
    max_image_size: int = 1280
    min_object_points: int = 16
    require_metric_geometry: bool = True
    reconstruction: ModelCommand = field(default_factory=ModelCommand)
    segmentation: ModelCommand = field(default_factory=ModelCommand)
    semantics: SemanticConfig = field(default_factory=SemanticConfig)

    # Demo backend parameters.
    sample_stride: int = 4
    segments: int = 6
    spatial_weight: float = 0.75
    min_region_fraction: float = 0.015
    seed: int = 7

    @classmethod
    def demo(cls, **overrides: Any) -> ScenePipelineConfig:
        values: dict[str, Any] = {
            "mode": "demo",
            "max_frames": 8,
            "max_image_size": 384,
            "require_metric_geometry": False,
            "semantics": SemanticConfig(provider="demo"),
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def from_toml(cls, path: str | Path) -> ScenePipelineConfig:
        config_path = Path(path).expanduser().resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"configuration not found: {config_path}")
        with config_path.open("rb") as handle:
            document = tomllib.load(handle)
        _reject_unknown_sections(document)
        pipeline = _table(document, "pipeline")
        _reject_unknown(
            pipeline,
            {
                "mode",
                "max_frames",
                "max_image_size",
                "min_object_points",
                "require_metric_geometry",
                "sample_stride",
                "segments",
                "spatial_weight",
                "min_region_fraction",
                "seed",
            },
            "pipeline",
        )
        config = cls(
            **pipeline,
            reconstruction=_command(document, "reconstruction"),
            segmentation=_command(document, "segmentation"),
            semantics=_semantics(document),
        )
        config.validate()
        return config

    @staticmethod
    def write_template(path: str | Path) -> Path:
        target = Path(path).expanduser().resolve()
        if target.exists():
            raise FileExistsError(f"config already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        template = (
            files("sceneweave.resources")
            .joinpath("model.toml")
            .read_text(encoding="utf-8")
        )
        target.write_text(template, encoding="utf-8")
        return target

    def validate(self) -> None:
        if self.mode not in {"model", "demo"}:
            raise ValueError(f"unsupported pipeline mode: {self.mode}")
        for name, value, minimum in (
            ("max_frames", self.max_frames, 1),
            ("max_image_size", self.max_image_size, 32),
            ("min_object_points", self.min_object_points, 1),
            ("sample_stride", self.sample_stride, 1),
            ("segments", self.segments, 2),
        ):
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
        if self.spatial_weight < 0:
            raise ValueError("spatial_weight cannot be negative")
        if not 0 <= self.min_region_fraction < 1:
            raise ValueError("min_region_fraction must be in [0, 1)")
        model_run = self.mode == "model"
        self.reconstruction.validate("reconstruction", required=model_run)
        self.segmentation.validate("segmentation", required=model_run)
        self.semantics.validate(self.mode)

    def readiness_errors(self) -> tuple[str, ...]:
        try:
            self.validate()
        except (TypeError, ValueError) as exc:
            return (str(exc),)
        if self.mode == "demo":
            return ()
        errors = (
            self.reconstruction.executable_error("reconstruction"),
            self.segmentation.executable_error("segmentation"),
        )
        return tuple(item for item in errors if item is not None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _reject_unknown_sections(document: dict[str, Any]) -> None:
    allowed = {"pipeline", "reconstruction", "segmentation", "semantics"}
    unknown = set(document) - allowed
    if unknown:
        raise ValueError(
            f"unknown configuration sections: {', '.join(sorted(unknown))}"
        )


def _table(document: dict[str, Any], name: str) -> dict[str, Any]:
    value = document.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"[{name}] must be a table")
    return value


def _command(document: dict[str, Any], name: str) -> ModelCommand:
    section = _table(document, name)
    _reject_unknown(section, {"command", "timeout_seconds"}, name)
    command = section.get("command", [])
    if not isinstance(command, list) or any(
        not isinstance(item, str) for item in command
    ):
        raise ValueError(f"{name}.command must be an array of strings")
    return ModelCommand(
        command=tuple(command),
        timeout_seconds=section.get("timeout_seconds", 3600.0),
    )


def _semantics(document: dict[str, Any]) -> SemanticConfig:
    section = _table(document, "semantics")
    allowed = {
        "provider",
        "max_classes",
        "min_class_frame_count",
        "base_url",
        "model",
        "api_key_env",
        "timeout_seconds",
        "strict_schema",
    }
    _reject_unknown(section, allowed, "semantics")
    return SemanticConfig(**section)


def _reject_unknown(section: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"unknown keys in [{name}]: {', '.join(sorted(unknown))}")
