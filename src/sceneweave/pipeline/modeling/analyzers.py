"""Scene-analysis backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import ScenePipelineConfig
from ..demo_analysis import DemoFrameAnalyzer
from ..inputs import select_keyframe
from .artifacts import write_json
from .contracts import SceneAnalysisOutput
from .reconstruction import load_reconstruction
from .runner import export_frames, run_stage
from .segmentation import load_segmentation


class DemoSceneAnalyzer:
    def analyze(
        self,
        frames: list[np.ndarray],
        output_dir: Path,
        config: ScenePipelineConfig,
    ) -> SceneAnalysisOutput:
        del output_dir
        keyframe_index = select_keyframe(frames)
        analysis = DemoFrameAnalyzer().analyze(frames[keyframe_index], config)
        return SceneAnalysisOutput(
            analysis=analysis,
            keyframe_index=keyframe_index,
            provenance={
                "reconstruction": {"backend": "demo"},
                "segmentation": {"backend": "demo"},
            },
            artifacts={},
            limitations=("demo geometry", "demo object clusters"),
        )


class ExternalModelSceneAnalyzer:
    def analyze(
        self,
        frames: list[np.ndarray],
        output_dir: Path,
        config: ScenePipelineConfig,
    ) -> SceneAnalysisOutput:
        root = output_dir / "model_stages"
        frame_records = export_frames(frames, root / "input")

        reconstruction_request = root / "reconstruction_request.json"
        write_json(
            reconstruction_request,
            {
                "schema": "sceneweave-reconstruction-request",
                "schema_version": "1.0",
                "frames": frame_records,
                "requirements": {
                    "metric_geometry": config.require_metric_geometry,
                    "multi_view_observations": True,
                },
            },
        )
        reconstruction_manifest = run_stage(
            "reconstruction",
            config.reconstruction,
            reconstruction_request,
            root / "reconstruction",
        )
        reconstruction = load_reconstruction(
            reconstruction_manifest,
            frames,
            require_metric=config.require_metric_geometry,
        )

        segmentation_request = root / "segmentation_request.json"
        write_json(
            segmentation_request,
            {
                "schema": "sceneweave-segmentation-request",
                "schema_version": "1.0",
                "frames": frame_records,
                "reconstruction_manifest": str(reconstruction_manifest.resolve()),
                "requirements": {
                    "instance_masks": True,
                    "cross_frame_tracking": len(frames) > 1,
                },
            },
        )
        segmentation_manifest = run_stage(
            "segmentation",
            config.segmentation,
            segmentation_request,
            root / "segmentation",
        )
        analysis, segmentation_backend = load_segmentation(
            segmentation_manifest,
            reconstruction,
            frames,
            min_object_points=config.min_object_points,
        )
        return SceneAnalysisOutput(
            analysis=analysis,
            keyframe_index=reconstruction.keyframe_index,
            provenance={
                "reconstruction": {
                    **reconstruction.backend,
                    "metric": reconstruction.metric,
                    "coordinate_system": reconstruction.coordinate_system,
                },
                "segmentation": segmentation_backend,
            },
            artifacts={"model_stages": "model_stages"},
        )
