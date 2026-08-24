import sys
from pathlib import Path

import numpy as np
from PIL import Image

from sceneweave import ModelCommand, ScenePipeline, ScenePipelineConfig, SemanticConfig


class GroundedTwoObjectProvider:
    name = "model-test-vlm"

    def identify_objects(self, frame):
        del frame
        return ["chair", "desk"]

    def canonicalize_classes(self, classes):
        return {item: item for item in classes}

    def describe_scene(self, frames):
        return {
            "label": "workspace",
            "description": f"A model-tested workspace in {len(frames)} frames.",
        }

    def describe_region(self, crop, candidate_classes, context):
        assert crop.size
        assert candidate_classes[:2] == ["chair", "desk"]
        label = ["chair", "desk"][context["region_id"]]
        return {
            "semantic_class": label,
            "function": ["seating", "work_surface"][context["region_id"]],
            "description": f"Tracked {label} instance.",
            "confidence": 0.95,
        }

    def propose_hyperedges(self, objects, frames):
        del objects, frames
        return {
            "relations": [
                {
                    "key": "chair_desk",
                    "relation_type": "co_functional_with",
                    "region_ids": [0, 1],
                    "description": "Chair and desk form a work area.",
                    "confidence": 0.9,
                }
            ],
            "kits": [],
            "basic_units": [
                {
                    "key": "work_area",
                    "label": "work_area",
                    "member_region_ids": [0, 1],
                    "description": "A seated work area.",
                    "roles": [
                        {"region_id": 0, "role": "seat"},
                        {"region_id": 1, "role": "surface"},
                    ],
                    "relation_keys": ["chair_desk"],
                    "kit_keys": [],
                    "child_unit_keys": [],
                }
            ],
            "high_level_units": [],
        }

    def validate_unit(self, unit, objects):
        del objects
        return {
            "is_valid": len(unit["member_region_ids"]) >= 2,
            "rejection_reason": "",
        }


def _write_adapter(path: Path) -> None:
    path.write_text(
        """\
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

request_path = Path(sys.argv[1])
output = Path(sys.argv[2])
request = json.loads(request_path.read_text())
frames = request["frames"]
height = frames[0]["height"]
width = frames[0]["width"]
ys, xs = np.mgrid[0:height, 0:width]
xy = np.stack([xs.ravel(), ys.ravel()], axis=1)
stage = os.environ["SCENEWEAVE_STAGE"]

if stage == "reconstruction":
    points = np.stack(
        [xs.ravel() / width, ys.ravel() / height, np.ones(height * width)],
        axis=1,
    )
    colors = np.asarray(Image.open(frames[0]["path"]).convert("RGB")).reshape(-1, 3)
    np.save(output / "points.npy", points)
    np.save(output / "colors.npy", colors)
    np.save(output / "observation_point_indices.npy", np.tile(np.arange(len(points)), len(frames)))
    np.save(output / "observation_frame_indices.npy", np.repeat(np.arange(len(frames)), len(points)))
    np.save(output / "observation_pixel_xy.npy", np.tile(xy, (len(frames), 1)))
    manifest = {
        "schema": "sceneweave-reconstruction",
        "schema_version": "1.0",
        "backend": {
            "name": "test-reconstructor",
            "model": "dense-test-model",
            "checkpoint": "test-checkpoint",
            "device": "cpu",
        },
        "metric": True,
        "coordinate_system": "right-handed, metres, +z forward",
        "keyframe_index": 0,
        "artifacts": {
            "points": "points.npy",
            "colors": "colors.npy",
            "observation_point_indices": "observation_point_indices.npy",
            "observation_frame_indices": "observation_frame_indices.npy",
            "observation_pixel_xy": "observation_pixel_xy.npy",
        },
    }
else:
    tracks = []
    for track_id, bounds in [("left", (0, width // 2)), ("right", (width // 2, width))]:
        observations = []
        for frame in frames:
            mask = np.zeros((height, width), dtype=bool)
            mask[:, bounds[0]:bounds[1]] = True
            mask_name = f"mask_{track_id}_{frame['index']}.npy"
            np.save(output / mask_name, mask)
            observations.append({"frame_index": frame["index"], "mask": mask_name})
        tracks.append({
            "track_id": track_id,
            "label_hint": "",
            "score": 0.99,
            "observations": observations,
        })
    manifest = {
        "schema": "sceneweave-instance-segmentation",
        "schema_version": "1.0",
        "backend": {
            "name": "test-segmenter",
            "model": "tracking-test-model",
            "checkpoint": "test-checkpoint",
            "device": "cpu",
        },
        "tracks": tracks,
    }

(output / "manifest.json").write_text(json.dumps(manifest))
""",
        encoding="utf-8",
    )


def test_external_models_fuse_multiview_masks_and_run_full_pipeline(tmp_path):
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    for index in range(2):
        image = np.zeros((12, 16, 3), dtype=np.uint8)
        image[:, :8] = (180 + index, 30, 30)
        image[:, 8:] = (30, 40, 180 + index)
        Image.fromarray(image).save(input_dir / f"frame_{index}.png")
    adapter = tmp_path / "model_adapter.py"
    _write_adapter(adapter)
    command = ModelCommand(
        command=(sys.executable, str(adapter), "{request}", "{output}"),
        timeout_seconds=30,
    )
    config = ScenePipelineConfig(
        max_frames=2,
        max_image_size=64,
        min_object_points=8,
        reconstruction=command,
        segmentation=command,
        semantics=SemanticConfig(
            base_url="http://unused.local/v1",
            model="injected-test-model",
        ),
    )

    result = ScenePipeline(semantic_provider=GroundedTwoObjectProvider()).run(
        input_dir, tmp_path / "run", config
    )

    assert result.summary["mode"] == "model"
    assert result.summary["models"]["reconstruction"]["metric"] is True
    assert result.summary["models"]["reconstruction"]["model"] == "dense-test-model"
    assert result.summary["models"]["segmentation"]["model"] == ("tracking-test-model")
    assert result.summary["hyperedges"]["functional_relations"] == 1
    assert result.summary["hyperedges"]["basic_units"] == 1
    assert (tmp_path / "run/model_stages/reconstruction/manifest.json").is_file()
    assert (tmp_path / "run/model_stages/segmentation/manifest.json").is_file()
    object_nodes = [
        node for node in result.graph.nodes.values() if node.kind == "object"
    ]
    assert len(object_nodes) == 2
    assert all(
        node.metadata["region_type"] == "instance_track" for node in object_nodes
    )
    assert all(node.metadata["sampled_point_count"] == 96 for node in object_nodes)
    scene_node = next(
        node for node in result.graph.nodes.values() if node.kind == "scene"
    )
    assert scene_node.metadata["metric_geometry"] is True
    assert scene_node.metadata["geometry_type"] == "multi_view_reconstruction"
