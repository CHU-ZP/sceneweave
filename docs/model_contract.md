# Heavy model adapter contract

SceneWeave deliberately keeps reconstruction and segmentation frameworks out of
its lightweight environment. Each configured command may use its own Python,
CUDA, PyTorch, checkpoints, and repository. SceneWeave starts it without a shell
and replaces two command tokens:

- `{request}`: absolute path to a JSON request;
- `{output}`: absolute path to an existing stage output directory.

The same values are also available as `SCENEWEAVE_REQUEST` and
`SCENEWEAVE_OUTPUT`. `SCENEWEAVE_STAGE` is `reconstruction` or `segmentation`.
The command must exit with code zero and create `{output}/manifest.json`.

This boundary is model-agnostic. A dense multi-view model, photogrammetry
system, or another reconstruction stack is acceptable if it emits the exact
contract below. Likewise, any instance segmentation plus tracking stack is
acceptable if it emits the required per-frame masks.

## Reconstruction request

```json
{
  "schema": "sceneweave-reconstruction-request",
  "schema_version": "1.0",
  "frames": [
    {"index": 0, "path": "/abs/frame_000000.png", "width": 1280, "height": 720}
  ],
  "requirements": {
    "metric_geometry": true,
    "multi_view_observations": true
  }
}
```

The adapter must not resize or reorder these frames unless it maps its results
back to the supplied pixel coordinates and frame indices.

## Reconstruction output

```json
{
  "schema": "sceneweave-reconstruction",
  "schema_version": "1.0",
  "backend": {
    "name": "adapter-name",
    "model": "model-name-and-version",
    "checkpoint": "checkpoint-name-or-hash",
    "device": "cuda:0"
  },
  "metric": true,
  "coordinate_system": "right-handed, metres, +z forward, +y down",
  "keyframe_index": 0,
  "artifacts": {
    "points": "points.npy",
    "colors": "colors.npy",
    "observation_point_indices": "observation_point_indices.npy",
    "observation_frame_indices": "observation_frame_indices.npy",
    "observation_pixel_xy": "observation_pixel_xy.npy"
  }
}
```

All artifact paths are relative to the reconstruction manifest and may not
escape its directory. Arrays are loaded with `allow_pickle=False`:

| Artifact | Shape | Dtype/meaning |
|---|---:|---|
| `points.npy` | `[N, 3]` | finite world-space XYZ |
| `colors.npy` | `[N, 3]` | RGB numeric values in `[0, 255]` |
| `observation_point_indices.npy` | `[M]` | integer index into `points` |
| `observation_frame_indices.npy` | `[M]` | integer input-frame index |
| `observation_pixel_xy.npy` | `[M, 2]` | integer pixel `(x, y)` in that frame |

The observation table is what makes multi-view mask-to-geometry fusion
possible. Multiple rows may refer to the same reconstructed point.

## Segmentation request

```json
{
  "schema": "sceneweave-segmentation-request",
  "schema_version": "1.0",
  "frames": [
    {"index": 0, "path": "/abs/frame_000000.png", "width": 1280, "height": 720}
  ],
  "reconstruction_manifest": "/abs/reconstruction/manifest.json",
  "requirements": {
    "instance_masks": true,
    "cross_frame_tracking": true
  }
}
```

`cross_frame_tracking` is false for a single image. For video or an image
sequence, one physical object must keep one `track_id` across observations.

## Segmentation output

```json
{
  "schema": "sceneweave-instance-segmentation",
  "schema_version": "1.0",
  "backend": {
    "name": "adapter-name",
    "model": "model-name-and-version",
    "checkpoint": "checkpoint-name-or-hash",
    "device": "cuda:0"
  },
  "tracks": [
    {
      "track_id": "object-0001",
      "label_hint": "chair",
      "score": 0.97,
      "observations": [
        {"frame_index": 0, "mask": "masks/object-0001/frame-000000.npy"}
      ]
    }
  ]
}
```

Each mask is a 2D NumPy array with the exact height and width of its referenced
input frame. Boolean and zero/nonzero numeric arrays are accepted. Empty masks,
duplicate track IDs, out-of-range frames, invalid confidence values, path
traversal, and tracks without enough reconstructed points are rejected.

## Fusion and strictness

SceneWeave joins a track mask to every reconstruction observation at the same
frame and pixel, unions the corresponding 3D point IDs across frames, resolves
overlap by track confidence, and produces one grounded object cloud per retained
track. `pipeline.min_object_points` controls the minimum support.

Production `model` mode additionally requires:

1. both external commands;
2. metric reconstruction when `require_metric_geometry = true`;
3. non-empty model/backend/checkpoint/device provenance;
4. an OpenAI-compatible vision-language endpoint;
5. complete structured VLM responses for scene and object semantics.

There is no appearance or heuristic fallback in this mode. Missing models,
malformed artifacts, failed commands, empty inference, and incomplete VLM
responses stop the run with a specific error while preserving stage logs.
