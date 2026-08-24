# Model adapter interface

Reconstruction and segmentation run as external commands. In each configured
command, SceneWeave replaces:

- `{request}` with the request JSON path;
- `{output}` with the stage output directory.

The same paths are available in `SCENEWEAVE_REQUEST` and `SCENEWEAVE_OUTPUT`.
`SCENEWEAVE_STAGE` contains `reconstruction` or `segmentation`. A successful
command exits with code `0` and writes `{output}/manifest.json`.

## Reconstruction

Request:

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

Manifest:

```json
{
  "schema": "sceneweave-reconstruction",
  "schema_version": "1.0",
  "backend": {
    "name": "adapter-name",
    "model": "model-name",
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

| Artifact | Shape | Content |
|---|---:|---|
| `points.npy` | `[N, 3]` | finite XYZ coordinates |
| `colors.npy` | `[N, 3]` | RGB values in `[0, 255]` |
| `observation_point_indices.npy` | `[M]` | point indices |
| `observation_frame_indices.npy` | `[M]` | input-frame indices |
| `observation_pixel_xy.npy` | `[M, 2]` | integer pixel coordinates `(x, y)` |

Artifact paths are relative to the manifest. NumPy arrays must not contain
pickled objects. Pixel coordinates must refer to the original input frames.

## Segmentation

Request:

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

Manifest:

```json
{
  "schema": "sceneweave-instance-segmentation",
  "schema_version": "1.0",
  "backend": {
    "name": "adapter-name",
    "model": "model-name",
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

Each mask is a two-dimensional NumPy array matching its input frame. A tracked
object keeps the same `track_id` across frames. The pipeline maps mask pixels to
reconstruction observations, merges their point IDs, and assigns overlapping
points to the higher-confidence track.
