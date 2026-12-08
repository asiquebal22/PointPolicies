# Prepared data contract

Use the prepared joint-training manifest. Download, segmentation, tracking, depth
estimation, and simulator reconstruction are separate pipelines and are not bundled
in this trajectory repository snapshot. This launcher never regenerates them.

## Manifest

JSON object with a `records` list. Every record identifies its original source,
episode, split group, split, instruction, point archive, and initial RGB image:

```json
{
  "records": [{
    "dataset": "molmospaces",
    "episode_id": "example-episode",
    "video_id": "example-view",
    "split_group": "molmospaces/example-house",
    "split": "train",
    "instruction": "Pick up the cup and place it in the bowl",
    "record": "examples/example/tracks.npz",
    "initial_image": "examples/example/initial_rgb.png"
  }]
}
```

File paths are relative to the manifest file unless absolute. Keep original
`record_sha256`, `initial_image_sha256`, video identities, and augmentation provenance
fields when present. Separate train/validation/test records must use disjoint split
groups according to the source split policy. The audit rejects inconsistent groups,
malformed labels, changed hashes, and unsupported anchors. It retains partial
coverage rather than silently changing the corpus.

## Original NPZ arrays

`T`: source timestamps; `N`: original points. Scalar string fields are NumPy strings,
not Python pickles; archives are loaded with `allow_pickle=False`.

| Field | Shape / meaning |
|---|---|
| `xyz_m` | `T,N,3` floating-point positions |
| `valid_3d` | `T,N` valid XYZ labels |
| `roles` | `N` integers: 0 object, 1 gripper |
| `entity_ids`, `point_ids` | `N` persistent identities, unique point IDs |
| `initial_rgb` | `N,3` uint8 color |
| `initial_rgb_valid` | `N` color-valid mask |
| `times_s`, `time_valid` | `T` physical timestamps and support mask |
| `video_times_s` | `T` source-video timestamps for context alignment/overlays |
| `anchor_frame` | Scalar saved initial frame index |
| `visible`, `visibility_known` | `T,N` visibility target and known-label mask |
| `instruction` | Scalar string, identical to manifest instruction |
| `units` | Scalar `meters` |
| `coordinate_frame` | Scalar `initial_camera_opencv` |

The model consumes only the saved anchor and requested relative future times.
Training uses supported native timestamps after that anchor. It does not substitute
a later frame for missing initial geometry. A legacy record's saved anchor can be
nonzero: inspect `anchor_frame`; it is not automatically video frame zero.

## Optional 3D context augmentation

The existing merged format keeps original arrays and appends separate `context_*`
arrays in the same archive. `M` is the number of added points:

- `context_schema`: `observed_context_3d_v1`.
- `context_xyz_m`, `context_valid_3d`, `context_visible`,
  `context_visibility_known`: `T,M,3` or `T,M` as appropriate.
- `context_roles`: `M` strings `object`, `context_object`, or `support_surface`;
  additional `object` points are mapped to model role 2, context object.
- `context_entity_ids`, `context_point_ids`, `context_initial_rgb`,
  `context_initial_rgb_valid`: corresponding added-point metadata. Entity IDs must
  not overlap the original groups.
- `context_anchor_frame`, `context_video_times_s`, `context_units`,
  `context_coordinate_frame`: must match original anchor, clock, units, and frame.

The loader maps added context objects to role 2 and support surface to role 3.
Original-only, surface-only, context-only, and combined examples are all retained.
Only initially supported finite points enter the forecast; future invalid targets
remain masked. Added tracks must not be promoted to ground truth merely because
they passed a file-integrity audit. Keep depth/calibration/rigidity provenance.

For overlays, preserve `xy`, `context_xy`, `K`, `T_camera_from_reference`,
`video_times_s`, and the manifest's `video` field. The renderer checks source clock
alignment and stops on discrepancies instead of guessing a temporal offset.
Auxiliary original 2D destination annotations are preserved in source files but are
not an additional optimized 2D destination loss in these trainers.

## Initial-only inference

`--input` accepts a separate NPZ containing `initial_xyz` (`N,3`, finite meters in the
initial OpenCV camera frame), `initial_rgb` (`N,3`, uint8), `initial_rgb_valid` (`N`),
`roles` (`N`, integer role IDs), and `entity_ids` (`N`). Optional `point_ids` must be
unique. Object and gripper points are required. Supply the image, instruction,
duration, and requested frame rate separately. No future video is used.

An initial-only prediction produces a 3D HTML visualization; overlaying a recorded
video requires an existing record with the original camera and video metadata.

## Existing run portability

Keep `best.pt` or `last.pt`, `frozen_manifest.json`, and `text_features.pt` together.
Frozen manifests contain resolved data paths; moving data to another machine
requires deliberate path migration. Do not edit frozen labels or disable identity
checks to make a mismatched run load. Reusing a trained checkpoint in a new initial
scene requires no training manifest but does require its frozen text-feature file.
Unseen instructions use the same pinned MPNet model, potentially downloading it.
Only load trusted checkpoints: optimizer-bearing PyTorch files use pickle loading.
