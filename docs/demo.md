# README demonstration media

The homepage animation should pair an original recorded demonstration on the left
with the matching saved model-predicted 3D points on the right. Use a looping GIF
embedded with a relative Markdown image link. Keep the example's source, split,
checkpoint identity, and saved anchor explicit in the caption/provenance.

The exporter is `tools/readme_demo.py`. It performs no inference or physics replay.
It does not substitute ground-truth points, shift anchors, interpolate predictions,
or claim that predicted actions succeeded. Context and surface points retain their
saved model outputs, including exact static coordinates for a fixed-context model.

## Package an existing server prediction

Run on the machine containing the saved forecast **and its original video/record**:

```bash
python tools/readme_demo.py pack \
  --prediction /full/path/to/saved/prediction_folder \
  --require-split train \
  --output "$HOME/PointPolicies_demo.zip"
```

The folder must contain `prediction.npz` and `prediction.json`; the latter identifies
the original recorded video and point record. Source hashes are checked where
available. Initial-only forecasts without a recorded demonstration are rejected.
`--require-split train` additionally verifies the dataset/video identity, source
fields, and split against the checkpoint run's `frozen_manifest.json`. A folder
name such as `training_example_checks` alone is not treated as proof of membership.
The source and split are displayed in the animation and retained in its JSON.

The ZIP contains exactly three files: the original video, saved point prediction,
and a small source/timing manifest. It does not package model weights, full training
data, robot assets, or private machine paths. The saved prediction's original arrays
are copied without modification.

## Render the animation

On a machine with the repository's plotting/video requirements installed:

```bash
python tools/readme_demo.py render \
  --bundle "$HOME/Downloads/PointPolicies_demo.zip" \
  --output docs/media/trajectory_demo.gif --fps 10 --width 1000
```

Each display frame uses a matched native source-video/prediction pair. Only the
display cadence is reduced for a compact GIF; prediction coordinates are not
resampled or smoothed. The timestamp and original source-frame index are visible.
Saved frame count and the encoded constant-rate source clock must agree. No offset
or playback-time correction is guessed. A nonzero saved anchor is retained and
reported, rather than being mislabeled as the original video's first frame.

The GIF loops automatically and includes point-role colors and the instruction.
The adjacent JSON records source/checkpoint hashes, split, anchor, and display
settings. Rendering alone is not evidence of accurate trajectories or task success.

Inspect the complete loop before publishing. Then embed it near the top of README:

```markdown
![Recorded demonstration and predicted 3D point trajectories](docs/media/trajectory_demo.gif)
```

The caption should name the dataset and split and distinguish the released model
from an experimental checkpoint when applicable. Preserve dataset attribution;
do not present a simulated demonstration as a real-robot recording.
