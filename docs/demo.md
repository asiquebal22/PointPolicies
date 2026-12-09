# README demonstration media

The homepage uses the [four-panel layout](#four-panel-homepage-demo): original
initial frame and instruction, predicted point trajectories, original demonstration,
and predicted-action MuJoCo execution. Its source, split, checkpoint identity and
saved anchor are retained in the caption and provenance. The original two-panel
renderer is also documented below.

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

## Four-panel homepage demo

The selected example is `pick_place_color_2cam_randomized__house_7328__00000019__exo_camera_1`,
verified as **train** in the checkpoint run's frozen manifest. Its exact instruction
is “Pick up the timekeeper and place it in or on the tan ashtray.”

The top-left image is original dataset frame 0 and remains fixed. Top-right shows
the saved model-predicted points with motion trails; context/surface outputs remain
fixed. Bottom-left is original MolmoSpaces dataset video, not a replay of recorded
commands. Bottom-right is actual MuJoCo execution of the matching predicted
commands in the reconstructed scene, not prescribed object motion.

The experimental phase-balanced checkpoint has SHA-256
`3379163d00cedaa271bb7bf0e04afed2f0273e2bddfb9fb0cd00935f78e9f0ef`.
It is not the newer grasp-relative-pose checkpoint currently being trained. The
released repository backends remain trajectory-only; the demo does not imply that
the experimental action trainer is included.

The loop samples original source-frame identities and exact saved point predictions
at eight display frames per second. The dataset's saved video timestamps, shared
with the trajectory labels, determine alignment; the source container average-FPS
clock differs by up to 0.066 seconds over this example. There is no guessed frame
offset, point interpolation, trajectory smoothing, or speed-up. The replay's 64px
diagnostic header is cropped for presentation; its camera image is preserved.
Only the common source/forecast/action time span is shown, omitting the replay's
extra settling tail. The MP4 retains 1000px width; the looping GIF is spatially
reduced to 800px and uses a 128-color palette for a compact README image.

The predicted replay meets its stable pick-and-place criterion. The separate
recorded-command control replay does **not** meet that stricter settling criterion,
although its final official task/support flags are true. Its outcome and the
predicted outcome are retained in the provenance JSON. These are selected-example
observations, not a controlled superiority claim or aggregate benchmark result.
Scene restoration uses saved poses/assets/state and is not a bit-exact restoration
of the original simulator state and RNG.

Reproduce locally with the exported source bundle and matching replay directories:

```bash
python tools/four_panel_demo.py \
  --bundle /path/to/PointPolicies_selected_demo.zip \
  --replay /path/to/molmo_action_replay/outputs/20261209T202732_525326Z \
  --replay-bundle /path/to/molmo_action_replay/bundles/server_8a5be49610a46da0 \
  --output docs/media/pointpolicies_demo.gif --fps 8 --width 1000
```

The renderer checks source file hashes, verified split membership, video ID,
checkpoint hash, anchor, frame counts, clocks, and replayed command values before
rendering. A GIF, MP4 and provenance JSON are produced. No model inference,
training, downloads, action correction, or new physics rollout occurs.
