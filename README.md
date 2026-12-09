# PointPolicies

**Language-Conditioned Point World Models for Robot Learning**

Research code for predicting joint 3D point trajectories from an initial RGB image,
initial scene points, and a language instruction. The model represents the manipulated
object, gripper, context objects such as a destination bowl, and supporting surfaces.

**Status:** the trajectory forecasting workflow is included here. Action prediction,
grasp refinement, and successful policy execution remain ongoing experiments; they
are not part of this initial repository snapshot. Predicted trajectories are not
automatically successful demonstrations. This release does not take candidate robot
actions as inputs or establish action-conditioned physical simulation.

## Demonstration

![Initial observation, predicted point trajectories, recorded demonstration, and predicted-action MuJoCo rollout](docs/media/pointpolicies_demo.gif?v=2)

**Instruction:** “Pick up the timekeeper and place it in or on the tan ashtray.”

A verified **MolmoSpaces training example**, starting at the original frame 0.
Top: original initial image and instruction; saved joint point forecasts.
Bottom: original simulated demonstration; predicted commands executed in a
reconstructed MuJoCo scene. This uses an **experimental phase-balanced joint
action/trajectory checkpoint**; the released trajectory backends are listed below.

[Watch the MP4](docs/media/pointpolicies_demo.mp4) ·
[Example provenance](docs/media/pointpolicies_demo.json) ·
[Rendering details](docs/demo.md#four-panel-homepage-demo) ·
[Source dataset: MolmoMotion-1M](https://huggingface.co/datasets/allenai/molmo-motion-1m)

## Models

| `--model` | Predicted motion | Scene context | Existing checkpoint schema |
|---|---|---|---|
| `static-context` (default) | Object and gripper | Context/surface XYZ remain exactly at their initial positions | 3 |
| `joint-context` | Object, gripper, context, surface | All four roles are predicted | 2 |
| `object-gripper` | Object and gripper | Historical baseline without additional context points | 1 |

The fixed-context assumption is appropriate only when the relevant context and
surfaces remain static in the reference frame. It does not model a movable bowl,
deformable surface, or the consequences of contact. All variants use shared attention
over initial point features, image patches, and frozen language features.

## Setup

Use Python 3.10 or 3.11. Select an existing PyTorch environment, or create one:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On a server, select the PyTorch build appropriate for its CUDA installation before
installing the remaining requirements. The launcher uses the active interpreter;
it does not replace packages automatically. Video overlays additionally require
`ffmpeg` and `ffprobe` on `PATH`. MuJoCo is not required for trajectory training.
The portable launcher adapts the equivalent frame-passthrough flag for FFmpeg
versions that removed `-vsync`; the underlying source-clock checks remain enabled.

## Train on prepared records

Datasets and trained weights are not included. Use the existing merged manifest
containing the original object/gripper tracks and optional context augmentations.
See [the data contract](docs/data.md) for required arrays and provenance.

From the repository root, point these variables at your actual files and output drive:

```bash
export POINTPOLICIES_MANIFEST=/path/to/training_manifest.json
export POINTPOLICIES_WORK=/path/to/pointpolicies_training

python run.py config --model static-context \
  --manifest "$POINTPOLICIES_MANIFEST" --work-dir "$POINTPOLICIES_WORK" \
  --device cuda:0 --output config.local.json
python run.py check --config config.local.json
python -u run.py train --config config.local.json
```

The configuration command records paths; it does not copy or regenerate data.
Configuration paths are resolved relative to the JSON file. Change the device,
batch size, epochs, and output drive in that file as needed. Existing configurations
are never overwritten by the configuration command.
Generated configurations record their model variant, which the launcher selects
automatically. For older configurations without that field, supply `--model` explicitly.

To keep training running after an SSH disconnection:

```bash
nohup python -u run.py train --config config.local.json > training.log 2>&1 < /dev/null &
tail -n 30 -F training.log
```

Resume the same run with `--resume latest`. For a new static-context run initialized
from compatible four-role weights, use `--initialize-from /full/path/checkpoint.pt`.
Initialization starts a fresh optimizer; resuming restores the optimizer and schedule.

## Predict and visualize

Change `INDEX` to select another example. By default, indices refer to the requested
split across both sources in the frozen manifest; list the examples first if needed.

```bash
INDEX=13
python run.py list --config config.local.json --split test
python run.py predict --config config.local.json \
  --checkpoint latest --split test --index "$INDEX" --device cpu --overlay
```

`latest` selects the most recently modified checkpoint **within the configured
latest run**, excluding the text-feature file. For a deliberate choice, supply
`--checkpoint best.pt`, `--checkpoint last.pt`, or an absolute checkpoint path.
If omitted, the checkpoint defaults to `best.pt`, selected using validation data.

Each prediction prints its instruction, checkpoint, and output directory. Outputs:

- `prediction.npz`: predicted XYZ, times, point identities, roles, and visibility.
- `prediction.json`: conditioning, source, checkpoint hash, and static assumptions.
- `trajectories.html`: interactive 3D trajectories.
- `overlay.mp4`: complete source-clock video overlay when `--overlay` is requested
  and the saved record includes video and camera information.

To use an existing run without changing a training configuration:

```bash
python run.py predict --model static-context \
  --run-dir /full/path/to/run --checkpoint last.pt \
  --split test --index 0 --device cpu --overlay
```

Use `--model joint-context` or `--model object-gripper` for those checkpoints.
Keep the run's `frozen_manifest.json` and `text_features.pt` alongside its checkpoint.
Source checks remain enabled; incompatible checkpoints fail explicitly.

New scenes can be forecast without future video using `--input initial_points.npz`,
`--image initial_rgb.png`, `--instruction "..."`, `--duration 8`, and `--fps 15`.
The initial-point file must include metric XYZ and role/entity identities; an RGB
frame alone is insufficient. See [inference inputs](docs/data.md#initial-only-inference).

## Evaluate and understand the objective

```bash
python run.py evaluate --config config.local.json \
  --checkpoint best.pt --split test --device cuda:0
```

Reports include ADE/FDE in millimeters, stationary baselines, per-source results,
and role-specific losses. Static-context checkpoint selection uses source-balanced
object/gripper validation ADE; the test split never selects a checkpoint.

Plot completed epochs from a context-aware run without rereading the dataset:

```bash
python plot_losses.py --run-dir /full/path/to/run
```

This saves `plots/role_losses.png` inside that run, with separate panels for each
role's training/validation loss, contribution, and validation ADE/FDE.

Training retains examples with original-only, surface-only, context-only, and combined
coverage. Missing labels are masked rather than replaced or silently filtered out.
Role scales are estimated from training labels only. Fixed context/surface errors
are diagnostics with zero optimized contribution; their geometry still conditions
the object/gripper forecast. See [the objective](docs/objective.md) for the exact
normalization and its consequences.

## Repository organization

```text
run.py                    Portable launcher and checkpoint selection
configs/                  Editable, machine-independent configuration templates
backends/static-context/  Frozen trajectory trainer (default)
backends/joint-context/   Frozen four-role learned-motion trainer
backends/object-gripper/  Frozen historical two-role baseline
backends/SOURCE_SNAPSHOTS.json  Per-file source identities
docs/                     Data contract, objective, and research status
tests/                    Source preservation and portable workflow checks
```

Backend Python files are preserved byte-for-byte for checkpoint compatibility.
Historical helper scripts inside those snapshots may contain the original lab's
paths; use the top-level launcher and templates for portable operation. Do not add
Python files to a frozen backend: its checkpoint identity hashes every `.py` file.

## Reproducibility and scope

The prepared corpus contains 41,154 records: 33,291 training, 3,681 validation, and
4,182 test examples from DROID and MolmoSpaces. Context coverage differs substantially
between sources. These are corpus counts, not counts of successful predicted grasps.
Original 2D destination packets remain in the source archives; this trainer's
position objective supervises supported 3D labels, not those auxiliary 2D packets.

Some added context labels are calibrated learned-depth and rigid-tracking estimates,
not original simulator ground truth. Preserve their provenance and validity masks.
Auditing checks structural integrity and identity; it does not establish physical
accuracy. See [research status](docs/status.md) before interpreting results.

This is independently developed research code, not the official PointWAM or PointWorld
implementation. Apart from the selected demonstration clip above, no recordings, trained weights,
simulator assets, credentials, or personal runtime configurations are distributed. Software licensing and formal paper
citation metadata are pending author review; no third-party data rights are granted.
