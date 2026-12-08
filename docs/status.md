# Research status

This repository records the trajectory-model stage of PointPolicies. It separates
software checks from evidence of task success.

| Component | Included status |
|---|---|
| Initial-observation and language-conditioned point forecasting | Included |
| Historical object/gripper baseline | Included |
| Joint prediction of all four point roles | Included historical variant |
| Fixed initial context/surface with dynamic object/gripper prediction | Included default variant |
| Partial context masks, per-role logs, ADE/FDE and stationary baselines | Included |
| Recorded action prediction and action/trajectory consistency | Ongoing experiments outside this snapshot |
| Phase-balanced action/grasp training | Ongoing experiments outside this snapshot |
| Reliable generated grasps and successful imitation learning | Not established |
| Candidate-action-conditioned dynamics or policy learning inside imagination | Future work |

The default is a task-conditioned trajectory forecaster. It cannot answer what would
happen under an arbitrary supplied action sequence. Qualitatively plausible point
motion can coexist with grasp errors, collisions, or an unsupported placement.

In native-scene replay experiments, predicted approaches and closure sometimes
missed the object sufficiently to prevent lifting. Those experiments motivate
ongoing grasp and control work; they do not validate the forecasts as expert actions.
No simulator or real-robot success rate is claimed by this initial repository.

The static-context assumption avoids optimizing small estimated context drift, but
cannot represent context objects that move during the task. Scene conditioning also
does not itself enforce containment, stable support, collision avoidance, or contact.

The corpus combines real DROID recordings with simulated MolmoSpaces examples.
Context coverage is substantially richer for MolmoSpaces. Report results separately
by source and role, with valid-label counts and estimation provenance; aggregate
results alone can hide these differences. Frozen source code and deterministic
sampling aid reproducibility, while exact results still depend on data, software
versions, hardware, and the checkpoint.

The initial repository does not package model weights, data-extraction pipelines,
robot assets, or the current action/grasp experiments. Those remain in the working
research directories until independently documented and checked for release.
