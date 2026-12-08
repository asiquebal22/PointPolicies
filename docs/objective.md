# Trajectory objective

The model receives initial observations and requested future times. It does not
receive future frames, future points, ground-truth phases, or candidate actions.

For role `r` and example `b`, average squared Euclidean position error over its valid
future point/timestamps after dividing each coordinate residual by the role's
training-only displacement RMS `s_r`. Average this value over examples with support
for that role to obtain `P_r`. The result is dimensionless; it is not ADE in meters.

For the static-context model, let `R` be the number of roles with any valid future
3D support in the current batch, including static roles. The optimized loss is

```text
L_position = (P_object + P_gripper) / R
L_visibility = sum(dynamic known-label BCE) / max(number of all known labels, 1)
L_total = L_position + visibility_weight * L_visibility
```

An unsupported dynamic role contributes nothing. The default visibility weight is
0.05. Context and surface position/visibility numerators contribute zero. Their
original denominators are retained to preserve the earlier model's dynamic-role
gradient coefficients. Consequently, label coverage can change a dynamic role's
coefficient: a batch containing all four supported roles divides position by four;
a batch supporting just object and gripper divides by two. This normalization is
explicitly retained for experimental continuity, not a claim of optimal weighting.

Static output XYZ equals initial XYZ at every requested time. Static visibility
logits are zero (probability 0.5, unsupervised), not a claim that the points are
visible. Static labels are retained unchanged for diagnostic comparisons.

The historical joint-context model instead optimizes all supported roles with the
same role averaging and pooled known-label visibility objective. The object-gripper
baseline has two roles. Loss contributions add to the total loss, not to one.

ADE averages valid point-position distances across future timestamps; FDE measures
error at the requested final timestamp and stays missing when that timestamp lacks
support. Stationary baselines repeat initial coordinates. Full metric definitions,
masks, and source aggregation are implemented in each frozen `objectives.py`.

Shared attention permits object/gripper predictions to depend on context geometry.
There is no separate optimized object-to-context relative-position term, contact
constraint, grasp-success objective, gravity model, or collision solver here.
Geometric and temporal forecast accuracy do not guarantee executable actions.
