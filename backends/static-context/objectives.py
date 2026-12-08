"""Dynamic-role supervision; fixed scene errors remain diagnostic only.

Original per-batch position and visibility denominators are retained so removal
of static penalties preserves the original object/gripper gradient coefficients.
Static labels are never rewritten or used as optimized error terms.
"""
import numpy as np
import torch
from torch.nn import functional as F
from context_data import ROLE_NAMES


def objective(output, inputs, targets, scales, visibility_weight):
    support = targets["valid_3d"] & inputs["time_mask"][:, :, None] & inputs["point_mask"][:, None]
    residual = torch.where(support[..., None], output["xyz_m"] - targets["xyz_m"], 0.)
    squared = (residual / scales[inputs["roles"]][:, None, :, None]).square().sum(-1)
    role_losses = []
    reference_supported_roles = 0
    positions, position_counts = [], []
    for role in range(len(scales)):
        mask = support & (inputs["roles"][:, None] == role)
        counts = mask.sum((1, 2)); per_example = (squared*mask).sum((1, 2))/counts.clamp_min(1)
        if (counts > 0).any():
            role_loss = per_example[counts > 0].mean()
            reference_supported_roles += 1
            if role < 2:
                role_losses.append(role_loss)
            positions.append(role_loss.detach())
        else:
            positions.append(squared.new_zeros(()))
        position_counts.append(counts.sum())
    if not role_losses:
        raise RuntimeError("Training batch has no valid future 3D labels")
    position = torch.stack(role_losses).sum()/reference_supported_roles
    known = targets["visibility_known"] & inputs["time_mask"][:, :, None] & inputs["point_mask"][:, None]
    binary = F.binary_cross_entropy_with_logits(output["visibility_logits"], targets["visible"].float(), reduction="none")
    # Unknown gripper occlusion is never treated as a visible/hidden target.
    dynamic_known = known & (inputs['roles'][:, None] < 2)
    visibility = (binary*dynamic_known).sum()/known.sum().clamp_min(1)
    total = position + visibility_weight*visibility
    # Detached diagnostics share the masks and normalization used above. In
    # particular, each role's visibility contribution uses the GLOBAL number
    # of known labels, since the optimized visibility loss is pooled.
    rows = []
    for role, value in enumerate(positions):
        mask = known & (inputs['roles'][:, None] == role)
        count = mask.sum()
        visibility_sum = (binary.detach()*mask).sum()
        position_contribution = value/reference_supported_roles if role < 2 else value.new_zeros(())
        visibility_contribution = (visibility_weight*visibility_sum/known.sum().clamp_min(1)
                                   if role < 2 else value.new_zeros(()))
        rows.append(torch.stack((value, position_counts[role], position_contribution,
            visibility_sum/count.clamp_min(1), count, visibility_contribution,
            position_contribution+visibility_contribution)))
    values = torch.cat((torch.stack((position.detach(), visibility.detach(), total.detach())),
                        torch.stack(rows).flatten())).cpu().tolist()
    details = dict(position=values[0], visibility=values[1], total=values[2], roles={},
                   optimized_roles=['object','gripper'], fixed_roles=['context_object','support_surface'],
                   normalization='original supported-role and known-visibility denominators; static numerators zero')
    for role, name in enumerate(ROLE_NAMES[:len(scales)]):
        value, count, contribution, vis, vis_count, vis_contribution, combined = values[3+7*role:10+7*role]
        details['roles'][name] = dict(position=value if count else None, valid_point_timesteps=int(count),
            position_contribution=contribution, visibility=vis if vis_count else None,
            known_visibility_labels=int(vis_count), visibility_contribution=vis_contribution,
            total_contribution=combined)
        details['roles'][name]['optimized'] = role < 2
    return total, details


def sample_metrics(prediction, initial, target, valid, roles, entities):
    """ADE/FDE in mm; unsupported final frames have null FDE, never filled."""
    prediction, initial, target = [np.asarray(a, np.float64) for a in (prediction, initial, target)]
    valid = np.asarray(valid, bool)
    error = np.linalg.norm(prediction-target, axis=-1)*1000
    baseline = np.linalg.norm(initial[None]-target, axis=-1)*1000
    result = {}
    for role, name in enumerate(ROLE_NAMES):
        mask = valid & (roles[None] == role)
        final = mask[-1]
        peak_pred, peak_true = [], []
        for t in range(len(valid)):
            use = mask[t]
            if use.any():
                peak_pred.append(float(np.linalg.norm(prediction[t, use]-initial[use], axis=-1).mean()*1000))
                peak_true.append(float(np.linalg.norm(target[t, use]-initial[use], axis=-1).mean()*1000))
        result[name] = {"ade_mm": float(error[mask].mean()) if mask.any() else None,
                        "stationary_ade_mm": float(baseline[mask].mean()) if mask.any() else None,
                        "fde_mm": float(error[-1, final].mean()) if final.any() else None,
                        "stationary_fde_mm": float(baseline[-1, final].mean()) if final.any() else None,
                        "valid_point_timesteps": int(mask.sum()), "final_supported_points": int(final.sum()),
                        "predicted_peak_mean_movement_mm": max(peak_pred) if peak_pred else None,
                        "observed_peak_mean_movement_mm": max(peak_true) if peak_true else None}
    pair_error, stationary_pair_error = [], []
    grip = roles == 1
    for entity in np.unique(entities[roles == 0]):
        obj = (roles == 0) & (entities == entity)
        for t in range(len(valid)):
            o, g = obj & valid[t], grip & valid[t]
            if not o.any() or not g.any(): continue
            reference = target[t, o].mean(0)-target[t, g].mean(0)
            pair_error.append(np.linalg.norm(prediction[t, o].mean(0)-prediction[t, g].mean(0)-reference)*1000)
            stationary_pair_error.append(np.linalg.norm(initial[o].mean(0)-initial[g].mean(0)-reference)*1000)
    result["relative_centroid_ade_mm"] = float(np.mean(pair_error)) if pair_error else None
    result["stationary_relative_centroid_ade_mm"] = float(np.mean(stationary_pair_error)) if pair_error else None
    context_errors = []
    for entity in np.unique(entities[roles == 2]):
        mask = valid & ((roles == 2) & (entities == entity))[None]
        obj = valid & (roles == 0)[None]
        paired = mask.any(axis=1) & obj.any(axis=1)
        for step in np.flatnonzero(paired):
            o, c = obj[step], mask[step]
            pred_offset = prediction[step, o].mean(0) - prediction[step, c].mean(0)
            true_offset = target[step, o].mean(0) - target[step, c].mean(0)
            context_errors.append(float(np.linalg.norm(pred_offset - true_offset) * 1000))
    result["object_context_relative_centroid_ade_mm"] = float(np.mean(context_errors)) if context_errors else None
    return result


def aggregate(rows):
    def mean(values):
        values = [x for x in values if x is not None]
        return float(np.mean(values)) if values else None
    result = {"examples": len(rows), "roles": {}}
    for name in ROLE_NAMES:
        result["roles"][name] = {}
        for key in ("ade_mm", "fde_mm", "stationary_ade_mm", "stationary_fde_mm"):
            values = [row[name][key] for row in rows]
            result["roles"][name][key] = mean(values)
            result["roles"][name][key+"_episodes"] = sum(v is not None for v in values)
    result["balanced_ade_mm"] = mean([result["roles"][r]["ade_mm"] for r in ROLE_NAMES])
    result["balanced_stationary_ade_mm"] = mean([result["roles"][r]["stationary_ade_mm"] for r in ROLE_NAMES])
    for key in ("relative_centroid_ade_mm", "stationary_relative_centroid_ade_mm",
                "object_context_relative_centroid_ade_mm"):
        result[key] = mean([r[key] for r in rows])
    result["object_context_relative_centroid_ade_mm_episodes"] = sum(
        r["object_context_relative_centroid_ade_mm"] is not None for r in rows
    )
    return result
