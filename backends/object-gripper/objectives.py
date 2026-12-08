"""Masked, role-balanced supervision and episode-level metric summaries."""
import numpy as np
import torch
from torch.nn import functional as F


def objective(output, inputs, targets, scales, visibility_weight):
    squared = ((output["xyz_m"]-targets["xyz_m"])/scales[inputs["roles"]][:, None, :, None]).square().sum(-1)
    support = targets["valid_3d"] & inputs["time_mask"][:, :, None] & inputs["point_mask"][:, None]
    role_losses = []
    for role in (0, 1):
        mask = support & (inputs["roles"][:, None] == role)
        counts = mask.sum((1, 2)); per_example = (squared*mask).sum((1, 2))/counts.clamp_min(1)
        if (counts > 0).any(): role_losses.append(per_example[counts > 0].mean())
    if len(role_losses) != 2: raise RuntimeError("Training batch lacks future support for an entire role")
    position = torch.stack(role_losses).mean()
    known = targets["visibility_known"] & inputs["time_mask"][:, :, None] & inputs["point_mask"][:, None]
    binary = F.binary_cross_entropy_with_logits(output["visibility_logits"], targets["visible"].float(), reduction="none")
    # Unknown gripper occlusion is never treated as a visible/hidden target.
    visibility = (binary*known).sum()/known.sum().clamp_min(1)
    return position + visibility_weight*visibility, {"position": float(position.detach()), "visibility": float(visibility.detach())}


def sample_metrics(prediction, initial, target, valid, roles, entities):
    """ADE/FDE in mm; unsupported final frames have null FDE, never filled."""
    prediction, initial, target = [np.asarray(a, np.float64) for a in (prediction, initial, target)]
    valid = np.asarray(valid, bool)
    error = np.linalg.norm(prediction-target, axis=-1)*1000
    baseline = np.linalg.norm(initial[None]-target, axis=-1)*1000
    result = {}
    for role, name in enumerate(("object", "gripper")):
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
    return result


def aggregate(rows):
    def mean(values):
        values = [x for x in values if x is not None]
        return float(np.mean(values)) if values else None
    result = {"examples": len(rows), "roles": {}}
    for name in ("object", "gripper"):
        result["roles"][name] = {}
        for key in ("ade_mm", "fde_mm", "stationary_ade_mm", "stationary_fde_mm"):
            values = [row[name][key] for row in rows]
            result["roles"][name][key] = mean(values)
            result["roles"][name][key+"_episodes"] = sum(v is not None for v in values)
    result["balanced_ade_mm"] = mean([result["roles"][r]["ade_mm"] for r in ("object", "gripper")])
    result["balanced_stationary_ade_mm"] = mean([result["roles"][r]["stationary_ade_mm"] for r in ("object", "gripper")])
    for key in ("relative_centroid_ade_mm", "stationary_relative_centroid_ade_mm"):
        result[key] = mean([r[key] for r in rows])
    return result
