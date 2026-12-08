"""Reader for the current joint_training_records manifest, with fixed splits.

No episode filtering, shifted anchors, trajectory filling or resampling occurs.
Only initially supported points are sampled; every supported native future time
is requested. Point sampling is deterministic per video, not per manifest order.
"""
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from common import digest, read_json, write_json, sha256, log_interval
from audit_cache import AuditCache
from context_data import ROLE_NAMES, load_arrays


def selected_points(packet, row, cfg):
    a = int(packet["anchor_frame"])
    initial = packet["xyz_m"][a]
    valid = packet["valid_3d"][a].astype(bool) & np.isfinite(initial).all(-1)
    rng = np.random.default_rng(int(digest([cfg["seed"], row["dataset"], row["video_id"]])[:16], 16))
    chosen = []
    for role, name in enumerate(ROLE_NAMES):
        pool = np.flatnonzero((packet["roles"] == role) & valid)
        if role < 2 and not len(pool):
            raise ValueError(f"Saved anchor {a} has no supported {name} points")
        count = cfg.get(name + "_points")
        if count is not None and (not isinstance(count, int) or count < 1):
            raise ValueError(f"{name}_points must be positive or null (all)")
        groups = [pool] if role < 2 else [
            pool[packet["entity_ids"][pool] == entity] for entity in np.unique(packet["entity_ids"][pool])
        ]
        for group in groups:
            take = len(group) if count is None else min(len(group), count)
            chosen.extend(sorted(rng.choice(group, take, replace=False).tolist()))
    return np.asarray(chosen, np.int64)


def image_tensor(path, size):
    with Image.open(path) as image:
        image = ImageOps.pad(image.convert("RGB"), (size, size), method=Image.Resampling.BICUBIC,
                             color=(128, 128, 128))
        rgb = np.asarray(image, np.float32).copy() / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1)


def manifest_rows(path, manifest=None):
    path = Path(path).resolve()
    if manifest is None: manifest = read_json(path)
    rows = []
    for source in manifest["records"]:
        row = dict(source)
        for field in ("record", "initial_image", "video", "provenance"):
            if row.get(field): row[field] = str((path.parent / row[field]).resolve())
        rows.append(row)
    return rows


def _validate_packet(row, cfg):
    """Validate one content identity and retain split-independent sufficient stats."""
    with Image.open(row["initial_image"]) as image: image.verify()
    required = ("xyz_m", "valid_3d", "roles", "entity_ids", "point_ids", "times_s",
                "time_valid", "anchor_frame", "initial_rgb", "initial_rgb_valid",
                "visible", "visibility_known", "instruction", "coordinate_frame", "units")
    with np.load(row["record"], allow_pickle=False) as archive:
        for name in required:
            if name not in archive.files: raise ValueError(f"Missing field {name}")
        # NpzFile does not cache array reads. Materialize each required field once.
        p = load_arrays(archive, required)
    xyz = p["xyz_m"]; t, n, d = xyz.shape
    if d != 3 or t < 2 or n < 2: raise ValueError("Malformed XYZ")
    if str(p["units"].item()) != "meters": raise ValueError("XYZ must be in meters")
    if str(p["coordinate_frame"].item()) != "initial_camera_opencv":
        raise ValueError("XYZ must use the saved initial camera frame")
    if str(p["instruction"].item()) != row["instruction"]: raise ValueError("Instruction mismatch")
    for name in ("valid_3d", "visible", "visibility_known"):
        if p[name].shape != (t, n): raise ValueError(f"Wrong shape: {name}")
    for name in ("roles", "entity_ids", "point_ids", "initial_rgb_valid"):
        if p[name].shape != (n,): raise ValueError(f"Wrong shape: {name}")
    if p["initial_rgb"].shape != (n, 3): raise ValueError("Wrong initial_rgb shape")
    if p["initial_rgb"].dtype != np.uint8: raise ValueError("initial_rgb must be uint8")
    if not np.issubdtype(xyz.dtype, np.floating): raise ValueError("XYZ must be floating point")
    if not np.isin(p["roles"], range(len(ROLE_NAMES))).all(): raise ValueError("Unknown trajectory role")
    if len(np.unique(p["point_ids"])) != n: raise ValueError("Point IDs are not unique")
    valid = p["valid_3d"].astype(bool)
    if not np.isfinite(xyz[valid]).all(): raise ValueError("A supposedly valid XYZ is nonfinite")
    clock, tv = p["times_s"], p["time_valid"].astype(bool)
    if clock.shape != (t,) or tv.shape != (t,): raise ValueError("Wrong timestamp shape")
    if not np.isfinite(clock[tv]).all() or np.any(np.diff(clock[tv]) <= 0):
        raise ValueError("Supported timestamps are not finite/strictly increasing")
    a = int(p["anchor_frame"])
    if not 0 <= a < t-1 or not tv[a]: raise ValueError("Invalid saved anchor")
    future = np.flatnonzero((np.arange(t) > a) & tv)
    if not len(future): raise ValueError("No future native timestamps")
    ids = selected_points(p, row, cfg)
    sums, counts = [], []
    for role in range(len(ROLE_NAMES)):
        chosen = ids[p["roles"][ids] == role]
        support = valid[future][:, chosen]
        delta = xyz[future][:, chosen] - xyz[a, chosen][None]
        sums.append(float(np.square(delta[support].astype(np.float64)).sum()))
        counts.append(int(support.sum()))
    if not any(counts[:2]):
        raise ValueError("Neither original role has future training support")
    return {"sum_squared_m2": sums, "support_counts": counts,
            "horizon_s": float(clock[future[-1]]-clock[a])}


def audit(manifest_path, cfg, destination):
    """Fresh manifest/split checks, incrementally cached content validation."""
    # Freeze bytes once. Concurrent generation can publish newer manifests while
    # this run consistently uses the snapshot read here.
    raw = Path(manifest_path).read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    rows = manifest_rows(manifest_path, json.loads(raw))
    errors, groups, episodes, seen = [], {}, {}, set()
    scales = [[0., 0] for _ in ROLE_NAMES]
    coverage = {split: Counter() for split in ("train", "validation", "test")}
    labeled = {split: Counter() for split in coverage}
    counts = Counter(); source_counts = Counter(); horizons = []
    interval = log_interval(cfg, "audit_log_every_records", 25)
    validator = digest([inspect.getsource(f) for f in (_validate_packet, selected_points, load_arrays)])
    full = bool(cfg.get("full_audit", False))
    mode = "forced full" if full else "incremental (reuse verified, unchanged content)"
    print(f"Audit: checking {len(rows)} joint records | {mode}", flush=True)
    with AuditCache(cfg["work_dir"], full=full) as cache:
        for i, row in enumerate(rows):
            label = f"{row.get('dataset')}:{row.get('video_id')}"
            try:
                if row["split"] not in ("train", "validation", "test"): raise ValueError("Unknown split")
                if not str(row["instruction"]).strip(): raise ValueError("Missing language instruction")
                key = (row["dataset"], row["video_id"])
                if key in seen: raise ValueError("Duplicate video in manifest")
                seen.add(key)
                for table, identity in ((groups, str(row["split_group"])),
                                        (episodes, (row["dataset"], row["episode_id"]))):
                    if identity in table and table[identity] != row["split"]:
                        raise ValueError(f"Train/evaluation leakage in group {identity}")
                    table[identity] = row["split"]
                result = cache.validate(row, cfg, validator, _validate_packet)
                if not result["ok"]:
                    errors.append({"record": label, "error": result["error"]})
                else:
                    stats = result["statistics"]
                    # Reaggregate only rows in the CURRENT training split. No old
                    # split totals or partially failed record statistics are reused.
                    support = stats["support_counts"]
                    split = row["split"]
                    for name, count in zip(ROLE_NAMES, support):
                        labeled[split][name] += bool(count)
                    category = "context_and_surface" if support[2] and support[3] else (
                        "context_only" if support[2] else "surface_only" if support[3] else "original_only")
                    coverage[split][category] += 1
                    if split == "train":
                        for role in range(len(ROLE_NAMES)):
                            scales[role][0] += stats["sum_squared_m2"][role]
                            scales[role][1] += stats["support_counts"][role]
                    horizons.append(stats["horizon_s"])
                    counts[row["split"]] += 1
                    source_counts[(row["split"], row["dataset"])] += 1
            except Exception as error:
                errors.append({"record": label, "error": f"{type(error).__name__}: {error}"})
            if i == 0 or (i+1) % interval == 0 or i+1 == len(rows):
                print(f"Audit {i+1}/{len(rows)} | errors {len(errors)} | reused {cache.counts['reused_records']} | checked {cache.counts['validated_records']}", flush=True)
        cache_report = dict(cache.counts, path=str(cache.path), full_audit=full,
                            warm_file_check="device/inode/size/mtime_ns/ctime_ns; full hashes on new/changed files")
    for split in ("train", "validation", "test"):
        if not counts[split]: errors.append({"split": split, "error": "No usable examples in this saved split"})
    for role, name in enumerate(ROLE_NAMES[:2]):
        if counts["train"] and not scales[role][1]:
            errors.append({"split": "train", "error": f"No supervised {name} labels anywhere in the training split"})
    # A role absent from training gets a neutral one-metre scale. Its initialized
    # displacement is zero and no supervised error is credited to that role.
    role_scales = [max((total / count)**.5, .001) if count else 1. for total, count in scales]
    categories = ("original_only", "surface_only", "context_only", "context_and_surface")
    report = {"source_manifest": str(Path(manifest_path).resolve()), "source_manifest_sha256": source_hash,
              "records": len(rows), "counts": dict(counts), "errors": errors,
              "by_source": {f"{s}/{d}": c for (s, d), c in source_counts.items()},
              "train_only_role_rms_m": role_scales, "no_examples_filtered": True,
              "roles": list(ROLE_NAMES),
              "train_role_point_timesteps": {name: scales[i][1] for i, name in enumerate(ROLE_NAMES)},
              "examples_with_labels_by_split": {s: dict(c) for s, c in labeled.items()},
              "coverage_by_split": {s: {k: c[k] for k in categories} for s, c in coverage.items()},
              "native_horizon_range_s": [min(horizons), max(horizons)] if horizons else None,
              "source_snapshot_frozen_at_start": True, "cache": cache_report}
    write_json(destination, report)
    if errors: raise RuntimeError(f"Audit found {len(errors)} issue(s); inspect {destination}")
    return rows, report

class JointDataset(Dataset):
    def __init__(self, rows, split, cfg, text_features, targets=True):
        self.rows = [r for r in rows if split is None or r["split"] == split]
        self.cfg, self.text_features, self.targets = cfg, text_features, targets

    def __len__(self): return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(row["record"], allow_pickle=False) as archive:
            names = ("anchor_frame", "xyz_m", "valid_3d", "time_valid", "times_s", "roles",
                     "entity_ids", "point_ids", "initial_rgb", "initial_rgb_valid")
            if self.targets: names += ("visible", "visibility_known")
            p = load_arrays(archive, names)
            a = int(p["anchor_frame"]); ids = selected_points(p, row, self.cfg)
            future = np.flatnonzero((np.arange(len(p["times_s"])) > a) & p["time_valid"].astype(bool))
            initial = p["xyz_m"][a, ids].astype(np.float32)
            inputs = {"initial_xyz": torch.from_numpy(initial),
                      "initial_rgb": torch.as_tensor(p["initial_rgb"][ids].copy(), dtype=torch.float32)/255,
                      "initial_rgb_valid": torch.from_numpy(p["initial_rgb_valid"][ids].astype(bool)),
                      "roles": torch.from_numpy(p["roles"][ids].astype(np.int64)),
                      "entity_ids": torch.from_numpy(p["entity_ids"][ids].astype(np.int64)),
                      "times_s": torch.from_numpy((p["times_s"][future]-p["times_s"][a]).astype(np.float32)),
                      "text_features": self.text_features[row["instruction"]].clone(),
                      "image": image_tensor(row["initial_image"], self.cfg["image_size"])}
            result = {"inputs": inputs, "row": row, "indices": ids,
                      "point_ids": p["point_ids"][ids].copy(), "frame_indices": future, "anchor_frame": a}
            if self.targets:
                valid = p["valid_3d"][future][:, ids].astype(bool)
                xyz = p["xyz_m"][future][:, ids].astype(np.float32)
                if not np.isfinite(xyz[valid]).all(): raise ValueError(f"Nonfinite supervised XYZ: {row['record']}")
                xyz[~valid] = 0  # This value is masked out of every loss/metric.
                known = p["visibility_known"][future][:, ids].astype(bool)
                known &= (p["roles"][ids] < 2)[None] | valid.any(axis=0)[None]
                result["targets"] = {"xyz_m": torch.from_numpy(xyz), "valid_3d": torch.from_numpy(valid),
                    "visible": torch.from_numpy(p["visible"][future][:, ids].astype(bool)),
                    "visibility_known": torch.from_numpy(known)}
        return result


def collate(samples):
    from torch.nn.utils.rnn import pad_sequence
    point_keys = ("initial_xyz", "initial_rgb", "initial_rgb_valid", "roles", "entity_ids")
    inputs = {k: pad_sequence([s["inputs"][k] for s in samples], batch_first=True) for k in point_keys}
    inputs["point_mask"] = pad_sequence([torch.ones(len(s["inputs"]["roles"]), dtype=torch.bool)
                                          for s in samples], batch_first=True)
    inputs["times_s"] = pad_sequence([s["inputs"]["times_s"] for s in samples], batch_first=True)
    inputs["time_mask"] = pad_sequence([torch.ones(len(s["inputs"]["times_s"]), dtype=torch.bool)
                                        for s in samples], batch_first=True)
    for k in ("image", "text_features"): inputs[k] = torch.stack([s["inputs"][k] for s in samples])
    result = {"inputs": inputs, "samples": samples}
    if "targets" in samples[0]:
        b, t = inputs["times_s"].shape; n = inputs["point_mask"].shape[1]
        targets = {"xyz_m": torch.zeros(b, t, n, 3), "valid_3d": torch.zeros(b, t, n, dtype=torch.bool),
                   "visible": torch.zeros(b, t, n, dtype=torch.bool),
                   "visibility_known": torch.zeros(b, t, n, dtype=torch.bool)}
        for i, s in enumerate(samples):
            ti, ni = s["targets"]["valid_3d"].shape
            for k in targets: targets[k][i, :ti, :ni] = s["targets"][k]
        result["targets"] = targets
    return result


def to_device(values, device):
    return {k: v.to(device, non_blocking=True) for k, v in values.items()}
