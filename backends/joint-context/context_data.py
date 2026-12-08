"""Merge optional observed 3D context and freeze committed augmentation exports."""

import hashlib
import json
from pathlib import Path

import numpy as np

from common import read_json, write_json


ROLE_NAMES = ("object", "gripper", "context_object", "support_surface")


def load_arrays(archive, fields):
    base = {name: archive[name] for name in fields}
    if "context_schema" not in archive:
        return base
    if str(archive["context_schema"].item()) != "observed_context_3d_v1":
        raise ValueError("Expected observed full-video 3D context")
    if (str(archive["context_units"].item()) != "meters"
            or str(archive["context_coordinate_frame"].item()) != str(archive["coordinate_frame"].item())
            or int(archive["context_anchor_frame"].item()) != int(archive["anchor_frame"].item())
            or not np.array_equal(archive["context_video_times_s"], archive["video_times_s"])):
        raise ValueError("Context and original points must share the saved metric frame, anchor and video clock")
    names = archive["context_roles"]
    if names.ndim != 1 or not np.isin(names, ["object", "context_object", "support_surface"]).all():
        raise ValueError("Unsupported role in augmented context")
    count = len(names)
    frames, original_points = archive["valid_3d"].shape
    if "roles" in base:
        if not np.isin(base["roles"], [0, 1]).all():
            raise ValueError("Unexpected role in original points")
        base["roles"] = np.r_[base["roles"], np.where(names == "support_surface", 3, 2)]
    for key in ("entity_ids", "point_ids", "initial_rgb", "initial_rgb_valid"):
        if key not in base:
            continue
        extra = archive[f"context_{key}"]
        if extra.shape != (count, *base[key].shape[1:]):
            raise ValueError(f"Wrong shape for context_{key}")
        if key == "entity_ids" and np.intersect1d(extra, base[key]).size:
            raise ValueError("Context and original entity IDs overlap")
        if key == "initial_rgb" and extra.dtype != np.uint8:
            raise ValueError("Context RGB must be uint8")
        if key == "point_ids":
            extra = extra.astype(str)
            base[key] = base[key].astype(str) if count else base[key]
        base[key] = np.concatenate((base[key], extra), axis=0) if count else base[key]
    for key in ("xyz_m", "xy", "valid_3d", "visible", "visibility_known"):
        if key not in base:
            continue
        extra = archive[f"context_{key}"]
        if base[key].shape[:2] != (frames, original_points) or extra.shape != (frames, count, *base[key].shape[2:]):
            raise ValueError(f"Wrong shape or timeline for context_{key}")
        base[key] = np.concatenate((base[key], extra), axis=1) if count else base[key]
    return base


def snapshot(base_manifest, context_output, destination):
    """Read atomic completion receipts once. Keep original rows for unfinished clips."""
    from data import manifest_rows

    base_manifest = Path(base_manifest).resolve()
    raw = base_manifest.read_bytes()
    rows = manifest_rows(base_manifest, json.loads(raw))
    by_id = {(row["dataset"], row["video_id"]): row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError("Duplicate example in base manifest")
    pointer = read_json(Path(context_output).expanduser() / "latest.json")
    dataset = Path(pointer["dataset_dir"])
    identity = read_json(pointer["configuration"])["identity"]
    used = set()
    # Freeze the receipt list before reading it. Each receipt is committed only
    # after the augmented arrays and its metadata have been written.
    for path in sorted(dataset.glob("episodes/*/complete.json")):
        saved = read_json(path)
        augmented = saved["row"]
        key = augmented["dataset"], augmented["video_id"]
        original = by_id.get(key)
        if original is None or key in used or saved["identity"] != identity:
            raise ValueError(f"Unexpected or duplicate completed augmentation {path}")
        expected = (
            Path(augmented["original_record"]).resolve() == Path(original["record"]).resolve()
            and Path(augmented["initial_image"]).resolve() == Path(original["initial_image"]).resolve()
            and all(augmented.get(k) == original.get(k) for k in
                    ("instruction", "split", "episode_id", "split_group", "initial_image_sha256"))
            and (not original.get("record_sha256")
                 or augmented["original_record_sha256"] == original["record_sha256"])
        )
        if not expected or augmented.get("context_schema") != "observed_context_3d_v1":
            raise ValueError(f"Augmentation source, split, or schema differs for {key}")
        by_id[key] = dict(original, **{field: augmented[field] for field in
            ("record", "record_sha256", "provenance", "provenance_sha256", "augmentation_status")})
        used.add(key)
    report = dict(records=list(by_id.values()), base_manifest=str(base_manifest),
                  base_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                  augmentation_dataset=str(dataset), augmented_records=len(used),
                  original_records_without_augmentation=len(rows) - len(used))
    write_json(destination, report)
    return report
