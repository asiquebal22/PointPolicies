"""Predict from initial observations only, or inspect an existing manifest case."""
from pathlib import Path
import json
import numpy as np
import torch
from common import digest, load_checkpoint, read_json, save_npz, sha256, utc, write_json
from data import collate, image_tensor, JointDataset, manifest_rows, to_device
from engine import open_model
from text import cached_text


def predict(args):
    model, saved, device = open_model(args.checkpoint, args.device)
    cfg = dict(saved["config"]); run = Path(args.checkpoint).resolve().parent
    instruction = args.instruction
    if args.input:
        if not args.image or not instruction or args.duration is None or args.fps is None:
            raise ValueError("Initial-only inference needs --input, --image, --instruction, --duration and --fps")
        if args.duration <= 0 or args.fps <= 0: raise ValueError("duration/fps must be positive")
        with np.load(args.input, allow_pickle=False) as packet:
            required = ("initial_xyz", "initial_rgb", "initial_rgb_valid", "roles", "entity_ids")
            data = {k: packet[k].copy() for k in required}
            n = len(data["initial_xyz"])
            if data["initial_xyz"].shape != (n, 3) or not np.isfinite(data["initial_xyz"]).all():
                raise ValueError("Initial-only XYZ must be finite Nx3 camera coordinates in meters")
            if data["initial_rgb"].shape != (n, 3) or data["initial_rgb"].dtype != np.uint8:
                raise ValueError("initial_rgb must be Nx3 uint8")
            if any(data[k].shape != (n,) for k in ("initial_rgb_valid", "roles", "entity_ids")):
                raise ValueError("Malformed point metadata")
            if (not np.isin(data["roles"], range(len(saved["role_scales"]))).all()
                    or not {0, 1} <= set(data["roles"].tolist())):
                raise ValueError("Initial-only inference needs object (0), gripper (1), and valid optional role IDs")
            point_ids = packet["point_ids"].copy() if "point_ids" in packet else np.arange(n)
            if point_ids.shape != (n,) or len(np.unique(point_ids)) != n:
                raise ValueError("point_ids must be N unique identities")
        times = np.arange(1, int(np.floor(args.duration*args.fps+1e-8))+1, dtype=np.float32)/args.fps
        if not len(times): raise ValueError("Requested duration/fps produces no future timestep")
        inputs = {"initial_xyz": torch.as_tensor(data["initial_xyz"], dtype=torch.float32),
                  "initial_rgb": torch.as_tensor(data["initial_rgb"], dtype=torch.float32)/255,
                  "initial_rgb_valid": torch.as_tensor(data["initial_rgb_valid"], dtype=torch.bool),
                  "roles": torch.as_tensor(data["roles"], dtype=torch.long),
                  "entity_ids": torch.as_tensor(data["entity_ids"], dtype=torch.long),
                  "times_s": torch.from_numpy(times), "image": image_tensor(args.image, cfg["image_size"])}
        sample = {"inputs": inputs, "indices": np.arange(n), "point_ids": point_ids,
                  "frame_indices": np.full(len(times), -1, np.int64), "anchor_frame": 0,
                  "row": {"instruction": instruction, "record": None, "video_id": Path(args.input).stem,
                          "dataset": "new_initial_observation", "initial_image": str(Path(args.image).resolve())}}
    else:
        if args.fps is not None: raise ValueError("Existing records use their native timestamps; --fps is for --input only")
        rows = manifest_rows(args.manifest) if args.manifest else read_json(run/"frozen_manifest.json")["records"]
        rows = [r for r in rows if r["split"] == args.split]
        if not 0 <= args.index < len(rows): raise IndexError(f"{args.split} has {len(rows)} records; index {args.index} is unavailable")
        row = rows[args.index]
        for field in ("record", "initial_image"):
            if row.get(field+"_sha256") and sha256(row[field]) != row[field+"_sha256"]:
                raise ValueError(f"Input source checksum changed: {row[field]}")
        instruction = instruction if instruction is not None else row["instruction"]
        sample = JointDataset([row], None, cfg, {row["instruction"]: torch.zeros(saved["text_dim"])}, targets=False)[0]
        if args.duration is not None:
            if args.duration <= 0: raise ValueError("duration must be positive")
            keep = sample["inputs"]["times_s"] <= args.duration+1e-7
            sample["inputs"]["times_s"] = sample["inputs"]["times_s"][keep]
            sample["frame_indices"] = sample["frame_indices"][keep.numpy()]
            if not keep.any(): raise ValueError("No native future time lies within the requested duration")
    if not instruction.strip(): raise ValueError("Instruction cannot be empty")
    # Existing run instructions work offline. A genuinely new instruction uses
    # exactly the same pinned MPNet, never a hash/random/zero fallback embedding.
    features = load_checkpoint(run/"text_features.pt")
    if instruction not in features: features.update(cached_text([instruction], cfg))
    sample["inputs"]["text_features"] = features[instruction]
    batch = collate([sample]); inputs = to_device(batch["inputs"], device)
    with torch.inference_mode(): output = model(inputs)
    folder = Path(args.output) if args.output else run/"predictions"/(utc()+"_"+digest([sample["row"]["video_id"], instruction])[:10])
    folder.mkdir(parents=True, exist_ok=False)
    save_npz(folder/"prediction.npz", xyz_m=output["xyz_m"][0].cpu().numpy(),
        visibility_probability=output["visibility_logits"][0].sigmoid().cpu().numpy(),
        initial_xyz=sample["inputs"]["initial_xyz"].numpy(), times_s=sample["inputs"]["times_s"].numpy(),
        roles=sample["inputs"]["roles"].numpy(), entity_ids=sample["inputs"]["entity_ids"].numpy(),
        point_ids=sample["point_ids"], selected_indices=sample["indices"], frame_indices=sample["frame_indices"],
        anchor_frame=np.asarray(sample["anchor_frame"]), instruction=np.asarray(instruction))
    report = {"checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": sha256(args.checkpoint),
              "source": sample["row"], "instruction": instruction, "future_observations_as_input": False,
              "conditioning": "initial RGB image, initial XYZ/RGB/roles/entities, frozen language, requested future times",
              "robot_actions_as_input": False, "requested_future_steps": len(sample["inputs"]["times_s"]),
              "roles_with_training_supervision": saved["selection_roles"],
              'experiment': saved['experiment'],
              'fixed_xyz_roles': saved['fixed_roles'],
              'static_visibility_probability': '0.5 means unsupervised; not a visibility prediction',
              "last_future_time_s": float(sample["inputs"]["times_s"][-1]),
              "coordinates": "initial camera OpenCV; meters", "prediction_visibility_hides_points": False}
    write_json(folder/"prediction.json", report)
    from visualize import plot3d
    plot3d(folder)
    print(json.dumps(report, indent=2)); print("Prediction folder:", folder, flush=True)
    if args.overlay:
        from visualize import overlay
        overlay(folder)
    return folder
