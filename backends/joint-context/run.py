#!/usr/bin/env python3
"""Terminal launcher. Uses the existing interaction-points environment by default."""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("snapshot", "setup", "check", "train", "evaluate", "predict", "visualize", "list"):
        q = sub.add_parser(name)
        q.add_argument("--config", default=str(HERE/"config.json"))
        q.add_argument("--python", help="Interpreter override; otherwise use config.json python")
        q.add_argument("--device", help="e.g. cuda:0, cuda:1 or cpu")
        if name == "snapshot":
            q.add_argument("--base-manifest", default="/mnt/data/aiquebal/molmo_motion_download/joint_training_records/manifest.json")
            q.add_argument("--context-output", default="/mnt/data/aiquebal/molmo_motion_download/context_trajectories_droid")
        if name in ("check", "train"):
            q.add_argument("--full-audit", action="store_true", help="Rehash and revalidate all records instead of reusing the audit cache")
        if name == "train": q.add_argument("--resume", help="Existing last.pt, or 'latest'; corpus/config must match")
        if name in ("evaluate", "predict", "list"):
            q.add_argument("--checkpoint", help="Default: best.pt in latest run")
            q.add_argument("--split", choices=("train", "validation", "test"), default="test")
        if name == "predict":
            q.add_argument("--index", type=int, default=0)
            q.add_argument("--manifest", help="Optional new joint-record manifest")
            q.add_argument("--instruction", help="Override the stored instruction")
            q.add_argument("--output", help="New prediction output folder (must not already exist)")
            q.add_argument("--overlay", action="store_true", help="Also render prediction over the saved video")
            q.add_argument("--input", help="Initial-only NPZ instead of a saved demonstration")
            q.add_argument("--image", help="Initial RGB image for --input")
            q.add_argument("--duration", type=float, help="Future seconds; default all native record times")
            q.add_argument("--fps", type=float, help="Only for --input; never retimes existing videos")
        if name == "visualize": q.add_argument("--prediction", required=True, help="Saved prediction folder")
    return p


def main():
    args = parser().parse_args()
    from common import config, expand, read_json
    cfg = config(args.config)
    chosen = args.python or os.environ.get("TRAJECTORY_PYTHON") or cfg["python"]
    interpreter = shutil.which(chosen) or str(expand(chosen))
    if not Path(interpreter).is_file():
        raise FileNotFoundError(f"Configured interpreter does not exist: {interpreter}. Set --python to the environment containing PyTorch.")
    environment = os.environ.copy()
    environment["PYTHONNOUSERSITE"] = "1"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment.setdefault("OMP_NUM_THREADS", "1"); environment.setdefault("MKL_NUM_THREADS", "1")
    if not os.environ.get("CONDITIONAL_TRAJECTORY_LAUNCHED"):
        environment["CONDITIONAL_TRAJECTORY_LAUNCHED"] = "1"
        return subprocess.call([interpreter, "-s", "-u", str(HERE/"run.py"), *sys.argv[1:]], env=environment)
    if args.device: cfg["device"] = args.device
    if getattr(args, "full_audit", False): cfg["full_audit"] = True
    args.device = cfg["device"]
    if args.command == "snapshot":
        from context_data import snapshot
        result = snapshot(args.base_manifest, args.context_output, cfg["manifest"])
        print(f"Saved {len(result['records']):,} records to {cfg['manifest']}")
        print(f"Augmented: {result['augmented_records']:,} | original records: {result['original_records_without_augmentation']:,}")
        return 0
    required = {"numpy": "numpy>=1.23,<3", "PIL": "pillow>=9.1", "transformers": "transformers>=4.43,<5",
                "huggingface_hub": "huggingface-hub>=0.23,<1", "plotly": "plotly>=5", "cv2": "opencv-python-headless==4.10.0.84"}
    if args.command == "setup":
        if importlib.util.find_spec("torch") is None:
            raise RuntimeError("PyTorch is missing in this interpreter. Select the existing working CUDA environment; setup never replaces PyTorch.")
        missing = [package for module, package in required.items() if importlib.util.find_spec(module) is None]
        if missing:
            subprocess.run([sys.executable, "-s", "-m", "pip", "install", "--disable-pip-version-check", *missing], check=True)
        import torch
        print("Interpreter:", sys.executable, "| PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda)
        print("Setup complete. Existing installed packages were retained; only missing libraries were installed.")
        return 0
    if args.command == "check":
        from data import audit
        from common import disk_check
        disk_check(cfg["work_dir"], cfg["min_free_gib"])
        _, report = audit(cfg["manifest"], cfg, Path(cfg["work_dir"])/"audit.json")
        print("Audited counts:", report["counts"], "| sources:", report["by_source"])
        print("Coverage by split:", report["coverage_by_split"])
        print("Training label counts by role:", report["train_role_point_timesteps"])
        print("Train-only displacement scales (meters):", dict(zip(report["roles"], report["train_only_role_rms_m"])))
        return 0
    if args.command == "train":
        from engine import train
        if args.resume == "latest":
            args.resume = str(Path(read_json(Path(cfg["work_dir"])/"latest.json")["run_dir"])/"last.pt")
        train(cfg, args.resume); return 0
    if args.command == "visualize":
        from visualize import plot3d, overlay
        plot3d(args.prediction); overlay(args.prediction); return 0
    if not args.checkpoint:
        args.checkpoint = str(Path(read_json(Path(cfg["work_dir"])/"latest.json")["run_dir"])/"best.pt")
    if args.command == "evaluate":
        from engine import evaluate
        evaluate(args.checkpoint, args.split, args.device)
    elif args.command == "predict":
        from predict import predict
        predict(args)
    elif args.command == "list":
        from common import load_checkpoint
        run = Path(args.checkpoint).resolve().parent
        rows = [r for r in read_json(run/"frozen_manifest.json")["records"] if r["split"] == args.split]
        for i, row in enumerate(rows): print(i, row["dataset"], row["video_id"], "|", row["instruction"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
