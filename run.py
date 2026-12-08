#!/usr/bin/env python3
"""Portable PointPolicies launcher; each command uses one frozen backend."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODELS = ("static-context", "joint-context", "object-gripper")


def expanded_path(value, base):
    value = os.path.expandvars(str(value))
    if "$" in value:
        raise ValueError(f"Unset environment variable in path: {value}")
    path = Path(value).expanduser()
    return str((base / path).resolve())


def load_config(path):
    path = Path(path).expanduser().resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg.pop("pointpolicies_model", None)  # Launcher metadata, not a legacy training hyperparameter.
    for key in ("manifest", "work_dir", "text_features_source"):
        if cfg.get(key):
            cfg[key] = expanded_path(cfg[key], path.parent)
    # Keep the selected environment interpreter, including its venv symlink.
    cfg["python"] = sys.executable
    return cfg


def select_checkpoint(cfg, value=None, run_dir=None):
    if value and value not in ("latest", "best.pt", "last.pt"):
        candidate = Path(value).expanduser().resolve()
    else:
        if run_dir:
            run = Path(run_dir).expanduser().resolve()
        else:
            pointer = Path(cfg["work_dir"]) / "latest.json"
            if not pointer.is_file():
                raise FileNotFoundError(f"No latest run at {pointer}. Supply --checkpoint /full/path/model.pt or --run-dir.")
            run = Path(json.loads(pointer.read_text())["run_dir"]).expanduser()
            if not run.is_absolute():
                run = pointer.parent / run
        if value == "latest":
            candidates = [p for p in run.glob("*.pt") if p.name != "text_features.pt" and not p.name.endswith(".part")]
            if not candidates:
                raise FileNotFoundError(f"No checkpoints in {run}")
            candidate = max(candidates, key=lambda p: (p.stat().st_mtime_ns, p.name))
        else:
            candidate = run / (value or "best.pt")
    if not candidate.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {candidate}")
    return str(candidate.resolve())


def write_config(argv):
    p = argparse.ArgumentParser(description="Create a portable training configuration; does not start training.")
    p.add_argument("--model", choices=MODELS, default="static-context")
    p.add_argument("--manifest", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    output = Path(args.output).expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; edit it directly or choose a new filename")
    cfg = load_config(ROOT / "configs" / f"{args.model}.json")
    cfg.update(manifest=expanded_path(args.manifest, Path.cwd()),
               work_dir=expanded_path(args.work_dir, Path.cwd()), device=args.device)
    cfg["pointpolicies_model"] = args.model
    cfg["python"] = "python"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Configuration saved: {output}")
    print(f"Model: {args.model} | dataset: {cfg['manifest']} | output: {cfg['work_dir']}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "config":
        return write_config(argv[1:])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", choices=MODELS)
    common.add_argument("--run-dir", help="Explicit saved run directory for list/predict/evaluate")
    choice, rest = common.parse_known_args(argv)
    if not rest or rest in (["-h"], ["--help"]):
        print(__doc__)
        print("Usage: python run.py {config,check,train,evaluate,predict,visualize,list} [options]")
        print("Models: " + ", ".join(MODELS))
        print("Use 'python run.py COMMAND --help' for command options. Also: --model MODEL, --run-dir PATH")
        return 0
    supplied_config = next((a.split("=", 1)[1] for a in rest if a.startswith("--config=")), None)
    if "--config" in rest and rest.index("--config") + 1 < len(rest):
        supplied_config = rest[rest.index("--config") + 1]
    declared_model = None
    if supplied_config:
        declared_model = json.loads(Path(supplied_config).expanduser().read_text()).get("pointpolicies_model")
        if declared_model is not None and declared_model not in MODELS:
            raise ValueError(f"Unknown configured model: {declared_model}")
    if choice.model and declared_model and choice.model != declared_model:
        raise ValueError(f"--model {choice.model} conflicts with the configuration's model {declared_model}")
    choice.model = choice.model or declared_model or "static-context"
    backend = ROOT / "backends" / choice.model
    sys.path.insert(0, str(backend))
    spec = importlib.util.spec_from_file_location("frozen_launcher", backend / "run.py")
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    parser = launcher.parser()
    args = parser.parse_args(rest)
    if "--config" not in rest and not any(a.startswith("--config=") for a in rest):
        args.config = str(ROOT / "configs" / f"{choice.model}.json")
    if args.python:
        import shutil
        interpreter = shutil.which(args.python) or os.path.expanduser(args.python)
        if os.path.abspath(interpreter) != os.path.abspath(sys.executable):
            # Do not resolve symlinks: that can leave a virtual environment.
            return subprocess.call([interpreter, "-u", str(ROOT / "run.py"), *argv])
    if args.command == "setup":
        raise ValueError("Install requirements.txt in the selected environment; see README.md. No automatic package changes are made.")
    cfg = load_config(args.config)
    if args.device:
        cfg["device"] = args.device
    if getattr(args, "full_audit", False):
        cfg["full_audit"] = True
    args.device = cfg["device"]
    from common import read_json
    if args.command == "check":
        from common import disk_check
        from data import audit
        disk_check(cfg["work_dir"], cfg["min_free_gib"])
        _, report = audit(cfg["manifest"], cfg, Path(cfg["work_dir"]) / "audit.json")
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "train":
        from engine import train
        resume = args.resume
        if resume == "latest":
            resume = select_checkpoint(cfg, "last.pt", choice.run_dir)
        if choice.model == "static-context":
            train(cfg, resume, args.initialize_from)
        else:
            train(cfg, resume)
        return 0
    if args.command == "visualize":
        from video_compat import prepare_overlay
        prepare_overlay()
        from visualize import plot3d, overlay
        plot3d(args.prediction)
        overlay(args.prediction)
        return 0
    args.checkpoint = select_checkpoint(cfg, args.checkpoint, choice.run_dir)
    print("Using checkpoint:", args.checkpoint, flush=True)
    if args.command == "evaluate":
        from engine import evaluate
        evaluate(args.checkpoint, args.split, args.device)
    elif args.command == "predict":
        if args.overlay:
            from video_compat import prepare_overlay
            prepare_overlay()
        from predict import predict
        predict(args)
    elif args.command == "list":
        run = Path(args.checkpoint).parent
        rows = [r for r in read_json(run / "frozen_manifest.json")["records"] if r["split"] == args.split]
        for i, row in enumerate(rows):
            print(i, row["dataset"], row["video_id"], "|", row["instruction"])
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc
