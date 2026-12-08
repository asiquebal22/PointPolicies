"""Static-context ablation: joint object/gripper motion with fixed scene anchors."""
import copy
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from common import (atomic_torch_save, code_hash, digest, disk_check, load_checkpoint,
                    read_json, RunLock, seed_all, sha256, utc, write_json,
                    log_interval, verify_checkpoint_source)
from data import audit, collate, JointDataset, to_device
from model import JointForecaster
from objectives import aggregate, objective, sample_metrics
from text import cached_text
from audit_cache import AuditCache
from loss_logging import LossAccumulator, format_role_losses

SCHEMA = 3
EXPERIMENT = 'static_context_joint_motion_v1'
SELECTION_ROLES = ['object', 'gripper']


def initial_text_features(instructions, cfg):
    source = cfg.get('text_features_source')
    if not source:
        return cached_text(instructions, cfg)
    path = Path(source)
    if sha256(path) != cfg['text_features_source_sha256']:
        raise ValueError('Source instruction features changed; run prepare.py again into a new work folder')
    features = load_checkpoint(path)
    missing = set(instructions)-set(features)
    if missing:
        raise ValueError(f'The source instruction cache is missing {len(missing)} texts; select matching training data/cache')
    selected = {text: features[text] for text in sorted(set(instructions))}
    for text, value in selected.items():
        if value.ndim != 1 or not torch.isfinite(value).all():
            raise ValueError(f'Invalid cached text feature for {text!r}')
    print(f'Reusing existing frozen instruction features: {len(selected)} | {path}', flush=True)
    return selected


def initialize_weights(model, path, cfg, scales):
    source = load_checkpoint(path)
    if source.get('schema') not in (2, SCHEMA):
        raise ValueError('Weight initialization needs a trusted four-role forecaster checkpoint')
    if source['config']['model'] != cfg['model'] or source['text_dim'] != model.text_dim:
        raise ValueError('Initialization architecture/text dimensions differ')
    if not np.array_equal(np.asarray(source['role_scales']), np.asarray(scales)):
        raise ValueError('Initialization scales differ; use the same frozen dataset and point settings')
    model.load_state_dict(source['model'], strict=True)
    return dict(path=str(Path(path).resolve()), sha256=sha256(path),
                schema=source['schema'], source_epoch=source.get('next_epoch'),
                optimizer_and_validation_score_imported=False)


def device_for(name):
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA was requested but is unavailable")
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count(): raise RuntimeError(f"Unavailable CUDA index {index}")
        torch.cuda.set_device(index); torch.cuda.init()
        device = torch.device("cuda", index)
    return device


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"]); torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"] is not None: torch.cuda.set_rng_state_all(state["cuda"])


def check_source_files(rows, cfg=None):
    # Reuse verified file identities; hash again when local file metadata changes.
    cfg = cfg or {"work_dir": str(Path(rows[0]["record"]).parent/"verification_cache")}
    interval = log_interval(cfg or {}, "audit_log_every_records", 25)
    print(f"Verifying {len(rows)} frozen source records", flush=True)
    with AuditCache(cfg["work_dir"], full=cfg.get("full_audit", False)) as cache:
        for number, row in enumerate(rows, 1):
            cache.stable(cache.prove(row))
            if number == 1 or number % interval == 0 or number == len(rows):
                print(f"Verified source records {number}/{len(rows)} | unchanged files {cache.counts['unchanged_files']} | hashed {cache.counts['hashed_files']}", flush=True)


def batches(dataset, cfg, epoch=0, training=False, start_batch=0):
    generator = torch.Generator().manual_seed(cfg["seed"]+epoch)
    if training:
        if cfg["balance_sources"]:
            from collections import Counter
            counts = Counter(r["dataset"] for r in dataset.rows)
            weights = torch.tensor([1/counts[r["dataset"]] for r in dataset.rows], dtype=torch.double)
            indices = torch.multinomial(weights, len(dataset), replacement=True, generator=generator).tolist()
        else: indices = torch.randperm(len(dataset), generator=generator).tolist()
        indices = indices[start_batch*cfg["batch_size"]:]
    else: indices = list(range(len(dataset)))
    # Independent generator: making an iterator cannot alter model dropout RNG.
    worker_generator = torch.Generator().manual_seed(cfg["seed"]+epoch+1000000)
    return DataLoader(dataset, batch_size=cfg["batch_size"], sampler=indices,
        num_workers=cfg["loader_workers"], collate_fn=collate, generator=worker_generator,
        pin_memory=cfg["device"].startswith("cuda"), persistent_workers=False)


@torch.no_grad()
def evaluate_model(model, dataset, cfg, device, selection_roles=None):
    selection_roles = list(SELECTION_ROLES) if selection_roles is None else selection_roles
    if list(selection_roles) != SELECTION_ROLES:
        raise ValueError('This experiment selects checkpoints using object and gripper only')
    model.eval(); rows = []
    losses = LossAccumulator()
    interval = log_interval(cfg, "evaluation_log_every_batches", 10)
    print(f"Evaluation: {len(dataset)} examples", flush=True)
    for batch_number, batch in enumerate(batches(dataset, cfg), 1):
        inputs = to_device(batch["inputs"], device)
        prediction = model(inputs)
        _, details = objective(prediction, inputs, to_device(batch['targets'], device), model.role_scales, cfg['visibility_weight'])
        losses.add(details)
        output = prediction['xyz_m'].cpu().numpy()
        for i, sample in enumerate(batch["samples"]):
            ti, ni = sample["targets"]["valid_3d"].shape
            metrics = sample_metrics(output[i, :ti, :ni], sample["inputs"]["initial_xyz"].numpy(),
                sample["targets"]["xyz_m"].numpy(), sample["targets"]["valid_3d"].numpy(),
                sample["inputs"]["roles"].numpy(), sample["inputs"]["entity_ids"].numpy())
            metrics.update(dataset=sample["row"]["dataset"], video_id=sample["row"]["video_id"])
            rows.append(metrics)
        if batch_number == 1 or batch_number % interval == 0 or len(rows) == len(dataset):
            print(f"Evaluation {len(rows)}/{len(dataset)} examples", flush=True)
    summary = aggregate(rows)
    summary['dynamic_balanced_ade_mm'] = float(np.mean([
        summary['roles'][name]['ade_mm'] for name in SELECTION_ROLES
        if summary['roles'][name]['ade_mm'] is not None]))
    summary['experiment'] = EXPERIMENT
    summary['fixed_geometry_roles'] = ['context_object', 'support_surface']
    summary['static_metrics_compared_to_original_labels'] = True
    summary['static_visibility_probability_is_unsupervised'] = True
    summary['loss'] = losses.summary()
    summary["by_source"] = {source: aggregate([r for r in rows if r["dataset"] == source])
                            for source in sorted(set(r["dataset"] for r in rows))}
    def selection_ade(source_report):
        names = selection_roles or tuple(source_report["roles"])
        values = [source_report["roles"][name]["ade_mm"] for name in names]
        supported = [value for value in values if value is not None]
        return float(np.mean(supported)) if supported else None
    values = [selection_ade(r) for r in summary["by_source"].values()]
    summary["checkpoint_selection_roles"] = selection_roles
    summary["by_coverage"] = {}
    for label, use_context, use_surface in (("original_only", False, False), ("surface_only", False, True),
                                            ("context_only", True, False), ("context_and_surface", True, True)):
        subset = [row for row in rows if bool(row["context_object"]["valid_point_timesteps"]) == use_context
                  and bool(row["support_surface"]["valid_point_timesteps"]) == use_surface]
        summary["by_coverage"][label] = aggregate(subset)
    summary["source_balanced_ade_mm"] = float(np.mean(values)) if values and all(v is not None for v in values) else None
    return summary, rows


def train(cfg, resume=None, initialize_from=None):
    interval = log_interval(cfg, "train_log_every_steps", 10)
    print(f"Starting training setup | device {cfg['device']} | work {cfg['work_dir']}", flush=True)
    torch.set_num_threads(cfg["cpu_threads"]); seed_all(cfg["seed"])
    device = device_for(cfg["device"])
    if not cfg.get('static_scene_assumption') or cfg.get('objective_normalization') != 'preserve_original_dynamic_coefficients':
        raise ValueError('Use the supplied static-context configuration; the experiment assumption and normalization must be explicit')
    if resume and initialize_from:
        raise ValueError('Use --resume for a static run or --initialize-from for a new run, not both')
    if cfg["epochs"] < 1 or cfg["batch_size"] < 1 or cfg["save_every_epochs"] < 1:
        raise ValueError("epochs, batch_size and save_every_epochs must be positive")
    if cfg["image_size"] % cfg["model"]["patch_size"]: raise ValueError("image_size must divide evenly into patches")
    disk_check(cfg["work_dir"], cfg["min_free_gib"])
    saved = load_checkpoint(resume) if resume else None
    if saved:
        if saved.get("schema") != SCHEMA or saved.get('experiment') != EXPERIMENT:
            raise ValueError('Resume requires a static-context checkpoint (schema 3). Use --initialize-from to start a new run from old four-role weights.')
        run = Path(resume).resolve().parent
        verify_checkpoint_source(saved["code_sha256"])
        # Relocating a work folder or changing device/workers is harmless; the
        # optimization, architecture, sampled points and frozen corpus stay fixed.
        ignored = {"device", "python", "loader_workers", "cpu_threads", "min_free_gib", "text_device", "work_dir", "manifest",
                   "train_log_every_steps", "audit_log_every_records", "text_log_every_batches", "evaluation_log_every_batches", "full_audit"}
        changes = [k for k in cfg if k not in ignored and cfg[k] != saved["config"].get(k)]
        if changes: raise ValueError(f"Resume config differs in {changes}")
        rows = read_json(run/"frozen_manifest.json")["records"]
        if digest(rows) != saved["dataset_identity"]: raise ValueError("Frozen manifest changed")
        if cfg.get("full_audit", False):
            _, report = audit(run/"frozen_manifest.json", cfg, run/"resume_full_audit.json")
            if report["train_only_role_rms_m"] != saved["role_scales"]:
                raise ValueError("Recomputed training scales differ from this checkpoint")
        else:
            check_source_files(rows, cfg)
        scales = saved["role_scales"]
        selection_roles = saved["selection_roles"]
    else:
        run = Path(cfg["work_dir"])/"runs"/utc(); run.mkdir(parents=True, exist_ok=False)
    with RunLock(run):
        if not saved:
            rows, report = audit(cfg["manifest"], cfg, run/"audit.json")
            scales = report["train_only_role_rms_m"]
            selection_roles = list(SELECTION_ROLES)
            print("Training coverage by split:", json.dumps(report["coverage_by_split"]), flush=True)
            print("Roles with training supervision:", ", ".join(selection_roles), flush=True)
            write_json(run/"frozen_manifest.json", {"records": rows, "source_sha256": report["source_manifest_sha256"]})
        write_json(run/"config.json", cfg)
        instructions = [r["instruction"] for r in rows]
        if saved:
            print("Loading the run's saved frozen instruction features", flush=True)
            if sha256(run/"text_features.pt") != saved["text_features_sha256"]:
                raise ValueError("Frozen instruction features changed")
            features = load_checkpoint(run/"text_features.pt")
        else:
            features = initial_text_features(instructions, cfg)
            # A run-local copy lets existing instructions be used entirely offline.
            atomic_torch_save(run/"text_features.pt", features)
        text_identity = sha256(run/"text_features.pt")
        train_data = JointDataset(rows, "train", cfg, features)
        validation_data = JointDataset(rows, "validation", cfg, features)
        model = JointForecaster(cfg["model"], len(next(iter(features.values()))), scales).to(device)
        initialization = saved.get('initialization') if saved else None
        if initialize_from:
            initialization = initialize_weights(model, initialize_from, cfg, scales)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        total_steps = cfg["epochs"]*math.ceil(len(train_data)/cfg["batch_size"])
        warmup = max(1, min(500, total_steps//20))
        def schedule(step):
            if step < warmup: return (step+1)/warmup
            return .1+.9*.5*(1+math.cos(math.pi*min(1., (step-warmup)/max(1, total_steps-warmup))))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        best, start_epoch, next_batch, global_step = float("inf"), 0, 0, 0
        if saved:
            model.load_state_dict(saved["model"], strict=True); optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            best, start_epoch, next_batch, global_step = saved["best_validation_mm"], saved["next_epoch"], saved["next_batch"], saved["global_step"]
            restore_rng(saved["rng"])
        identity = digest(rows); source = code_hash()
        loss_log = LossAccumulator()
        def checkpoint(epoch, batch, last_validation=None):
            return {"schema": SCHEMA, 'experiment': EXPERIMENT,
                "architecture": "joint object/gripper forecaster conditioned on fixed context and surface geometry",
                "run_dir": str(run.resolve()), "config": cfg, "code_sha256": source,
                "dataset_identity": identity, "text_dim": model.text_dim, "role_scales": list(scales),
                "selection_roles": selection_roles,
                'initialization': initialization,
                'fixed_roles': ['context_object', 'support_surface'],
                'static_xyz_output': 'exact initial XYZ at every requested future timestamp',
                'static_visibility_output': 'unsupervised logit 0 (probability 0.5); no visibility assertion',
                'data_labels_rewritten': False,
                "text_features_sha256": text_identity,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "next_epoch": epoch, "next_batch": batch, "global_step": global_step,
                "best_validation_mm": best, "last_validation": last_validation, "rng": rng_state(),
                "epoch_loss_log": copy.deepcopy(loss_log.state) if batch else None}
        write_json(Path(cfg["work_dir"])/"latest.json", {"run_dir": str(run.resolve())})
        print(f"Run: {run}\nTrain {len(train_data)} | validation {len(validation_data)} | parameters {sum(p.numel() for p in model.parameters()):,}", flush=True)
        print("All native future timestamps; no test-set checkpoint selection; FP32 training.", flush=True)
        print('STATIC CONTEXT: context/surface points condition attention; exact fixed XYZ; zero position/visibility loss contributions.', flush=True)
        print('Object/gripper loss coefficients retain the original per-batch normalization. Best checkpoint: validation source-balanced object/gripper ADE.', flush=True)
        print('Initialization:', initialization or 'fresh weights; existing model files remain separate', flush=True)
        if not saved:
            atomic_torch_save(run/"last.pt", checkpoint(0, 0))
        epoch, batch_cursor = start_epoch, next_batch
        try:
            for epoch in range(start_epoch, cfg["epochs"]):
                model.train(); began = time.monotonic(); losses = []
                offset = next_batch if epoch == start_epoch else 0
                previous_loss_log = saved.get('epoch_loss_log') if saved and epoch == start_epoch and offset else None
                loss_log = LossAccumulator(copy.deepcopy(previous_loss_log))
                losses_cover_full_epoch = offset == 0 or loss_log.state['batches'] == offset
                batch_cursor = offset
                epoch_batches = math.ceil(len(train_data)/cfg["batch_size"])
                print(f"Epoch {epoch+1:04d}/{cfg['epochs']} starting | next batch {offset+1}/{epoch_batches}", flush=True)
                for batch_index, batch in enumerate(batches(train_data, cfg, epoch, True, offset), start=offset):
                    inputs, targets = to_device(batch["inputs"], device), to_device(batch["targets"], device)
                    optimizer.zero_grad(set_to_none=True)
                    output = model(inputs)
                    loss, details = objective(output, inputs, targets, model.role_scales, cfg["visibility_weight"])
                    if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss; no optimizer update applied")
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
                    optimizer.step(); scheduler.step(); global_step += 1; batch_cursor = batch_index+1
                    losses.append(float(loss.detach()))
                    loss_log.add(details)
                    if batch_index == offset or global_step % interval == 0:
                        running = loss_log.summary()
                        print(f"Epoch {epoch+1} batch {batch_cursor}/{epoch_batches} | global step {global_step} | batch loss {losses[-1]:.6f} | epoch mean loss {running['total']:.6f}", flush=True)
                        print('TRAIN ROLE LOSS | '+format_role_losses(running), flush=True)
                    if global_step % 250 == 0:
                        disk_check(run, cfg["min_free_gib"])
                        atomic_torch_save(run/"last.pt", checkpoint(epoch, batch_cursor))
                validation, _ = evaluate_model(model, validation_data, cfg, device, selection_roles)
                score = validation["source_balanced_ade_mm"]
                if score is None or not math.isfinite(score): raise RuntimeError("Validation has no supported finite score")
                improved = score < best
                if improved: best = score
                training_losses = loss_log.summary()
                training_losses['covers_full_epoch'] = losses_cover_full_epoch
                record = {"epoch": epoch+1, "global_step": global_step, "train_loss": training_losses['total'],
                          "train_loss_details": training_losses, "validation_loss": validation['loss']['total'],
                          "validation": validation, "seconds": time.monotonic()-began, "best": improved}
                # Each epoch report has its own file, so resume never duplicates JSONL rows.
                write_json(run/"history"/f"epoch_{epoch+1:05d}.json", record)
                state = checkpoint(epoch+1, 0, validation)
                atomic_torch_save(run/"last.pt", state)
                if improved: atomic_torch_save(run/"best.pt", state)
                if (epoch+1) % cfg["save_every_epochs"] == 0: atomic_torch_save(run/f"epoch_{epoch+1:05d}.pt", state)
                print(f"Epoch {epoch+1:04d}/{cfg['epochs']} | loss {record['train_loss']} | validation {score:.3f} mm | {record['seconds']:.1f}s" + (" | best" if improved else ""), flush=True)
                print('TRAIN ROLE LOSS | '+format_role_losses(training_losses), flush=True)
                print(f"VALIDATION LOSS | total {validation['loss']['total']:.6f} | "+format_role_losses(validation['loss']), flush=True)
                disk_check(run, cfg["min_free_gib"])
                batch_cursor = 0
        except KeyboardInterrupt:
            # A signal may land halfway through optimizer.step(). Never overwrite
            # a committed checkpoint with a possibly half-updated model/optimizer.
            print(f"Interrupted; resume the last atomic checkpoint at {run/'last.pt'} (up to 249 updates may repeat).", flush=True)
            return run
        write_json(run/"completed.json", {"epochs": cfg["epochs"], "global_step": global_step, "best_validation_mm": best})
    return run


def open_model(path, device_name):
    saved = load_checkpoint(path)
    if saved.get('schema') != SCHEMA or saved.get('experiment') != EXPERIMENT:
        raise ValueError('Use this static-context trainer with its schema-3 checkpoints; old checkpoints use their original trainer')
    cfg = saved["config"]
    verify_checkpoint_source(saved["code_sha256"])
    if sha256(Path(path).resolve().parent/"text_features.pt") != saved["text_features_sha256"]:
        raise ValueError("Frozen instruction features changed")
    device = device_for(device_name)
    model = JointForecaster(cfg["model"], saved["text_dim"], saved["role_scales"])
    model.load_state_dict(saved["model"], strict=True); model.to(device).eval()
    return model, saved, device


def evaluate(path, split, device_name):
    model, saved, device = open_model(path, device_name)
    run = Path(path).resolve().parent; cfg = dict(saved["config"]); cfg["device"] = str(device)
    frozen = read_json(run/"frozen_manifest.json")["records"]
    if digest(frozen) != saved["dataset_identity"]: raise ValueError("Frozen manifest changed")
    rows = [r for r in frozen if r["split"] == split]
    if not rows: raise ValueError(f"No {split} examples in this run")
    check_source_files(rows, cfg)
    features = load_checkpoint(run/"text_features.pt")
    dataset = JointDataset(rows, None, cfg, features)
    summary, individual = evaluate_model(model, dataset, cfg, device, saved["selection_roles"])
    output = run/"evaluations"/(Path(path).stem+"_"+split)
    write_json(output.with_suffix(".json"), {"checkpoint": str(Path(path).resolve()),
        "checkpoint_sha256": sha256(path), "split": split, "summary": summary, "per_example": individual,
        "test_used_for_model_selection": False, "selection_metric": "validation source/role/episode-balanced ADE over object and gripper only"})
    print(json.dumps(summary, indent=2), flush=True); print("Saved:", output.with_suffix(".json"), flush=True)
    return summary
