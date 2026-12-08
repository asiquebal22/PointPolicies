"""Regression checks for mixed coverage and live extraction snapshots."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from common import load_checkpoint, read_json, sha256, write_json
from context_data import snapshot
from data import JointDataset, audit, collate
from engine import evaluate, train
from model import JointForecaster
from objectives import objective


def build_example(folder, index, split):
    folder.mkdir()
    path = folder / "tracks.npz"
    image = folder / "initial.png"
    times = np.arange(4, dtype=float) / 5
    xyz = np.ones((4, 4, 3), np.float32)
    xyz[:, :, 0] = np.arange(4)[None] * .02 + times[:, None] * .05
    valid = np.ones((4, 4), bool)
    if index == 2:
        valid[1:, 2:] = False  # A gripper with a valid anchor but no future labels.
    np.savez(path, xyz_m=xyz, valid_3d=valid, times_s=times, video_times_s=times,
        time_valid=np.ones(4, bool), anchor_frame=np.array(0), roles=np.array([0, 0, 1, 1]),
        entity_ids=np.array([0, 0, 1, 1]), point_ids=np.arange(4),
        initial_rgb=np.zeros((4, 3), np.uint8), initial_rgb_valid=np.ones(4, bool),
        visible=valid, visibility_known=valid, instruction=np.array("Place the object in the bowl"),
        units=np.array("meters"), coordinate_frame=np.array("initial_camera_opencv"))
    Image.new("RGB", (32, 32)).save(image)
    return dict(dataset="droid", episode_id=f"episode-{index}", video_id=f"video-{index}",
                split_group=f"group-{index}", split=split, instruction="Place the object in the bowl",
                record=str(path), record_sha256=sha256(path),
                initial_image=str(image), initial_image_sha256=sha256(image))


def add_receipt(dataset, row, roles, has_future=True):
    folder = dataset / "episodes" / row["video_id"]
    folder.mkdir(parents=True)
    path = folder / "augmented.npz"
    with np.load(row["record"]) as base:
        values = dict(base)
    n = len(roles)
    xyz = np.full((4, n, 3), .5, dtype=np.float32)
    xyz[1:] += np.arange(1, 4)[:, None, None] * .02
    valid = np.ones((4, n), bool)
    if not has_future:
        valid[1:] = False
        xyz[1:] = np.nan
    np.savez(path, **values, context_xyz_m=xyz, context_valid_3d=valid, context_visible=valid,
        context_visibility_known=np.ones_like(valid), context_roles=np.array(roles), context_entity_ids=np.arange(n)+2,
        context_point_ids=np.array([f"context:{i}" for i in range(n)]), context_initial_rgb=np.zeros((n, 3), np.uint8),
        context_initial_rgb_valid=np.ones(n, bool), context_anchor_frame=values["anchor_frame"],
        context_video_times_s=values["video_times_s"], context_units=values["units"],
        context_coordinate_frame=values["coordinate_frame"], context_schema=np.array("observed_context_3d_v1"))
    augmented = dict(row, original_record=row["record"], original_record_sha256=row["record_sha256"],
        record=str(path), record_sha256=sha256(path), provenance=str(folder/"provenance.json"),
        provenance_sha256="fixture", augmentation_status="complete", context_schema="observed_context_3d_v1")
    write_json(folder/"complete.json", dict(identity="fixture", row=augmented))


class ContextTrainingTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.base = root / "base.json"
        self.root = root
        self.rows = [build_example(root/f"clip{i}", i, split)
                     for i, split in enumerate(("train", "train", "train", "validation", "test"))]
        self.rows[0]["dataset"] = "molmospaces"
        write_json(self.base, dict(records=self.rows))
        dataset = root/"dataset"
        write_json(root/"latest.json", dict(dataset_dir=str(dataset), configuration=str(root/"extract_config.json")))
        write_json(root/"extract_config.json", dict(identity="fixture"))
        add_receipt(dataset, self.rows[1], ["support_surface"])
        add_receipt(dataset, self.rows[2], ["object"], has_future=False)
        add_receipt(dataset, self.rows[3], ["object", "support_surface"])
        add_receipt(dataset, self.rows[4], ["object"])
        self.cfg = read_json(Path(__file__).with_name("config.json"))
        self.cfg.update(manifest=str(root/"mixed.json"), work_dir=str(root/"work"), device="cpu",
                        min_free_gib=0, image_size=32, epochs=1, batch_size=3, cpu_threads=1, loader_workers=0)
        self.cfg["model"] = dict(width=16, heads=2, spatial_layers=1, temporal_layers=1, patch_size=16, dropout=0.0)
        self.features = {self.rows[0]["instruction"]: torch.ones(4)}
        torch.set_num_threads(1)
        self.snapshot = snapshot(self.base, root, self.cfg["manifest"])

    def test_snapshot_and_mixed_batches_retain_missing_supervision(self):
        self.assertEqual(self.snapshot["augmented_records"], 4)
        rows, report = audit(self.cfg["manifest"], self.cfg, self.root/"audit.json")
        self.assertEqual(report["coverage_by_split"]["train"]["original_only"], 2)
        self.assertEqual(report["coverage_by_split"]["train"]["surface_only"], 1)
        self.assertEqual(report["train_role_point_timesteps"]["context_object"], 0)
        self.assertEqual(report["examples_with_labels_by_split"]["train"]["gripper"], 2)
        self.assertEqual(report["coverage_by_split"]["validation"]["context_and_surface"], 1)
        data = JointDataset(rows, None, self.cfg, self.features)
        samples = [data[i] for i in range(len(data))]
        self.assertEqual(samples[2]["inputs"]["roles"].tolist(), [0, 0, 1, 1, 2])
        self.assertFalse(samples[2]["targets"]["valid_3d"][:, -1].any())
        batch = collate(samples)
        scales = report["train_only_role_rms_m"]
        model = JointForecaster(self.cfg["model"], 4, scales)
        out = model(batch["inputs"])
        target = batch["targets"]
        loss, _ = objective(out, batch["inputs"], target, model.role_scales, .05)
        target["xyz_m"][~target["valid_3d"]] = torch.nan
        masked_loss, _ = objective(out, batch["inputs"], target, model.role_scales, .05)
        torch.testing.assert_close(loss, masked_loss)
        masked_loss.backward()
        self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()))
        self.assertGreater(model.heads[2].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.heads[3].weight.grad.abs().sum().item(), 0)

    def test_train_checkpoint_evaluate_and_resume_freeze_coverage(self):
        with patch("engine.cached_text", return_value=self.features):
            run = train(self.cfg)
        checkpoint = run/"best.pt"
        self.assertEqual(load_checkpoint(checkpoint)["selection_roles"], ["object", "gripper", "support_surface"])
        result = evaluate(checkpoint, "test", "cpu")
        self.assertEqual(result["roles"]["context_object"]["ade_mm_episodes"], 1)
        self.assertEqual(result["roles"]["support_surface"]["ade_mm_episodes"], 0)
        self.assertEqual(result["by_coverage"]["context_only"]["examples"], 1)
        self.assertEqual(result["object_context_relative_centroid_ade_mm_episodes"], 1)
        add_receipt(self.root/"dataset", self.rows[0], ["object"])
        snapshot(self.base, self.root, self.cfg["manifest"])
        self.assertEqual(train(self.cfg, run/"last.pt"), run.resolve())
        frozen = read_json(run/"frozen_manifest.json")["records"]
        self.assertEqual(Path(frozen[0]["record"]).resolve(), Path(self.rows[0]["record"]).resolve())
        self.assertEqual(read_json(self.cfg["manifest"])["augmented_records"], 5)
        with patch("engine.cached_text", return_value=self.features):
            updated = train(self.cfg)
        trained = load_checkpoint(updated/"best.pt")
        self.assertIn("context_object", trained["selection_roles"])
        self.assertGreater(trained["model"]["heads.2.weight"].abs().sum().item(), 0)
