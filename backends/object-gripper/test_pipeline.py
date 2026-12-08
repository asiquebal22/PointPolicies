"""Offline synthetic checks; these are not real-data generalization results."""
import copy
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_json, sha256, write_json, load_checkpoint
from data import audit, collate, JointDataset
from model import JointForecaster
from objectives import aggregate, objective, sample_metrics


def tiny_config(root):
    cfg = read_json(Path(__file__).parent/"config.json")
    cfg.update(manifest=str(root/"manifest.json"), work_dir=str(root/"work"), device="cpu", text_device="cpu",
        image_size=32, object_points=4, gripper_points=4, epochs=3, batch_size=2, loader_workers=0,
        cpu_threads=1, min_free_gib=0, learning_rate=.003, balance_sources=False, save_every_epochs=1)
    cfg["model"] = {"width": 32, "heads": 4, "spatial_layers": 1, "temporal_layers": 1,
                    "patch_size": 16, "dropout": 0.0}
    return cfg


def fixture(root):
    rows = []
    for number, split in enumerate(("train", "train", "validation", "test")):
        folder = root/f"record{number}"; folder.mkdir()
        times = np.arange(6, dtype=np.float64)*.2
        initial = np.asarray([[-.05+i*.02, -.04, 1] for i in range(4)] +
                             [[-.05+i*.02, .04, 1] for i in range(4)], np.float32)
        roles = np.repeat([0, 1], 4).astype(np.int64)
        direction = 1 if number % 2 == 0 else -1
        instruction = "Move right" if direction == 1 else "Move left"
        xyz = np.repeat(initial[None], len(times), axis=0)
        xyz[:, :, 0] += (direction*times[:, None]*np.where(roles == 0, .05, .10)).astype(np.float32)
        K = np.asarray([[60, 0, 32], [0, 60, 32], [0, 0, 1]], np.float64)
        uv = xyz[..., :2]/xyz[..., 2:]*60+32
        valid = np.ones((len(times), 8), bool)
        arrays = dict(xyz_m=xyz, xy=uv, valid_3d=valid, visible=valid,
            visibility_known=np.repeat((roles == 0)[None], len(times), 0), roles=roles,
            entity_ids=roles.copy(), point_ids=np.arange(8), times_s=times, video_times_s=times,
            time_valid=np.ones(len(times), bool), anchor_frame=np.asarray(0),
            initial_rgb=np.full((8, 3), 128, np.uint8), initial_rgb_valid=np.ones(8, bool),
            K=K, T_camera_from_reference=np.repeat(np.eye(4)[None], len(times), 0),
            instruction=np.asarray(instruction), units=np.asarray("meters"),
            coordinate_frame=np.asarray("initial_camera_opencv"))
        np.savez_compressed(folder/"tracks.npz", **arrays)
        Image.new("RGB", (64, 64), (70, 100, 130)).save(folder/"initial.png")
        row = dict(dataset="droid" if number % 2 == 0 else "molmospaces", video_id=f"video{number}",
            episode_id=f"episode{number}", split_group=f"group{number}", split=split,
            instruction=instruction, record=str(folder/"tracks.npz"), initial_image=str(folder/"initial.png"), video=None)
        rows.append(row)
    write_json(root/"manifest.json", {"records": rows})
    features = {"Move right": torch.tensor([1., 0., 0., 0., 0., 0., 0., 0.]),
                "Move left": torch.tensor([0., 1., 0., 0., 0., 0., 0., 0.])}
    return rows, features


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="conditional_trajectory_test_")
        self.root = Path(self.tmp.name)
        self.rows, self.features = fixture(self.root)
        self.cfg = tiny_config(self.root)
        torch.manual_seed(7)

    def tearDown(self): self.tmp.cleanup()

    def batch(self, targets=True):
        data = JointDataset(self.rows, "train", self.cfg, self.features, targets=targets)
        return collate([data[0], data[1]])

    def model(self): return JointForecaster(self.cfg["model"], 8, [.05, .1])

    def test_audit_current_schema_and_train_only_scales(self):
        rows, report = audit(self.cfg["manifest"], self.cfg, self.root/"audit.json")
        self.assertEqual(report["counts"], {"train": 2, "validation": 1, "test": 1})
        before = report["train_only_role_rms_m"]
        packet_path = Path(rows[3]["record"])
        with np.load(packet_path) as p: packet = {k: p[k] for k in p.files}
        packet["xyz_m"][1:] *= 100
        np.savez_compressed(packet_path, **packet)
        _, report = audit(self.cfg["manifest"], self.cfg, self.root/"audit2.json")
        np.testing.assert_allclose(before, report["train_only_role_rms_m"])

    def test_split_leakage_rejected_without_dropping(self):
        self.rows[3]["split_group"] = self.rows[0]["split_group"]
        write_json(self.cfg["manifest"], {"records": self.rows})
        with self.assertRaises(RuntimeError): audit(self.cfg["manifest"], self.cfg, self.root/"audit.json")
        self.assertIn("leakage", str(read_json(self.root/"audit.json")["errors"]))

    def test_bad_anchor_is_not_shifted(self):
        path = Path(self.rows[0]["record"])
        with np.load(path) as p: packet = {k: p[k] for k in p.files}
        packet["valid_3d"][0, 4:] = False
        np.savez_compressed(path, **packet)
        with self.assertRaisesRegex(ValueError, "no supported gripper"):
            JointDataset(self.rows, "train", self.cfg, self.features)[0]

    def test_sampler_independent_of_future_and_manifest_order(self):
        self.cfg["object_points"] = 2
        a = JointDataset(self.rows, None, self.cfg, self.features)[0]
        other = list(reversed(self.rows))
        b = JointDataset(other, None, self.cfg, self.features)[3]
        np.testing.assert_array_equal(a["indices"], b["indices"])
        path = Path(self.rows[0]["record"])
        with np.load(path) as p: packet = {k: p[k] for k in p.files}
        packet["xyz_m"][1:] += 8
        np.savez_compressed(path, **packet)
        c = JointDataset(self.rows, None, self.cfg, self.features)[0]
        for key in a["inputs"]: torch.testing.assert_close(a["inputs"][key], c["inputs"][key])
        self.assertFalse(torch.equal(a["targets"]["xyz_m"], c["targets"]["xyz_m"]))

    def test_initial_only_reader_contains_no_targets(self):
        batch = self.batch(targets=False)
        self.assertNotIn("targets", batch)
        self.assertEqual(set(batch["inputs"]), {"initial_xyz", "initial_rgb", "initial_rgb_valid", "roles",
            "entity_ids", "times_s", "text_features", "image", "point_mask", "time_mask"})
        output = self.model()(batch["inputs"])
        self.assertEqual(tuple(output["xyz_m"].shape), (2, 5, 8, 3))

    def test_initial_stationary_and_exact_zero_at_t0(self):
        model = self.model().eval(); inputs = self.batch()["inputs"]
        torch.testing.assert_close(model(inputs)["xyz_m"], inputs["initial_xyz"][:, None].expand(-1, 5, -1, -1))
        for head in model.heads:
            with torch.no_grad(): head.weight.fill_(.1); head.bias.fill_(1)
        inputs["times_s"][:, 0] = 0
        torch.testing.assert_close(model(inputs)["xyz_m"][:, 0], inputs["initial_xyz"], atol=0, rtol=0)

    def test_audit_logging_interval_and_first_record(self):
        self.cfg["audit_log_every_records"] = 2
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            audit(self.cfg["manifest"], self.cfg, self.root/"audit.json")
        text = out.getvalue()
        for line in ("Audit: checking 4", "Audit 1/4", "Audit 2/4", "Audit 4/4"):
            self.assertIn(line, text)
        self.assertNotIn("Audit 3/4", text)

    def test_only_declared_logging_upgrade_is_compatible(self):
        from common import code_hash, verify_checkpoint_source, log_interval
        path = Path(__file__).parent/"logging_compatibility.json"
        compatibility = read_json(path)
        self.assertEqual(code_hash(), compatibility["updated_code_sha256"])
        verify_checkpoint_source(compatibility["original_code_sha256"])
        with self.assertRaises(ValueError): verify_checkpoint_source("unknown_source")
        with patch("common.code_hash", return_value="changed_model_source"):
            with self.assertRaises(ValueError): verify_checkpoint_source(compatibility["original_code_sha256"])
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError): log_interval({"train_log_every_steps": value}, "train_log_every_steps", 10)

    def test_unknown_visibility_and_invalid_xyz_are_masked(self):
        batch = self.batch(); model = self.model()
        output = model(batch["inputs"])
        a, _ = objective(output, batch["inputs"], batch["targets"], model.role_scales, .05)
        targets = copy.deepcopy(batch["targets"])
        targets["visible"][:, :, 4:] = ~targets["visible"][:, :, 4:]
        b, _ = objective(output, batch["inputs"], targets, model.role_scales, .05)
        torch.testing.assert_close(a, b)
        targets["valid_3d"][:, :, 0] = False
        targets["xyz_m"][:, :, 0] = 1e8
        c, _ = objective(output, batch["inputs"], targets, model.role_scales, .05)
        targets["xyz_m"][:, :, 0] = 0
        d, _ = objective(output, batch["inputs"], targets, model.role_scales, .05)
        torch.testing.assert_close(c, d)

    def test_point_permutation_equivariance(self):
        model = self.model().eval()
        with torch.no_grad():
            for head in model.heads: head.weight.normal_(0, .1)
        inputs = self.batch()["inputs"]; before = model(inputs)["xyz_m"]
        order = torch.tensor([5, 0, 7, 1, 4, 2, 6, 3])
        moved = dict(inputs)
        for key in ("initial_xyz", "initial_rgb", "initial_rgb_valid", "roles", "entity_ids", "point_mask"):
            moved[key] = inputs[key][:, order]
        torch.testing.assert_close(model(moved)["xyz_m"], before[:, :, order], atol=2e-6, rtol=1e-5)

    def test_future_padding_does_not_change_valid_predictions(self):
        model = self.model().eval()
        with torch.no_grad():
            for head in model.heads: head.weight.normal_(0, .1)
        inputs = self.batch()["inputs"]; before = model(inputs)["xyz_m"]
        padded = dict(inputs)
        padded["times_s"] = torch.cat((inputs["times_s"], torch.full((2, 3), 999.)), 1)
        padded["time_mask"] = torch.cat((inputs["time_mask"], torch.zeros(2, 3, dtype=torch.bool)), 1)
        torch.testing.assert_close(model(padded)["xyz_m"][:, :5], before, atol=2e-6, rtol=1e-5)

    def test_language_conditioned_fit_two_opposite_motions(self):
        batch = self.batch(); model = self.model(); optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=0)
        model.eval()  # dropout=0; eval keeps this tiny optimization deterministic.
        for step in range(180):
            optimizer.zero_grad()
            loss, _ = objective(model(batch["inputs"]), batch["inputs"], batch["targets"], model.role_scales, 0)
            loss.backward(); optimizer.step()
        with torch.no_grad():
            output = model(batch["inputs"])["xyz_m"]
            error = torch.linalg.vector_norm(output-batch["targets"]["xyz_m"], dim=-1).mean().item()
            baseline = torch.linalg.vector_norm(batch["inputs"]["initial_xyz"][:, None]-batch["targets"]["xyz_m"], dim=-1).mean().item()
            swapped = dict(batch["inputs"]); swapped["text_features"] = swapped["text_features"].flip(0)
            difference = (model(swapped)["xyz_m"]-output).abs().max().item()
        self.assertLess(error, baseline*.2, (error, baseline))
        self.assertGreater(difference, .03)
        self.assertGreater(float(output[0, -1, :, 0].mean()-output[1, -1, :, 0].mean()), .08)

    def test_unsupported_final_frame_metrics_are_null(self):
        data = JointDataset(self.rows, "train", self.cfg, self.features)[0]
        target = data["targets"]["xyz_m"].numpy(); valid = data["targets"]["valid_3d"].numpy().copy()
        valid[-1, :4] = False
        report = sample_metrics(target, data["inputs"]["initial_xyz"].numpy(), target, valid,
                                 data["inputs"]["roles"].numpy(), data["inputs"]["entity_ids"].numpy())
        self.assertEqual(report["object"]["ade_mm"], 0)
        self.assertIsNone(report["object"]["fde_mm"])
        self.assertEqual(report["gripper"]["fde_mm"], 0)

    def test_frozen_text_adapter_and_cache_without_network(self):
        # Tiny RANDOM MPNet is only a test fixture for the real HF API path;
        # it is not a substitute production encoder or a pretrained result.
        from transformers import MPNetConfig, MPNetModel, MPNetTokenizer
        from text import cached_text
        snapshot = self.root/"tiny_mpnet"; snapshot.mkdir()
        vocab = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "move", "right", "left"]
        (snapshot/"vocab.txt").write_text("\n".join(vocab)+"\n", encoding="utf-8")
        tokenizer = MPNetTokenizer(str(snapshot/"vocab.txt")); tokenizer.save_pretrained(snapshot)
        MPNetModel(MPNetConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                   num_attention_heads=4, intermediate_size=32, max_position_embeddings=32)).save_pretrained(snapshot)
        with patch("huggingface_hub.snapshot_download", return_value=str(snapshot)) as mocked:
            rng = torch.get_rng_state().clone()
            a = cached_text(["Move right", "Move left"], self.cfg)
            torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)
            b = cached_text(["Move left", "Move right"], self.cfg)
            self.assertEqual(mocked.call_count, 1)
        torch.testing.assert_close(a["Move right"], b["Move right"])
        self.assertEqual(tuple(a["Move right"].shape), (16,))
        self.assertFalse(torch.equal(a["Move right"], a["Move left"]))
        self.assertFalse(a["Move right"].requires_grad)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_video_overlay_keeps_clock_and_projects_moving_camera(self):
        from visualize import overlay, project, video_info
        from common import save_npz
        row = dict(self.rows[0]); path = Path(row["record"])
        with np.load(path) as p: packet = {k: p[k].copy() for k in p.files}
        # Camera translates independently; future XYZ remains in initial-camera frame.
        packet["T_camera_from_reference"][:, 0, 3] = np.arange(6)*.005
        for t in range(6): packet["xy"][t], _ = project(packet["xyz_m"][t], packet["T_camera_from_reference"][t], packet["K"])
        np.savez_compressed(path, **packet)
        row["video"] = str(self.root/"source.mp4")
        command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64",
                   "-r", "5", "-i", "-", "-an", "-c:v", "libx264", "-threads", "1", "-pix_fmt", "yuv420p", row["video"]]
        subprocess.run(command, input=np.full((6, 64, 64, 3), 90, np.uint8).tobytes(), check=True)
        folder = self.root/"prediction"; folder.mkdir()
        save_npz(folder/"prediction.npz", xyz_m=packet["xyz_m"][1:], initial_xyz=packet["xyz_m"][0],
                 roles=packet["roles"], selected_indices=np.arange(8), frame_indices=np.arange(1, 6),
                 anchor_frame=np.asarray(0), times_s=packet["times_s"][1:])
        write_json(folder/"prediction.json", {"source": row})
        output = overlay(folder)
        _, _, fps, clock = video_info(output)
        self.assertEqual(fps, "5/1")
        np.testing.assert_allclose(clock, packet["video_times_s"])
        self.assertFalse(read_json(folder/"overlay.json")["retimed"])
        # Altering saved timing is rejected, not repaired with a delay/speed change.
        packet["video_times_s"][2] += .1; np.savez_compressed(path, **packet)
        with self.assertRaisesRegex(ValueError, "clocks disagree"): overlay(folder)

    def test_train_resume_evaluate_predict_integration(self):
        import engine
        with patch("engine.cached_text", return_value=self.features):
            run = engine.train(self.cfg)
            expected = copy.deepcopy(load_checkpoint(run/"last.pt")["model"])
            engine.train(self.cfg, run/"epoch_00001.pt")
        actual = load_checkpoint(run/"last.pt")["model"]
        for key in expected: torch.testing.assert_close(expected[key], actual[key], atol=0, rtol=0)
        report = engine.evaluate(run/"best.pt", "test", "cpu")
        self.assertEqual(report["examples"], 1)
        self.assertFalse((run/"evaluations"/"best_train.json").exists())
        from predict import predict
        args = SimpleNamespace(checkpoint=str(run/"best.pt"), device="cpu", instruction=None, input=None,
                               manifest=None, split="test", index=0, duration=None, fps=None, output=None, overlay=False)
        folder = predict(args)
        self.assertTrue((folder/"prediction.npz").is_file())
        self.assertTrue((folder/"trajectories.html").is_file())
        self.assertFalse(read_json(folder/"prediction.json")["future_observations_as_input"])
        # Pure inference file has no future tracks, timestamps, video or targets.
        initial = JointDataset(self.rows, "train", self.cfg, self.features, targets=False)[0]
        values = {k: initial["inputs"][k].numpy() for k in ("initial_xyz", "initial_rgb_valid", "roles", "entity_ids")}
        values["initial_rgb"] = np.full((8, 3), 128, np.uint8)
        np.savez(self.root/"initial_only.npz", **values)
        args.input = str(self.root/"initial_only.npz"); args.image = self.rows[0]["initial_image"]
        args.instruction = "Move right"; args.duration = 1.; args.fps = 5
        folder2 = predict(args)
        self.assertEqual(read_json(folder2/"prediction.json")["requested_future_steps"], 5)


if __name__ == "__main__": unittest.main()
