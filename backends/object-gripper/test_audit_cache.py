"""Incremental work reuse and cache invalidation, with synthetic records only."""
import copy
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import data
from common import read_json, sha256, write_json
from data import audit, JointDataset
from test_pipeline import fixture, tiny_config
from text import cached_text


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="conditional_cache_test_")
        self.root = Path(self.temp.name)
        self.rows, self.features = fixture(self.root); self.cfg = tiny_config(self.root)

    def tearDown(self): self.temp.cleanup()

    def scan(self, cfg=None):
        return audit(self.cfg["manifest"], cfg or self.cfg, self.root/"audit.json")[1]

    def rewrite(self, index, change):
        path = Path(self.rows[index]["record"])
        with np.load(path, allow_pickle=False) as p: packet = {k: p[k].copy() for k in p.files}
        change(packet)
        np.savez_compressed(path, **packet)

    def test_warm_cache_never_reopens_arrays_or_images_or_hashes(self):
        first = self.scan()
        self.assertEqual(first["cache"]["validated_records"], 4)
        self.assertEqual(first["cache"]["hashed_files"], 8)
        with patch("data.np.load", side_effect=AssertionError("Should reuse record validation")), \
             patch("data.Image.open", side_effect=AssertionError("Should reuse image validation")), \
             patch("audit_cache.sha256", side_effect=AssertionError("Should reuse unchanged-file proof")):
            second = self.scan()
        self.assertEqual(second["cache"]["reused_records"], 4)
        self.assertEqual(second["cache"]["validated_records"], 0)
        self.assertEqual(second["cache"]["hashed_files"], 0)
        self.assertEqual(first["train_only_role_rms_m"], second["train_only_role_rms_m"])

    def test_changed_content_revalidates_only_changed_record(self):
        first = self.scan()
        self.rewrite(0, lambda p: p["xyz_m"].__setitem__((slice(1, None), slice(None), 0), .5))
        second = self.scan()
        self.assertEqual(second["cache"]["reused_records"], 3)
        self.assertEqual(second["cache"]["validated_records"], 1)
        self.assertEqual(second["cache"]["hashed_files"], 1)
        self.assertNotEqual(first["train_only_role_rms_m"], second["train_only_role_rms_m"])
        full = self.scan(dict(self.cfg, full_audit=True))
        self.assertEqual(second["train_only_role_rms_m"], full["train_only_role_rms_m"])

    def test_restored_mtime_still_detects_change_and_checksum_failure(self):
        self.rows[0]["record_sha256"] = sha256(self.rows[0]["record"])
        write_json(self.cfg["manifest"], {"records": self.rows})
        self.scan(); path = Path(self.rows[0]["record"]); previous = path.stat()
        self.rewrite(0, lambda p: p["xyz_m"].__setitem__((1, 0, 0), 2))
        os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        with self.assertRaises(RuntimeError): self.scan()
        self.assertIn("checksum mismatch", str(read_json(self.root/"audit.json")["errors"]))

    def test_full_audit_forces_fresh_checks(self):
        self.scan(); report = self.scan(dict(self.cfg, full_audit=True))
        self.assertEqual(report["cache"]["reused_records"], 0)
        self.assertEqual(report["cache"]["hashed_files"], 8)
        self.assertEqual(report["cache"]["validated_records"], 4)

    def test_current_split_changes_reaggregate_stats_without_arrays(self):
        self.rewrite(2, lambda p: p["xyz_m"].__setitem__((slice(1, None), slice(None), 0), 2))
        first = self.scan()
        self.rows[0]["split"], self.rows[2]["split"] = "validation", "train"
        write_json(self.cfg["manifest"], {"records": self.rows})
        second = self.scan()
        self.assertEqual(second["cache"]["reused_records"], 4)
        self.assertNotEqual(first["train_only_role_rms_m"], second["train_only_role_rms_m"])
        full = self.scan(dict(self.cfg, full_audit=True))
        self.assertEqual(second["train_only_role_rms_m"], full["train_only_role_rms_m"])

    def test_split_leakage_rechecked_even_with_warm_content_cache(self):
        self.scan(); self.rows[3]["split_group"] = self.rows[0]["split_group"]
        write_json(self.cfg["manifest"], {"records": self.rows})
        with self.assertRaises(RuntimeError): self.scan()
        self.assertIn("leakage", str(read_json(self.root/"audit.json")["errors"]))

    def test_sampling_settings_invalidate_record_validation(self):
        self.scan(); cfg = dict(self.cfg, object_points=2)
        report = self.scan(cfg)
        self.assertEqual(report["cache"]["validated_records"], 4)
        self.assertEqual(report["cache"]["hashed_files"], 0)

    def test_failed_pass_saves_good_records_for_explicit_reviewed_manifest(self):
        self.rewrite(0, lambda p: p["valid_3d"].__setitem__((slice(1, None), slice(4, None)), False))
        with self.assertRaises(RuntimeError): self.scan()
        before = read_json(self.root/"audit.json")
        self.assertEqual(before["cache"]["validated_records"], 4)
        self.assertEqual(len(before["errors"]), 1)
        # Explicit test selection: production audit never drops this row itself.
        write_json(self.cfg["manifest"], {"records": self.rows[1:]})
        with patch("data.np.load", side_effect=AssertionError("Completed checks should survive failure")):
            report = self.scan()
        self.assertEqual(report["cache"]["reused_records"], 3)
        self.assertEqual(report["records"], 3)
        self.assertTrue(Path(self.rows[0]["record"]).is_file())

    def test_interrupted_pass_retains_committed_record_checks(self):
        load = np.load; calls = []
        def interrupt(*args, **kwargs):
            calls.append(args[0])
            if len(calls) == 2: raise KeyboardInterrupt()
            return load(*args, **kwargs)
        with patch("data.np.load", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt): self.scan()
        report = self.scan()
        self.assertEqual(report["cache"]["reused_records"], 1)
        self.assertEqual(report["cache"]["validated_records"], 3)

    def test_transient_io_failure_is_retried_without_rechecking_good_records(self):
        load = np.load; calls = []
        def fail_once(*args, **kwargs):
            calls.append(args[0])
            if len(calls) == 1: raise OSError("temporary storage error")
            return load(*args, **kwargs)
        with patch("data.np.load", side_effect=fail_once):
            with self.assertRaises(RuntimeError): self.scan()
        report = self.scan()
        self.assertEqual(report["cache"]["reused_records"], 3)
        self.assertEqual(report["cache"]["validated_records"], 1)

    def test_published_manifest_update_does_not_discard_frozen_snapshot(self):
        expected = hashlib.sha256(Path(self.cfg["manifest"]).read_bytes()).hexdigest()
        load = np.load; changed = []
        def publish(*args, **kwargs):
            if not changed:
                changed.append(True)
                write_json(self.cfg["manifest"], {"records": self.rows[:3]})
            return load(*args, **kwargs)
        with patch("data.np.load", side_effect=publish): report = self.scan()
        self.assertEqual(report["records"], 4)
        self.assertEqual(report["source_manifest_sha256"], expected)
        self.assertEqual(len(read_json(self.cfg["manifest"])["records"]), 3)

    def test_dataset_decompresses_each_requested_array_once(self):
        actual = np.lib.npyio.NpzFile.__getitem__; reads = {}
        def count(packet, name):
            reads[name] = reads.get(name, 0)+1
            return actual(packet, name)
        with patch.object(np.lib.npyio.NpzFile, "__getitem__", count):
            JointDataset(self.rows, "train", self.cfg, self.features)[0]
        self.assertTrue(reads)
        self.assertTrue(all(v == 1 for v in reads.values()), reads)

    def test_record_audit_decompresses_each_array_once(self):
        actual = np.lib.npyio.NpzFile.__getitem__; reads = {}
        def count(packet, name):
            key = (packet.zip.filename, name)
            reads[key] = reads.get(key, 0)+1
            return actual(packet, name)
        with patch.object(np.lib.npyio.NpzFile, "__getitem__", count): self.scan()
        self.assertTrue(reads)
        self.assertTrue(all(v == 1 for v in reads.values()), reads)

    def fake_encode(self, instructions, cfg, on_batch=None):
        values = {t: torch.tensor([float(ord(t[0])), 1., 2., 3.]) for t in instructions}
        if on_batch: on_batch(values)
        return values

    def test_instruction_subsets_and_additions_reuse_previous_embeddings(self):
        with patch("text.encode", side_effect=self.fake_encode) as encode:
            first = cached_text(["a", "b"], self.cfg)
            self.assertEqual(encode.call_count, 1)
            subset = cached_text(["b"], self.cfg)
            self.assertEqual(encode.call_count, 1)
            torch.testing.assert_close(first["b"], subset["b"], atol=0, rtol=0)
            larger = cached_text(["a", "b", "c"], self.cfg)
            self.assertEqual(encode.call_count, 2)
            self.assertEqual(encode.call_args.args[0], ["c"])
            torch.testing.assert_close(larger["a"], first["a"], atol=0, rtol=0)

    def test_interrupted_instruction_encoding_keeps_finished_batches(self):
        def interrupted(instructions, cfg, on_batch=None):
            on_batch(self.fake_encode(["a"], cfg)); raise KeyboardInterrupt()
        with patch("text.encode", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt): cached_text(["a", "b"], self.cfg)
        with patch("text.encode", side_effect=self.fake_encode) as encode:
            values = cached_text(["a", "b"], self.cfg)
            self.assertEqual(encode.call_args.args[0], ["b"])
            self.assertEqual(set(values), {"a", "b"})
