"""Identity, paths, and checkpoint choice independent of data/model downloads."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pointpolicies_launcher", ROOT / "run.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class PortabilityTests(unittest.TestCase):
    def test_frozen_python_sources_and_checkpoint_identities(self):
        snapshots = json.loads((ROOT / "backends" / "SOURCE_SNAPSHOTS.json").read_text())
        for name, info in snapshots.items():
            files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((ROOT / "backends" / name).glob("*.py"))}
            self.assertEqual(files, info["python_files"], name)
            digest = hashlib.sha256(json.dumps(files, sort_keys=True, allow_nan=False).encode()).hexdigest()
            self.assertEqual(digest, info["code_sha256"], name)

    def test_config_paths_are_relative_to_configuration(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = root / "config.json"
            path.write_text(json.dumps(dict(manifest="records.json", work_dir="$POINTPOLICIES_TEST_ROOT/output", python="/missing/python")))
            with patch.dict(os.environ, POINTPOLICIES_TEST_ROOT=tmp):
                cfg = launcher.load_config(path)
            self.assertEqual(cfg["manifest"], str(root / "records.json"))
            self.assertEqual(cfg["work_dir"], str(root / "output"))
            self.assertEqual(cfg["python"], sys.executable)
            path.write_text(json.dumps(dict(manifest="$POINTPOLICIES_UNSET/records.json", work_dir="output")))
            with patch.dict(os.environ):
                os.environ.pop("POINTPOLICIES_UNSET", None)
                with self.assertRaisesRegex(ValueError, "Unset environment"):
                    launcher.load_config(path)

    def test_latest_uses_saved_time_and_excludes_frozen_text(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            for stamp, name in ((10, "inspect_9.pt"), (20, "last.pt"), (30, "text_features.pt"), (40, "last.pt.part")):
                path = run / name
                path.touch()
                os.utime(path, (stamp, stamp))
            self.assertEqual(Path(launcher.select_checkpoint({}, "latest", run)).name, "last.pt")
            self.assertEqual(Path(launcher.select_checkpoint({}, str(run / "inspect_9.pt"))).name, "inspect_9.pt")
            with self.assertRaisesRegex(FileNotFoundError, "best.pt"):
                launcher.select_checkpoint({}, "best.pt", run)

    def test_configuration_creation_does_not_overwrite_existing_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            args = ["--manifest", str(Path(tmp) / "manifest.json"), "--work-dir", str(Path(tmp) / "work"), "--output", str(path)]
            launcher.write_config(args)
            before = path.read_bytes()
            self.assertEqual(json.loads(before)["pointpolicies_model"], "static-context")
            with self.assertRaises(FileExistsError):
                launcher.write_config(args)
            self.assertEqual(before, path.read_bytes())

    def test_configuration_prevents_silently_changing_model_variant(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(dict(pointpolicies_model="object-gripper")))
            result = subprocess.run([sys.executable, str(ROOT / "run.py"), "predict", "--config", str(path),
                                     "--model", "static-context"], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("conflicts", result.stderr)

    def test_all_model_command_help(self):
        for model in launcher.MODELS:
            result = subprocess.run([sys.executable, str(ROOT / "run.py"), "predict", "--model", model, "--help"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--overlay", result.stdout)

    def test_frame_passthrough_adapts_only_the_equivalent_ffmpeg_option(self):
        spec = importlib.util.spec_from_file_location("video_compat", ROOT / "video_compat.py")
        video = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(video)
        self.assertEqual(video.passthrough_option("-vsync value  video sync\n"), "-vsync")
        self.assertEqual(video.passthrough_option("-fps_mode[:<stream_spec>]  set framerate mode\n"), "-fps_mode")
        with self.assertRaises(RuntimeError):
            video.passthrough_option("Unrelated command help")
        from unittest.mock import Mock
        process = Mock()
        wrapped = video.FFmpegSubprocess(process)
        wrapped.Popen(["ffmpeg", "-i", "video.mp4", "-vsync", "0", "-"])
        process.Popen.assert_called_once_with(["ffmpeg", "-i", "video.mp4", "-fps_mode", "passthrough", "-"])


if __name__ == "__main__":
    unittest.main()
