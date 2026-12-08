"""Exercise the frozen implementation and the new launcher with tiny synthetic data.

The cached synthetic language vectors are fixtures, not semantic embeddings or
evidence of model quality. No network, real data, or trained weights are needed.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    def call(self, args, cwd=ROOT):
        result = subprocess.run([sys.executable, *map(str, args)], cwd=cwd,
                                capture_output=True, text=True,
                                env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        self.assertEqual(result.returncode, 0, result.stdout[-8000:] + "\n" + result.stderr[-8000:])
        return result.stdout

    def test_static_context_behavior_and_training_regressions(self):
        self.call([ROOT / "tests" / "run_backend.py", "--model", "static-context"])

    def test_joint_context_regressions(self):
        self.call([ROOT / "tests" / "run_backend.py", "--model", "joint-context"])

    def test_object_gripper_regressions(self):
        self.call([ROOT / "tests" / "run_backend.py", "--model", "object-gripper"])

    def test_portable_train_evaluate_predict_and_plot(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = '''
import sys, json
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import torch
from test_static_context import StaticContextTests
case = StaticContextTests()
case.setUp()
try:
    folder = Path(sys.argv[2])
    # Complete all subprocesses before fixture cleanup.
    text = folder / 'text.pt'
    torch.save(case.features, text)
    from common import sha256
    cfg = dict(case.cfg, text_features_source=str(text), text_features_source_sha256=sha256(text))
    path = folder / 'config.json'
    path.write_text(json.dumps(cfg))
    import subprocess
    command = [sys.executable, sys.argv[3]]
    for operation in [
        ['check'], ['train'], ['evaluate', '--split', 'test'],
        ['predict', '--split', 'test', '--index', '0', '--output', str(folder/'prediction')],
        ['train', '--resume', 'latest']
    ]:
        subprocess.run(command + operation + ['--config', str(path), '--device', 'cpu'], check=True)
    work = Path(cfg['work_dir'])
    run = json.loads((work/'latest.json').read_text())['run_dir']
    subprocess.run([sys.executable, str(Path(sys.argv[3]).with_name('plot_losses.py')), '--run-dir', run, '--output', str(folder/'loss.png')], check=True)
    assert (folder/'prediction'/'trajectories.html').is_file()
    assert (folder/'prediction'/'prediction.npz').is_file()
    assert (folder/'loss.png').stat().st_size > 1000
finally:
    case.doCleanups()
'''
            fixture = root / "exercise.py"
            fixture.write_text(script)
            self.call([fixture, ROOT / "backends" / "static-context", root, ROOT / "run.py"], cwd=root)


if __name__ == "__main__":
    unittest.main()
