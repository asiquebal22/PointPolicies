"""Run a frozen backend's tests through the repository's video compatibility layer."""
import argparse
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("static-context", "joint-context", "object-gripper"))
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    backend = ROOT / "backends" / args.model
    sys.path.insert(0, str(backend))
    from video_compat import prepare_overlay
    prepare_overlay()
    tests = unittest.defaultTestLoader.discover(str(backend), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    raise SystemExit(0 if result.wasSuccessful() else 1)
