"""Small persistence helpers. JSON is always UTF-8; saved outputs are atomic."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from datetime import datetime, timezone


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def code_hash():
    return digest({p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def verify_checkpoint_source(expected):
    """Accept exact source or explicitly tested numerical-compatible releases."""
    actual = code_hash()
    if actual == expected: return
    path = Path(__file__).parent/"logging_compatibility.json"
    if path.is_file():
        upgrade = read_json(path)
        prior = [upgrade["original_code_sha256"]] + upgrade.get("compatible_prior_code_sha256", [])
        if actual == upgrade["updated_code_sha256"] and expected in prior:
            return
    raise ValueError("Checkpoint was created with different predictor source code; use its matching package")


def log_interval(cfg, key, default):
    value = cfg.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def expand(path):
    return Path(os.path.expandvars(str(path))).expanduser().resolve()


def config(path):
    value = read_json(path)
    for key in ("manifest", "work_dir", "python"): value[key] = str(expand(value[key]))
    return value


def utc():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")


def disk_check(folder, reserve):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free / 1024**3
    if free < reserve: raise RuntimeError(f"{free:.1f} GiB free; configured reserve is {reserve} GiB")


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def atomic_torch_save(path, value):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    torch.save(value, tmp); tmp.replace(path)


def load_checkpoint(path):
    import torch
    # Checkpoints contain optimizer/RNG state. Load only your own trusted files.
    return torch.load(path, map_location="cpu", weights_only=False)


def save_npz(path, **arrays):
    import numpy as np
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as stream: np.savez_compressed(stream, **arrays)
    tmp.replace(path)


class RunLock:
    """OS releases this advisory lock even after a killed training process."""
    def __init__(self, folder): self.path = Path(folder) / "training.lock"
    def __enter__(self):
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a")
        try: fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close(); raise RuntimeError(f"Another process is training in {self.path.parent}")
        return self
    def __exit__(self, *args): self.stream.close()
