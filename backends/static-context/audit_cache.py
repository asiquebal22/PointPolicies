"""Persistent, incremental file/record verification; no model/data filtering.

Warm cache uses local file identity (device, inode, size, mtime_ns, ctime_ns).
New/changed files are hashed and new content/settings are validated. --full-audit
forces a fresh byte hash and record validation. SQLite commits each completed
record, including failures, so an interrupted pass retains its verified work.
"""
import json
from pathlib import Path
import sqlite3
from common import digest, sha256


def signature(path):
    stat = Path(path).stat()
    if not Path(path).is_file(): raise FileNotFoundError(path)
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


class AuditCache:
    def __init__(self, work_dir, full=False):
        self.path = Path(work_dir)/"audit_cache.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=60)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS files (
              path TEXT PRIMARY KEY, signature TEXT NOT NULL, sha256 TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS validations (
              identity TEXT PRIMARY KEY, result TEXT NOT NULL);
        """)
        self.full = bool(full)
        self.counts = {"hashed_files": 0, "unchanged_files": 0,
                       "validated_records": 0, "reused_records": 0}

    def __enter__(self): return self
    def __exit__(self, *args): self.connection.close()

    def prove(self, row):
        proofs = {}
        for field in ("record", "initial_image"):
            path = str(Path(row[field]).resolve())
            before = signature(path); encoded = json.dumps(before)
            old = self.connection.execute("SELECT signature,sha256 FROM files WHERE path=?", (path,)).fetchone()
            if not self.full and old and old[0] == encoded:
                actual = old[1]; self.counts["unchanged_files"] += 1
            else:
                actual = sha256(path)
                if signature(path) != before: raise ValueError(f"File changed while hashing: {path}")
                with self.connection:
                    self.connection.execute("INSERT OR REPLACE INTO files VALUES(?,?,?)", (path, encoded, actual))
                self.counts["hashed_files"] += 1
            expected = row.get(field+"_sha256")
            if expected and actual != expected: raise ValueError(f"{field} checksum mismatch: {path}")
            row[field+"_sha256"] = actual
            proofs[field] = {"path": path, "signature": before, "sha256": actual}
        return proofs

    @staticmethod
    def stable(proofs):
        for proof in proofs.values():
            if signature(proof["path"]) != proof["signature"]:
                raise ValueError(f"File changed during validation: {proof['path']}")

    def validate(self, row, cfg, validator_identity, function):
        proofs = self.prove(row)
        key = digest({"validator": validator_identity,
                      "files": {k: v["sha256"] for k, v in proofs.items()},
                      "dataset": row["dataset"], "video_id": row["video_id"],
                      "instruction": row["instruction"], "seed": cfg["seed"],
                      "object_points": cfg["object_points"], "gripper_points": cfg["gripper_points"],
                      "context_object_points": cfg.get("context_object_points"),
                      "support_surface_points": cfg.get("support_surface_points")})
        old = None if self.full else self.connection.execute(
            "SELECT result FROM validations WHERE identity=?", (key,)).fetchone()
        if old:
            result = json.loads(old[0]); self.counts["reused_records"] += 1
        else:
            cacheable = True
            try: result = {"ok": True, "statistics": function(row, cfg)}
            except Exception as error:
                result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                # Intentional schema/label failures are ValueError. Transient
                # I/O/resource failures must be retried, not permanently cached.
                cacheable = isinstance(error, ValueError)
            self.stable(proofs)
            if cacheable:
                with self.connection:
                    self.connection.execute("INSERT OR REPLACE INTO validations VALUES(?,?)",
                                            (key, json.dumps(result, allow_nan=False)))
            self.counts["validated_records"] += 1
        self.stable(proofs)
        return result
