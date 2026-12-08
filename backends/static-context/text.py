"""Pinned frozen MPNet instructions, cached once. No substitute text encoder."""
from pathlib import Path
import re
import sqlite3
import numpy as np
import torch
from common import digest, read_json, write_json, atomic_torch_save, load_checkpoint, log_interval


def encode(instructions, cfg, on_batch=None):
    # Encoder construction/download is auxiliary setup. Preserve forecaster CPU
    # RNG so a cache hit/miss cannot change its subsequent weight initialization.
    with torch.random.fork_rng(devices=[]):
        return _encode(instructions, cfg, on_batch)


def _encode(instructions, cfg, on_batch=None):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    revision = cfg["text_revision"]
    interval = log_interval(cfg, "text_log_every_batches", 1)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("text_revision must be an immutable 40-character commit")
    print(f"Loading frozen text encoder: {cfg['text_model']} | {len(instructions)} instructions", flush=True)
    snapshot = snapshot_download(cfg["text_model"], revision=revision,
        allow_patterns=["config.json", "model.safetensors", "pytorch_model.bin", "tokenizer*",
                        "vocab.txt", "special_tokens_map.json", "added_tokens.json"])
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(snapshot, local_files_only=True).to(cfg["text_device"]).eval()
    model.requires_grad_(False)
    outputs = {}
    with torch.inference_mode():
        for offset in range(0, len(instructions), cfg["text_batch_size"]):
            texts = instructions[offset:offset+cfg["text_batch_size"]]
            # No silent loss of a long instruction.
            lengths = [len(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in texts]
            maximum = min(tokenizer.model_max_length, model.config.max_position_embeddings)
            if max(lengths) > maximum: raise ValueError("Instruction exceeds the frozen encoder context length")
            tokens = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
            tokens = {k: v.to(cfg["text_device"]) for k, v in tokens.items()}
            hidden = model(**tokens).last_hidden_state.float()
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (hidden*mask).sum(1)/mask.sum(1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled, dim=-1).cpu()
            current = {text: feature.clone() for text, feature in zip(texts, pooled)}
            outputs.update(current)
            if on_batch is not None: on_batch(current)
            batch_number = offset//cfg["text_batch_size"]+1
            if batch_number == 1 or batch_number % interval == 0 or offset+len(texts) == len(instructions):
                print(f"Frozen instruction features {min(offset+len(texts), len(instructions))}/{len(instructions)}", flush=True)
    return outputs


def cached_text(instructions, cfg):
    instructions = sorted(set(instructions))
    identity = digest({"model": cfg["text_model"], "revision": cfg["text_revision"], "instructions": instructions})
    path = Path(cfg["work_dir"])/"text_cache"/(identity+".pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path.parent/"instructions.sqlite", timeout=60)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("CREATE TABLE IF NOT EXISTS features (identity TEXT PRIMARY KEY, instruction TEXT NOT NULL, vector BLOB NOT NULL, sha256 TEXT NOT NULL)")
    encoder_id = {"model": cfg["text_model"], "revision": cfg["text_revision"], "pooling": "mask-mean-l2-v1"}
    def key(text): return digest(dict(encoder_id, instruction=text))
    def persist(values):
        import hashlib
        stored = []
        for text, feature in values.items():
            array = np.asarray(feature.detach().cpu(), dtype="<f4")
            if array.ndim != 1 or not np.isfinite(array).all(): raise ValueError("Invalid encoded instruction")
            raw = array.tobytes()
            stored.append((key(text), text, raw, hashlib.sha256(raw).hexdigest()))
        with connection: connection.executemany("INSERT OR REPLACE INTO features VALUES(?,?,?,?)", stored)
    try:
        if path.is_file():
            print(f"Reusing frozen text features: {len(instructions)} instructions", flush=True)
            features = load_checkpoint(path)
            if set(features) != set(instructions): raise ValueError("Incomplete text cache")
            # Import the previous release's whole-set cache once, so future
            # subsets/additions can reuse it instruction-by-instruction.
            missing_import = {}
            for text in instructions:
                if connection.execute("SELECT 1 FROM features WHERE identity=?", (key(text),)).fetchone() is None:
                    missing_import[text] = features[text]
            if missing_import: persist(missing_import)
        else:
            import hashlib
            features = {}
            for text in instructions:
                row = connection.execute("SELECT instruction,vector,sha256 FROM features WHERE identity=?", (key(text),)).fetchone()
                if row:
                    if row[0] != text or hashlib.sha256(row[1]).hexdigest() != row[2]:
                        raise ValueError("Corrupted per-instruction cache")
                    features[text] = torch.from_numpy(np.frombuffer(row[1], dtype="<f4").copy())
            missing = [t for t in instructions if t not in features]
            print(f"Instruction cache: reused {len(features)}/{len(instructions)} | encode {len(missing)} new", flush=True)
            if missing: features.update(encode(missing, cfg, on_batch=persist))
            atomic_torch_save(path, features)
            write_json(path.with_suffix(".json"), {"model": cfg["text_model"], "revision": cfg["text_revision"],
                       "instructions": len(instructions), "pooling": "attention-mask mean; L2 normalized; frozen"})
    finally: connection.close()
    if set(features) != set(instructions): raise ValueError("Incomplete text cache")
    for value in features.values():
        if value.ndim != 1 or not torch.isfinite(value).all(): raise ValueError("Invalid text cache")
    return features
