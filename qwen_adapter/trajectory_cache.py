import json
import sqlite3
from collections import deque
from pathlib import Path

import torch

from qwen_adapter.decode import greedy


def open_trajectories(config, run, token_path, requested, count, generation_config):
    data = config["data"]
    settings = dict(data["generate_responses"], max_seq_length=data["max_seq_length"])
    model_path = Path(config["model"]["target_model_path"]).resolve()
    weights = {path.name: [path.stat().st_size, path.stat().st_mtime_ns]
               for path in model_path.glob("*.safetensors")}
    identity = dict(max_new_tokens=settings["max_new_tokens"], max_seq_length=settings["max_seq_length"],
                    temperature=0, dtype=config["training"]["dtype"], model=str(model_path), weights=weights,
                    eos=generation_config.eos_token_id, pad=generation_config.pad_token_id,
                    source=str(token_path.resolve()), source_mtime=token_path.stat().st_mtime_ns,
                    limit=requested, seed=data["seed"], num_samples=count)
    if settings.get("backend") == "vllm":
        identity["backend"] = "vllm"
    path = settings.get("cache_path", Path("data/generated-answers") / f"{run}.sqlite3")
    return TargetTrajectories(path, identity, settings)


class TargetTrajectories:
    def __init__(self, path, identity, settings):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.cache = sqlite3.connect(path, timeout=60)
        identity = json.dumps(identity, sort_keys=True)
        with self.cache:
            self.cache.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            self.cache.execute("CREATE TABLE IF NOT EXISTS continuations (sample INTEGER PRIMARY KEY, ids TEXT NOT NULL)")
            self.cache.execute("INSERT OR IGNORE INTO metadata VALUES ('identity', ?)", (identity,))
            saved = self.cache.execute("SELECT value FROM metadata WHERE key = 'identity'").fetchone()[0]
            if saved != identity:
                raise ValueError(f"Trajectory cache was created for a different dataset or Target: {path}")
        self.batch_size = settings["batch_size"]
        self.max_padded_tokens = settings["max_padded_tokens"]
        self.maximum = settings["max_new_tokens"]
        self.max_total = settings["max_seq_length"]
        if min(self.batch_size, self.max_padded_tokens, self.maximum, self.max_total) < 1:
            raise ValueError("Trajectory generation sizes must be positive")

    def count(self):
        return self.cache.execute("SELECT COUNT(*) FROM continuations").fetchone()[0]

    def lengths(self):
        return dict(self.cache.execute("SELECT sample, json_array_length(ids) FROM continuations"))

    def _read(self, indices):
        ids = {}
        for start in range(0, len(indices), 512):
            block = indices[start:start + 512]
            slots = ",".join("?" for _ in block)
            rows = self.cache.execute(f"SELECT sample, ids FROM continuations WHERE sample IN ({slots})", block)
            ids.update((index, json.loads(tokens)) for index, tokens in rows)
        return ids

    def missing(self, indices):
        return sorted(set(indices) - self._read(sorted(set(indices))).keys())

    def store(self, batch, generated, limits):
        pairs = []
        for index, tokens, limit in zip(batch, generated, limits, strict=True):
            if not 1 <= len(tokens) <= limit:
                raise ValueError(f"Invalid Target continuation for prompt {index}")
            pairs.append((index, json.dumps(tokens, separators=(",", ":"))))
        with self.cache:
            self.cache.executemany("INSERT OR IGNORE INTO continuations VALUES (?, ?)", pairs)

    def _pending_batches(self, prompts, missing):
        planned = sorted((min(self.maximum, self.max_total - len(prompts[i]["ids"])),
                          len(prompts[i]["ids"]), i) for i in missing)
        batch = []
        prior_limit = None
        for limit, length, index in planned:
            if limit < 1:
                raise ValueError(f"Prompt {index} leaves no room for a Target response")
            if batch and (limit != prior_limit or len(batch) >= self.batch_size
                          or (len(batch) + 1) * (length + limit) > self.max_padded_tokens):
                yield prior_limit, batch
                batch = []
            batch.append(index)
            prior_limit = limit
        if batch:
            yield prior_limit, batch

    def prepare(self, prompts, indices, qwen, on_generation=None):
        indices = sorted(set(indices))
        cached = self._read(indices)
        missing = set(indices) - cached.keys()
        if missing:
            if qwen is None:
                raise ValueError(f"vLLM has not prepared {len(missing)} training answers")
            if on_generation:
                on_generation()
            pending = deque(self._pending_batches(prompts, missing))
            while pending:
                limit, batch = pending.popleft()
                try:
                    generated, _ = greedy(qwen, [prompts[index]["ids"] for index in batch], limit)
                except torch.cuda.OutOfMemoryError:
                    if len(batch) == 1:
                        raise
                    middle = len(batch) // 2
                    pending.appendleft((limit, batch[middle:]))
                    pending.appendleft((limit, batch[:middle]))
                    continue
                self.store(batch, generated, [limit] * len(batch))
            cached.update(self._read(sorted(missing)))
        return {index: dict(ids=prompts[index]["ids"] + cached[index],
                            prompt_length=prompts[index]["prompt_length"]) for index in indices}
