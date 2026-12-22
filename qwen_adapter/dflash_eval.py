"""Strict DFlash -> full Qwen3 verification, with no intermediate screening."""
import gc
import json
from pathlib import Path

import torch
from safetensors.torch import load_model

from qwen_adapter.cascade import Cascade
from qwen_adapter.data import atomic_json
from qwen_adapter.model import make_adapter
from qwen_adapter.runtime import emit


def aggregate(runs, maximum):
    rounds = [r for run in runs for r in run["rounds"]]
    n = len(rounds)
    accepted = sum(r["accepted"] for r in rounds)
    proposed = sum(r["proposed"] for r in rounds)
    eligible = [sum(r["proposed"] >= i for r in rounds) for i in range(1, 16)]
    hist = [sum(r["accepted"] == i for r in rounds) for i in range(16)]
    rejected = [sum(r["accepted"] == i and r["reason"] == "target_reject" for r in rounds)
                for i in range(15)]
    committed = sum(len(run["tokens"]) - 1 for run in runs)
    return dict(examples=len(runs), rounds=n, accepted=accepted, proposed=proposed,
                avg_accepted_length=accepted / n, avg_committed_length=committed / n,
                acceptance_rate=accepted / proposed, first_token_acceptance_rate=1 - hist[0]/n,
                full_block_acceptance_rate=hist[15]/max(1, eligible[-1]),
                acceptance_histogram=hist, first_rejection_histogram=rejected,
                per_position_prefix_rate=[sum(hist[i+1:])/max(1, e) for i,e in enumerate(eligible)],
                position_proposal_counts=eligible, num_speculative_tokens=15, max_new_tokens=maximum,
                verification="direct_dflash_strict_8b", tokens_per_second=(committed+len(runs)) /
                sum(run["seconds"] for run in runs))


@torch.inference_mode()
def validate(qwen, cfg, run, step, checkpoint, val, train, full):
    root = Path("results") / run
    spec = cfg["speculative"]
    maximum = spec["max_new_tokens"]
    quick = spec["quick_samples"]
    rows = val if full else val[:quick]
    def publish(kind, records):
        result = aggregate(records, maximum)
        atomic_json(root / f"{kind}-{step:06}.json", result)
        emit(run, kind, step, **result)
        print(kind, step, "strict accepted", result["avg_accepted_length"], flush=True)
        return result["avg_accepted_length"]

    cached = root / "baseline/shard-0.json"
    data = None
    if step == 0 and cached.exists():
        info = json.loads(cached.read_text())
        settings = info["settings"]
        if (settings["mode"] == "direct" and settings["maximum"] == maximum and
                Path(settings["draft"]).resolve() == checkpoint.resolve() and
                [r["index"] for r in info["rows"]] == [r["index"] for r in rows]):
            data = [r["runs"]["direct"] for r in info["rows"]]
    if data:
        publish("quick", data[:quick])
        score = publish("val", data)
    emit(run, "status", step, status="evaluating_train")
    path = Path(cfg["model"]["screening_adapter"])
    adapter = make_adapter(json.loads((path/"config.json").read_text()), qwen.target.config,
                           qwen.target.device).eval().requires_grad_(False)
    load_model(adapter, path / "adapter.safetensors")
    capacity = max(len(row["ids"]) for row in rows + train) + maximum + 16
    runner = Cascade(qwen, adapter, checkpoint, capacity, graphs=True, group_rounds=1)
    assert runner.draft.ids == cfg["model"]["target_layer_ids"]
    runner.warmup()
    def decode(row):
        return runner.generate(row["ids"], maximum, mode="direct")
    publish("train", [decode(r) for r in train])
    if not data:
        emit(run, "status", step, status="evaluating_quick")
        data = [decode(r) for r in rows[:quick]]
        score = publish("quick", data)
        if full:
            emit(run, "status", step, status="evaluating_val")
            data += [decode(r) for r in rows[quick:]]
            score = publish("val", data)
    runner.graphs.clear()
    del runner, adapter
    gc.collect()
    torch.cuda.empty_cache()
    return score if full else None
