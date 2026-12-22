"""Run grouped DFlash screening or compare all four decode paths."""

import argparse
import gc
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_model

from qwen_adapter.cascade import Cascade
from qwen_adapter.data import atomic_json, eval_data, prompt_ids, tokenizer
from qwen_adapter.model import make_adapter


DEFAULT = Path("checkpoints/transformer-2layer-100m-4loss-qwen3-vllm/step-250060")
MODES = ("greedy", "direct", "cascade", "grouped")


def summarize(rows):
    result = {"examples": len(rows)}
    for mode in rows[0]["runs"]:
        runs = [row["runs"][mode] for row in rows]
        rounds = [item for run in runs for item in run["rounds"]]
        n = len(rounds)
        tokens = sum(len(run["tokens"]) for run in runs)
        seconds = sum(run["seconds"] for run in runs)
        metric = dict(tokens=tokens, seconds=seconds, tokens_per_second=tokens / seconds,
                      prefill_seconds=sum(run["prefill_seconds"] for run in runs),
                      kv_bytes=runs[0]["kv_bytes"])
        if n:
            sums = {key: sum(t[key] for t in rounds) for key in ("proposed", "passed", "accepted", "deep")}
            steps = [s for t in rounds for s in t.get("steps", [t])]
            bridges = sum(s.get("bridge", False) for s in steps)
            metric.update(rounds=n, totals=sums, ends=dict(Counter(t["reason"] for t in rounds)),
                          draft_rounds=len(steps), bridges=bridges,
                          group_sizes=dict(Counter(len(t.get("steps", [t])) for t in rounds)),
                          mean_passed_per_draft=sum(s["passed"] for s in steps) / len(steps),
                          mean_passed_by_step=[
                              sum(col)/len(col) for col in (
                                  [t["steps"][i]["passed"] for t in rounds if len(t["steps"]) > i]
                                  for i in range(max(len(t.get("steps", [])) for t in rounds)))],
                          target_acceptance_rate=sums["accepted"] / sums["passed"] if sums["passed"] else None,
                          mean_per_round={key: v / n for key, v in sums.items()},
                          stage_ms_per_round={key: sum(t["stage_ms"][key] for t in runs) / n
                                              for key in runs[0]["stage_ms"]},
                          acceptance_rate=sums["accepted"] / (sums["proposed"] + bridges))
        result[mode] = metric
    for mode, baseline in [("direct","greedy"), ("cascade","greedy"), ("cascade","direct"),
                           ("grouped","greedy"), ("grouped","direct"), ("grouped","cascade")]:
        if mode not in result or baseline not in result:
            continue
        mismatches = []
        for row in rows:
            a, b = (row["runs"][name]["tokens"] for name in (mode, baseline))
            if a != b:
                pos = next((i for i, (x, y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))
                mismatches.append({"index": row["index"], "position": pos})
        result[mode + "_vs_" + baseline] = dict(
            speedup=result[mode]["tokens_per_second"] / result[baseline]["tokens_per_second"],
            identical=len(rows) - len(mismatches), mismatches=mismatches)
    return result


def merge(out, shards):
    parts = [json.loads((out / f"shard-{i}.json").read_text()) for i in range(shards)]
    if any(p["settings"] != parts[0]["settings"] for p in parts):
        raise ValueError("Shard settings differ")
    rows = sorted([r for part in parts for r in part["rows"]], key=lambda r:r["ordinal"])
    if [r["ordinal"] for r in rows] != list(range(parts[0]["settings"]["samples"])):
        raise ValueError("Incomplete or overlapping shard outputs")
    summary = dict(settings=parts[0]["settings"], overall=summarize(rows),
                   by_device={p["device"]: summarize(p["rows"]) for p in parts},
                   parity=[p["parity"] for p in parts])
    atomic_json(out / "summary.json", summary)
    print(json.dumps(summary["overall"], indent=2))


@torch.inference_mode()
def parity(runner, prompt):
    """Compare all logits with a full uncached teacher and check overwritten Adapter KV."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    q = runner.qwen
    tokens = torch.tensor([prompt], device=runner.device)
    mask = torch.ones_like(tokens, dtype=torch.bool)
    pos = runner.keys[:len(prompt)][None]
    starts = torch.tensor([0, len(prompt)], device=runner.device, dtype=torch.int32)
    def attend(_layer, query, key, value):
        return flash_attn_varlen_func(query, key, value, len(prompt), starts, len(prompt),
                                      cu_seqlens_k=starts, causal=True, fa_version=2)

    # One uncached pass across all 36 layers, without splitting the residual at 15.
    aux = {runner.split - 1: None}
    final = q.run_layers(q.target.embed_input_ids(tokens.flatten()), pos.flatten(),
                         0, runner.depth, attend, aux=aux)
    raw = aux[runner.split - 1][None]
    split = max(1, len(prompt) - 16)
    ref = q.project(final[split:])[None]
    runner.prefill(tokens[:, :split], "cascade")
    end = pos[:, split:]
    # Write incorrect data including future positions, then shorten the live range.
    dirty_pos = runner.keys[split:len(prompt) + 3][None]
    dirty = q.paged(torch.zeros_like(dirty_pos), dirty_pos, runner.target, 0, runner.split)
    runner._adapt(dirty, dirty_pos)
    q.paged(dirty, dirty_pos, runner.target, runner.split, runner.depth)
    states = q.paged(tokens[:, split:], end, runner.target, 0, runner.split)
    target = q.paged(states, end, runner.target, runner.split, runner.depth)
    actual = q.project(target)
    diff = (actual.float() - ref.float()).abs()
    torch.testing.assert_close(actual, ref, rtol=0.01, atol=0.2)
    cached = runner._adapt(states, end)
    uncached = runner.adapter(raw.float(), mask, position_ids=pos).to(raw.dtype)[:, split:]
    adapter_delta = (cached.float() - uncached.float()).abs()
    return dict(positions=end.numel(), stale_suffix=3, max_logit_error=diff.max().item(), mean_logit_error=diff.mean().item(),
                target_top1_matches=int((actual.argmax(-1)==ref.argmax(-1)).sum()),
                adapter_mean_error=adapter_delta.mean().item(),
                adapter_top1_matches=int((q.project(cached).argmax(-1)==q.project(uncached).argmax(-1)).sum()))


@torch.inference_mode()
def run(args):
    from vllm.model_executor.models.qwen3_split import Qwen3Split

    cfg = json.loads((args.checkpoint / "config.json").read_text())
    tok = tokenizer(cfg)
    if args.prompt is not None:
        samples = [dict(ids=prompt_ids(tok,args.prompt,False), index=0)]
    else:
        samples = eval_data(cfg,tok)[:args.samples]
    if not 0 <= args.shard < args.shards <= len(samples):
        raise ValueError("Invalid shard or sample count")
    maximum = args.max_new_tokens
    capacity = max(len(row["ids"]) for row in samples) + maximum + 16
    if maximum < 1 or capacity > cfg["data"]["max_seq_length"]:
        raise ValueError("Generation must fit the context including 16 work slots")
    settings = dict(checkpoint=str(args.checkpoint), draft=str(args.draft), samples=len(samples),
                    maximum=maximum, graphs=not args.eager, capacity=capacity, seed=cfg["data"]["seed"],
                    mode=args.mode, target=cfg["model"]["target_model_path"], dtype=cfg["training"]["dtype"],
                    shards=args.shards, proposals=15, batch_size=1, thinking=False,
                    draft_dtype="bfloat16", adapter_dtype=cfg["adapter"]["compute_dtype"],
                    exit_layer=cfg["model"]["exit_layer"], verification="strict_top1",
                    group_rounds=args.group_rounds, screen_threshold=args.screen_threshold)
    if args.target_threshold is not None:
        settings.update(verification="relative_probability",target_threshold=args.target_threshold)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    # Each shard owns one GPU and uses no collectives. Keep its process group
    # on CPU so shutdown does not wait for vLLM's idle NCCL watchdog.
    qwen = Qwen3Split.load(cfg, device)
    adapter = make_adapter(cfg,qwen.target.config,device).eval()
    load_model(adapter,args.checkpoint / "adapter.safetensors")
    runner = Cascade(qwen, adapter, args.draft, capacity, graphs=not args.eager,
                     group_rounds=args.group_rounds if args.mode in ("all", "grouped") else 1,
                     screen_threshold=args.screen_threshold, target_threshold=args.target_threshold)
    settings["draft_taps"] = runner.draft.ids
    settings["provisional_taps"] = [i for i in runner.draft.ids if i >= runner.split]
    runner.warmup()
    local = list(enumerate(samples))[args.shard::args.shards]
    modes = MODES if args.mode=="all" else (args.mode,)
    first = local[0][1]["ids"]
    checks = parity(runner,first) if args.mode in ("grouped","all") and len(first)>1 else {}
    if args.mode in ("grouped", "all") and runner.graphs is not None:
        for mode in (("direct", "cascade", "grouped") if args.mode == "all" else ("grouped",)):
            captured = runner.generate(first, min(32, maximum), mode)
            graph_cache, runner.graphs = runner.graphs, None
            try:
                eager = runner.generate(first, min(32, maximum), mode)
            finally:
                runner.graphs = graph_cache
            checks[mode + "_graph_matches_eager"] = all(
                captured[k] == eager[k] for k in ("tokens", "rounds"))
            if not checks[mode + "_graph_matches_eager"]:
                raise RuntimeError(f"{mode} CUDA Graph differed from eager decoding")
        if not torch.isfinite(runner.draft.cache.layers).all():
            raise FloatingPointError("Nonfinite DFlash KV cache")
    print("parity",checks,flush=True)
    for mode in modes:
        runner.generate(first, min(maximum, 32), mode)
    records = []
    for ordinal,row in local:
        answers = {}
        offset = ordinal % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            result = runner.generate(row["ids"], maximum, mode)
            result["text"] = tok.decode(result["tokens"],skip_special_tokens=True)
            answers[mode] = result
            if args.prompt is not None:
                print(mode,result["text"])
        records.append(dict(ordinal=ordinal,index=row["index"],runs=answers))
        print(row["index"], {m:(len(r["tokens"]),len(r["rounds"]),round(r["seconds"],3))
                              for m,r in answers.items()},flush=True)
    atomic_json(args.out / f"shard-{args.shard}.json",
                dict(device=f"{args.shard} {torch.cuda.get_device_name(0)}",settings=settings,
                     rows=records,parity=checks))
    if args.shards == 1:
        merge(args.out, 1)
    torch.cuda.synchronize()
    if runner.graphs is not None:
        runner.graphs.clear()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft",type=Path,default=Path("/data/share/zlab_qwen3_8b_dflash_b16"))
    parser.add_argument("--checkpoint",type=Path,default=DEFAULT)
    parser.add_argument("--out",type=Path,default=Path("results/dflash-grouped"))
    parser.add_argument("--prompt")
    parser.add_argument("--samples",type=int,default=20)
    parser.add_argument("--max-new-tokens",type=int,default=128)
    parser.add_argument("--mode",choices=(*MODES, "all"),default="grouped")
    parser.add_argument("--target-threshold",type=float,
                        help="Optional lossy 8B acceptance ratio relative to the top probability")
    parser.add_argument("--screen-threshold",type=float,
                        help="Relative light confidence for provisional acceptance before strict 8B verification")
    parser.add_argument("--group-rounds",type=int,choices=range(1, 6),default=3)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--merge",action="store_true")
    parser.add_argument("--eager",action="store_true")
    args = parser.parse_args()
    if args.merge:
        merge(args.out, args.shards)
        return
    from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
    try:
        run(args)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
