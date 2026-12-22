import argparse
import json
import re
import time
from fractions import Fraction
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_model
from transformers.cache_utils import DynamicCache

from qwen_adapter.config import load_config, require_reference_config
from qwen_adapter.data import atomic_json, eval_data, tokenizer
from qwen_adapter.decode import DecodeStats, greedy, left_pad, positions, speculative_decode
from qwen_adapter.model import Qwen, causal_mask, make_adapter
from qwen_adapter.runtime import collect, emit, setup

NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*-?\d+)?")

def reference_path(run, *, target_only=False):
    return Path("results", run, "target-reference.json" if target_only else "greedy-reference.json")


def load_greedy_reference(run, maximum, *, target_only=False):
    payload = json.loads(reference_path(run, target_only=target_only).read_text())
    if payload["backend"] != "vllm_cuda_graph" or payload["identity"]["max_new_tokens"] != maximum:
        raise ValueError("The cached vLLM greedy comparison has a different backend or token limit")
    return {int(index): tokens for index, tokens in payload["outputs"].items()}


def evaluation_exists(run, kind, step, examples=None):
    path = Path("results", run, f"{kind}-{step:06}.json")
    return path.is_file() and (examples is None or json.loads(path.read_text()).get("examples") == examples)


def answer_value(text):
    # The GSM8K reference delimiter and common final-answer markers take precedence.
    text = re.split(r"####|\\boxed\{|(?:the )?(?:final )?answer is\b",
                    text, flags=re.IGNORECASE)[-1]
    matches = NUMBER.findall(text)
    if not matches:
        return None
    try:
        return Fraction(matches[-1].replace(",", "").replace(" ", ""))
    except (ValueError, ZeroDivisionError):
        return None


def count_correct_answers(tok, outputs, rows):
    texts = tok.batch_decode(outputs, skip_special_tokens=True)
    values = (answer_value(text) for text in texts)
    return sum(value is not None and value == answer_value(row["answer"])
               for value, row in zip(values, rows, strict=True))


def target_accuracy_metrics(tok, rows, outputs, quick_samples):
    subsets = {"quick": rows[:quick_samples], "val": rows}
    examples = {kind: len(subset) for kind, subset in subsets.items() if subset}
    accuracy = {kind: count_correct_answers(tok, [outputs[row["index"]] for row in subsets[kind]], subsets[kind]) / count
                for kind, count in examples.items()}
    return dict(accuracy=accuracy, examples=examples)


def evaluate(qwen, adapter, rows, tok, spec, rank=0, world=1, *,
             shared=True, compare_greedy=True, measure_kl=True, verbose=False, greedy_reference=None,
             evaluate_draft_only=False, target_reference=None):
    shared = shared and getattr(qwen, "is_prefix", True)
    stats = DecodeStats(spec["num_speculative_tokens"])
    if greedy_reference is not None:
        rows = sorted(rows, key=lambda row: len(greedy_reference[row["index"]]), reverse=True)
    local = rows[rank::world]
    batch = spec["eval_batch_size"]
    max_prompt = max((len(row["ids"]) for row in local), default=0)
    runner = (qwen.decode_runner(adapter, max_prompt, spec, shared, measure_kl)
              if local and hasattr(qwen, "decode_runner") else None)
    has_answers = bool(rows) and "answer" in rows[0]
    measure_draft_accuracy = evaluate_draft_only and has_answers
    measure_target_accuracy = target_reference is not None and has_answers
    draft_limit = spec.get("draft_only_max_new_tokens", spec["max_new_tokens"]) if measure_draft_accuracy else None
    correct = target_correct = equivalent = total = generated_tokens = 0
    greedy_seconds = 0.0
    example_mismatches = []
    for offset in range(0, len(local), batch):
        examples = local[offset:offset + batch]
        prompts = [row["ids"] for row in examples]
        result, batch_stats = speculative_decode(qwen, adapter, prompts, spec, shared=shared,
                                                 measure_kl=measure_kl, runner=runner)
        stats.merge(batch_stats)
        if compare_greedy:
            if greedy_reference is None:
                expected, spent = greedy(qwen, prompts, spec["max_new_tokens"])
                greedy_seconds += spent
            else:
                expected = [greedy_reference[row["index"]] for row in examples]
            for row, actual, reference in zip(examples, result, expected):
                equivalent += actual == reference
                if actual != reference and len(example_mismatches) < 10:
                    first = next((i for i, (a, b) in enumerate(zip(actual, reference)) if a != b),
                                 min(len(actual), len(reference)))
                    example_mismatches.append(dict(index=row.get("index"), first_different_token=first))
        if has_answers:
            correct += count_correct_answers(tok, result, examples)
        if measure_target_accuracy:
            outputs = [target_reference[row["index"]] for row in examples]
            target_correct += count_correct_answers(tok, outputs, examples)
        total += len(examples)
        generated_tokens += sum(map(len, result))
        if verbose:
            print(f"rank={rank} evaluated={total}/{len(local)} shared={shared} "
                  f"accepted={stats.metrics()['avg_accepted_length']:.4f} "
                  f"greedy_equal={equivalent}/{total} decode_s={stats.seconds:.2f}", flush=True)
    del runner
    draft_correct = 0
    draft_seconds = 0.0
    if measure_draft_accuracy and local:
        started = time.perf_counter()
        draft_spec = dict(spec, max_new_tokens=draft_limit)
        draft = qwen.decode_runner(adapter, max_prompt, draft_spec, False, False, draft_only=True)
        for offset in range(0, len(local), batch):
            examples = local[offset:offset + batch]
            outputs = draft.generate_draft([row["ids"] for row in examples])
            draft_correct += count_correct_answers(tok, outputs, examples)
            if verbose:
                evaluated = offset + len(examples)
                print(f"rank={rank} draft_only={evaluated}/{len(local)} "
                      f"correct={draft_correct} max_new_tokens={draft_limit} "
                      f"decode_s={time.perf_counter() - started:.2f}", flush=True)
        draft_seconds = time.perf_counter() - started
    gathered = collect((stats, correct, equivalent, total, greedy_seconds, generated_tokens,
                        example_mismatches, draft_correct, draft_seconds, target_correct), world)
    combined = DecodeStats(spec["num_speculative_tokens"])
    for item in gathered:
        combined.merge(item[0])
    wall_decode = max(item[0].seconds for item in gathered)
    wall_greedy = max(item[4] for item in gathered) if compare_greedy and greedy_reference is None else None
    count = sum(item[3] for item in gathered)
    return dict(**combined.metrics(), examples=count,
                gsm8k_accuracy=sum(item[1] for item in gathered) / count if has_answers else None,
                draft_only_gsm8k_accuracy=sum(item[7] for item in gathered) / count if measure_draft_accuracy else None,
                draft_only_max_new_tokens=draft_limit,
                draft_only_wall_seconds=max(item[8] for item in gathered) if measure_draft_accuracy else None,
                target_only_gsm8k_accuracy=sum(item[9] for item in gathered) / count if measure_target_accuracy else None,
                target_only_max_new_tokens=spec.get("target_only_max_new_tokens") if measure_target_accuracy else None,
                greedy_agreement=sum(item[2] for item in gathered) / count if compare_greedy else None,
                greedy_mismatch_examples=[m for item in gathered for m in item[6]],
                greedy_reference_backend=("vllm_cuda_graph" if greedy_reference is not None else "huggingface")
                if compare_greedy else None,
                greedy_seconds=wall_greedy,
                greedy_speedup=wall_greedy / wall_decode if wall_greedy is not None and wall_decode else None,
                wall_decode_seconds=wall_decode, aggregate_tokens_per_second=(
                    sum(item[5] for item in gathered) / wall_decode if wall_decode else 0),
                shared=shared or getattr(qwen, "target_prefix_kv", False),
                target_prefix_kv=getattr(qwen, "target_prefix_kv", False),
                decode_backend=getattr(qwen, "decode_backend", "huggingface"),
                dtype=str(qwen.target.dtype), max_new_tokens=spec["max_new_tokens"])


def benchmark_paths(qwen, adapter, subset, tok, spec, rank=0, world=1):
    results = {}
    for shared in (True, False):
        if rank < len(subset):
            speculative_decode(qwen, adapter, [subset[rank]["ids"]],
                               dict(spec, max_new_tokens=4), shared=shared, measure_kl=False)
        label = "shared" if shared else "independent"
        results[label] = evaluate(qwen, adapter, subset, tok, spec, rank, world,
                                  shared=shared, measure_kl=False, verbose=True,
                                  compare_greedy=not hasattr(qwen, "decode_runner"))
    results["shared_speedup_over_independent"] = (
        results["independent"]["wall_decode_seconds"] / results["shared"]["wall_decode_seconds"])
    return results


@torch.inference_mode()
def check_model(qwen, rows):
    model = qwen.target
    ids, valid = left_pad([row["ids"] for row in rows[:2]], model.generation_config.pad_token_id,
                          model.device)
    pos = positions(valid, ids.shape[1])
    mask = causal_mask(valid, ids.shape[1])
    shallow, final = qwen.teacher(ids, valid, pos)
    raw = qwen.shallow(ids, mask, pos)
    native = model(ids, attention_mask=valid, position_ids=pos, use_cache=False).logits
    split = qwen.project(qwen.deep(raw, mask, pos))
    layers = len(qwen.body.layers)
    assert layers == 36 and qwen.exit_layer == 15 and not any(p.requires_grad for p in model.parameters())
    actual = split[valid]
    expected = native[valid]
    torch.testing.assert_close(actual, expected, rtol=0.001, atol=0.005)
    torch.testing.assert_close(shallow[valid], raw[valid], rtol=0.001, atol=0.005)
    torch.testing.assert_close(qwen.project(final)[valid], expected, rtol=0, atol=0)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))
    # Verify the production call pattern: prefill, single-token shallow forwards,
    # then a single deep verification block using the cached raw states.
    cached = DynamicCache()
    end = ids.shape[1]
    cut = end - min(15, end - 1)
    prefill_mask = causal_mask(valid[:, :cut], cut)
    prefix = qwen.shallow(ids[:, :cut], prefill_mask, pos[:, :cut], cached)
    qwen.deep(prefix, prefill_mask, pos[:, :cut], cached)
    parts = []
    for index in range(cut, end):
        parts.append(qwen.shallow(ids[:, index:index + 1], causal_mask(valid[:, :index + 1], 1),
                                  pos[:, index:index + 1], cached))
    assert cached.get_seq_length(0) == end and cached.get_seq_length(qwen.exit_layer) == cut
    incremental = qwen.project(qwen.deep(torch.cat(parts, dim=1), causal_mask(valid, end - cut),
                                         pos[:, cut:], cached))
    assert cached.get_seq_length(qwen.exit_layer) == end
    expected_incremental = native[:, cut:][valid[:, cut:]]
    actual_incremental = incremental[valid[:, cut:]]
    atol = 0.15 if model.dtype != torch.float32 else 0.005
    torch.testing.assert_close(actual_incremental, expected_incremental, rtol=0.01, atol=atol)
    return dict(total_layers=layers, exit_layer=qwen.exit_layer, dtype=str(model.dtype),
                shallow_shape=list(shallow.shape),
                shallow_max_absolute_difference=float((raw[valid] - shallow[valid]).abs().max()),
                logits_max_absolute_difference=float((actual - expected).abs().max()),
                cached_logits_max_absolute_difference=float((actual_incremental - expected_incremental).abs().max()),
                cached_top1_agreement=float(actual_incremental.argmax(-1).eq(
                    expected_incremental.argmax(-1)).float().mean()))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/adapter_mlp.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--sharded", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--mode", choices=["shared", "independent", "both"], default="shared")
    parser.add_argument("--skip-kl", action="store_true")
    parser.add_argument("--verify-model", action="store_true")
    parser.add_argument("--benchmark-samples", type=int, default=0)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--output", default="results/baseline.json")
    parser.add_argument("--run")
    args = parser.parse_args()
    rank, world, device = setup()
    cfg = load_config(args.config)
    require_reference_config(cfg)
    spec = cfg["speculative"]
    if args.batch_size:
        spec["eval_batch_size"] = args.batch_size
    if args.max_new_tokens:
        spec["max_new_tokens"] = args.max_new_tokens
    tok = tokenizer(cfg)
    rows = eval_data(cfg, tok)[:args.limit]
    if args.sharded and (world != 1 or torch.cuda.device_count() < 2):
        parser.error("--sharded requires one process and two visible CUDA cards")
    qwen = Qwen.load(cfg, device, verification_device=torch.device("cuda", 1) if args.sharded else None)
    adapter = make_adapter(cfg, qwen.target.config, device).eval() if args.checkpoint else None
    if adapter is not None:
        path = Path(args.checkpoint)
        load_model(adapter, path / "adapter.safetensors" if path.is_dir() else path)
    if args.verify_model:
        parity = check_model(qwen, rows)
        if rank == 0:
            path = ("results/real-model-check.json" if qwen.target.dtype == torch.float32
                    else "results/real-model-cache-check.json")
            atomic_json(path, parity)
            print("split model check", parity, flush=True)
    if args.benchmark_only:
        benchmark = benchmark_paths(qwen, adapter, rows, tok, spec, rank, world)
        if rank == 0:
            atomic_json(args.output, benchmark)
            print("benchmark shared/independent", benchmark["shared_speedup_over_independent"], flush=True)
        if world > 1:
            dist.destroy_process_group()
        return
    modes = {"shared": [True], "independent": [False], "both": [True, False]}[args.mode]
    results = {}
    for shared in modes:
        label = "shared" if shared else "independent"
        result = evaluate(qwen, adapter, rows, tok, spec, rank, world, shared=shared,
                          measure_kl=not args.skip_kl, verbose=True)
        results[label] = result
        if rank == 0:
            atomic_json(args.output, results)
            print(label, result, flush=True)
            if args.run:
                emit(args.run, "baseline" if not args.checkpoint else "val", 0, **result)
    if rank == 0 and len(modes) == 2:
        results["shared_speedup_over_independent"] = (
            results["independent"]["wall_decode_seconds"] / results["shared"]["wall_decode_seconds"])
        atomic_json(args.output, results)
    if args.benchmark_samples:
        benchmark = benchmark_paths(qwen, adapter, rows[:args.benchmark_samples], tok, spec, rank, world)
        if rank == 0:
            atomic_json(Path(args.output).with_stem(Path(args.output).stem + "-benchmark"), benchmark)
            print("benchmark shared/independent", benchmark["shared_speedup_over_independent"], flush=True)
        results["benchmark"] = benchmark
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
