import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from transformers import GenerationConfig

from qwen_adapter.config import load_config
from qwen_adapter.data import atomic_json, eval_data, read_training, tokenizer, train_cache
from qwen_adapter.evaluate import evaluation_exists, reference_path, target_accuracy_metrics
from qwen_adapter.runtime import emit
from qwen_adapter.trajectory_cache import open_trajectories
from train import batches


def load_prompts(config):
    data = config["data"]
    tok = tokenizer(config)
    token_path = train_cache(config, tok, eval_data(config, tok))
    rows = read_training(token_path, config["training"]["max_train_samples"], data["seed"], prompts_only=True)
    return token_path, rows


def reference_identity(cache, rows, maximum):
    prompts = {row["index"]: row["ids"] for row in rows}
    return dict(model=cache.identity["model"], weights=cache.identity["weights"],
                dtype=cache.identity["dtype"], eos=cache.identity["eos"], max_new_tokens=maximum,
                prompts=hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest())


def generate(args, config, state):
    from vllm import LLM, SamplingParams
    from vllm.config import CUDAGraphMode, CompilationConfig, CompilationMode

    control, data = config["training"], config["data"]
    model_path = config["model"]["target_model_path"]
    if "prompts" not in state:
        token_path, prompts = load_prompts(config)
        gen = GenerationConfig.from_pretrained(model_path, local_files_only=True)
        cache = open_trajectories(config, args.run, token_path, control["max_train_samples"], len(prompts), gen)
        order = batches(prompts, control["batch_size"], args.world, control["gradient_accumulation_steps"],
                        data["seed"], 0, control.get("length_bucket_size"))
        state.update(prompts=prompts, gen=gen, cache=cache, order=order)
    prompts, gen, cache, order = (state[key] for key in ("prompts", "gen", "cache", "order"))
    indices = sorted({i for batch in order[args.start:args.stop] for i in batch})
    pending = cache.missing(indices[args.rank::args.world])
    spec = config["speculative"]
    validation_steps = [step for step in (control["quick_eval_steps"], control["full_eval_steps"],
                                           control["max_steps"]) if step]
    if control.get("complete_step_zero_baseline") and control["train_rollout_eval_steps"]:
        validation_steps.append(control["train_rollout_eval_steps"])
    if args.rank == 0 and (control.get("eval_at_start") or not validation_steps or args.stop >= min(validation_steps)):
        references = [(spec["max_new_tokens"], False)] if spec.get("greedy_reference") == "vllm" else []
        if spec.get("target_only_max_new_tokens"):
            references.append((spec["target_only_max_new_tokens"], True))
        if references and "validation" not in state:
            tok = tokenizer(config)
            state["validation"] = tok, eval_data(config, tok)
        planned_references = []
        for maximum, target_only in references:
            tok, rows = state["validation"]
            path = reference_path(args.run, target_only=target_only)
            identity = reference_identity(cache, rows, maximum)
            if not path.is_file() or json.loads(path.read_text()).get("identity") != identity:
                planned_references.append((maximum, target_only, path, identity))
    else:
        planned_references = []
    if not pending and not planned_references:
        return dict(tokens=0, seconds=0, engine_seconds=0, sleep_seconds=0)
    size = data["generate_responses"]["vllm_batch_size"]
    sizes = sorted({n for n in (1, 2, 4, size, *range(8, size, 4)) if n <= size})
    engine_start = time.perf_counter()
    cold_start = "llm" not in state
    if cold_start:
        graph = CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                                  cudagraph_capture_sizes=sizes)
        state["llm"] = LLM(model=model_path, dtype=control["dtype"], max_model_len=data["max_seq_length"],
                           max_num_seqs=size, gpu_memory_utilization=0.90,
                           kv_cache_memory_bytes=data["generate_responses"]["vllm_kv_cache_mib"] * 2**20,
                           compilation_config=graph, generation_config="vllm", attention_backend="TRITON_ATTN",
                           enable_prefix_caching=True, enable_sleep_mode=args.worker, skip_tokenizer_init=True)
    llm = state["llm"]
    if not cold_start and args.worker:
        llm.wake_up()
    engine_seconds = time.perf_counter() - engine_start
    print(f"vLLM rank={args.rank} engine={'cold' if cold_start else 'wake'} seconds={engine_seconds:.2f}", flush=True)
    eos = gen.eos_token_id if isinstance(gen.eos_token_id, list) else [gen.eos_token_id]
    for maximum, target_only, path, identity in planned_references:
        reference_start = time.perf_counter()
        params = SamplingParams(temperature=0, max_tokens=maximum, stop_token_ids=eos, detokenize=False)
        replies = llm.generate([{"prompt_token_ids": row["ids"]} for row in rows], params, use_tqdm=False)
        seconds = time.perf_counter() - reference_start
        outputs = {row["index"]: list(reply.outputs[0].token_ids)
                   for row, reply in zip(rows, replies, strict=True)}
        atomic_json(path, dict(identity=identity, backend="vllm_cuda_graph", outputs=outputs,
                               seconds=seconds, output_tokens=sum(map(len, outputs.values()))))
        print(f"vLLM cached {len(outputs)} validation references with max_new_tokens={maximum} "
              f"in {seconds:.2f}s", flush=True)
        if target_only:
            scores = target_accuracy_metrics(tok, rows, outputs, spec["quick_samples"])
            emit(args.run, "target_accuracy", args.start, max_new_tokens=maximum, **scores)
    started = time.perf_counter()
    tokens = 0
    queue_size = size * 8
    for offset in range(0, len(pending), queue_size):
        group = pending[offset:offset + queue_size]
        limits = [min(cache.maximum, cache.max_total - len(prompts[index]["ids"])) for index in group]
        if min(limits) < 1:
            raise ValueError("A training prompt leaves no room for a Target answer")
        params = [SamplingParams(temperature=0, max_tokens=limit, stop_token_ids=eos,
                                 detokenize=False) for limit in limits]
        replies = llm.generate([{"prompt_token_ids": prompts[index]["ids"]} for index in group],
                               params, use_tqdm=False)
        outputs = [list(reply.outputs[0].token_ids) for reply in replies]
        cache.store(group, outputs, limits)
        tokens += sum(map(len, outputs))
        seconds = time.perf_counter() - started
        progress = cache.count()
        print(f"vLLM rank={args.rank} generated={offset + len(group)}/{len(pending)} "
              f"cached={progress}/{len(prompts)} tokens={tokens} seconds={seconds:.2f} "
              f"output_tokens_per_second={tokens / seconds:.2f}", flush=True)
    seconds = time.perf_counter() - started
    sleep_start = time.perf_counter()
    if args.worker:
        llm.sleep(level=1)
    return dict(tokens=tokens, seconds=seconds, engine_seconds=engine_seconds, cold_start=cold_start,
                sleep_seconds=time.perf_counter() - sleep_start)


def generation_metric(run, step, rank):
    return Path("logs", run, f"generation-{step:06}-{rank}.json")


def generation_worker(args, config):
    state = {}
    for line in sys.stdin:
        args.start, args.stop = json.loads(line)
        stats = generate(args, config, state)
        atomic_json(generation_metric(args.run, args.stop, args.rank), stats)


def stop_workers(workers):
    for proc in workers:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    for proc in workers:
        if proc.poll() is None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def wait_workers(workers):
    try:
        while True:
            status = [proc.poll() for proc in workers]
            if any(code not in (None, 0) for code in status):
                raise RuntimeError(f"Worker exit codes: {status}")
            if all(code == 0 for code in status):
                return
            time.sleep(1)
    finally:
        stop_workers(workers)


def train_phase(args, world, checkpoint, step_stop):
    command = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
               f"--nproc-per-node={world}", "--", "train.py", "--run", args.run,
               "--config", args.config, "--pause-after", str(step_stop)]
    if checkpoint:
        command.extend(("--resume", str(checkpoint)))
    wait_workers([subprocess.Popen(command, start_new_session=True)])


def supervise(args, config):
    gpus = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    world = len(gpus)
    if not all(gpus):
        raise ValueError("Expose the selected GPUs with CUDA_VISIBLE_DEVICES")
    control = config["training"]
    size = world * control["batch_size"] * control["gradient_accumulation_steps"]
    config_path = Path("logs", args.run, "config.json")
    atomic_json(config_path, config)
    emit(args.run, "status", 0, status="preparing_training_data")
    token_path, prompts = load_prompts(config)
    steps_epoch = math.ceil(len(prompts) / size)
    total = min(control["epochs"] * steps_epoch, control["max_steps"] or math.inf)
    model_path = config["model"]["target_model_path"]
    gen = GenerationConfig.from_pretrained(model_path, local_files_only=True)
    cache = open_trajectories(config, args.run, token_path, control["max_train_samples"], len(prompts), gen)
    root = Path("checkpoints", args.run)
    checkpoints = sorted(p for p in root.glob("step-*") if (p / "training.pt").is_file())
    checkpoint = checkpoints[-1] if checkpoints else None
    step = int(checkpoint.name.split("-")[-1]) if checkpoint else 0
    if checkpoint and step < total:
        emit(args.run, "resume", step, status="resuming", checkpoint=str(checkpoint))
    if args.replay_validation_step is not None:
        replay = args.replay_validation_step
        saved = root / f"step-{replay:06}"
        if not (saved / "training.pt").is_file() or replay > step:
            raise ValueError(f"Validation replay requires a saved training step: {saved}")
        emit(args.run, "status", replay, status="preparing_validation")
        command = [sys.executable, "-u", "-m", "qwen_adapter.vllm_training", "--run", args.run,
                   "--config", args.config, "--start", str(replay), "--stop", str(replay),
                   "--world", str(world), "--rank", "0"]
        wait_workers([subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[0]),
                                       start_new_session=True)])
        train_phase(args, world, saved, replay)
    if step == total:
        events_path = config_path.with_name("events.jsonl")
        if events_path.is_file() and any(event.get("status") == "completed" and event["step"] == step
                                        for event in map(json.loads, events_path.read_text().splitlines())):
            return
    spec = config["speculative"]
    cached_count = cache.count()
    all_cached = False
    if cached_count == len(prompts):
        limits = []
        if spec.get("greedy_reference") == "vllm":
            limits.append((spec["max_new_tokens"], False))
        if spec.get("target_only_max_new_tokens"):
            limits.append((spec["target_only_max_new_tokens"], True))
        rows = eval_data(config, tokenizer(config)) if limits else []
        all_cached = all(
            (path := reference_path(args.run, target_only=target_only)).is_file()
            and json.loads(path.read_text()).get("identity") == reference_identity(cache, rows, maximum)
            for maximum, target_only in limits
        )
    if all_cached:
        print(f"Reusing all {cached_count} Target responses and validation references", flush=True)
        train_phase(args, world, checkpoint, total)
        if not (root / f"step-{total:06}" / "training.pt").is_file():
            raise RuntimeError(f"Training exited without its checkpoint at step {total}")
        return
    if checkpoint and control.get("complete_step_zero_baseline"):
        eval_count = config["data"]["eval_samples"]
        schedule = (("train", "train_rollout_eval_steps", min(spec["train_samples"], len(prompts))),
                    ("quick", "quick_eval_steps", min(spec["quick_samples"], eval_count)),
                    ("val", "full_eval_steps", eval_count))
        intervals = [control[key] for _, key, _ in schedule if control[key]]
        missing = [kind for kind, key, count in schedule if control[key]
                   and not evaluation_exists(args.run, kind, 0, count)]
        references_ready = (spec.get("greedy_reference") != "vllm" or reference_path(args.run).is_file()) and (
            not spec.get("target_only_max_new_tokens") or reference_path(args.run, target_only=True).is_file())
        if missing and references_ready and step >= min(intervals):
            train_phase(args, world, checkpoint, step)
    workers = []
    try:
        if step < steps_epoch:
            for rank, gpu in enumerate(gpus):
                command = [sys.executable, "-u", "-m", "qwen_adapter.vllm_training",
                           "--run", args.run, "--config", args.config, "--worker",
                           "--world", str(world), "--rank", str(rank)]
                workers.append(subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                                stdin=subprocess.PIPE, text=True, start_new_session=True))
        run_phases(args, total, steps_epoch, step, checkpoint, workers, world, root, cache, len(prompts))
    finally:
        stop_workers(workers)


def run_phases(args, total, steps_epoch, step, checkpoint, workers, world, root, cache, sample_count):
    while True:
        if step < steps_epoch:
            first_phase, phase_size = 4, 256
            if step < first_phase:
                phase_end = first_phase
            else:
                phase_end = step + phase_size - (step - first_phase) % phase_size
            step_stop = min(steps_epoch, total, phase_end)
            emit(args.run, "status", step, status="generating_vllm")
            started = time.perf_counter()
            metrics = [generation_metric(args.run, step_stop, rank) for rank in range(world)]
            for proc, path in zip(workers, metrics, strict=True):
                path.unlink(missing_ok=True)
                proc.stdin.write(json.dumps((step, step_stop)) + "\n")
                proc.stdin.flush()
            while not all(path.is_file() for path in metrics):
                if any(proc.poll() is not None for proc in workers):
                    raise RuntimeError(f"vLLM generation worker exited: {[p.poll() for p in workers]}")
                time.sleep(1)
            duration = time.perf_counter() - started
            generated = [json.loads(path.read_text()) for path in metrics]
            tokens = sum(item["tokens"] for item in generated)
            seconds = max((item["seconds"] for item in generated), default=0)
            emit(args.run, "trajectories", step, generated=cache.count(), total=sample_count,
                 seconds=duration, backend="vllm", output_tokens=tokens,
                 engine_setup_seconds=max(item["engine_seconds"] for item in generated),
                 engine_sleep_seconds=max(item["sleep_seconds"] for item in generated),
                 engine_cold_start=any(item.get("cold_start") for item in generated),
                 output_tokens_per_second=tokens / seconds if seconds else None,
                 overall_tokens_per_second=tokens / duration)
            if step_stop == steps_epoch:
                stop_workers(workers)
        else:
            step_stop = total
        train_phase(args, world, checkpoint, step_stop)
        step = step_stop
        checkpoint = root / f"step-{step:06}"
        if not (checkpoint / "training.pt").is_file():
            raise RuntimeError(f"Training exited without its checkpoint at step {step}")
        if step == total:
            return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/transformer_vllm_native.yaml")
    parser.add_argument("--run", default="transformer-qwen3-vllm-native-10ep")
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world", type=int, default=1)
    parser.add_argument("--replay-validation-step", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run):
        parser.error("Invalid run name")
    config = load_config(args.config)
    if config["data"]["generate_responses"]["backend"] != "vllm":
        parser.error("This supervisor requires vLLM generation")
    if args.worker:
        generation_worker(args, config)
        return
    if args.start is not None:
        stats = generate(args, config, {})
        atomic_json(generation_metric(args.run, args.stop, args.rank), stats)
        return
    def stop(_signal, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        supervise(args, config)
    except KeyboardInterrupt:
        emit(args.run, "status", 0, status="stopped")
    except Exception as error:
        emit(args.run, "status", 0, status="failed", error_type=type(error).__name__)
        raise


if __name__ == "__main__":
    main()
