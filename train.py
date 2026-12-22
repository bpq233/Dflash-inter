import argparse
import contextlib
import gc
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, load_model, save_model
from torch.nn.parallel import DistributedDataParallel

from qwen_adapter.config import load_config, require_reference_config
from qwen_adapter.data import atomic_json, collate, eval_data, read_training, tokenizer, train_cache
from qwen_adapter.evaluate import benchmark_paths, evaluate, evaluation_exists, load_greedy_reference
from qwen_adapter.loss import objective, rollout_windows, windows
from qwen_adapter.mixed import MixedResponses
from qwen_adapter.model import Head, Qwen, make_adapter
from qwen_adapter.offline import manifest, pack_cached
from qwen_adapter.runtime import collect, emit, hardware, seed_all, setup
from qwen_adapter.trajectory_cache import open_trajectories


def prune_checkpoints(directory, keep):
    if not keep:
        return
    candidates = sorted(p for p in directory.iterdir()
                        if re.fullmatch(r"step-\d+", p.name) and p.is_dir() and not p.is_symlink())
    best_file = directory / "best.json"
    best_name = Path(json.loads(best_file.read_text())["checkpoint"]).name if best_file.is_file() else None
    for old in candidates[:-keep]:
        if old.name != best_name:
            shutil.rmtree(old)


def save_checkpoint(run, step, adapter, optimizer, scheduler, cfg, rng, device, world, rank, best):
    local = dict(python=rng.getstate(), global_python=random.getstate(), torch=torch.get_rng_state(),
                 cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
    states = collect(local, world)
    target = Path("checkpoints") / run / f"step-{step:06}"
    if rank == 0 and not target.exists():
        tmp = target.with_name(f".{target.name}-{os.getpid()}")
        tmp.mkdir(parents=True)
        save_model(adapter, tmp / "adapter.safetensors")
        torch.save(dict(step=step, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        random=states, best=best, config=cfg), tmp / "training.pt")
        atomic_json(tmp / "config.json", cfg)
        tmp.replace(target)
        emit(run, "checkpoint", step, checkpoint=str(target))
        prune_checkpoints(target.parent, cfg["training"].get("keep_recent_checkpoints"))
    return target


def restore_checkpoint(path, adapter, optimizer, scheduler, rng, rank, device):
    load_model(adapter, path / "adapter.safetensors")
    state = torch.load(path / "training.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if rank >= len(state["random"]):
        # A checkpoint from fewer ranks has no saved random stream for this rank.
        seed = state["config"]["data"]["seed"] + state["step"] + rank
        seed_all(seed)
        rng.seed(seed)
        return state
    local = state["random"][rank]
    rng.setstate(local["python"])
    if "global_python" in local:
        random.setstate(local["global_python"])
    torch.set_rng_state(local["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(local["cuda"], device)
    return state


def synchronized(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def batches(rows, batch, world, accumulation, seed, epoch, length_bucket_size=None, lengths=None):
    order = list(range(len(rows)))
    random.Random(seed + epoch).shuffle(order)
    group = batch * world * accumulation
    bucket_size = max(group, 128)
    if length_bucket_size is not None:
        # Keep batches inside a single length bucket even when the batch size changes.
        bucket_size = max(group, length_bucket_size // group * group)
    sequence = []
    if lengths is None:
        lengths = [len(row["ids"]) for row in rows]
    for start in range(0, len(order), bucket_size):
        bucket = sorted(order[start:start + bucket_size], key=lengths.__getitem__)
        sequence.extend(bucket)
    global_batches = [sequence[i:i + group] for i in range(0, len(sequence), group)]
    if len(global_batches[-1]) != group:
        needed = group - len(global_batches[-1])
        global_batches[-1].extend((sequence * math.ceil(needed / len(sequence)))[:needed])
    random.Random(seed + epoch + 1000).shuffle(global_batches)
    return global_batches


def auto_batch(device, cfg):
    if device.type != "cuda":
        return 1, 1
    vram = torch.cuda.get_device_properties(device).total_memory / 2**30
    maximum = cfg["data"]["max_seq_length"]
    return max(1, int((6 if vram < 30 else 12) * 1024 / maximum)), 1


def rollout_period(evaluator, adapter, due, cfg, tok, args, step, rank, world, device):
    spec = cfg["speculative"]
    if not due:
        return {}
    sharded = spec.get("evaluation_precision") == "fp32_sharded"
    if sharded and (device.type != "cuda" or torch.cuda.device_count() < 2):
        raise ValueError("FP32 validation needs two visible GPUs. Select local precision for one card.")
    if sharded:
        if evaluator is not None:
            evaluator.target.cpu()
        torch.cuda.empty_cache()
        if world > 1:
            dist.barrier()
    results = {}
    status = [None]
    if not sharded or rank == 0:
        validation_model = evaluator
        try:
            if sharded:
                validation_model = Qwen.load(cfg, device, verification_device=torch.device("cuda", 1))
            elif validation_model is None:
                validation_model = Qwen.load(cfg, device)
            if adapter is not None:
                adapter.eval()
            reference = target_reference = None
            if any(kind in {"quick", "val"} for kind, _ in due):
                if spec.get("greedy_reference") == "vllm":
                    reference = load_greedy_reference(args.run, spec["max_new_tokens"])
                if spec.get("target_only_max_new_tokens"):
                    target_reference = load_greedy_reference(args.run, spec["target_only_max_new_tokens"],
                                                             target_only=True)
            for kind, rows in due:
                if rank == 0:
                    emit(args.run, "status", step, status=f"evaluating_{kind}")
                local_rank, local_world = (0, 1) if sharded else (rank, world)
                if kind == "benchmark":
                    result = benchmark_paths(validation_model, adapter, rows, tok, spec, local_rank, local_world)
                else:
                    result = evaluate(validation_model, adapter, rows, tok, spec, local_rank, local_world,
                                      compare_greedy=kind != "train", verbose=True,
                                      greedy_reference=reference if kind != "train" else None,
                                      target_reference=target_reference if kind in {"quick", "val"} else None,
                                      evaluate_draft_only=spec.get("evaluate_draft_only", False)
                                      and kind in {"quick", "val"})
                results[kind] = result
                if rank == 0:
                    atomic_json(Path("results") / args.run / f"{kind}-{step:06}.json", result)
                    emit(args.run, kind, step, **result)
            status[0] = results
        except Exception as error:
            if not sharded:
                raise
            status[0] = {"error": f"{type(error).__name__}: {error}"}
        finally:
            if adapter is not None:
                adapter.train()
            if sharded or evaluator is None:
                del validation_model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    if sharded and world > 1:
        dist.broadcast_object_list(status, src=0)
    if "error" in status[0]:
        raise RuntimeError(status[0]["error"])
    if sharded and evaluator is not None:
        evaluator.target.to(device)
    if rank == 0:
        emit(args.run, "status", step, status="training")
    return status[0]


def run_training(args, cfg, rank, world, device, *, shared_target=None):
    control, spec = cfg["training"], cfg["speculative"]
    seed = cfg["data"]["seed"]
    seed_all(seed)
    tok = tokenizer(cfg)
    validation = eval_data(cfg, tok)
    token_path = train_cache(cfg, tok, validation) if rank == 0 else None
    if world > 1:
        dist.barrier()
    if token_path is None:
        token_path = train_cache(cfg, tok, validation)
    requested = 8 if args.smoke else control["max_train_samples"]
    generation = cfg["data"].get("generate_responses")
    mixed = bool(generation and generation.get("draft_fraction"))
    if mixed and (control["mode"] != "online" or control.get("target_backend") != "vllm"
                  or generation.get("backend") != "vllm"):
        raise ValueError("Mixed trajectories require online vLLM training")
    samples = read_training(token_path, requested, seed, prompts_only=bool(generation))
    fixed_train = [dict(index=i, ids=samples[i]["ids"][:samples[i]["prompt_length"]])
                   for i in random.Random(seed).sample(range(len(samples)),
                                                       min(len(samples), spec["train_samples"]))]
    use_offline = control["mode"] == "offline" or (control["mode"] == "auto" and args.offline_cache)
    directory = Path(args.offline_cache) if use_offline and args.offline_cache else None
    if use_offline and not directory:
        raise ValueError("Offline training requires --offline-cache")
    rollout_sampling = cfg["loss"].get("rollout_window_sampling", False)
    target_prefix = cfg["model"].get("target_prefix_kv", False)
    if target_prefix and (use_offline or rollout_sampling or control.get("target_backend") != "vllm"):
        raise ValueError("Target prefix KV requires online vLLM and independent window sampling")
    if rollout_sampling and (use_offline or not generation or control.get("target_backend") != "vllm"):
        raise ValueError("Rollout window sampling needs online vLLM distillation on cached Target responses")
    if generation and use_offline:
        raise ValueError("Target trajectory generation requires the online Target model")
    if generation and generation["lookahead_steps"] < 1:
        raise ValueError("Trajectory lookahead_steps must be positive")
    if directory and json.loads((directory / "manifest.json").read_text()) != dict(
        identity=manifest(cfg, token_path), rows=len(samples)
    ):
        raise ValueError("Offline feature cache identity differs from training data/configuration")
    if rank == 0:
        emit(args.run, "status", 0, status="loading_model", hardware=hardware())
    if control.get("target_backend") == "vllm":
        from vllm.model_executor.models.qwen3_split import Qwen3Split
        evaluator = shared_target if shared_target is not None else Qwen3Split.load(cfg, device)
    else:
        evaluator = None if directory else Qwen.load(cfg, device)
    frozen = Head(cfg, device) if directory else evaluator
    model_cfg = frozen.config if directory else evaluator.target.config
    if model_cfg.hidden_size == 4096 and model_cfg.num_hidden_layers != 36:
        raise ValueError("Qwen3-8B is expected to have 36 layers")
    adapter = make_adapter(cfg, model_cfg, device)
    if adapter.output_norm is not None:
        target_norm = frozen.norm if directory else evaluator.body.norm
        with torch.no_grad():
            adapter.output_norm.weight.copy_(target_norm.weight)
    if args.init:
        weights = Path(args.init) / "adapter.safetensors"
        if args.init_mlp_block:
            if cfg["adapter"]["type"] != "transformer":
                raise ValueError("--init-mlp-block is intended for a Transformer Adapter")
            tensors = load_file(weights)
            block = {key.removeprefix("layers.0."): value for key, value in tensors.items()}
            adapter.layers[1].load_state_dict(block)
        else:
            load_model(adapter, weights)
    parallel = DistributedDataParallel(adapter, device_ids=[rank] if device.type == "cuda" else None,
                                        broadcast_buffers=False, gradient_as_bucket_view=True) if world > 1 else adapter
    batch_auto, accum_auto = auto_batch(device, cfg)
    batch = 2 if args.smoke else control["batch_size"]
    batch = batch_auto if batch == "auto" else int(batch)
    accum = control["gradient_accumulation_steps"]
    accum = accum_auto if accum == "auto" else int(accum)
    size = batch * world * accum
    steps_epoch = math.ceil(len(samples) / size)
    total_steps = min(control["epochs"] * steps_epoch, args.steps or control["max_steps"] or math.inf)
    stop_step = min(total_steps, args.pause_after if args.pause_after is not None else total_steps)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=control["learning_rate"], fused=device.type == "cuda")
    schedule_steps = min(total_steps, control.get("lr_schedule_epochs", control["epochs"]) * steps_epoch)
    warmup = max(1, round(control["warmup_ratio"] * schedule_steps))
    def lr_multiplier(step):
        if control.get("constant_lr"):
            return 1.0
        return min((step + 1) / warmup, max(0.1, 1 - max(step - warmup, 0) / max(schedule_steps - warmup, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    rng = random.Random(seed + rank)
    step, best = 0, -1.0
    if control.get("warm_start") and not args.resume:
        if args.init or not control.get("constant_lr"):
            raise ValueError("Warm start requires constant_lr and no separate --init")
        source = Path(control["warm_start"])
        state = restore_checkpoint(source, adapter, optimizer, scheduler, rng, rank, device)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"] = control["learning_rate"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
        if rank == 0:
            emit(args.run, "warm_start", 0, source=str(source), source_step=state["step"])
        save_checkpoint(args.run, 0, adapter, optimizer, scheduler, cfg, rng, device, world, rank, best)
        del state
    if args.resume:
        path = Path(args.resume)
        state = restore_checkpoint(path, adapter, optimizer, scheduler, rng, rank, device)
        step, best = state["step"], state["best"]
        if control.get("rebase_lr_on_resume"):
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier, last_epoch=step - 1)
        best_path = path.parent / "best.json"
        if best_path.is_file():
            best = max(best, json.loads(best_path.read_text())["avg_accepted_length"])
    initial_step = step
    mixer = MixedResponses(cfg, samples, evaluator, adapter) if mixed else None
    trajectories = None
    if generation:
        samples = [dict(ids=row["ids"][:row["prompt_length"]], prompt_length=row["prompt_length"])
                   for row in samples]
        trajectories = open_trajectories(cfg, args.run, token_path, requested, len(samples),
                                         evaluator.target.generation_config)
        generated_count = trajectories.count() if rank == 0 else None
    label = "offline" if directory else "online"
    if rank == 0:
        stats = evaluator.stats(adapter, cfg["data"]["max_seq_length"]) if evaluator else {
            "adapter_params": sum(p.numel() for p in adapter.parameters())
        }
        emit(args.run, "start", step, status="training", mode=label, total_steps=total_steps,
             num_speculative_tokens=spec["num_speculative_tokens"],
             batch_size=batch, world_size=world, gradient_accumulation=accum,
             learning_rate=optimizer.param_groups[0]["lr"],
             total_epochs=control["epochs"], samples_per_epoch=len(samples),
             response_source="mixed" if mixed else ("qwen3" if trajectories else "dataset"),
             generation_backend=generation.get("backend", "hf") if trajectories else None,
             target_backend=control.get("target_backend", "huggingface"),
             adapter=cfg["adapter"]["type"], **stats, **{"hardware": hardware()})
        atomic_json(Path("logs") / args.run / "config.json", cfg)
        print(f"{label} world={world} batch_per_gpu={batch} accumulation={accum} "
              f"num_speculative_tokens={spec['num_speculative_tokens']} "
              f"steps={total_steps} parameters={stats}", flush=True)
        if trajectories and generated_count:
            emit(args.run, "trajectories", step, generated=generated_count, total=len(samples), seconds=0)
            print(f"Reusing {generated_count}/{len(samples)} cached Target responses", flush=True)

    prior_elapsed = 0.0
    if initial_step:
        old_events = Path("logs") / args.run / "events.jsonl"
        if old_events.is_file():
            for line in old_events.read_text().splitlines():
                event = json.loads(line)
                if event["kind"] == "train_step" and event["step"] <= initial_step:
                    prior_elapsed = event["elapsed_seconds"]
    started = synchronized(device) - prior_elapsed
    args.active_step = step
    period = (("train", control["train_rollout_eval_steps"], fixed_train),
              ("quick", control["quick_eval_steps"], validation[:spec["quick_samples"]]),
              ("val", control["full_eval_steps"], validation))
    baseline_all = [(kind, rows) for kind, interval, rows in period if interval
                    and not (args.quick_only and kind == "val")]

    def evaluate_baseline(jobs):
        missing = [(kind, rows) for kind, rows in jobs if not evaluation_exists(args.run, kind, 0, len(rows))]
        if not missing:
            return
        initial_adapter = None
        if not cfg["adapter"]["residual"] or args.init or adapter.output_norm is not None:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                seed_all(seed)
                initial_adapter = make_adapter(cfg, model_cfg, device)
                if initial_adapter.output_norm is not None:
                    with torch.no_grad():
                        initial_adapter.output_norm.weight.copy_(target_norm.weight)
        rollout_period(evaluator, initial_adapter, missing, cfg, tok, args, 0, rank, world, device)

    def evaluate_step(step):
        nonlocal best
        if args.no_eval or args.smoke:
            return
        due = [(kind, rows) for kind, interval, rows in period
               if not (args.quick_only and kind == "val")
               and ((interval and step % interval == 0) or step == total_steps)]
        if step == control.get("benchmark_step"):
            due.append(("benchmark", validation[:spec["quick_samples"]]))
        if not due:
            return
        save_checkpoint(args.run, step, adapter, optimizer, scheduler, cfg, rng, device, world, rank, best)
        if control.get("complete_step_zero_baseline"):
            evaluate_baseline(baseline_all)
        elif control.get("deferred_full_baseline"):
            evaluate_baseline([(kind, rows) for kind, rows in due if kind in {"quick", "val"}])
        if step == initial_step:
            due = [(kind, rows) for kind, rows in due
                   if not evaluation_exists(args.run, kind, step, None if kind == "benchmark" else len(rows))]
        if mixer and due:
            mixer.runner = None
            gc.collect()
            torch.cuda.empty_cache()
        evaluations = rollout_period(evaluator, adapter, due, cfg, tok, args, step, rank, world, device)
        result = evaluations.get("val")
        if result and result["avg_accepted_length"] > best:
            best = result["avg_accepted_length"]
            target = Path("checkpoints") / args.run / f"step-{step:06}"
            if rank == 0:
                atomic_json(target.parent / "best.json", dict(checkpoint=str(target), **result))
                emit(args.run, "best", step, checkpoint=str(target), avg_accepted_length=best)

    if step == 0 and control.get("eval_at_start") and not (args.no_eval or args.smoke):
        baseline = baseline_all if control.get("complete_step_zero_baseline") else [
            (kind, rows) for kind, _, rows in period if kind == "quick" or (kind == "val" and not args.quick_only)]
        rollout_period(evaluator, adapter, baseline, cfg, tok, args, step, rank, world, device)
    if initial_step:
        if control.get("complete_step_zero_baseline") and not (args.no_eval or args.smoke) and any(
                interval and initial_step >= interval for _, interval, _ in period):
            evaluate_baseline(baseline_all)
        evaluate_step(initial_step)
    recent = []
    sequence_lengths = None
    for epoch in range(step // steps_epoch, control["epochs"]):
        order_epoch = epoch + control.get("epoch_offset", 0)
        if order_epoch > 0 and trajectories and control.get("bucket_generated_lengths") and sequence_lengths is None:
            answer_lengths = trajectories.lengths()
            sequence_lengths = [len(row["ids"]) + answer_lengths[index] for index, row in enumerate(samples)]
        epoch_batches = batches(samples, batch, world, accum, seed, order_epoch,
                                control.get("length_bucket_size"), sequence_lengths)
        prepared_until = 0
        for offset, indices in enumerate(epoch_batches):
            if epoch * steps_epoch + offset < initial_step:
                continue
            if step >= stop_step:
                break
            if trajectories and offset >= prepared_until:
                prepared_until = offset + min(generation["lookahead_steps"], stop_step - step)
                upcoming = epoch_batches[offset:prepared_until]
                pending = [index for group in upcoming for micro in range(accum)
                           for index in group[(micro * world + rank) * batch:(micro * world + rank + 1) * batch]]
                generation_started = time.perf_counter()

                def mark_generation():
                    if rank == 0:
                        emit(args.run, "status", step, status="generating_trajectories")

                generator = None if generation.get("backend") == "vllm" else evaluator
                if mixer:
                    optimizer.zero_grad(set_to_none=True)
                    if rank == 0:
                        emit(args.run, "status", step, status="generating_draft")
                    mixed_rows, counts = mixer.prepare(trajectories, samples, pending, rank, step, len(upcoming))
                    mixed_start = offset
                    all_counts = collect(counts, world)
                    generation_time = time.perf_counter() - generation_started
                    if rank == 0:
                        totals = {key: sum(entry[key] for entry in all_counts) for key in counts}
                        emit(args.run, "mixed_responses", step, **totals, seconds=generation_time,
                             output_tokens_per_second=totals["draft_tokens"] / generation_time)
                        emit(args.run, "status", step, status="training")
                        print(f"mixed step={step} {totals} generation_s={generation_time:.2f}", flush=True)
                else:
                    prepared = trajectories.prepare(samples, pending, generator, mark_generation)
                if generation.get("backend") != "vllm" and generated_count != len(samples):
                    if world > 1:
                        dist.barrier()
                    if rank == 0:
                        current_count = trajectories.count()
                        if current_count > generated_count:
                            generated_count = current_count
                            emit(args.run, "trajectories", step, generated=generated_count, total=len(samples),
                                 seconds=time.perf_counter() - generation_started)
                            emit(args.run, "status", step, status="training")
                            print(f"Target responses cached={generated_count}/{len(samples)} before step={step + 1}",
                                  flush=True)
                    if world > 1:
                        cache_progress = [generated_count]
                        dist.broadcast_object_list(cache_progress, src=0)
                        generated_count = cache_progress[0]
            step_start = time.perf_counter()
            if mixer and offset == mixed_start:
                step_start = generation_started
            optimizer.zero_grad(set_to_none=True)
            step_stats = []
            tokens = 0
            timer = {key: [] for key in ("target_forward", "adapter_forward", "backward", "optimizer")}
            def mark():
                if device.type != "cuda":
                    return time.perf_counter()
                event = torch.cuda.Event(enable_timing=True)
                event.record()
                return event
            for micro in range(accum):
                start = (micro * world + rank) * batch
                selected = indices[start:start + batch]
                if mixer:
                    pos = ((offset - mixed_start) * accum + micro) * batch
                    rows = mixed_rows[pos:pos + batch]
                else:
                    rows = [prepared[i] for i in selected] if trajectories else [samples[i] for i in selected]
                ids, mask, positions, loss_mask = collate(rows, tok.pad_token_id, device)
                tokens += sum(len(row["ids"]) for row in rows)
                if not rollout_sampling:
                    idx, valid = windows(rows, ids.shape[1], spec["num_speculative_tokens"],
                                         cfg["loss"]["anchors_per_sample"], rng, device)
                before = mark()
                cached, normalized = None, None
                window_args = {}
                if target_prefix:
                    shallow, final, normalized, history = evaluator.teacher_windows(
                        ids, mask, positions, idx, valid)
                    window_args = dict(teacher_history=history, anchors=idx[:, 0])
                    positions = positions.flatten()[idx]
                    mask = valid
                    idx = torch.arange(idx.numel(), device=device).view_as(idx)
                elif directory:
                    records = pack_cached(directory, selected, ids.shape[1], device)
                    shallow, final = records["shallow"], records["final"]
                    mask = records["attention_mask"]
                    cached = (records["top_indices"], records["top_log_probs"], records["top1"])
                else:
                    shallow, final, normalized = evaluator.teacher(ids, mask, positions, normalized=True)
                middle = mark()
                sync = parallel.no_sync() if world > 1 and micro + 1 < accum else contextlib.nullcontext()
                with sync:
                    head_input, projected = parallel(shallow.float(), mask, position_ids=positions,
                                                    return_raw=True, **window_args)
                    uses_draft_norm = adapter.output_norm is not None
                    if rollout_sampling:
                        rounds = rollout_windows(frozen, rows, head_input, normalized, final.dtype,
                                                 spec["num_speculative_tokens"], control["logit_chunk"],
                                                 draft_normalized=uses_draft_norm)
                        round_rng = random.Random(seed + (step * accum + micro) * world + rank)
                        idx, valid = windows(rows, ids.shape[1], spec["num_speculative_tokens"],
                                             cfg["loss"]["anchors_per_sample"], rng, device,
                                             rollout=rounds, rollout_rng=round_rng)
                    loss, metrics = objective(frozen, projected, final, idx, valid, cfg["loss"],
                                              control["logit_chunk"], offline=cached, normalized=normalized,
                                              normalized_draft=head_input if uses_draft_norm else None)
                    after = mark()
                    (loss / accum).backward()
                timer["target_forward"].append((before, middle))
                timer["adapter_forward"].append((middle, after))
                timer["backward"].append((after, mark()))
                step_stats.append(torch.stack(list(metrics.values())))
            before_opt = mark()
            grad = torch.nn.utils.clip_grad_norm_(adapter.parameters(), control["gradient_clip"],
                                                  error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            timer["optimizer"].append((before_opt, mark()))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = time.perf_counter()
            step += 1
            args.active_step = step
            average = torch.stack(step_stats).mean(0).tolist()
            seconds = {key: sum(a.elapsed_time(b) / 1000 if device.type == "cuda" else b - a
                                for a, b in pairs) for key, pairs in timer.items()}
            recent.append((average, tokens, now - step_start, seconds, float(grad)))
            log_every = 1 if args.smoke else control["logging_steps"]
            if step == 1 or step % log_every == 0 or step == stop_step:
                gathered = collect(recent, world)
                if rank == 0:
                    flat = [item for rank_log in gathered for item in rank_log]
                    m = {key: sum(item[0][n] for item in flat) / len(flat)
                         for n, key in enumerate(metrics)}
                    elapsed = max(sum(item[2] for item in rank_log) for rank_log in gathered)
                    for key in seconds:
                        m[key + "_seconds"] = sum(item[3][key] for item in flat) / len(flat)
                    m.update(num_speculative_tokens=spec["num_speculative_tokens"],
                             tokens_per_second=sum(item[1] for item in flat) / elapsed,
                             samples_per_second=size * len(recent) / elapsed,
                             step_seconds=elapsed / len(recent), gradient_norm=sum(x[4] for x in flat) / len(flat),
                             learning_rate=optimizer.param_groups[0]["lr"], epoch=epoch + 1,
                             samples_processed=step * size, progress=step / total_steps,
                             elapsed_seconds=now - started, eta_seconds=(total_steps - step) * elapsed / len(recent),
                             hardware=hardware())
                    emit(args.run, "train_step", step, **m)
                    print(f"step={step}/{total_steps} loss={m['loss']:.4f} "
                          f"top1={m['top1_agreement']:.4f} tokens/s={m['tokens_per_second']:.1f}", flush=True)
                recent.clear()
            if args.smoke:
                checkpoint = save_checkpoint(args.run, step, adapter, optimizer, scheduler,
                                             cfg, rng, device, world, rank, best)
                if world > 1:
                    dist.barrier()
                replica = make_adapter(cfg, model_cfg, device)
                load_model(replica, checkpoint / "adapter.safetensors")
                assert all(torch.equal(x, y) for x, y in zip(adapter.parameters(), replica.parameters()))
                assert float(grad) > 0
                break
            evaluate_step(step)
            if step == stop_step or (control["save_steps"] and step % control["save_steps"] == 0):
                save_checkpoint(args.run, step, adapter, optimizer, scheduler, cfg, rng, device, world, rank, best)
        if args.smoke or step >= stop_step:
            break
    if rank == 0:
        duration = time.perf_counter() - started
        status = "waiting_for_trajectories" if stop_step < total_steps else "completed"
        emit(args.run, "status", step, status=status, elapsed_seconds=duration)
        print(f"{status} step={step}, total_seconds={duration:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/adapter_mlp.yaml")
    parser.add_argument("--run", default=time.strftime("mlp-%Y%m%d-%H%M%S"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--pause-after", type=int, help="Checkpoint and exit at this global step")
    parser.add_argument("--offline-cache")
    parser.add_argument("--resume")
    parser.add_argument("--init")
    parser.add_argument("--init-mlp-block", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--quick-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run):
        parser.error("Invalid run name")
    cfg = load_config(args.config)
    require_reference_config(cfg)
    rank, world, device = setup()
    try:
        run_training(args, cfg, rank, world, device)
    except BaseException as error:
        emit(args.run, "status", getattr(args, "active_step", 0), status="failed",
             rank=rank, error_type=type(error).__name__)
        raise
    else:
        if cfg["training"].get("target_backend") == "vllm":
            from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
            destroy_model_parallel()
            destroy_distributed_environment()
        elif world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
