"""Compare training kernels without consuming data or updating optimizer state."""
import gc
import json
import math
import random
import statistics
import time
import traceback
from pathlib import Path

import torch

from qwen_adapter.data import atomic_json
from qwen_adapter.dflash_pipeline import batch_depth, prepared_batches
from qwen_adapter.runtime import emit


def synchronize():
    for i in (0, 1):
        torch.cuda.synchronize(i)


def profile(pipeline, row, groups, seed, options, reference=None):
    model = pipeline.model
    opts = options.copy()
    ahead = opts.pop('prefetch')
    pipeline.configure(**opts)
    iterator = prepared_batches(row, groups, seed, pipeline.count, ahead, pipeline.teacher)
    seconds, wait, metrics = [], [], []
    tokens = 0
    synchronize()
    for i in (0,1):
        torch.cuda.reset_peak_memory_stats(i)
    for i in range(len(groups)):
        start = time.perf_counter()
        batch = next(iterator)
        wait.append(time.perf_counter()-start)
        model.zero_grad(set_to_none=True)
        numbers = pipeline.step(batch, depth=batch_depth(batch))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        synchronize()
        seconds.append(time.perf_counter()-start)
        metrics.append(numbers.tolist()+[norm.item()])
        if i >= 2:
            tokens += sum(example[0].numel() for example in batch)
    iterator.close()
    peaks = [round(torch.cuda.max_memory_allocated(i)/2**20) for i in (0,1)]
    timing = statistics.mean(seconds[2:])
    result = dict(options=options, seconds=seconds, seconds_per_step=timing, peak_MiB=peaks,
                  tokens_per_second=tokens/sum(seconds[2:]), data_wait_ms=statistics.mean(wait[2:])*1000,
                  metrics=metrics)
    if reference is None:
        return result, {k:p.grad.detach().cpu() for k,p in model.named_parameters()}
    # Compare every parameter's gradient on the same last microbatch group.
    # Keep reference gradients on the host so the timing is unaffected.
    delta, scale = 0., 0.
    for name, p in model.named_parameters():
        target = reference[name]
        delta += (target - p.grad.detach().cpu()).norm().item()**2
        scale += target.norm().item()**2
    result['gradient_relative_l2'] = math.sqrt(delta/scale)
    return result, None


def tune(pipeline, row, groups, seed, run, step, path):
    emit(run, 'status', step, status='benchmarking_pipeline')
    base = dict(flex=False, compile_ops=False, fused_chunk=0, prefetch=0)
    preload = dict(base, prefetch=2)
    ce = dict(preload, fused_chunk=960)
    variants = [('original',base), ('prefetch',preload), ('fused_ce',ce),
                ('ce_compile',dict(ce,compile_ops=True)),
                ('ce_flex',dict(ce,flex=True)), ('all',dict(ce,flex=True,compile_ops=True))]
    record = dict(step=step, groups=groups, warmup=2, optimizer_update=False, trials={})
    reference = None
    for label, opts in variants:
        print('Testing kernels',label,opts,flush=True)
        try:
            result, grads = profile(pipeline, row, groups, seed, opts, reference)
            if reference is None:
                reference = grads
                baseline = result
                result['valid'] = True
            else:
                diff = (torch.tensor(result['metrics'])-torch.tensor(baseline['metrics'])).abs().amax(0)
                result['max_delta_loss_hit_prefix_norm'] = diff.tolist()
                result['valid'] = (bool((diff < torch.tensor([.01,.015,.2,.08])).all()) and
                                   result['gradient_relative_l2'] < .04)
            result['speedup'] = baseline['seconds_per_step'] / result['seconds_per_step']
            print('Training kernels',label,{k:v for k,v in result.items()
                  if k not in ('metrics','seconds','options')},flush=True)
        except Exception as exc:
            if reference is None:
                raise
            traceback.print_exc(limit=6)
            result = dict(options=opts,valid=False,error=str(exc)[:800])
        finally:
            pipeline.model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        record['trials'][label] = result
        atomic_json(path.parent/f'comparison-{step:06}.json',record)
    trials = record['trials']
    winner = max((k for k,r in trials.items() if r['valid']),key=lambda k:trials[k]['speedup'])
    selection = dict(step=step, name=winner, options=trials[winner]['options'])
    atomic_json(path,selection)
    return selection


def configure(pipeline, row, usable, cfg, run, step, per_epoch, retune):
    path = Path('results')/run/'tuning'/'kernels'/'selection.json'
    if retune:
        epoch = step//per_epoch
        order = usable.copy()
        seed = cfg['data']['seed']
        random.Random(seed+epoch).shuffle(order)
        batch = cfg['training']['gradient_accumulation_steps']
        offset = (step%per_epoch)*batch
        groups = [order[i:i+batch] for i in range(offset,len(order),batch)][:10]
        if len(groups)<10:
            groups = [order[i:i+batch] for i in range(0,min(len(order),batch*10),batch)]
        selected = tune(pipeline,row,groups,seed+epoch*len(order),run,step,path)
    elif path.exists():
        selected = json.loads(path.read_text())
    else:
        selected = dict(name='original',options=dict(prefetch=0))
    print('Training kernel selection', selected, flush=True)
    opts = selected['options'].copy()
    opts.pop('prefetch')
    pipeline.configure(**opts)
    emit(run, 'training_kernels', step, **selected['options'])
    return selected['options']
