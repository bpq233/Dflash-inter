"""DFlash b16 fine-tuning across two RTX 3090s."""
import argparse
import json
import math
import os
import random
import shutil
import signal
import sqlite3
import time
import threading
from pathlib import Path

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")

import torch
from safetensors.torch import save_file

from qwen_adapter.config import load_config
from qwen_adapter.data import atomic_json, eval_data, read_training, tokenizer
from qwen_adapter.dflash_eval import validate
from qwen_adapter.dflash_training import DFlashDraft
from qwen_adapter.dflash_pipeline import Pipeline, prepare_batch, serial_step, prepared_batches, batch_depth
from qwen_adapter.dflash_tuning import configure
from qwen_adapter.runtime import emit, hardware

RUN = 'dflash-front15-qwen3-vllm'


def corpus(cfg):
    data = cfg['data']
    source = Path(data['token_cache'])
    uri = 'file:' + data['generate_responses']['cache_path'] + '?mode=ro'
    db = sqlite3.connect(uri, uri=True)
    identity = json.loads(db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()[0])
    prompts = read_training(source, None, data['seed'], prompts_only=True)
    if not (Path(identity['source']) == source.resolve() and identity['source_mtime'] == source.stat().st_mtime_ns
            and identity['model'] == str(Path(cfg['model']['target_model_path']).resolve())
            and identity['num_samples'] == len(prompts) and identity['temperature'] == 0
            and identity['backend'] == 'vllm' and identity['seed'] == data['seed']):
        raise ValueError("Cached Qwen3 responses do not match the training prompts")
    usable = [i for i,n in db.execute('SELECT sample,json_array_length(ids) FROM continuations ORDER BY sample')
              if n >= 16 and prompts[i]['prompt_length'] + 16 <= data['max_seq_length']]
    db.close()
    local = threading.local()
    def row(i):
        if not hasattr(local, 'db'):
            local.db = sqlite3.connect(uri, uri=True)
        answer = json.loads(local.db.execute('SELECT ids FROM continuations WHERE sample=?',(i,)).fetchone()[0])
        return (prompts[i]['ids'] + answer)[:data['max_seq_length']], prompts[i]['prompt_length']
    fixed = random.Random(data['seed']).sample(usable, cfg['speculative']['train_samples'])
    return usable, row, [prompts[i] for i in fixed]


def save(root, step, model, opt, dcfg, cfg, best):
    target = root / f'step-{step:06}'
    tmp = root / f'.step-{step:06}-{time.time_ns()}'
    tmp.mkdir()
    atomic_json(tmp/'config.json', dcfg)
    save_file({k:t.cpu().bfloat16() for k,t in model.state_dict().items()}, tmp/'model.safetensors')
    if step:
        torch.save(dict(step=step, model=model.state_dict(), optimizer=opt.state_dict(), best=best,
                        config=cfg), tmp/'training.pt')
    tmp.replace(target)
    atomic_json(root/'latest.json', dict(step=step, checkpoint=str(target)))
    emit(root.name, 'checkpoint', step, checkpoint=str(target))
    saved = sorted(p for p in root.glob('step-[0-9]*') if p.name != 'step-000000' and p.is_dir())
    best_path = root/'best.json'
    keep = json.loads(best_path.read_text())['checkpoint'] if best_path.exists() else None
    for old in saved[:-cfg['training']['keep_recent_checkpoints']]:
        if str(old) != keep and not old.is_symlink():
            shutil.rmtree(old)
    return target


def check_resume_config(old, new):
    """Permit only a 512 -> 64 anchor change with the same operator and data settings."""
    if old == new:
        return
    keys = ('anchors_per_sample', 'anchors_per_sequence')
    if all(old['loss'].get(k)==512 and new['loss'].get(k)==64 for k in keys):
        adjusted = dict(old, loss=dict(old['loss'], **{k:64 for k in keys}))
        if adjusted == new:
            return
    raise ValueError('Resume configuration mismatch')


def sync_both():
    for index in (0,1):
        torch.cuda.synchronize(index)


def measure(model, batches, fn):
    times = []
    for i,batch in enumerate(batches):
        sync_both()
        start = time.monotonic()
        model.zero_grad(set_to_none=True)
        stats = fn(batch)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        sync_both()
        times.append(time.monotonic()-start)
        if i==0:
            grads = {k:p.grad.detach().cpu() for k,p in model.named_parameters()}
            first_stats = stats.cpu()
            first_norm = norm.item()
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return grads,first_stats,first_norm,sum(times[1:])/(len(times)-1)


def setup_pipeline(model, q, cfg, benchmark, batches, run):
    if benchmark:
        ref, stats, norm, serial_s = measure(model,batches,lambda b:serial_step(model,q,b,cfg))
        print('64 anchors serial',serial_s,stats.tolist(),norm,flush=True)
    pipeline = Pipeline(model,q,cfg)
    if benchmark:
        other, current, grad, pipeline_s = measure(model,batches,pipeline.step)
        torch.testing.assert_close(stats,current,rtol=1e-4,atol=1e-5)
        errors = {}
        delta, magnitude = 0.,0.
        for name, target in ref.items():
            diff = (target - other[name]).norm().item()
            scale = target.norm().item()
            errors[name] = diff / max(scale, 1e-12)
            delta += diff**2
            magnitude += scale**2
        relative = math.sqrt(delta/magnitude)
        result = dict(serial_seconds=serial_s,pipeline_seconds=pipeline_s,
                      relative_gradient_error=relative,relative_errors=errors,
                      original=stats.tolist(),pipelined=current.tolist(),norms=[norm,grad],
                      samples=sum(len(b) for b in batches[1:]),warmup=1)
        atomic_json(Path('results')/run/'tuning'/'comparison.json',result)
        print('64 anchors pipeline',pipeline_s,current.tolist(),grad,
              'gradient relative L2',relative,'max per-param',max(errors.values()),flush=True)
        # A different reduction order for the shared BF16 context may change low bits.
        if not relative < .01 or max(errors.values()) > .03:
            raise ValueError("Pipeline gradients differ from the serial reference")
    return pipeline


def train(args):
    run = args.run
    root = Path('checkpoints') / run
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    control, loss = cfg['training'], cfg['loss']
    seed, batch = cfg['data']['seed'], control['gradient_accumulation_steps']
    device = torch.device('cuda:1')
    if os.getenv("CUDA_VISIBLE_DEVICES") != '0,1' or torch.cuda.device_count() != 2 or any(
            'RTX 3090' not in torch.cuda.get_device_name(i) for i in (0,1)):
        raise RuntimeError('Only GPUs 0 and 1, both RTX 3090, are allowed')
    torch.cuda.set_device(0)
    initial_step = int(Path(args.resume).name.split('-')[-1]) if args.resume else 0
    args.step = initial_step
    emit(run,'status',initial_step,status='loading_model',hardware=hardware())
    from vllm.model_executor.models.qwen3_split import Qwen3Split
    q = Qwen3Split.load(cfg, torch.device('cuda:0'))
    val = eval_data(cfg,tokenizer(cfg))
    usable, row, fixed = corpus(cfg)
    per_epoch = math.ceil(len(usable)/batch)
    total_steps = per_epoch * control['epochs']
    warmup = max(1, round(total_steps*control['warmup_ratio']))
    path = Path(cfg['model']['dflash_base'])
    dcfg = json.loads((path/'config.json').read_text())
    taps = cfg['model']['target_layer_ids']
    dcfg['dflash_config']['target_layer_ids'] = taps
    assert len(q.body.layers) == dcfg['num_target_layers'] == 36 and max(taps)==14
    assert dcfg['block_size'] == 16 and loss['type'] == 'dflash_weighted_cross_entropy'
    model = DFlashDraft(dcfg,device,torch.float32)
    params = sum(p.numel() for p in model.parameters())
    step, best, elapsed_before = 0, -1., 0.
    if args.resume:
        state = torch.load(Path(args.resume)/'training.pt', weights_only=True, map_location='cpu',mmap=True)
        check_resume_config(state['config'],cfg)
        model.load_state_dict(state['model'])
        step, best = state['step'],state['best']
        if step != initial_step:
            raise ValueError("Step mismatch")
        if (root/'best.json').exists():
            best = max(best,json.loads((root/'best.json').read_text())['avg_accepted_length'])
        events = Path("logs")/run/"events.jsonl"
        if events.exists():
            for line in events.read_text().splitlines():
                event = json.loads(line)
                if event['kind']=='train_step' and event['step']<=step:
                    elapsed_before=event['elapsed_seconds']
    elif (root/'latest.json').exists():
        raise ValueError('Existing training checkpoint, use --resume')
    else:
        model.load_pretrained(path)
    batches = []
    if args.benchmark:
        emit(run,'status',step,status='benchmarking_pipeline')
        epoch = step//per_epoch
        order = usable.copy()
        random.Random(seed+epoch).shuffle(order)
        index = (step%per_epoch)*batch
        for start in range(index,index+batch*8,batch):
            batches.append(list(prepare_batch(row,order[start:start+batch],seed+epoch*len(order),
                                              loss['anchors_per_sequence'])))
    pipeline = setup_pipeline(model,q,cfg,args.benchmark,batches,run)
    kernels = configure(pipeline,row,usable,cfg,run,step,per_epoch,args.tune)
    opt = torch.optim.AdamW(model.parameters(),lr=control['learning_rate'],betas=(0.9,0.95),fused=True)
    if args.resume:
        opt.load_state_dict(state['optimizer'])
        previous = state['config']['loss']['anchors_per_sequence']
        del state
        if not all(int(s['step'].item())==step for s in opt.state.values()):
            raise RuntimeError("Inconsistent AdamW step")
        emit(run,'resume',step,old_anchors=previous,anchors_per_sequence=loss['anchors_per_sequence'],
             schedule='two_stage')
        print('Resumed model and AdamW at',step, 'anchors',previous,'->',loss['anchors_per_sequence'],flush=True)
    resumed_at = step
    panel = dict(cfg, training=dict(control,kernels=kernels), adapter=dict(type='DFlash',num_layers=5,compute_dtype='bfloat16',target_layer_ids=taps))
    atomic_json(Path('logs')/run/'config.json',panel)
    emit(run,'start',step,status='loading_model',total_steps=total_steps,total_epochs=control['epochs'],
         world_size=2,batch_size=batch,adapter='DFlash b16',adapter_params=params,num_speculative_tokens=15,
         learning_rate=opt.param_groups[0]['lr'] if step else control['learning_rate']/warmup,samples_per_epoch=len(usable),target_backend='vllm',
         response_source='qwen3',hardware=hardware())
    print(f"Two 3090s, {len(usable)} responses, {params} trainable, {total_steps} steps, taps={taps}",flush=True)

    def evaluate(checkpoint,full):
        nonlocal best
        score = validate(q,cfg,run,step,checkpoint,val,fixed,full)
        if score is not None and score>best:
            best = score
            record = dict(checkpoint=str(checkpoint),avg_accepted_length=best)
            atomic_json(root/'best.json',record)
            emit(run,'best',step,**record)
        emit(run,'status',step,status='training')

    if not step:
        initial = root/'step-000000'
        if not initial.exists():
            initial = save(root,0,model,opt,dcfg,cfg,best)
        if json.loads((initial/'config.json').read_text()) != dcfg:
            raise ValueError('Initial DFlash config mismatch')
        evaluate(initial,True)
    emit(run,'status',step,status='training')

    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    started = time.monotonic()
    history = []
    for epoch in range(step//per_epoch,control['epochs']):
        order = usable.copy()
        random.Random(seed+epoch).shuffle(order)
        offsets = range((step%per_epoch)*batch,len(order),batch)
        count = loss['anchors_per_sequence']
        groups = (order[i:i+batch] for i in offsets)
        batches = prepared_batches(row,groups,seed+epoch*len(usable),count,
                                   kernels['prefetch'],pipeline.teacher)
        for offset in offsets:
            start = time.monotonic()
            ids_batch = order[offset:offset+batch]
            lr = control['learning_rate'] * ((step+1)/warmup if step<warmup else
                    0.5*(1+math.cos(math.pi*(step-warmup)/(total_steps-warmup))))
            opt.param_groups[0]['lr'] = lr
            opt.zero_grad(set_to_none=True)
            before = model.fc.weight[0].detach().clone() if step==resumed_at else None
            fetch_start = time.monotonic()
            examples = next(batches)
            fetch_time = time.monotonic()-fetch_start
            ntokens = sum(ex[0].numel() for ex in examples)
            metrics = pipeline.step(examples,depth=batch_depth(examples))
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),control['gradient_clip'],error_if_nonfinite=True)
            numbers = metrics.tolist()
            if not all(map(math.isfinite,numbers)):
                raise FloatingPointError(f"Nonfinite metrics at step {step}")
            opt.step()
            sync_both()
            step += 1
            args.step = step
            if before is not None:
                delta = (model.fc.weight[0]-before).abs().max().item()
                if not delta>0:
                    raise RuntimeError("DFlash weights did not update")
                print("First optimizer update, max |delta fc[0]|",delta, flush=True)
            history.append((*numbers,grad.item(),time.monotonic()-start,ntokens,len(ids_batch),fetch_time))
            if step<=resumed_at+3 or not step%control['logging_steps'] or step==total_steps or stopping:
                ce,acc,prefix,norm,dt,tokens,samples,waiting = map(sum,zip(*history))
                n = len(history)
                emit(run,'train_step',step,loss=ce/n,ce_loss=ce/n,teacher_forced_accepted_length=prefix/n,
                     top1_agreement=acc/n,gradient_norm=norm/n,learning_rate=lr,epoch=epoch+1,
                     samples_processed=epoch*len(order)+offset+len(ids_batch),progress=step/total_steps,
                     tokens_per_second=tokens/dt,samples_per_second=samples/dt,step_seconds=dt/n,data_wait_ms=waiting*1000/n,
                     hardware=hardware(),elapsed_seconds=elapsed_before+time.monotonic()-started,eta_seconds=(total_steps-step)*dt/n,
                     num_speculative_tokens=15,anchors_per_sequence=count,masked_tokens_per_second=samples*count*15/dt)
                print(f"step={step} loss={ce/n:.5f} tf={prefix/n:.4f} seconds/step={dt/n:.3f} tok/s={tokens/dt:.1f}",flush=True)
                history.clear()
            full = not step%control['full_eval_steps'] or step==total_steps
            quick = not step%control['quick_eval_steps']
            if stopping or quick or full or not step%control['save_steps']:
                opt.zero_grad(set_to_none=True)
                checkpoint = save(root,step,model,opt,dcfg,cfg,best)
                if stopping:
                    batches.close()
                    emit(run,'status',step,status='stopped')
                    return
                if quick or full:
                    evaluate(checkpoint,full)
        batches.close()
    emit(run,'status',step,status='completed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/dflash_front15_vllm.yaml')
    parser.add_argument('--run',default=RUN)
    parser.add_argument('--resume')
    parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--tune',action='store_true',help='Compare kernels before updating the model')
    args = parser.parse_args()
    try:
        train(args)
    except Exception as e:
        emit(args.run,'status',getattr(args,'step',0),status='failed',error=str(e)[:400])
        raise
