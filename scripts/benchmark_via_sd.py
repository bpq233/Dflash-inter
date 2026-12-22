"""GSM8K VIA-style DFlash benchmark. Use one process per GPU."""
import argparse
import gc
import json
from pathlib import Path

import torch
from safetensors.torch import load_model

from qwen_adapter.data import atomic_json, eval_data, tokenizer
from qwen_adapter.model import make_adapter
from qwen_adapter.via_sd import ViaCascade
from scripts.benchmark_cascade import DEFAULT, parity


@torch.inference_mode()
def check_lag(r, ids):
    """Compare the delayed 21 layers with immediate verification on the same positions."""
    ids = torch.tensor([ids],device=r.device)
    end = ids.shape[1]
    start = end-21
    pos = r.keys[start:end][None]
    r.prefill(ids[:,:start],'cascade')
    raw = r.qwen.paged(ids[:,start:],pos,r.target,0,r.split)
    r.history[:,start:end].copy_(raw)
    ref = r.qwen.paged(raw,pos,r.target,r.split,r.depth)
    top = r.qwen.project(ref[0,-16:]).argmax(-1)
    r.qwen.paged(torch.zeros_like(raw),pos,r.target,r.split,r.depth)
    actual,size = r._catch_up(start,end-16)
    matches = int((top == actual).sum())
    if matches < 15:
        raise RuntimeError(f'Delayed KV test {matches}/16')
    return dict(lag=5,padded=size,matched=matches,positions=16)


@torch.inference_mode()
def run(args):
    from vllm.model_executor.models.qwen3_split import Qwen3Split
    cfg = json.loads((args.adapter/'config.json').read_text())
    tok = tokenizer(cfg)
    samples = eval_data(cfg,tok)[:args.samples]
    assert len(samples)==args.samples and 0<=args.shard<args.shards<=len(samples)
    capacity = max(len(r['ids']) for r in samples)+args.maximum+16
    assert 128 <= capacity <= cfg['data']['max_seq_length']
    settings = dict(checkpoint=str(args.adapter),draft=str(args.draft),samples=len(samples),
                    maximum=args.maximum,graphs=True,capacity=capacity,seed=cfg['data']['seed'],
                    mode='routed',target=cfg['model']['target_model_path'],dtype=cfg['training']['dtype'],
                    shards=args.shards,proposals=15,batch_size=1,thinking=cfg['data']['thinking'],
                    low=args.low,high=args.high,exit_layer=15,draft_dtype='bfloat16',
                    adapter_dtype=cfg['adapter']['compute_dtype'])
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    qwen = Qwen3Split.load(cfg,device)
    adapter = make_adapter(cfg,qwen.target.config,device).eval().requires_grad_(False)
    load_model(adapter,args.adapter/'adapter.safetensors')
    runner = ViaCascade(qwen,adapter,args.draft,capacity,low=args.low,high=args.high)
    runner.warmup()
    local = list(enumerate(samples))[args.shard::args.shards]
    prompt = local[0][1]['ids']
    checks = parity(runner,prompt)
    checks['delayed_kv'] = check_lag(runner,prompt)
    graph = runner.routed(prompt, min(args.maximum,96))
    cache,runner.graphs = runner.graphs,None
    try:
        eager = runner.routed(prompt,min(args.maximum,96))
    finally:
        runner.graphs = cache
    checks['graph_eager_tokens'] = graph['tokens']==eager['tokens']
    checks['graph_eager_routes'] = graph['rounds']==eager['rounds']
    print('Checks',checks,flush=True)
    if not checks['graph_eager_tokens'] or not checks['graph_eager_routes']:
        raise RuntimeError('Graph/eager mismatch')
    rows = []
    file = args.out/f'shard-{args.shard}.json'
    if file.exists():
        saved = json.loads(file.read_text())
        assert settings == saved['settings']
        rows = saved['rows']
        assert [r['ordinal'] for r in rows]==[idx for idx,_ in local[:len(rows)]]
    for ordinal,row in local[len(rows):]:
        result = runner.routed(row['ids'],args.maximum)
        ids = result['tokens']
        assert len(ids)<=args.maximum and not runner.eos.intersection(ids[:-1])
        assert len(ids)==args.maximum or ids[-1] in runner.eos
        assert len(ids)==1+sum(r['committed'] for r in result['rounds'])
        result.update(text=tok.decode(ids,skip_special_tokens=True),eos=ids[-1] in runner.eos)
        rows.append(dict(ordinal=ordinal,index=row['index'],runs=dict(routed=result)))
        n = len(result['rounds'])
        print('done',len(rows),'index',row['index'],'tokens',len(ids),'rounds',n,
              'full',sum(r['action']=='full' for r in result['rounds']),
              'tok/s',round(len(ids)/result['seconds'],1),flush=True)
        atomic_json(file,dict(device=f'{args.shard} {torch.cuda.get_device_name(0)}',
                              settings=settings,rows=rows,parity=checks))
    runner.graphs.clear()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--draft',type=Path,required=True)
    p.add_argument('--adapter',type=Path,default=DEFAULT)
    p.add_argument('--samples',type=int,default=100)
    p.add_argument('--maximum',type=int,default=2048)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=2)
    p.add_argument('--low',type=float,default=.3)
    p.add_argument('--high',type=float,default=.5)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
    try:
        run(args)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
        destroy_model_parallel()
        destroy_distributed_environment()
