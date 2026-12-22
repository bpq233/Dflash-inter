"""Compare the same samples and weights without committing any parameter updates."""
from pathlib import Path
import json
import random
import time
import torch
from scripts.train_dflash import corpus,RUN,load_config
from qwen_adapter.dflash_training import DFlashDraft
from qwen_adapter.dflash_pipeline import Pipeline,prepare_batch,serial_step
from qwen_adapter.data import atomic_json

def sync():
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)


def main():
    assert [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] == ['NVIDIA GeForce RTX 3090']*2
    from vllm.model_executor.models.qwen3_split import Qwen3Split
    cfg=load_config('configs/dflash_front15_vllm.yaml')
    q=Qwen3Split.load(cfg,torch.device('cuda:0'))
    root=Path('checkpoints')/RUN
    path=Path(json.loads((root/'latest.json').read_text())['checkpoint'])
    dc=json.loads((path/'config.json').read_text())
    m=DFlashDraft(dc,'cuda:1',torch.float32)
    state=torch.load(path/'training.pt',map_location='cpu',weights_only=True,mmap=True)
    m.load_state_dict(state['model'])
    order,row,_=corpus(cfg)
    random.Random(42).shuffle(order)
    off=state['step']*4
    batches=[list(prepare_batch(row,order[s:s+4],42,64)) for s in range(off,off+32,4)]
    snapshot={}
    report={}
    def measure(name,fn):
        results=[]
        for i,b in enumerate(batches):
            sync()
            start=time.monotonic()
            m.zero_grad(set_to_none=True)
            stats=fn(b)
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            sync()
            elapsed=time.monotonic()-start
            print(name,i,round(elapsed,4),stats.tolist(),norm.item(),flush=True)
            if i==0:
                if not snapshot:
                    snapshot['grad']={k:p.grad.detach().cpu() for k,p in m.named_parameters()}
                    snapshot['stats']=stats.tolist()
                else:
                    torch.testing.assert_close(stats,torch.tensor(snapshot['stats'],device='cuda:0'),rtol=1e-4,atol=1e-5)
                    errors=[]
                    for k,p in m.named_parameters():
                        ref=snapshot['grad'][k]
                        errors.append(float((ref-p.grad.detach().cpu()).norm()/(ref.norm()+1e-12)))
                    print('max relative gradient error',max(errors),flush=True)
                    print("grad errors", dict(zip(snapshot['grad'],errors)), flush=True)
                    report['relative_errors']=errors
                    assert max(errors)<0.03
            results.append(elapsed)
        report[name]=sum(results[1:])/len(results[1:])
        m.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    measure('serial64',lambda b:serial_step(m,q,b,cfg))
    pipe=Pipeline(m,q,cfg)
    opt=torch.optim.AdamW(m.parameters(),lr=1e-6,betas=(.9,.95),fused=True)
    opt.load_state_dict(state['optimizer'])
    del state
    measure('pipeline64',pipe.step)
    snapshot.clear()
    for i in (0,1):
        torch.cuda.reset_peak_memory_stats(i)
    ids=torch.arange(3072)%128
    extended=list(prepare_batch(lambda s:(ids.tolist(),64),range(4),42,64))
    m.zero_grad(set_to_none=True)
    metrics=pipe.step(extended)
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    sync()
    print('stress',metrics.tolist(),grad.item(),flush=True)
    report['peak_GiB']=[torch.cuda.max_memory_allocated(i)/2**30 for i in (0,1)]
    print(report,flush=True)
    atomic_json(Path('results')/RUN/'tuning/benchmark.json',report)


if __name__=='__main__':
    main()
