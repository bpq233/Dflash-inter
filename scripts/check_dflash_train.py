"""Preflight on the two designated GPUs. No checkpoints or training events."""
import json
from pathlib import Path
import torch
from qwen_adapter.config import load_config
from qwen_adapter.dflash_training import DFlashDraft, weighted_ce, extract_prefix_features, block_labels

def run():
    cfg = load_config('configs/dflash_front15_vllm.yaml')
    assert [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] == ['NVIDIA GeForce RTX 3090'] * 2
    from vllm.model_executor.models.qwen3_split import Qwen3Split
    q = Qwen3Split.load(cfg,torch.device('cuda:0'))
    path = Path(cfg['model']['dflash_base'])
    c = json.loads((path / 'config.json').read_text())
    taps = cfg['model']['target_layer_ids']
    c['dflash_config']['target_layer_ids'] = taps
    model = DFlashDraft(c,'cuda:1',torch.float32)
    print('DFlash parameters',model.load_pretrained(path),flush=True)
    opt = torch.optim.AdamW(model.parameters(),lr=1e-6, fused=True)
    def embed(x):
        return q.target.embed_input_ids(x.to(q.target.device))
    import sqlite3
    from qwen_adapter.data import read_training
    prompts = read_training(cfg['data']['token_cache'],None,42,prompts_only=True)
    db = sqlite3.connect(cfg['data']['generate_responses']['cache_path'])
    for sample in (0,1,2):
        row = prompts[sample]
        values = row['ids'] + json.loads(db.execute('select ids from continuations where sample=?',(sample,)).fetchone()[0])
        if sample:
            values = (values * 50)[:3072]
        ids = torch.tensor([values],device='cuda:0')
        features = extract_prefix_features(q,ids,taps).to('cuda:1')
        ids = ids.to('cuda:1')
        anchors = torch.arange(ids.size(1)-16, row['prompt_length']-1, -1, device='cuda:1')[:128]
        opt.zero_grad(set_to_none=True)
        before = model.fc.weight[0].detach().clone()
        for a in anchors.split(64):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                h = model(features,ids,a,embed)
            metrics = weighted_ce(h,q.target.lm_head.weight,block_labels(ids,a),torch.ones_like(a),7,len(anchors))
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        print('Preflight',sample,'loss/top1/prefix last chunk',metrics.tolist(),'norm',gn.item(),
              'delta',(before-model.fc.weight[0]).abs().max().item(),'peak GiB',[torch.cuda.max_memory_allocated(i)/2**30 for i in range(2)],flush=True)
if __name__=='__main__':
    run()
