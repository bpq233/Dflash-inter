"""Verify Target-prefix skip windows, training gradients and paged verification."""
import torch
import torch.nn.functional as F
from vllm.model_executor.models.qwen3_split import Qwen3Split, Qwen3PagedKV
from vllm.distributed import destroy_distributed_environment, destroy_model_parallel

from qwen_adapter.config import load_config
from qwen_adapter.data import tokenizer, eval_data, collate
from qwen_adapter.model import make_adapter
from qwen_adapter.loss import objective
from qwen_adapter.decode import speculative_decode


def check():
    cfg = load_config("configs/uniform18_vllm.yaml")
    tok = tokenizer(cfg)
    prompts = [r["ids"] for r in eval_data(cfg, tok)[:2]]
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    q = Qwen3Split.load(cfg, device)
    adapter = make_adapter(cfg, q.target.config, device).eval()
    assert q.target_prefix_kv and q.draft_layer_ids == tuple(range(1, 36, 2))
    assert not any(p.requires_grad for p in q.target.parameters())
    rows = [dict(ids=p, prompt_length=1) for p in prompts]
    ids, mask, pos, _ = collate(rows, tok.pad_token_id, device)
    width = ids.size(1)
    cuts = [(0, 0), (0, 16), (0, 19), (1, 11), (1, len(prompts[1])-4)]
    anchors = torch.tensor([r*width+c for r,c in cuts], device=device)
    idx = anchors[:,None] + torch.arange(15, device=device)
    end = torch.tensor([r*width+len(prompts[r])-2 for r,c in cuts], device=device)
    valid = idx <= end[:,None]
    idx = idx.minimum(end[:,None])
    visited = []
    hooks = [layer.mlp.register_forward_pre_hook(lambda mod, args, i=i: visited.append(i))
             for i, layer in enumerate(q.body.layers)]
    raw, final, norm, history = q.teacher_windows(ids,mask,pos,idx,valid)
    for hook in hooks:
        hook.remove()
    assert visited == list(range(36)) + list(range(1, 36, 2))
    print("Executed",visited)
    # Nonzero weights make Adapter history and masking observable.
    with torch.no_grad():
        for layer in adapter.layers:
            (layer.out if hasattr(layer,"out") else layer.up).weight.normal_(std=.003)
    pred = adapter(raw.float(),valid,teacher_history=history,anchors=anchors)
    local = torch.arange(idx.numel(),device=device).view_as(idx)
    loss, _ = objective(q,pred,final,local,valid,cfg["loss"],64,normalized=norm)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
    assert grad>0 and all(p.grad is not None for p in adapter.parameters())
    print("Loss and gradient",loss.item(),grad.item())
    adapter.zero_grad(set_to_none=True)
    with torch.inference_mode():
        for j,(r,c) in enumerate(cuts):
            n = int(valid[j].sum())
            past = Qwen3PagedKV(q,1,width)
            scratch = Qwen3PagedKV(q,1,width,18)
            if c:
                previous = q.paged(ids[r:r+1,:c],pos[r:r+1,:c],past,0,36)
                for slot,layer in enumerate(q.draft_layer_ids):
                    scratch.layers[slot].copy_(past.layers[layer])
            else:
                previous = history[r:r+1,:0]
            actual = torch.cat([q.paged(ids[r:r+1,t:t+1],pos[r:r+1,t:t+1],scratch,0,18,draft=True)
                                for t in range(c,c+n)],1)
            ref = adapter(torch.cat([previous,actual],1).float())[:,c:]
            sims = [F.cosine_similarity(a.float(),b.float(),dim=-1).min().item()
                    for a,b in [(actual,raw[j,:n]),(ref,pred[j,:n])]]
            print("row cut length, min cosine",r,c,n,sims)
            assert min(sims)>.99
        spec = dict(cfg["speculative"], max_new_tokens=16)
        runner = q.decode_runner(adapter, max(map(len,prompts)),spec,True,True)
        out,_ = speculative_decode(q,adapter,prompts,spec,runner=runner)
        batch = runner.batches[2]
        assert batch.shallow is batch.target and batch.target.layers.size(0)==36
        for prompt,tokens in zip(prompts,out):
            seq = torch.tensor([prompt+tokens[:-1]],device=device)
            positions = torch.arange(seq.size(1),device=device)[None]
            _,target = Qwen3Split(q.target,15).teacher(seq,torch.ones_like(seq,dtype=torch.bool),positions)
            expected = q.project(target[0,len(prompt)-1:]).argmax(-1).tolist()
            print("Target Top1",tokens,expected)
            assert tokens==expected
        print("Peak GiB",torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    try:
        check()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
