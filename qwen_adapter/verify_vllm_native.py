import argparse
from pathlib import Path

import torch
from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
from vllm.model_executor.models.qwen3_split import Qwen3PagedKV, Qwen3Split

from qwen_adapter.config import load_config
from qwen_adapter.data import atomic_json, eval_data, tokenizer
from qwen_adapter.decode import speculative_decode
from qwen_adapter.model import make_adapter


@torch.inference_mode()
def check(qwen, cfg, maximum):
    device = qwen.target.device
    prompts = [row["ids"] for row in eval_data(cfg, tokenizer(cfg))[:2]]
    target_eos = qwen.target.generation_config.eos_token_id
    eos = set(target_eos if isinstance(target_eos, list) else [target_eos])
    references = []
    errors = []
    for prompt in prompts:
        ids = torch.tensor([prompt], device=device)
        pos = torch.arange(len(prompt), device=device)[None, :]
        _, _, full = qwen.teacher(ids, torch.ones_like(ids, dtype=torch.bool), pos, normalized=True)
        paged = Qwen3PagedKV(qwen, 1, len(prompt) + maximum)
        raw = qwen.paged(ids, pos, paged, 0, qwen.exit_layer)
        deep = qwen.paged(raw, pos, paged, qwen.exit_layer, len(qwen.body.layers))
        expected, actual = qwen.project_normalized(full), qwen.project(deep)
        delta = (expected.float() - actual.float()).abs()
        errors.append(dict(max_logit_difference=delta.max().item(), mean_logit_difference=delta.mean().item(),
                           matching_top1=int((expected.argmax(-1) == actual.argmax(-1)).sum().item()),
                           positions=len(prompt)))
        generated = []
        for step in range(maximum):
            token = int(actual[0, -1].argmax().item())
            generated.append(token)
            if token in eos or step == maximum - 1:
                break
            input_id = torch.tensor([[token]], device=device)
            position = torch.tensor([[len(prompt) + step]], device=device)
            hidden = qwen.paged(input_id, position, paged, 0, qwen.exit_layer)
            hidden = qwen.paged(hidden, position, paged, qwen.exit_layer, len(qwen.body.layers))
            actual = qwen.project(hidden)
        references.append(generated)
    del paged, expected, actual, delta
    adapter = make_adapter(cfg, qwen.target.config, device).eval()
    spec = dict(cfg["speculative"], max_new_tokens=maximum)
    scores = {}
    for shared in (True, False):
        result, stats = speculative_decode(qwen, adapter, prompts, spec, shared=shared)
        scores["shared" if shared else "independent"] = dict(
            **stats.metrics(), greedy_matches=sum(a == b for a, b in zip(result, references, strict=True)))
    return dict(prompts=len(prompts), max_new_tokens=maximum, logits=errors, **scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/transformer_vllm_native.yaml")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    try:
        qwen = Qwen3Split.load(cfg, torch.device("cuda:0"))
        result = check(qwen, cfg, args.max_new_tokens)
        atomic_json(args.output, result)
        print(result, flush=True)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


if __name__ == "__main__":
    main()
