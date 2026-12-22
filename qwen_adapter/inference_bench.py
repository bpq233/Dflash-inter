import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache

from qwen_adapter.config import load_config
from qwen_adapter.data import atomic_json, eval_data, tokenizer
from qwen_adapter.decode import greedy, left_pad, positions
from qwen_adapter.model import Qwen, causal_mask, make_adapter


def run_generation(args, config, prompts):
    maximum = args.max_new_tokens
    started = time.perf_counter()
    if args.mode == "hf":
        qwen = Qwen.load(config, torch.device("cuda:0"))

        def generate(batch):
            return greedy(qwen, batch, maximum)[0]
    else:
        from transformers import GenerationConfig
        from vllm import LLM, SamplingParams
        from vllm.config import CUDAGraphMode, CompilationConfig, CompilationMode

        model_path = config["model"]["target_model_path"]
        eos = GenerationConfig.from_pretrained(model_path, local_files_only=True).eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        graph = args.mode in {"vllm-graph", "vllm-dflash"}
        step = args.dflash_tokens + 1 if args.mode == "vllm-dflash" else 1
        capture_sizes = sorted({n * step for n in (1, 2, 4, 8, 16, 24, args.batch_size) if n <= args.batch_size})
        draft = dict(method="dflash", model=args.dflash_model, num_speculative_tokens=args.dflash_tokens
                     ) if args.mode == "vllm-dflash" else None
        compile_cfg = CompilationConfig(mode=CompilationMode.NONE,
                                        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY if graph else CUDAGraphMode.NONE,
                                        cudagraph_capture_sizes=capture_sizes if graph else [])
        llm = LLM(model=model_path, dtype=config["training"]["dtype"],
                  max_model_len=max(len(p) for p in prompts) + maximum,
                  max_num_seqs=args.batch_size, gpu_memory_utilization=args.memory_fraction,
                  kv_cache_memory_bytes=args.kv_cache_mib * 2**20 if args.kv_cache_mib else None,
                  enforce_eager=not graph, compilation_config=compile_cfg, generation_config="vllm",
                  enable_prefix_caching=False, skip_tokenizer_init=True,
                  attention_backend=args.attention_backend, speculative_config=draft)
        options = SamplingParams(temperature=0, max_tokens=maximum, stop_token_ids=eos,
                                 detokenize=False)

        def generate(batch):
            return [list(row.outputs[0].token_ids) for row in llm.generate(
                [{"prompt_token_ids": ids} for ids in batch], options, use_tqdm=False)]

    initialization = time.perf_counter() - started
    generate(prompts[:1])
    started = time.perf_counter()
    outputs = []
    if args.mode == "hf":
        for offset in range(0, len(prompts), args.batch_size):
            outputs.extend(generate(prompts[offset:offset + args.batch_size]))
    else:
        outputs = generate(prompts)
    elapsed = time.perf_counter() - started
    tokens = sum(map(len, outputs))
    return dict(initialization_seconds=initialization, elapsed_seconds=elapsed,
                output_tokens=tokens, tokens_per_second=tokens / elapsed, token_ids=outputs)


class SingleTokenCache:
    """A fixed history plus one reusable write slot for a draft graph probe."""
    def __init__(self, prefix, position):
        self.slots = [(torch.nn.functional.pad(layer.keys, (0, 0, 0, 1)),
                       torch.nn.functional.pad(layer.values, (0, 0, 0, 1))) for layer in prefix.layers]
        self.position = position

    def update(self, keys, values, index):
        cached_keys, cached_values = self.slots[index]
        cached_keys.index_copy_(-2, self.position, keys)
        cached_values.index_copy_(-2, self.position, values)
        return cached_keys, cached_values


@torch.inference_mode()
def run_draft_graph(args, config, prompts):
    qwen = Qwen.load(config, torch.device("cuda:0"))
    adapter = make_adapter(config, qwen.target.config, qwen.target.device).eval()
    if args.checkpoint:
        from safetensors.torch import load_model
        checkpoint = Path(args.checkpoint)
        load_model(adapter, checkpoint / "adapter.safetensors" if checkpoint.is_dir() else checkpoint)
    device = qwen.target.device
    pad = qwen.target.generation_config.pad_token_id
    ids, valid = left_pad(prompts[:args.batch_size], pad, device)
    if ids.shape[1] < 2:
        raise ValueError("Draft graph probe requires a padded prompt of at least two tokens")
    pos = positions(valid, ids.shape[1])
    early = DynamicCache()
    adapter_cache = DynamicCache() if adapter.kind != "mlp" else None
    raw = qwen.shallow(ids[:, :-1], causal_mask(valid[:, :-1], ids.shape[1] - 1), pos[:, :-1], early)
    if adapter_cache is not None:
        adapter(raw.float(), valid[:, :-1], adapter_cache)
    write_at = torch.tensor([ids.shape[1] - 1], device=device)
    early_fixed = SingleTokenCache(early, write_at)
    adapter_fixed = SingleTokenCache(adapter_cache, write_at) if adapter_cache is not None else None
    source = ids[:, -1:].clone()
    mask = causal_mask(valid, 1)
    last_pos = pos[:, -1:].contiguous()
    project_draft = qwen.project_normalized if adapter.kind == "cats" else qwen.project

    def draft(cache, hidden_cache):
        raw = qwen.shallow(source, mask, last_pos, cache)
        adapted = adapter(raw.float(), valid, hidden_cache).to(qwen.target.dtype)
        return project_draft(adapted)[:, -1, :]

    torch.testing.assert_close(draft(early_fixed, adapter_fixed), draft(early, adapter_cache))

    # Warm kernels on a side stream, then capture the same repeatable forward.
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        for _ in range(3):
            draft(early_fixed, adapter_fixed)
    torch.cuda.current_stream().wait_stream(capture_stream)
    torch.cuda.synchronize()
    start = time.perf_counter()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        graph_output = draft(early_fixed, adapter_fixed)
    torch.cuda.synchronize()
    capture_seconds = time.perf_counter() - start
    for token_offset in (0, 1, 7):
        source.copy_((ids[:, -1:] + token_offset) % qwen.target.config.vocab_size)
        reference = draft(early_fixed, adapter_fixed)
        graph.replay()
        if not torch.equal(reference.argmax(-1), graph_output.argmax(-1)):
            raise ValueError("CUDA Graph draft tokens diverged from eager")
        torch.testing.assert_close(graph_output, reference)

    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(args.repeats):
        draft(early_fixed, adapter_fixed)
    torch.cuda.synchronize()
    eager = time.perf_counter() - started
    started = time.perf_counter()
    for _ in range(args.repeats):
        graph.replay()
    torch.cuda.synchronize()
    replay = time.perf_counter() - started
    samples = source.shape[0] * args.repeats
    return dict(padded_context=valid.shape[1], capture_seconds=capture_seconds,
                eager_tokens_per_second=samples / eager, graph_tokens_per_second=samples / replay,
                graph_speedup=eager / replay, matching_draft_logits=True,
                scope="single draft forward with one shared-history KV write slot")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/transformer_long_context_100m.yaml")
    parser.add_argument("--model", help="Override the local Qwen checkpoint for a compatibility probe")
    parser.add_argument("--mode", choices=["hf", "vllm-eager", "vllm-graph", "vllm-dflash", "draft-graph"], required=True)
    parser.add_argument("--dflash-model", default="/data/share/zlab_qwen3_8b_dflash_b16")
    parser.add_argument("--dflash-tokens", type=int, default=7)
    parser.add_argument("--checkpoint")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--memory-fraction", type=float, default=0.90)
    parser.add_argument("--kv-cache-mib", type=int)
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("A visible CUDA GPU is required")
    if min(args.samples, args.batch_size, args.max_new_tokens, args.repeats) < 1:
        parser.error("Sample, batch, token and repeat counts must be positive")
    config = load_config(args.config)
    if args.model:
        config["model"]["target_model_path"] = args.model
    model_config = AutoConfig.from_pretrained(config["model"]["target_model_path"], local_files_only=True)
    tok = tokenizer(config)
    rows = eval_data(config, tok)[:args.samples]
    prompts = [row["ids"] for row in rows]
    if args.mode == "draft-graph":
        if args.model and args.checkpoint is None:
            config["adapter"]["bottleneck_dim"] = min(config["adapter"]["bottleneck_dim"],
                                                       model_config.hidden_size)
        result = run_draft_graph(args, config, prompts)
    else:
        result = run_generation(args, config, prompts)
    result.update(mode=args.mode, model=config["model"]["target_model_path"], samples=len(rows),
                  batch_size=args.batch_size, max_new_tokens=args.max_new_tokens,
                  prompt_indices=[row["index"] for row in rows], gpu=torch.cuda.get_device_name(0))
    atomic_json(args.output, result)
    print(json.dumps({key: value for key, value in result.items() if key != "token_ids"}), flush=True)


if __name__ == "__main__":
    main()
