import argparse
import json
import os
import random
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch.distributed as dist

from qwen_adapter.config import load_config
from qwen_adapter.data import eval_data, tokenizer, train_cache
from qwen_adapter.decode import greedy
from qwen_adapter.model import Qwen
from qwen_adapter.runtime import collect, setup


def select_prompts(table, count, maximum, seed, held_out_count):
    total = len(table)
    held_out = set(random.Random(seed).sample(range(total), min(held_out_count, total)))
    response_lengths = pc.subtract(pc.list_value_length(table["ids"]), table["prompt_length"])
    eligible = [index for index, length in enumerate(response_lengths.to_pylist())
                if index not in held_out and length >= maximum]
    if not 1 <= count <= len(eligible):
        raise ValueError(f"Requested {count} prompts, with {len(eligible)} eligible")
    indices = random.Random(seed + 1).sample(eligible, count)
    return table.take(indices).to_pylist(), indices


def pair_responses(rows, continuations, maximum):
    original, generated = [], []
    for row, continuation in zip(rows, continuations, strict=True):
        boundary = row["prompt_length"]
        size = len(continuation)
        if not 1 <= size <= maximum or boundary + size > len(row["ids"]):
            raise ValueError("Generated response cannot be paired at the same length")
        original.append(dict(ids=row["ids"][:boundary + size], prompt_length=boundary))
        generated.append(dict(ids=row["ids"][:boundary] + continuation, prompt_length=boundary))
    return original, generated


def write_pairs(output, rows, continuations, maximum, metadata):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as directory:
        bundle = Path(directory) / "bundle"
        bundle.mkdir()
        original, generated = pair_responses(rows, continuations, maximum)
        schema = pa.schema([("ids", pa.list_(pa.int32())), ("prompt_length", pa.int32())])
        for name, source in (("orca", original), ("target", generated)):
            pq.write_table(pa.Table.from_pylist(source, schema=schema), bundle / f"{name}.parquet",
                           compression="zstd")
        (bundle / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        os.rename(bundle, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/transformer_large.yaml")
    parser.add_argument("--output", type=Path, default=Path("data/trajectory-pilot"))
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    config = load_config(args.config)
    if config["data"].get("token_cache"):
        parser.error("Use the original Orca training configuration to generate paired trajectories")

    rank, world, device = setup()
    try:
        tok = tokenizer(config)
        validation = eval_data(config, tok)
        if rank == 0:
            train_cache(config, tok, validation)
        if world > 1:
            dist.barrier()
        source = train_cache(config, tok, validation)
        spec = config["speculative"]
        maximum = spec["max_new_tokens"]
        seed = config["data"]["seed"]
        table = pq.read_table(source, memory_map=True)
        rows, source_indices = select_prompts(table, args.samples, maximum, seed, spec["train_samples"])
        del table
        prompts = [row["ids"][:row["prompt_length"]] for row in rows]
        qwen = Qwen.load(config, device)
        # Group similar prompt lengths for generation. Restore the sampled order before writing.
        local = sorted(range(rank, len(prompts), world), key=lambda index: len(prompts[index]))
        generated = {}
        for start in range(0, len(local), args.batch_size):
            indices = local[start:start + args.batch_size]
            continuations, _ = greedy(qwen, [prompts[i] for i in indices], maximum)
            generated.update(zip(indices, continuations, strict=True))
            if start % (20 * args.batch_size) == 0 or len(generated) == len(local):
                print(f"rank={rank} generated={len(generated)}/{len(local)}", flush=True)
        parts = collect(generated, world)
        if rank == 0:
            merged = {index: tokens for part in parts for index, tokens in part.items()}
            metadata = dict(source_cache=source.name, model_path=config["model"]["target_model_path"],
                            seed=seed, temperature=0, max_new_tokens=maximum, source_indices=source_indices)
            write_pairs(args.output, rows, [merged[i] for i in range(len(rows))], maximum, metadata)
            print(f"Wrote {len(rows)} paired trajectories to {args.output}", flush=True)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
