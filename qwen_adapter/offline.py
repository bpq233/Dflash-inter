import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

from qwen_adapter.config import load_config
from qwen_adapter.data import atomic_json, collate, eval_data, read_training, tokenizer, train_cache
from qwen_adapter.loss import compress
from qwen_adapter.model import Qwen
from qwen_adapter.runtime import setup


def manifest(cfg, token_path):
    source = Path(cfg["model"]["target_model_path"])
    return dict(model=str(source.resolve()), exit_layer=cfg["model"]["exit_layer"],
                weights={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in source.glob("*.safetensors")},
                tokens=token_path.name, dtype=cfg["training"]["dtype"],
                top_k=cfg["training"]["offline_top_k"], temperature=cfg["loss"]["temperature"],
                max_train_samples=cfg["training"]["max_train_samples"], seed=cfg["data"]["seed"])


@torch.no_grad()
def features(qwen, ids, mask, positions, loss_mask, cfg):
    shallow, final, normalized = qwen.teacher(ids, mask, positions, normalized=True)
    indices, log_probs, labels = [], [], []
    control = cfg["training"]
    for chunk in normalized.flatten(0, 1).split(control["logit_chunk"]):
        supervision = compress(qwen.project_normalized(chunk), control["offline_top_k"], cfg["loss"]["temperature"])
        for parts, tensor in zip((indices, log_probs, labels), supervision):
            parts.append(tensor)
    shape = ids.shape
    return dict(shallow=shallow, final=final, top_indices=torch.cat(indices).reshape(*shape, -1),
                top_log_probs=torch.cat(log_probs).reshape(*shape, -1),
                top1=torch.cat(labels).reshape(shape), attention_mask=mask,
                loss_mask=loss_mask, position_ids=positions)


def pack_cached(directory, indices, width, device):
    records = [load_file(directory / f"{i:08}.safetensors") for i in indices]
    packed = {}
    for key in records[0]:
        values = records[0][key]
        tensor = values.new_zeros((len(records), width, *values.shape[1:]))
        for i, record in enumerate(records):
            tensor[i, :len(record[key])] = record[key]
        packed[key] = tensor.to(device, non_blocking=True)
    return packed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/adapter_mlp.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rank, world, device = setup()
    config = load_config(args.config)
    tok = tokenizer(config)
    rows_val = eval_data(config, tok)
    if rank == 0:
        train_cache(config, tok, rows_val)
    if world > 1:
        dist.barrier()
    path = train_cache(config, tok, rows_val)
    rows = read_training(path, config["training"]["max_train_samples"], config["data"]["seed"])
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    spec = manifest(config, path)
    metadata = directory / "identity.json"
    if rank == 0:
        if metadata.exists() and json.loads(metadata.read_text()) != spec:
            raise ValueError("Offline cache was created for a different model, data or temperature")
        atomic_json(metadata, spec)
    if world > 1:
        dist.barrier()
    qwen = Qwen.load(config, device)
    selected = [i for i in range(rank, len(rows), world)
                if not (directory / f"{i:08}.safetensors").exists()]
    for start in range(0, len(selected), 4):
        indices = selected[start:start + 4]
        batch = [rows[i] for i in indices]
        tensors = features(qwen, *collate(batch, tok.pad_token_id, device), config)
        for j, i in enumerate(indices):
            length = len(rows[i]["ids"])
            output = directory / f"{i:08}.safetensors"
            temp = output.with_suffix(".tmp")
            save_file({k: v[j, :length].cpu().contiguous() for k, v in tensors.items()}, temp)
            temp.replace(output)
    if world > 1:
        dist.barrier()
    if rank == 0:
        atomic_json(directory / "manifest.json", dict(identity=spec, rows=len(rows)))
        print(f"Cached {len(rows)} rows at {directory}", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
