"""Compare error weighting with equal updates, identical batches and a shared frozen Target."""

import argparse
import gc
import json
from pathlib import Path

import torch
from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
from vllm.model_executor.models.qwen3_split import Qwen3Split

from qwen_adapter.runtime import setup
from train import run_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--multiplier", type=float, default=5.0)
    args = parser.parse_args()
    start = int(args.checkpoint.name.removeprefix("step-"))
    stop = start + args.steps
    cfg = json.loads((args.checkpoint / "config.json").read_text())
    train = cfg["training"]
    train.setdefault("lr_schedule_epochs", train["epochs"])
    train.update(epochs=train["epochs"] + 1, save_steps=0, rebase_lr_on_resume=False, max_steps=stop)
    trial = f"rejection-trial-{start}"
    rank, world, device = setup()
    target = Qwen3Split.load(cfg, device)
    for count in (0, 1, 3):
        run = f"{trial}/errors-{count}"
        if (Path("checkpoints") / run / f"step-{stop:06}").exists():
            raise FileExistsError(run)
        cfg["loss"].update(upweight_first_mismatches=count, mismatch_multiplier=args.multiplier)
        opts = argparse.Namespace(run=run, resume=args.checkpoint, steps=stop, pause_after=None,
                                  smoke=False, init=None, offline_cache=None, no_eval=True, quick_only=False)
        if rank == 0:
            print(f"Trial {run} steps={args.steps} multiplier={args.multiplier}", flush=True)
        run_training(opts, cfg, rank, world, device, shared_target=target)
        gc.collect()
        torch.cuda.empty_cache()
    destroy_model_parallel()
    destroy_distributed_environment()


if __name__ == "__main__":
    main()
