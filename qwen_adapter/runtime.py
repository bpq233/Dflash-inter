import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch
import torch.distributed as dist


def setup():
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if world > 1:
        if device.type == "cuda":
            dist.init_process_group(backend="nccl", device_id=device)
        else:
            dist.init_process_group(backend="gloo")
    return local, world, device


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def collect(value, world):
    if world == 1:
        return [value]
    values = [None] * world
    dist.all_gather_object(values, value)
    return values


def emit(run, kind, step, **fields):
    if run:
        path = Path("logs") / run / "events.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(dict(kind=kind, step=step, time=time.time(), **fields),
                                 allow_nan=False, ensure_ascii=False) + "\n")


def hardware():
    try:
        selected = os.getenv("CUDA_VISIBLE_DEVICES", "")
        command = ["nvidia-smi"]
        if selected:
            command += ["-i", selected]
        command += ["--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits"]
        output = subprocess.check_output(command, text=True, timeout=2, stderr=subprocess.DEVNULL)
        return [dict(index=int(index), name=name, utilization=int(util), memory_mib=int(used),
                     total_mib=int(total)) for index, name, util, used, total in
                (line.split(", ") for line in output.strip().splitlines())]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
