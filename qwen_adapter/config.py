from pathlib import Path

import yaml


def merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path):
    path = Path(path)
    config = yaml.safe_load(path.read_text())
    parent = config.pop("extends", None)
    return merge(load_config(path.parent / parent), config) if parent else config


def require_reference_config(config):
    spec = config["speculative"]
    block = spec["num_speculative_tokens"]
    if type(block) is not int or block < 1:
        raise ValueError("num_speculative_tokens must be a positive integer")
    if (spec["temperature"], spec["verification"]) != (0, "strict"):
        raise ValueError("Evaluation requires temperature 0 and strict Top-1")
    if not config["model"]["freeze_target"]:
        raise ValueError("Qwen3 weights must remain frozen")
