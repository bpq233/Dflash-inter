import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from qwen_adapter.config import load_config


def tokenizer(config):
    return AutoTokenizer.from_pretrained(config["model"]["target_model_path"], local_files_only=True)


def prompt_ids(tokenizer, messages, thinking):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=thinking, return_dict=False)


def sample_text(row):
    messages = row.get("messages")
    if isinstance(messages, str):
        messages = json.loads(messages)
    if messages:
        last = messages[-1]
        if last["role"] != "assistant" or not messages[:-1]:
            return None
        return messages[:-1], last["content"]
    question = next((row[key] for key in ("question", "prompt", "instruction") if row.get(key)), None)
    answer = next((row[key] for key in ("answer", "response", "output") if row.get(key)), None)
    if not isinstance(question, str) or not isinstance(answer, str):
        return None
    return [{"role": "user", "content": question}], answer


def canonical(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def eval_data(config, tok):
    data = config["data"]
    source = Path(data["eval_path"])
    identity = hashlib.sha256(source.read_bytes()).hexdigest()
    path = Path(f"data/gsm8k-{data['eval_split']}-{data['eval_samples']}-seed{data['seed']}.json")
    rows = pq.read_table(source).to_pylist()
    indices = random.Random(data["seed"]).sample(range(len(rows)), data["eval_samples"])
    records = [dict(index=i, question=rows[i]["question"], answer=rows[i]["answer"]) for i in indices]
    payload = dict(source_sha256=identity, source_rows=len(rows), samples=records)
    if not path.exists() or json.loads(path.read_text()) != payload:
        atomic_json(path, payload)
    return [dict(row, ids=prompt_ids(tok, row["question"], data["thinking"])) for row in records]


def train_cache(config, tok, validation):
    data = config["data"]
    if data.get("token_cache"):
        path = Path(data["token_cache"])
        if not path.is_file():
            raise FileNotFoundError(f"Training token cache does not exist: {path}")
        return path
    source = Path(data["train_path"])
    info = source.stat()
    question_keys = {canonical(row["question"]) for row in validation}
    identity = [str(source.resolve()), info.st_size, info.st_mtime_ns, data["max_seq_length"],
                data["thinking"], sorted(question_keys), tok.chat_template, "v3"]
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:12]
    path = Path(f"data/train-tokens-{digest}.parquet")
    if path.exists():
        return path
    source_file = pq.ParquetFile(source)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    schema = pa.schema([("ids", pa.list_(pa.int32())), ("prompt_length", pa.int32())])
    stats = dict(rows=source_file.metadata.num_rows, bytes=info.st_size, columns=source_file.schema.names,
                 invalid=0, validation_duplicates=0, too_long=0)
    lengths = []
    raw_lengths = []
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for batch in source_file.iter_batches(batch_size=2048):
            prompts, answers = [], []
            for row in batch.to_pylist():
                try:
                    item = sample_text(row)
                    if not item:
                        raise ValueError("Missing response")
                    messages, answer = item
                    users = [canonical(m["content"]) for m in messages if m["role"] == "user"]
                    if not users or not all(users) or not isinstance(answer, str) or not answer.strip():
                        raise ValueError("Empty message")
                    if any(key in question_keys for key in users):
                        stats["validation_duplicates"] += 1
                        continue
                    prompts.append(tok.apply_chat_template(messages, tokenize=False,
                                                           add_generation_prompt=True,
                                                           enable_thinking=data["thinking"]))
                    answers.append(answer.strip() + tok.eos_token)
                except (ValueError, KeyError, AttributeError, TypeError):
                    stats["invalid"] += 1
            enc_prompts = tok(prompts, add_special_tokens=False)["input_ids"] if prompts else []
            enc_answers = tok(answers, add_special_tokens=False)["input_ids"] if answers else []
            out = []
            for prompt, response in zip(enc_prompts, enc_answers):
                length = len(prompt) + len(response)
                raw_lengths.append(length)
                if not prompt or length > data["max_seq_length"]:
                    stats["too_long"] += 1
                    continue
                out.append(dict(ids=prompt + response, prompt_length=len(prompt)))
                lengths.append(length)
            if out:
                writer.write_table(pa.Table.from_pylist(out, schema=schema))
    if not lengths:
        tmp.unlink()
        raise ValueError("No usable training samples")
    def quantiles(values):
        values.sort()
        return {f"p{q}": values[(len(values)-1)*q//100] for q in (0, 25, 50, 90, 95, 99, 100)}
    stats["tokens_before_length_filter"] = quantiles(raw_lengths)
    stats["tokens_retained"] = quantiles(lengths)
    stats["retained"] = len(lengths)
    atomic_json(path.with_suffix(".stats.json"), stats)
    tmp.replace(path)
    print(json.dumps(stats), flush=True)
    return path


def read_training(path, limit, seed, *, prompts_only=False):
    table = pq.read_table(path, memory_map=True)
    if limit and limit < len(table):
        table = table.take(random.Random(seed).sample(range(len(table)), limit))
    if not prompts_only:
        return table.to_pylist()

    rows = []
    for batch in table.select(["ids", "prompt_length"]).to_batches():
        sequences, lengths = batch.columns
        tokens = sequences.values.to_numpy()
        offsets = sequences.offsets.to_pylist()
        for offset, length in zip(offsets[:-1], lengths.to_pylist(), strict=True):
            rows.append(dict(ids=tokens[offset:offset + length].tolist(), prompt_length=length))
    return rows


def collate(rows, pad_id, device):
    width = max(len(row["ids"]) for row in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention = torch.zeros_like(ids, dtype=torch.bool)
    loss = torch.zeros_like(attention)
    for i, row in enumerate(rows):
        length = len(row["ids"])
        ids[i, :length] = torch.tensor(row["ids"])
        attention[i, :length] = True
        loss[i, row["prompt_length"]:length] = True
    positions = torch.arange(width).expand_as(ids)
    return tuple(x.to(device, non_blocking=True) for x in (ids, attention, positions, loss))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--config", default="configs/adapter_mlp.yaml")
    cfg = load_config(args.parse_args().config)
    tok = tokenizer(cfg)
    validation = eval_data(cfg, tok)
    print(train_cache(cfg, tok, validation), flush=True)


if __name__ == "__main__":
    main()
