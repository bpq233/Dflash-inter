"""Replay the dashboard's Draft-only GSM8K evaluation and retain paired outputs."""

import argparse
import json
import re
from fractions import Fraction
from pathlib import Path

import torch
from safetensors.torch import load_model
from vllm.distributed import destroy_distributed_environment, destroy_model_parallel
from vllm.model_executor.models.qwen3_split import Qwen3Split

from qwen_adapter.data import atomic_json, collate, eval_data, tokenizer
from qwen_adapter.evaluate import answer_value, evaluate, load_greedy_reference
from qwen_adapter.model import make_adapter
from qwen_adapter.runtime import collect, setup


def score(tok, ids, gold):
    text = tok.decode(ids, skip_special_tokens=True)
    value = answer_value(text)
    return dict(text=text, length=len(ids), answer=str(value) if value is not None else None,
                correct=value is not None and value == gold)


NUMBER = re.compile(r"[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?")


def number_agreement(tok, row, answer, prediction, gold):
    """Measure all digits of each number under the Target prefix, not free decoding."""
    prompt = tok.decode(row["ids"][:row["prompt_length"]])
    seen = {Fraction(m[0].replace(",", "")) for m in NUMBER.finditer(prompt)}
    pieces = tok.convert_ids_to_tokens(answer)
    text = "".join(pieces)
    positions = [i for i, piece in enumerate(pieces) for _ in piece]
    found_gold = False
    for match in NUMBER.finditer(text):
        value = Fraction(match[0].replace(",", ""))
        idx = {positions[j] for j in range(*match.span()) if text[j].isdigit()}
        correct = all(prediction[j] == answer[j] for j in idx)
        yield "seen_number" if value in seen else "new_number", correct
        if not found_gold and value == gold:
            yield "first_gold", correct
            if value not in seen:
                yield "first_gold_new", correct
            found_gold = True
        seen.add(value)


@torch.no_grad()
def token_agreement(qwen, adapter, rows, tok, reference, rank, world, device):
    """Compare next tokens along cached greedy answers, including all answer positions."""
    buckets = ("digit_start", "digit_continuation", "other")
    totals = {name: [0, 0] for name in (*buckets, "seen_number", "new_number", "first_gold", "first_gold_new")}
    local = rows[rank::world]
    for i in range(0, len(local), 2):
        batch = [dict(ids=row["ids"] + reference[row["index"]], prompt_length=len(row["ids"]))
                 for row in local[i:i + 2]]
        ids, mask, positions, answers = collate(batch, tok.pad_token_id, device)
        shallow, final = qwen.teacher(ids, mask, positions)
        states = adapter(shallow.float(), mask, position_ids=positions)[:, :-1][answers[:, 1:]]
        project = qwen.project_normalized if adapter.output_norm is not None else qwen.project
        pred = torch.cat([project(chunk.to(final.dtype)).argmax(-1) for chunk in states.split(128)]).tolist()
        offset = 0
        for row, example in zip(batch, local[i:i + 2], strict=True):
            answer = row["ids"][row["prompt_length"]:]
            choices = pred[offset:offset + len(answer)]
            for key, correct in number_agreement(tok, row, answer, choices, answer_value(example["answer"])):
                totals[key][0] += int(correct)
                totals[key][1] += 1
            prev_digit = False
            for token, piece in zip(answer, tok.convert_ids_to_tokens(answer), strict=True):
                digit = piece.isdecimal()
                key = buckets[int(prev_digit)] if digit else "other"
                totals[key][0] += int(pred[offset] == token)
                totals[key][1] += 1
                prev_digit = digit
                offset += 1
    parts = collect(totals, world)
    return {key: dict(matches=sum(part[key][0] for part in parts),
                      total=sum(part[key][1] for part in parts)) for key in totals}


@torch.no_grad()
def diagnose(qwen, adapter, rows, tok, spec, rank, world, reference, short_reference):
    # Match the sorting, rank assignment and batching of the original evaluation.
    local = sorted(rows, key=lambda row: -len(short_reference[row["index"]]))[rank::world]
    draft_spec = dict(spec, max_new_tokens=spec["draft_only_max_new_tokens"])
    batch = spec["eval_batch_size"]
    runner = qwen.decode_runner(adapter, max(len(row["ids"]) for row in local),
                                draft_spec, False, False, draft_only=True)
    records = []
    for offset in range(0, len(local), batch):
        examples = local[offset:offset + batch]
        predictions = runner.generate_draft([row["ids"] for row in examples])
        for row, ids in zip(examples, predictions, strict=True):
            index = row["index"]
            target = reference[index]
            gold = answer_value(row["answer"])
            prefix = next((i for i, (a, b) in enumerate(zip(ids, target)) if a != b),
                          min(len(ids), len(target)))
            records.append(dict(index=index, prompt=tok.decode(row["ids"], skip_special_tokens=True),
                                gold=str(gold), prefix=prefix, draft=score(tok, ids, gold),
                                target=score(tok, target, gold)))
        if rank == 0:
            print(f"Draft-only rank 0 {len(records)}/{len(local)}", flush=True)
    paired = {item["index"]: item for group in collect(records, world) for item in group}
    return [paired[row["index"]] for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-run", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strict", type=int, nargs="*", default=[])
    parser.add_argument("--skip-draft", action="store_true")
    parser.add_argument("--reuse-answers", action="store_true")
    parser.add_argument("--by-token", action="store_true")
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    rank, world, device = setup()
    cfg = json.loads((args.checkpoints[0] / "config.json").read_text())
    tok = tokenizer(cfg)
    rows = eval_data(cfg, tok)
    spec = cfg["speculative"]
    short_ref = load_greedy_reference(args.reference_run, spec["max_new_tokens"])
    ref = load_greedy_reference(args.reference_run, spec["target_only_max_new_tokens"], target_only=True)
    qwen = Qwen3Split.load(cfg, device)
    adapter = make_adapter(cfg, qwen.target.config, device).eval()
    if len({path.parent.name for path in args.checkpoints}) != len(args.checkpoints):
        parser.error("Use checkpoints with distinct parent run names")
    for path in args.checkpoints:
        if not args.by_token and not args.strict:
            break
        load_model(adapter, path / "adapter.safetensors")
        stem = args.out / path.parent.name
        if args.by_token:
            counts = token_agreement(qwen, adapter, rows, tok, ref, rank, world, device)
            if rank == 0:
                atomic_json(stem / "tokens.json", counts)
                print(path, counts, flush=True)
        for n in args.strict:
            result = evaluate(qwen, adapter, rows[:n], tok, dict(spec, max_new_tokens=2048), rank, world,
                              shared=True, greedy_reference=ref, verbose=True)
            if rank == 0:
                atomic_json(stem / f"strict-{n}.json", result)
                print(path, n, result["avg_accepted_length"], flush=True)
    if not args.skip_draft:
        for path in args.checkpoints:
            destination = args.out / path.parent.name / "answers.json"
            if args.reuse_answers and destination.exists():
                continue
            load_model(adapter, path / "adapter.safetensors")
            paired = diagnose(qwen, adapter, rows, tok, spec, rank, world, ref, short_ref)
            if rank == 0:
                counts = {name: sum(row[name]["correct"] for row in paired) for name in ("draft", "target")}
                atomic_json(destination, paired)
                print(path, counts, flush=True)
    destroy_model_parallel()
    destroy_distributed_environment()


if __name__ == "__main__":
    main()
