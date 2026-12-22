"""Single-request DFlash drafting, optional early screening and Qwen3 verification."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn import functional as F


def block_mask(keys, positions):
    """Causal mask for absolute query positions in a full-capacity Adapter cache."""
    return keys[None, None, None, :] <= positions[:, None, :, None]


def prefix(matches):
    return matches.long().cumprod(0).sum()


def eligible(proposals, room, eos):
    """Keep the first proposed EOS eligible for verification."""
    for i, token in enumerate(proposals[:room]):
        if token in eos:
            return i + 1
    return min(len(proposals), room)


@dataclass(frozen=True)
class Decision:
    accepted: int
    tokens: list
    reason: str

    @property
    def advance(self):
        # The pending token already belongs to the output, but needs its KV entry.
        return 1 + self.accepted


def decide(proposals, verified, room, eos):
    """verified[i] predicts proposals[i], with one additional 8B logit at the end."""
    passed = len(verified) - 1
    if not 0 <= passed <= eligible(proposals, room, eos) or room <= 0:
        raise ValueError("Invalid prefix or generation budget")
    n = next((i for i in range(passed) if verified[i] != proposals[i]), passed)
    emitted = proposals[:n]
    if n == room or (emitted and emitted[-1] in eos):
        return Decision(n, emitted, "terminal")
    if n < passed:
        reason = "target_reject"
    elif n < len(proposals):
        reason = "adapter_stop"
    else:
        reason = "bonus"
    return Decision(n, emitted + [verified[n]], reason)


@dataclass(frozen=True)
class DraftStep:
    proposed: int
    passed: int
    bridge: int | None


def screen_step(proposals, predictions, room, eos, another):
    """An Adapter correction/bonus may seed another block, never final output."""
    count = eligible(proposals, room, eos)
    if count == 0 or len(predictions) < count + 1:
        raise ValueError("Need proposals and a prediction after the last one")
    passed = next((i for i in range(count) if predictions[i] != proposals[i]), count)
    bridge = None
    if (another and passed + 1 < room and predictions[passed] not in eos
            and not (passed and proposals[passed - 1] in eos)):
        bridge = predictions[passed]
    # If the bridge would end generation, the Target's last logit decides
    # that token directly. No additional shallow forward is required.
    return DraftStep(count, passed, bridge)


def tentative_choices(logits, proposals, threshold, *, with_top1=False):
    """Keep a confident proposal, otherwise use the light verifier's top-1.
    The first mismatch becomes the next round's pending token. None are final.
    """
    peak, choices = logits.max(-1)
    selected = logits[:-1].gather(1, proposals[:, None]).squeeze(-1)
    ratio = (selected.float() - peak[:-1].float()).exp()
    kept = torch.where(ratio >= threshold, proposals, choices[:-1])
    result = torch.cat((kept, choices[-1:]))
    return torch.cat((result, choices[:-1])) if with_top1 else result


class DFlash:
    """Dense Qwen3 b16 checkpoint, sharing embedding, RoPE and output head with 8B."""

    def __init__(self, qwen, directory, capacity):
        from vllm import _custom_ops as ops
        from vllm.model_executor.models.qwen3_split import Qwen3PagedKV

        self.ops = ops
        self.qwen = qwen
        target = qwen.target
        path = Path(directory)
        cfg = json.loads((path / "config.json").read_text())
        spec = cfg["dflash_config"]
        self.ids = spec["target_layer_ids"]
        self.mask = spec["mask_token_id"]
        self.block = cfg["block_size"]
        self.layers = cfg["num_hidden_layers"]
        self.eps = cfg["rms_norm_eps"]
        self.dim = cfg["head_dim"]
        self.kv_heads = cfg["num_key_value_heads"]
        self.width = cfg["hidden_size"]
        self.kv_width = self.dim * self.kv_heads
        self.rope = qwen.body.layers[0].self_attn.rotary_emb
        if (len(self.ids) != 5 or self.ids != sorted(set(self.ids))
                or min(self.ids) < 0 or max(self.ids) >= len(qwen.body.layers)
                or self.block != 16 or self.layers != 5
                or cfg["num_target_layers"] != len(qwen.body.layers)
                or cfg["layer_types"] != ["full_attention"] * self.layers
                or cfg.get("is_causal", spec.get("causal", False))
                or cfg["rope_theta"] != 1000000 or self.rope.head_size != self.dim
                or any(cfg[k] != getattr(target.config, k) for k in
                       ("hidden_size", "head_dim", "num_key_value_heads", "num_attention_heads", "vocab_size"))):
            raise ValueError("Expected zlab Qwen3-8B DFlash b16 and matching Qwen3 weights")
        # The context projection before hidden_norm can exceed FP16's range.
        self.dtype = torch.bfloat16
        self.cache = Qwen3PagedKV(qwen, 1, capacity, self.layers, dtype=self.dtype)
        self.queries = torch.full((self.block,), self.mask, device=target.device, dtype=torch.long)
        self.starts = torch.tensor([0, self.block], device=target.device, dtype=torch.int32)
        self.weights = []
        with safe_open(path / "model.safetensors", framework="pt") as f:
            def read(name):
                return f.get_tensor(name + ".weight").to(target.device, self.dtype)

            self.fc = read("fc")
            self.hidden_norm = read("hidden_norm")
            self.norm = read("norm")
            for i in range(self.layers):
                layer = f"layers.{i}."
                attn = layer + "self_attn."
                mlp = layer + "mlp."
                self.weights.append(dict(
                    pre=read(layer + "input_layernorm"), post=read(layer + "post_attention_layernorm"),
                    qkv=torch.cat([read(attn + x + "_proj") for x in "qkv"]),
                    qnorm=read(attn + "q_norm"), knorm=read(attn + "k_norm"),
                    out=read(attn + "o_proj"), down=read(mlp + "down_proj"),
                    gate_up=torch.cat([read(mlp + "gate_proj"), read(mlp + "up_proj")]),
                ))
        self.context_kv = torch.cat([w["qkv"][self.width:] for w in self.weights])
        self.k_norms = torch.stack([w["knorm"] for w in self.weights])
        self.cos_sin = self.rope.cos_sin_cache.to(device=target.device, dtype=self.dtype)

    def rms(self, x, weight):
        y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        self.ops.rms_norm(y, x, weight, self.eps)
        return y

    def context(self, aux, positions, keep=None):
        """Promote only verified Target features, replacing temporary mask KV."""
        pos = positions.flatten()
        size = pos.numel()
        states = torch.cat([aux[i][:size] for i in self.ids], dim=-1)
        x = self.rms(F.linear(states.to(self.dtype), self.fc), self.hidden_norm)
        kv = F.linear(x, self.context_kv).view(size, self.layers, 2, self.kv_heads, self.dim)
        k, v = kv.permute(2, 1, 0, 3, 4).contiguous().unbind(0)
        k = self.rms(k, self.k_norms)
        self.ops.rotary_embedding(pos.repeat(self.layers), k.view(-1, self.kv_width), None,
                                  self.dim, self.cos_sin, self.rope.is_neox_style)
        slots = pos if keep is None else pos.masked_fill(pos >= pos[0] + keep, -1)
        for i in range(self.layers):
            keys, values = self.cache.layers[i].unbind(0)
            self.ops.reshape_and_cache_flash(k[i], v[i], keys, values, slots, "auto",
                                             self.cache.scale, self.cache.scale)

    def propose(self, pending, positions):
        pos = positions.flatten()
        self.queries[:1].copy_(pending.view(1))
        x = self.qwen.target.embed_input_ids(self.queries).to(self.dtype)
        lengths = (pos[-1:] + 1).int()
        for i, w in enumerate(self.weights):
            qkv = F.linear(self.rms(x, w["pre"]), w["qkv"])
            q, k, v = qkv.split([self.width, self.kv_width, self.kv_width], dim=-1)
            q = self.rms(q.view(self.block, -1, self.dim), w["qnorm"])
            k = self.rms(k.view(self.block, -1, self.dim), w["knorm"])
            self.ops.rotary_embedding(pos, q.flatten(1), k.flatten(1), self.dim,
                                      self.cos_sin, self.rope.is_neox_style)
            attention = self.cache.attention(i, q, k, v.view_as(k), pos, lengths, self.starts,
                                             self.block, causal=False)
            x = x + F.linear(attention.flatten(1), w["out"])
            gate, up = F.linear(self.rms(x, w["post"]), w["gate_up"]).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, w["down"])
        normed = self.rms(x[1:], self.norm).to(self.qwen.target.dtype)
        return self.qwen.project_normalized(normed).argmax(-1)


class Cascade:
    """One committed length and a temporary shallow cursor within each group."""

    def __init__(self, qwen, adapter, draft_path, capacity, graphs=True, group_rounds=3,
                 screen_threshold=None, target_threshold=None):
        from vllm.model_executor.models.qwen3_split import Qwen3PagedKV
        from vllm.model_executor.models.qwen3_split_decode import AdapterKV

        self.qwen = qwen
        self.adapter = adapter
        self.device = qwen.target.device
        self.depth = len(qwen.body.layers)
        self.split = qwen.exit_layer
        if (self.split, self.depth, adapter.kind) != (15, 36, "transformer"):
            raise ValueError("Expected 15+21 split and Transformer Adapter")
        self.draft = DFlash(qwen, draft_path, capacity)
        self.block = self.draft.block
        self.target = Qwen3PagedKV(qwen, 1, capacity)
        self.adapter_kv = AdapterKV(capacity)
        self.keys = torch.arange(capacity, device=self.device)
        self.inputs = torch.zeros((1, self.block), device=self.device, dtype=torch.long)
        self.pos = self.keys[:self.block].clone().unsqueeze(0)
        self.raw = torch.zeros((1, self.block, self.draft.width), device=self.device,
                               dtype=qwen.target.dtype)
        if group_rounds not in range(1, 6):
            raise ValueError("Expected one to five draft rounds per verification")
        self.group_rounds = group_rounds
        if screen_threshold is not None and not 0 < screen_threshold <= 1:
            raise ValueError("Invalid light verifier threshold")
        self.screen_threshold = screen_threshold
        if target_threshold is not None and not 0 < target_threshold <= 1:
            raise ValueError("Invalid target threshold")
        self.target_threshold = target_threshold
        self.adapted = torch.zeros_like(self.raw)
        self.aux = {i: torch.zeros_like(self.raw[0]) for i in self.draft.ids if i < self.split}
        # Save the pending token and each matched span once. The next step
        # computes the missing KV and hidden state of its own bridge token.
        size = min(capacity, self.block * group_rounds)
        self.group_pos = self.keys[:size].clone()[None]
        self.group_ids = torch.zeros_like(self.group_pos)
        self.group_raw = self.raw.new_zeros((1, size, self.draft.width))
        self.group_aux = {i: torch.zeros_like(self.group_raw[0]) for i in self.aux}
        end = qwen.target.generation_config.eos_token_id
        self.eos = set(end if isinstance(end, list) else [end])
        self.graphs = {} if graphs else None
        self.stream = torch.cuda.Stream(device=self.device)
        self.capacity = capacity

    def _adapt(self, raw, pos):
        self.adapter_kv.positions = pos
        return self.adapter(raw.float(), block_mask(self.keys, pos), self.adapter_kv,
                            position_ids=pos).to(raw.dtype)

    def _propose(self):
        self.inputs[0, 1:].copy_(self.draft.propose(self.inputs[0, :1], self.pos))

    def _shallow(self):
        aux = {i: None for i in self.draft.ids if i < self.split}
        self.raw.copy_(self.qwen.paged(self.inputs, self.pos, self.target, 0, self.split, aux=aux))
        for i, state in aux.items():
            self.aux[i].copy_(state)

    def _screen(self):
        states = self._adapt(self.raw, self.pos)
        self.adapted.copy_(states)
        logits = self.qwen.project(states[0])
        if self.screen_threshold is None:
            choices = logits.argmax(-1)
        else:
            choices = tentative_choices(logits, self.inputs[0, 1:], self.screen_threshold)
        return torch.cat((self.inputs[0, 1:], choices))

    def _preview(self):
        # The front-15 draft has exact taps in every round. Only the original
        # zlab checkpoint needs substitutes for unavailable deep features.
        aux = self.aux
        if len(aux) != len(self.draft.ids):
            aux = {**aux, 17: self.raw[0], 25: self.adapted[0], 33: self.adapted[0]}
        self.draft.context(aux, self.pos)

    def _stage(self, offset, length):
        dest = slice(offset, offset + length)
        self.group_pos[:, dest].copy_(self.pos[:, :length])
        self.group_ids[:, dest].copy_(self.inputs[:, :length])
        self.group_raw[:, dest].copy_(self.raw[:, :length])
        for i, states in self.aux.items():
            self.group_aux[i][dest].copy_(states[:length])

    def _deep(self, size):
        pos = self.group_pos[:, :size]
        aux = {i: self.group_aux.get(i) for i in self.draft.ids}
        hidden = self.qwen.paged(self.group_raw[:, :size], pos, self.target,
                                 self.split, self.depth, aux=aux)
        logits = self.qwen.project(hidden[0])
        proposals = self.group_ids[0, 1:size]
        # Decisions precede the original argmax IDs used for diagnostic counts.
        if self.target_threshold is None:
            choices = logits.argmax(-1)
        else:
            choices = tentative_choices(logits, proposals, self.target_threshold, with_top1=True)
        keep = 1 + prefix(choices[:size-1] == proposals) if size > 1 else 1
        # Replace every committed provisional slot with actual five-tap features.
        self.draft.context(aux, pos, keep)
        return choices

    def _greedy(self):
        raw = self.qwen.paged(self.inputs[:, :1], self.pos[:, :1], self.target, 0, self.split)
        final = self.qwen.paged(raw, self.pos[:, :1], self.target, self.split, self.depth)
        return self.qwen.project(final[0]).argmax(-1)

    def _run(self, fn, *args):
        if self.graphs is None:
            return fn(*args)
        graph, output = self.graphs[(fn.__name__, *args)]
        graph.replay()
        return output

    @torch.inference_mode()
    def warmup(self):
        # Capture every prefix length before prefill so capture cannot overwrite live KV.
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            jobs = [(self._greedy,), (self._propose,), (self._shallow,), (self._screen,)]
            if self.group_rounds > 1:
                jobs.append((self._preview,))
            jobs.extend((self._deep, n) for n in range(self.group_pos.shape[1], 0, -1))
            for fn, *args in jobs:
                fn(*args)
                if self.graphs is not None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=self.stream):
                        output = fn(*args)
                    self.graphs[(fn.__name__, *args)] = graph, output
                    graph.replay()
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize(self.device)

    def kv_bytes(self, mode):
        return dict(target=self.target.layers.nbytes,
                    dflash=self.draft.cache.layers.nbytes if mode != "greedy" else 0,
                    adapter=self.adapter_kv.nbytes() if mode in ("cascade", "grouped") else 0)

    def prefill(self, ids, mode):
        pos = self.keys[:ids.shape[1]][None]
        aux = dict.fromkeys(self.draft.ids) if mode != "greedy" else None
        raw = self.qwen.paged(ids, pos, self.target, 0, self.split, aux=aux)
        if mode in ("cascade", "grouped"):
            self._adapt(raw, pos)
        final = self.qwen.paged(raw, pos, self.target, self.split, self.depth, aux=aux)
        if aux is not None:
            self.draft.context(aux, pos)
        return self.qwen.project(final[0, -1:]).argmax(-1).item()

    @torch.inference_mode()
    def generate(self, prompt, maximum, mode="grouped"):
        if mode not in ("direct", "cascade", "grouped", "greedy"):
            raise ValueError(mode)
        if not prompt or maximum < 1 or len(prompt) + maximum + self.block > self.capacity:
            raise ValueError("Invalid prompt or requested length exceeds allocated capacity")
        ids = torch.tensor([prompt], device=self.device)
        trace = []
        timings = []
        # Collect event durations only after the request has completed.
        def mark():
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev

        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        output = [self.prefill(ids, mode)]
        committed = len(prompt)
        ready = time.perf_counter()
        rounds = self.group_rounds if mode == "grouped" else 1
        while len(output) < maximum and output[-1] not in self.eos:
            if mode == "greedy":
                self.inputs[0, 0].fill_(output[-1])
                self.pos.copy_(self.keys[committed:committed + self.block][None])
                output.append(self._run(self._greedy).item())
                committed += 1
                continue
            room = maximum - len(output)
            pending = output[-1]
            candidates, steps = [], []
            for index in range(rounds):
                offset = len(candidates)
                cursor = committed + offset
                self.inputs[0, 0].fill_(pending)
                self.pos.copy_(self.keys[cursor:cursor + self.block][None])
                t0 = mark()
                self._run(self._propose)
                t1 = mark()
                self._run(self._shallow)
                t2 = mark()
                if mode == "direct":
                    proposals = self.inputs[0, 1:].tolist()
                    count = eligible(proposals, room, self.eos)
                    step = DraftStep(count, count, None)
                else:
                    scores = self._run(self._screen).tolist()
                    proposals = scores[:self.block - 1]
                    step = screen_step(proposals, scores[self.block - 1:], room - offset,
                                       self.eos, index + 1 < rounds)
                self._stage(offset, 1 + step.passed)
                candidates.extend(proposals[:step.passed])
                steps.append(dict(proposed=step.proposed, passed=step.passed,
                                  bridge=step.bridge is not None))
                if step.bridge is None:
                    break
                pending = step.bridge
                candidates.append(pending)
                self._run(self._preview)
                t3 = mark()
                timings.append((t0, t1, t2, t3, t3))

            # No provisional candidate, including bridges, is committed yet.
            size = 1 + len(candidates)
            t3 = mark()
            verified = self._run(self._deep, size).tolist()
            timings.append((t0, t1, t2, t3, mark()))
            result = decide(candidates, verified[:size], room, self.eos)
            if mode == "grouped":
                # Count only candidates inside the accepted prefix.
                offset = 0
                for record in steps:
                    passed = record["passed"]
                    record["accepted_draft"] = max(0, min(passed, result.accepted-offset))
                    offset += passed
                    if record["bridge"]:
                        record["bridge_kind"] = "rewrite" if passed < record["proposed"] else "bonus"
                        record["bridge_result"] = ("accepted" if offset < result.accepted else
                                                   "rejected" if offset == result.accepted else "discarded")
                        offset += 1
                assert offset == len(candidates)
            reason = result.reason
            if reason == "bonus" and step.passed < step.proposed:
                reason = "adapter_stop"
            # Start the next write at the first uncommitted slot. Stale entries
            # are excluded by seqused_k and the absolute Adapter mask.
            committed += result.advance
            output.extend(result.tokens)
            trace.append(dict(proposed=sum(s["proposed"] for s in steps), passed=len(candidates),
                              accepted=result.accepted, deep=size, reason=reason, steps=steps))
            if self.target_threshold is not None:
                trace[-1]["non_top1"] = sum(x != y for x, y in zip(
                    candidates[:result.accepted], verified[size:size+result.accepted], strict=True))
        torch.cuda.synchronize(self.device)
        stop = time.perf_counter()
        stage_ms = {name: sum(ts[i].elapsed_time(ts[i+1]) for ts in timings)
                    for i, name in enumerate(("draft", "shallow", "screen_and_sync", "deep_and_context"))}
        return dict(tokens=output, rounds=trace, seconds=stop-start, prefill_seconds=ready-start,
                    stage_ms=stage_ms, kv_bytes=self.kv_bytes(mode))
