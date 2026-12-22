"""VIA-SD inspired routing with a shared Qwen3 prefix and a learned verifier."""
from dataclasses import dataclass
import time

import torch

from qwen_adapter.cascade import Cascade, decide, eligible


@dataclass(frozen=True)
class Route:
    direct: int
    action: str
    count: int


def route(proposed, scores, room, eos, low, high):
    """s = p_light(draft) / p_light(top1). Only the contiguous prefix is valid."""
    if not 0 < low < high <= 1 or room <= 0 or not proposed or len(scores) != len(proposed):
        raise ValueError('Invalid thresholds, proposals or output budget')
    count = eligible(proposed, room, eos)
    for i, score in enumerate(scores[:count]):
        if not 0 <= score <= 1:
            raise FloatingPointError('Invalid verifier confidence')
        if score < high:
            return Route(i, 'rewrite' if score >= low else 'full', count)
    terminal = count == room or proposed[count-1] in eos
    return Route(count, 'terminal' if terminal else 'light_bonus', count)


class ViaCascade(Cascade):
    """A late 8B call must first fill every missing deep KV from the raw 15th layer."""
    buckets = (16, 24, 32, 48, 64, 96, 128)

    def __init__(self, qwen, adapter, draft_path, capacity, *, low=.3, high=.5, graphs=True):
        super().__init__(qwen, adapter, draft_path, capacity, graphs=graphs, group_rounds=1)
        if max(self.draft.ids) >= self.split or not qwen.is_prefix:
            raise ValueError('Need DFlash features entirely in the first 15 layers')
        self.low, self.high = low, high
        self.history = self.raw.new_zeros((1, capacity, self.draft.width))
        self.late_pos = self.keys[:max(self.buckets)].clone()[None]
        self.late_input = self.history[:, :max(self.buckets)].clone()
        self.readout = self.keys[:self.block].clone()

    def _confidence(self):
        adapted = self._adapt(self.raw, self.pos)
        logits = self.qwen.project(adapted[0])
        best, top = logits.max(-1)
        proposals = self.inputs[0, 1:]
        selected = logits[:-1].gather(1,proposals[:,None]).squeeze(-1)
        scores = (selected.float() - best[:-1].float()).exp()
        # These taps are all exact, causal states. Any unused suffix is
        # overwritten by propose() before it is visible to the next block.
        self.draft.context(self.aux, self.pos)
        return torch.cat((proposals.float(),top.float(),scores))

    def _late(self, size):
        hidden = self.qwen.paged(self.late_input[:,:size], self.late_pos[:,:size],
                                 self.target, self.split, self.depth)
        return self.qwen.project(hidden[0].index_select(0,self.readout)).argmax(-1)

    def _catch_up(self, start, current):
        size = current + self.block - start
        if size < self.block or current + self.block > self.capacity:
            raise ValueError('Invalid cache cursor')
        bucket = next((n for n in self.buckets if n >= size and start+n <= self.capacity),None)
        if bucket is None:
            # Rare long lag or end of allocated storage. One exact-size vLLM pass.
            hidden = self.qwen.paged(self.history[:,start:current+self.block],
                                     self.keys[start:current+self.block][None],
                                     self.target,self.split,self.depth)
            return self.qwen.project(hidden[0,-self.block:]).argmax(-1),size
        self.late_input[:,:size].copy_(self.history[:,start:current+self.block])
        self.late_pos[:,:bucket].copy_(self.keys[start:start+bucket][None])
        self.readout.copy_(self.keys[size-self.block:size])
        # Causal attention hides the tail; next deep call overwrites stale slots.
        return self._run(self._late,bucket),bucket

    @torch.inference_mode()
    def warmup(self):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            jobs = [(self._propose,), (self._shallow,), (self._confidence,)]
            jobs.extend((self._late,n) for n in self.buckets)
            for fn,*args in jobs:
                fn(*args)
                if self.graphs is not None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=self.stream):
                        result = fn(*args)
                    self.graphs[(fn.__name__,*args)] = graph,result
                    graph.replay()
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def routed(self, prompt, maximum):
        if not prompt or maximum < 1 or len(prompt)+maximum+self.block > self.capacity:
            raise ValueError('Invalid request length')
        def mark():
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        ids = torch.tensor([prompt],device=self.device)
        trace, timings = [], []
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        output = [self.prefill(ids,'cascade')]
        ready = time.perf_counter()
        deep = cursor = len(prompt)
        while len(output) < maximum and output[-1] not in self.eos:
            room = maximum - len(output)
            self.inputs[0,0].fill_(output[-1])
            self.pos.copy_(self.keys[cursor:cursor+self.block][None])
            t0 = mark()
            self._run(self._propose)
            t1 = mark()
            self._run(self._shallow)
            self.history[:,cursor:cursor+self.block].copy_(self.raw)
            t2 = mark()
            packet = self._run(self._confidence).tolist()
            proposed = list(map(int,packet[:15]))
            light = list(map(int,packet[15:31]))
            scores = packet[31:]
            r = route(proposed,scores,room,self.eos,self.low,self.high)
            sent = proposed[:r.direct]
            lag, processed, extra, bonus = cursor-deep, 0, 0, None
            t3 = mark()
            if r.action == 'full':
                choices,processed = self._catch_up(deep,cursor)
                # The high-confidence prefix has already been accepted.
                # Only the outstanding suffix is subject to strict greedy verification.
                target = choices.tolist()[r.direct:r.count+1]
                d = decide(proposed[r.direct:r.count],target,room-r.direct,self.eos)
                sent.extend(d.tokens)
                extra,bonus = d.accepted,d.reason
            elif r.action in ('rewrite','light_bonus'):
                sent.append(light[r.direct])
            assert sent and len(sent) <= room
            cursor += len(sent)
            if processed:
                deep = cursor
            output.extend(sent)
            assert cursor == len(prompt)+len(output)-1 and deep <= cursor
            timings.append((t0,t1,t2,t3,mark()))
            trace.append(dict(action=r.action,proposed=r.count,direct=r.direct,extra=extra,
                              accepted=r.direct+extra,committed=len(sent),reason=bonus,
                              lag=lag,deep=processed,score=scores[r.direct] if r.direct<r.count else None))
        torch.cuda.synchronize(self.device)
        stop = time.perf_counter()
        stage_ms = {k:sum(t[i].elapsed_time(t[i+1]) for t in timings)
                    for i,k in enumerate(('draft','shallow','screen_and_context','deep_and_sync'))}
        return dict(tokens=output,rounds=trace,seconds=stop-start,prefill_seconds=ready-start,
                    stage_ms=stage_ms,kv_bytes=self.kv_bytes('cascade'),
                    history_bytes=self.history.nbytes)
