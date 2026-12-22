"""Two-stage training pipeline for the shared Qwen3/DFlash model."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from qwen_adapter.dflash_kernels import fused_head_gradient
import random
import torch

from qwen_adapter.dflash_training import (
    block_labels, extract_prefix_features, head_gradient, sample_anchors, weighted_ce
)


def prepare_batch(row, indices, seed, count):
    """Build anchors and check bounds on CPU, without device synchronization."""
    for sample in indices:
        values, first = row(sample)
        pairs = sample_anchors(first, len(values)-15, count, random.Random(seed+sample))
        anchors, freq = torch.tensor(pairs).unbind(1)
        ids = torch.tensor([values])
        yield ids, anchors, freq, block_labels(ids, anchors)


def prepared_batches(row, groups, seed, count, ahead=2, device=None):
    """Bounded FIFO. Decode and sample on a worker, optionally stage on a copy stream."""
    if ahead < 0:
        raise ValueError("Negative prefetch depth")
    if not ahead:
        for indices in groups:
            yield list(prepare_batch(row, indices, seed, count))
        return
    stream = torch.cuda.Stream(device=device) if device is not None else None

    def load(indices):
        batch = list(prepare_batch(row, indices, seed, count))
        if stream is None:
            return batch
        with torch.cuda.device(device), torch.cuda.stream(stream):
            gpu = [t.pin_memory().to(device, non_blocking=True) for example in batch for t in example]
            return stream.record_event(), gpu

    groups = iter(groups)
    with ThreadPoolExecutor(1, thread_name_prefix='dflash-input') as pool:
        pending = deque()
        for _ in range(ahead):
            indices = next(groups, None)
            if indices is not None:
                pending.append(pool.submit(load, indices))
        while pending:
            result = pending.popleft().result()
            indices = next(groups, None)
            if indices is not None:
                pending.append(pool.submit(load, indices))
            if stream is None:
                yield result
            else:
                ready = Transfer.get(result)
                yield [tuple(ready[i:i+4]) for i in range(0,len(ready),4)]


def batch_depth(batch):
    return 1 if max(ex[0].numel() for ex in batch) > 1536 else 2


def serial_step(model, qwen, batch, cfg):
    """Original one-sequence-at-a-time schedule for controlled comparisons."""
    device = model.norm.weight.device
    teacher = qwen.target.device
    metrics = torch.zeros(3, device=teacher)
    def embed(x):
        return qwen.target.embed_input_ids(x.to(teacher))
    loss = cfg['loss']
    count = loss['anchors_per_sequence']
    for ids, anchors, freq, labels in batch:
        ids = ids.to(teacher)
        features = extract_prefix_features(qwen, ids, model.target_layer_ids).to(device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h = model(features, ids.to(device), anchors.to(device), embed)
        metrics += weighted_ce(h, qwen.target.lm_head.weight, labels, freq,
                               loss['position_decay_gamma'], count*len(batch),
                               cfg['training']['logit_chunk'])
    return metrics


class Transfer:
    """Use separate copy streams. The receiver only waits when consuming the result."""
    def __init__(self, source, destination):
        self.sender = torch.cuda.Stream(device=source)
        self.receiver = torch.cuda.Stream(device=destination)

    def send(self, *tensors):
        self.sender.wait_stream(torch.cuda.current_stream(self.sender.device))
        with torch.cuda.stream(self.sender), torch.cuda.stream(self.receiver):
            copied = []
            for x in tensors:
                x.record_stream(self.sender)
                copied.append(x.detach().to(self.receiver.device, non_blocking=True))
            return self.receiver.record_event(), copied

    @staticmethod
    def get(message):
        event, values = message
        stream = torch.cuda.current_stream(event.device)
        stream.wait_event(event)
        for x in values:
            x.record_stream(stream)
        return values


@dataclass
class Work:
    first: tuple
    leaves: tuple
    hidden: torch.Tensor
    output: tuple
    labels: torch.Tensor
    counts: torch.Tensor


class Pipeline:
    """Use the teacher GPU for the context projection, block 0 and CE.

    Two examples at a time are in flight. Keep both backward graphs independent
    and send gradients of both the residual and the shared context across cards.
    """
    def __init__(self, model, qwen, cfg):
        self.model = model
        self.qwen = qwen
        self.teacher = qwen.target.device
        self.draft = model.norm.weight.device
        self.to_head = Transfer(self.draft, self.teacher)
        self.to_body = Transfer(self.teacher, self.draft)
        self.count = cfg['loss']['anchors_per_sequence']
        self.gamma = cfg['loss']['position_decay_gamma']
        self.chunk = cfg['training']['logit_chunk']
        self.fused_chunk = 0
        if self.count > cfg['training']['anchor_chunk']:
            raise ValueError("Training pipeline needs all anchors of a sequence to fit in one chunk")
        # Move before optimizer construction to keep both moments colocated.
        for module in (model.fc, model.hidden_norm, model.layers[0]):
            module.to(self.teacher)

    def configure(self, flex=False, compile_ops=False, fused_chunk=0):
        self.model.set_kernels(flex, compile_ops)
        self.fused_chunk = fused_chunk

    def forward(self, example):
        model = self.model
        ids, anchors, freq, labels = (t if t.is_cuda else t.pin_memory().to(self.teacher, non_blocking=True)
                                      for t in example)
        features = extract_prefix_features(self.qwen, ids, model.target_layer_ids)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            x, context = model.inputs(features, ids, anchors, self.qwen.target.embed_input_ids)
            first = (model.blocks(x, context, anchors, 0, 1), context)
            x1, ctx1, a1 = Transfer.get(self.to_body.send(*first, anchors))
            leaves = x1.requires_grad_(), ctx1.requires_grad_()
            h = model.output(model.blocks(*leaves, a1, 1, len(model.layers)))
        return Work(first, leaves, h, self.to_head.send(h), labels, freq)

    def backward(self, work, total):
        output, = Transfer.get(work.output)
        loss_grad = fused_head_gradient if self.fused_chunk else head_gradient
        gradient, metrics = loss_grad(output, self.qwen.target.lm_head.weight, work.labels,
                                      work.counts, self.gamma, total, self.fused_chunk or self.chunk)
        grad, = Transfer.get(self.to_body.send(gradient))
        work.hidden.backward(grad)
        return metrics, self.to_head.send(*(t.grad for t in work.leaves))

    def step(self, batch, depth=2):
        total = self.count * len(batch)
        metrics = torch.zeros(3, device=self.teacher)
        for start in range(0, len(batch), depth):
            # Stage 0 of example B overlaps stage 1 of A. On the way back
            # the LM head for B overlaps the last four blocks' backward on A.
            pair = [self.forward(example) for example in batch[start:start+depth]]
            returns = []
            for work in pair:
                stats, message = self.backward(work, total)
                metrics += stats
                returns.append(message)
            for work, message in zip(pair, returns, strict=True):
                torch.autograd.backward(work.first, Transfer.get(message))
            del pair, returns, work, message
        return metrics
