import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, apply_rotary_pos_emb
from safetensors import safe_open


def causal_mask(valid, query_length):
    width = valid.shape[1]
    keys = torch.arange(width, device=valid.device)
    queries = keys[-query_length:]
    return (keys <= queries[:, None]) & valid[:, None, None, :]


class Bottleneck(nn.Module):
    def __init__(self, width, bottleneck, eps):
        super().__init__()
        self.norm = Qwen3RMSNorm(width, eps)
        self.down = nn.Linear(width, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden, **kwargs):
        return self.up(F.silu(self.down(self.norm(hidden))))


class SwiGLUFFN(nn.Module):
    def __init__(self, width, intermediate_size, eps):
        super().__init__()
        self.norm = Qwen3RMSNorm(width, eps)
        self.gate_up = nn.Linear(width, 2 * intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, width, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, hidden, **kwargs):
        gate, up = self.gate_up(self.norm(hidden)).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class CausalAttention(nn.Module):
    def __init__(self, width, bottleneck, heads, eps, *, rope_theta=None):
        super().__init__()
        if bottleneck % heads:
            raise ValueError("Adapter bottleneck must be divisible by heads")
        self.heads = heads
        self.norm = Qwen3RMSNorm(width, eps)
        self.qkv = nn.Linear(width, 3 * bottleneck, bias=False)
        self.out = nn.Linear(bottleneck, width, bias=False)
        nn.init.zeros_(self.out.weight)
        inv_freq = None
        if rope_theta is not None:
            head_dim = bottleneck // heads
            if head_dim % 2:
                raise ValueError("Rotary attention needs an even head dimension")
            inv_freq = rope_theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, hidden, mask=None, cache=None, index=0, position_ids=None):
        batch, length, _ = hidden.shape
        q, k, v = self.qkv(self.norm(hidden)).view(batch, length, 3, self.heads, -1).unbind(2)
        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
        if self.inv_freq is not None:
            phases = position_ids.float().unsqueeze(-1) * self.inv_freq
            phases = torch.cat((phases, phases), dim=-1)
            q, k = apply_rotary_pos_emb(q, k, phases.cos().to(q.dtype), phases.sin().to(q.dtype))
        if cache is not None:
            k, v = cache.update(k, v, index)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.out(context.transpose(1, 2).reshape(batch, length, -1))


class WindowKV:
    """Build differentiable Adapter history once, then branch at each cut."""
    def __init__(self):
        self.history = {}
        self.rows = None

    def update(self, keys, values, index):
        if self.rows is None:
            self.history[index] = (keys, values)
            return keys, values
        old_k, old_v = self.history[index]
        return (torch.cat((old_k.index_select(0, self.rows), keys), dim=2),
                torch.cat((old_v.index_select(0, self.rows), values), dim=2))


class Adapter(nn.Module):
    def __init__(self, config, width, eps, *, rope_theta=10000.0):
        super().__init__()
        kind, bottleneck = config["type"], config["bottleneck_dim"]
        self.residual = config["residual"]
        self.kind = kind
        self.output_norm = None
        compute_dtype = config.get("compute_dtype")
        self.compute_dtype = getattr(torch, compute_dtype) if compute_dtype else None
        if kind == "mlp":
            self.layers = nn.ModuleList([Bottleneck(width, bottleneck, eps)])
        elif kind == "cats":
            depth = config["num_layers"]
            if depth not in (1, 2) or not self.residual:
                raise ValueError("The CATS Adapter uses one or two residual blocks")
            attention_width = config.get("attention_width", width)
            if attention_width <= 0:
                raise ValueError("CATS attention width must be positive")
            ffn_width = config.get("ffn_intermediate_size")
            if ffn_width is not None and ffn_width <= 0:
                raise ValueError("CATS FFN intermediate size must be positive")
            layers = []
            for _ in range(depth):
                layers.append(CausalAttention(width, attention_width, config["heads"], eps, rope_theta=rope_theta))
                if ffn_width is not None:
                    layers.append(SwiGLUFFN(width, ffn_width, eps))
            self.layers = nn.ModuleList(layers)
            self.output_norm = Qwen3RMSNorm(width, eps)
        elif kind in {"attention", "transformer"}:
            depth = config["num_layers"]
            if depth not in (1, 2) or (kind == "attention" and depth != 1):
                raise ValueError("Attention uses one layer, Transformer uses one or two blocks")
            layers = []
            for _ in range(depth):
                layers.append(CausalAttention(width, bottleneck, config["heads"], eps))
                if kind == "transformer":
                    layers.append(Bottleneck(width, bottleneck, eps))
            self.layers = nn.ModuleList(layers)
        else:
            raise ValueError(f"Unsupported Adapter {kind}")

    def forward(self, hidden, attention_mask=None, cache=None, *, position_ids=None, return_raw=False,
                teacher_history=None, anchors=None):
        if teacher_history is not None:
            if cache is not None or self.kind != "transformer" or anchors is None:
                raise ValueError("Window training requires a Transformer Adapter and cuts")
            width = teacher_history.size(1)
            cache = WindowKV()
            # Right padding is always after valid history. Causal attention keeps
            # prefix states independent of later teacher tokens and padding.
            self.forward(teacher_history.float(), cache=cache)
            cache.rows = anchors // width
            cuts = anchors % width
            keys = torch.arange(width, device=hidden.device)
            local = torch.arange(hidden.size(1), device=hidden.device)
            prefix = (keys[None, :] < cuts[:, None])[:, None, :].expand(-1, len(local), -1)
            causal = (local[None, :] <= local[:, None]).expand(len(cuts), -1, -1)
            attention_mask = torch.cat((prefix, causal), dim=2)[:, None]
        mask = None
        if self.kind != "mlp" and attention_mask is not None:
            # A fixed-capacity cache may contain a rejected suffix past the query.
            mask = (attention_mask if attention_mask.ndim == 4
                    else causal_mask(attention_mask, hidden.shape[1]))
        if self.output_norm is not None and position_ids is None:
            length = hidden.shape[1]
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(1)[:, -length:] - 1).clamp_min_(0)
            else:
                offset = cache.get_seq_length() if cache is not None else 0
                position_ids = torch.arange(offset, offset + length, device=hidden.device)[None, :]
        index = 0
        with torch.autocast("cuda", dtype=self.compute_dtype,
                            enabled=hidden.is_cuda and self.compute_dtype is not None):
            for layer in self.layers:
                delta = layer(hidden, mask=mask, cache=cache, index=index, position_ids=position_ids)
                hidden = hidden + delta if self.residual else delta
                if isinstance(layer, CausalAttention):
                    index += 1
        output = self.output_norm(hidden) if self.output_norm is not None else hidden
        return (output, hidden) if return_raw else output

    def compute_stats(self, frozen, draft_frozen, context_length, width):
        from collections import Counter
        params = sum(p.numel() for p in self.parameters())
        projections = sum(p.numel() for p in self.parameters() if p.ndim == 2)
        dims = Counter(layer.out.in_features for layer in self.layers if isinstance(layer, CausalAttention))
        flops = 2 * projections + sum(count * 4 * dim * context_length for dim, count in dims.items())
        return dict(adapter_params=params, total_params=frozen + params,
                    draft_params=draft_frozen + params,
                    trainable_percent=100 * params / max(1, frozen + params),
                    adapter_flops_per_token=flops, flops_context=context_length,
                    hidden_size=width)


class Qwen:
    def __init__(self, model, exit_layer):
        self.target = model.eval().requires_grad_(False)
        self.body = model.model
        self.exit_layer = exit_layer
        if not 0 < exit_layer < len(self.body.layers):
            raise ValueError("exit_layer must lie inside the target")
        if set(model.config.layer_types) != {"full_attention"}:
            raise ValueError("The split path expects Qwen3 full causal attention only")

    @classmethod
    def load(cls, config, device, *, verification_device=None):
        if config["model"].get("draft_layer_ids") is not None:
            raise ValueError("Use Qwen3Split for non-contiguous draft layers")
        dtype = torch.float32 if verification_device is not None else getattr(torch, config["training"]["dtype"])
        model = Qwen3ForCausalLM.from_pretrained(
            config["model"]["target_model_path"], local_files_only=True,
            dtype=dtype, attn_implementation="sdpa",
        )
        qwen = cls(model, config["model"]["exit_layer"])
        if verification_device is None:
            model.to(device)
        else:
            qwen.place_split(device, verification_device)
        return qwen

    def place_split(self, shallow_device, deep_device):
        """Keep FP32 weights on two cards while retaining the stock Target entry point."""
        self.body.embed_tokens.to(shallow_device)
        self.body.rotary_emb.to(shallow_device)
        self.body.norm.to(shallow_device)
        self.target.lm_head.to(shallow_device)
        last = {}

        def move(tensor):
            identity = id(tensor)
            if identity not in last:
                last[identity] = (tensor, tensor.to(deep_device, non_blocking=True))
            return last[identity][1]

        def transfer(module, args, kwargs):
            if module is self.body.layers[self.exit_layer]:
                last.clear()
            for key in ("attention_mask", "position_ids"):
                if kwargs.get(key) is not None:
                    kwargs[key] = move(kwargs[key])
            if kwargs.get("position_embeddings") is not None:
                kwargs["position_embeddings"] = tuple(move(x) for x in kwargs["position_embeddings"])
            return (args[0].to(deep_device, non_blocking=True), *args[1:]), kwargs

        for i, layer in enumerate(self.body.layers):
            layer.to(shallow_device if i < self.exit_layer else deep_device)
            if i >= self.exit_layer:
                layer.register_forward_pre_hook(transfer, with_kwargs=True)
        self.body.norm.register_forward_pre_hook(
            lambda module, args: (args[0].to(shallow_device, non_blocking=True),)
        )

    @torch.no_grad()
    def teacher(self, ids, mask, positions, *, normalized=False):
        captured = {}

        def capture(name):
            def hook(module, inputs, output):
                captured[name] = output
            return hook

        early = self.body.layers[self.exit_layer - 1].register_forward_hook(capture("shallow"))
        final = self.body.layers[-1].register_forward_hook(capture("deep"))
        try:
            output = self.body(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False)
        finally:
            early.remove()
            final.remove()
        states = (captured["shallow"], captured["deep"])
        return (*states, output.last_hidden_state) if normalized else states

    def project_normalized(self, hidden):
        return self.target.lm_head(hidden)

    def project(self, hidden):
        return self.project_normalized(self.body.norm(hidden))

    def forward_layers(self, hidden, start, end, mask, positions, cache=None):
        rope = self.body.rotary_emb(hidden, positions)
        for index in range(start, end):
            hidden = self.body.layers[index](
                hidden, attention_mask=mask, position_ids=positions, past_key_values=cache,
                position_embeddings=rope, use_cache=cache is not None,
            )
        return hidden

    def shallow(self, ids, mask, positions, cache=None):
        return self.forward_layers(self.body.embed_tokens(ids), 0, self.exit_layer,
                                   mask, positions, cache)

    def deep(self, hidden, mask, positions, cache=None):
        return self.forward_layers(hidden, self.exit_layer, len(self.body.layers),
                                   mask, positions, cache)

    def stats(self, adapter, context_length):
        frozen = sum(p.numel() for p in self.target.parameters())
        unused = sum(p.numel() for i in range(self.exit_layer, len(self.body.layers))
                     for p in self.body.layers[i].parameters())
        return adapter.compute_stats(frozen, frozen - unused, context_length, self.target.config.hidden_size)


class Head:
    """Loads only the two frozen projection modules for offline distillation."""
    def __init__(self, config, device):
        import json
        from pathlib import Path

        source = Path(config["model"]["target_model_path"])
        self.config = AutoConfig.from_pretrained(source, local_files_only=True)
        dtype = getattr(torch, config["training"]["dtype"])
        self.norm = Qwen3RMSNorm(self.config.hidden_size, self.config.rms_norm_eps).to(device, dtype)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False,
                                 device="meta", dtype=dtype)
        files = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
        with torch.no_grad():
            for name, module in [("model.norm.weight", self.norm), ("lm_head.weight", self.lm_head)]:
                with safe_open(source / files[name], framework="pt", device="cpu") as shard:
                    module.weight = nn.Parameter(shard.get_tensor(name).to(device=device, dtype=dtype),
                                                 requires_grad=False)

    def project(self, hidden):
        return self.project_normalized(self.norm(hidden))

    def project_normalized(self, hidden):
        return self.lm_head(hidden)


def make_adapter(config, model_config, device):
    settings = config["adapter"]
    rope = getattr(model_config, "rope_parameters", None) or {}
    rope_theta = rope.get("rope_theta", getattr(model_config, "rope_theta", 10000.0))
    adapter = Adapter(settings, model_config.hidden_size, model_config.rms_norm_eps, rope_theta=rope_theta)
    limit = settings.get("max_trainable_params")
    count = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    if limit is not None and count > limit:
        raise ValueError(f"Adapter has {count:,} trainable parameters, above {limit:,}")
    return adapter.to(device)
