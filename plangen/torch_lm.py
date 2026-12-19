from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F


def build_attention_mask(seq_len: int, device: torch.device, attention_mode: str = "full_causal", local_window_size: int = 128) -> torch.Tensor:
    i = torch.arange(seq_len, device=device).unsqueeze(1)
    j = torch.arange(seq_len, device=device).unsqueeze(0)
    future = j > i
    if attention_mode == "full_causal":
        return future
    if attention_mode == "local_window":
        too_old = (i - j) > int(local_window_size)
        return future | too_old
    raise ValueError(f"unknown attention_mode: {attention_mode}")


class LocalAuxiliaryAdapter(nn.Module):
    def __init__(self, hidden_dim: int, bottleneck: int | None = None):
        super().__init__()
        bottleneck = int(bottleneck or hidden_dim)
        self.net = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, bottleneck), nn.GELU(), nn.Linear(bottleneck, hidden_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.net(h)


class LocalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        hidden_dim: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        max_seq_len: int = 1024,
        dropout: float = 0.1,
        attention_mode: str = "full_causal",
        local_window_size: int = 128,
        parameter_matched_local: bool = False,
        local_extra_params_target: int | str | None = None,
        **_: object,
    ):
        super().__init__()
        attention_mode = "local_window" if attention_mode == "local_window" else "full_causal"
        adapter_bottleneck = hidden_dim
        if parameter_matched_local and isinstance(local_extra_params_target, int) and local_extra_params_target > 0:
            adapter_bottleneck = max(1, int(local_extra_params_target) // max(1, 2 * hidden_dim))
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            attention_mode=attention_mode,
            local_window_size=int(local_window_size),
            parameter_matched_local=bool(parameter_matched_local),
        )
        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.local_adapter = LocalAuxiliaryAdapter(hidden_dim, adapter_bottleneck) if parameter_matched_local else None
        self.ln_f = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return build_attention_mask(seq_len, device, self.config.attention_mode, self.config.local_window_size)

    def hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        h = self.token_emb(input_ids) + self.pos_emb(pos)
        h = self.blocks(h, mask=self.causal_mask(seq_len, input_ids.device))
        if self.local_adapter is not None:
            h = self.local_adapter(h)
        return self.ln_f(h)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_: object):
        h = self.hidden_states(input_ids)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits, hidden_states=h)


class PlanEncoder(nn.Module):
    def __init__(self, hidden_dim: int, plan_dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, plan_dim))

    def forward(self, block_tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(block_tokens.mean(dim=-2))


def _pad_to_blocks(x: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int]:
    bsz, seq_len, hidden = x.shape
    n_blocks = (seq_len + block_size - 1) // block_size
    padded_len = n_blocks * block_size
    if padded_len != seq_len:
        x = torch.cat([x, x.new_zeros(bsz, padded_len - seq_len, hidden)], dim=1)
    return x.view(bsz, n_blocks, block_size, hidden), n_blocks


def build_plan_source(hidden_states: torch.Tensor, block_size: int, mode: str) -> torch.Tensor:
    blocks, n_blocks = _pad_to_blocks(hidden_states, int(block_size))
    if mode == "block_hidden_upper":
        return blocks
    if mode == "prev_block":
        out = torch.zeros_like(blocks)
        if n_blocks > 1:
            out[:, 1:] = blocks[:, :-1]
        return out
    if mode == "prefix_online":
        bsz, seq_len, hidden = hidden_states.shape
        csum = hidden_states.cumsum(dim=1)
        starts = torch.arange(n_blocks, device=hidden_states.device) * int(block_size)
        prefix = hidden_states.new_zeros(bsz, n_blocks, hidden)
        valid = starts > 0
        if valid.any():
            prev_idx = (starts[valid] - 1).clamp(max=seq_len - 1)
            denom = starts[valid].to(hidden_states.dtype).view(1, -1, 1).clamp_min(1)
            prefix[:, valid] = csum[:, prev_idx] / denom
        return prefix.unsqueeze(2).expand(-1, -1, int(block_size), -1).contiguous()
    raise ValueError(f"unknown plan encoder mode: {mode}")


def prefix_source(hidden_states: torch.Tensor) -> torch.Tensor:
    denom = torch.arange(1, hidden_states.size(1) + 1, device=hidden_states.device, dtype=hidden_states.dtype)
    return hidden_states.cumsum(dim=1) / denom.view(1, -1, 1)


def apply_bank_change(plan_bank: torch.Tensor, spec: dict) -> torch.Tensor:
    kind = spec.get("type", "none")
    params = spec.get("params", {})
    seed = spec.get("seed")
    if kind in (None, "none"):
        return plan_bank
    if kind == "swap":
        other = params.get("other_plan_bank")
        if other is None:
            other = torch.flip(plan_bank, dims=[0])
        start, end = params.get("idx_range", [0, plan_bank.size(1)])
        out = plan_bank.clone()
        out[:, start:end] = other[:, start:end].to(out.device)
        return out
    if kind == "scramble":
        gen = torch.Generator(device=plan_bank.device)
        if seed is not None:
            gen.manual_seed(int(seed))
        perm = torch.randperm(plan_bank.size(1), generator=gen, device=plan_bank.device)
        return plan_bank[:, perm]
    if kind == "dropout":
        prob = float(params.get("p", 0.5))
        gen = torch.Generator(device=plan_bank.device)
        if seed is not None:
            gen.manual_seed(int(seed))
        keep = (torch.rand(plan_bank.shape[:-1], generator=gen, device=plan_bank.device) >= prob).to(plan_bank.dtype)
        return plan_bank * keep.unsqueeze(-1)
    if kind == "boundary_shift":
        delta = int(params.get("delta_blocks", 1))
        return torch.roll(plan_bank, shifts=delta, dims=1)
    raise ValueError(f"unknown change type: {kind}")


class PlanBankLM(LocalLM):
    def __init__(
        self,
        plan_dim: int = 128,
        block_size: int = 32,
        plan_fusion: str = "gated",
        plan_encoder_mode: str = "block_hidden_upper",
        bos_plan: str = "learned",
        detach_plan_encoder: bool = False,
        plan_delay_blocks: int = 1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.plan_dim = plan_dim
        self.block_size = block_size
        self.plan_fusion = plan_fusion
        self.plan_encoder_mode = plan_encoder_mode
        self.bos_plan_mode = bos_plan
        self.detach_plan_encoder = bool(detach_plan_encoder)
        self.plan_delay_blocks = int(plan_delay_blocks)
        hidden_dim = self.config.hidden_dim
        self.plan_encoder = PlanEncoder(hidden_dim, plan_dim)
        self.bos_plan = nn.Parameter(torch.zeros(plan_dim)) if bos_plan == "learned" else None
        self.plan_to_hidden = nn.Linear(plan_dim, hidden_dim)
        self.plan_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, self.config.n_heads, batch_first=True)

    def _apply_plan_delay(self, block_tokens: torch.Tensor) -> torch.Tensor:
        if self.plan_encoder_mode != "prev_block" or self.plan_delay_blocks == 1:
            return block_tokens
        delay = max(0, self.plan_delay_blocks)
        out = torch.zeros_like(block_tokens)
        if delay == 0:
            return block_tokens
        if block_tokens.size(1) > delay:
            out[:, delay:] = block_tokens[:, :-delay]
        return out

    def _encode_plan_bank(self, h: torch.Tensor) -> torch.Tensor:
        source_h = h.detach() if self.detach_plan_encoder else h
        block_tokens = build_plan_source(source_h, self.block_size, self.plan_encoder_mode)
        block_tokens = self._apply_plan_delay(block_tokens)
        plans = self.plan_encoder(block_tokens)
        if self.detach_plan_encoder:
            plans = plans.detach()
        if self.plan_encoder_mode == "prev_block" and self.bos_plan is not None and plans.size(1) > 0:
            plans = plans.clone()
            plans[:, 0] = self.bos_plan.to(plans.dtype)
        return plans

    def _encode_prefix_per_token(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        source_h = h.detach() if self.detach_plan_encoder else h
        plans_tok = self.plan_encoder.proj(prefix_source(source_h))
        if self.detach_plan_encoder:
            plans_tok = plans_tok.detach()
        idx = torch.arange(0, h.size(1), self.block_size, device=h.device)
        plan_bank = plans_tok[:, idx]
        if self.bos_plan is not None and plan_bank.size(1) > 0:
            plan_bank = plan_bank.clone()
            plan_bank[:, 0] = self.bos_plan.to(plan_bank.dtype)
            plans_tok = plans_tok.clone()
            plans_tok[:, 0] = self.bos_plan.to(plans_tok.dtype)
        return plans_tok, plan_bank

    def _plan_per_token(self, plan_bank: torch.Tensor, seq_len: int) -> torch.Tensor:
        idx = torch.arange(seq_len, device=plan_bank.device).div(self.block_size, rounding_mode="floor")
        idx = idx.clamp(max=plan_bank.size(1) - 1)
        return self.plan_to_hidden(plan_bank[:, idx])

    def forward(self, input_ids, plan_bank=None, labels=None, intervention=None):
        h = self.hidden_states(input_ids)
        if plan_bank is None and self.plan_encoder_mode == "prefix_online":
            plan_token_bank, plan_bank = self._encode_prefix_per_token(h)
            if intervention is not None:
                plan_bank = apply_bank_change(plan_bank, intervention)
                p = self._plan_per_token(plan_bank, input_ids.size(1))
            else:
                p = self.plan_to_hidden(plan_token_bank)
        else:
            if plan_bank is None:
                plan_bank = self._encode_plan_bank(h)
            if intervention is not None:
                plan_bank = apply_bank_change(plan_bank, intervention)
            p = self._plan_per_token(plan_bank, input_ids.size(1))
        if self.plan_fusion == "cross_attn":
            memory = self.plan_to_hidden(plan_bank)
            p, _ = self.cross_attn(h, memory, memory, need_weights=False)
            fused = h + p
        else:
            gate = torch.sigmoid(self.plan_gate(torch.cat([h, p], dim=-1)))
            fused = h + gate * p
        logits = self.lm_head(self.ln_f(fused))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(loss=loss, logits=logits, hidden_states=fused, plan_bank=plan_bank)
