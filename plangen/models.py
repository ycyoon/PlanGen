from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from .interventions import apply_plan_change


def _safe_prob(count: int, total: int, vocab: int, alpha: float = 0.1) -> float:
    return (count + alpha) / (total + alpha * vocab)


@dataclass
class LocalWindowModel:
    vocab_size: int = 1
    counts: Counter[int] | None = None
    total: int = 0

    def fit(self, rows: list[dict]) -> "LocalWindowModel":
        counts: Counter[int] = Counter()
        vocab = 1
        for row in rows:
            counts.update(row["tokens"])
            vocab = max(vocab, int(row.get("vocab_size", 1)))
        self.vocab_size = vocab
        self.counts = counts
        self.total = sum(counts.values())
        return self

    def prob(self, token: int, prev: int | None = None, pos: int | None = None) -> float:
        counts = self.counts or Counter()
        return _safe_prob(counts[token], self.total, self.vocab_size)

    def nll(self, row: dict, **kwargs) -> float:
        vals = [-math.log(self.prob(t)) for t in row["tokens"]]
        return sum(vals) / max(1, len(vals))


@dataclass
class EqualParamLocalControl(LocalWindowModel):
    by_prev: dict[int, Counter[int]] | None = None
    total_by_prev: Counter[int] | None = None

    def fit(self, rows: list[dict]) -> "EqualParamLocalControl":
        super().fit(rows)
        by_prev: dict[int, Counter[int]] = defaultdict(Counter)
        totals: Counter[int] = Counter()
        for row in rows:
            prev = -1
            for tok in row["tokens"]:
                by_prev[prev][tok] += 1
                totals[prev] += 1
                prev = tok
        self.by_prev = dict(by_prev)
        self.total_by_prev = totals
        return self

    def prob(self, token: int, prev: int | None = None, pos: int | None = None) -> float:
        if prev is not None and self.by_prev and prev in self.by_prev:
            return _safe_prob(self.by_prev[prev][token], self.total_by_prev[prev], self.vocab_size, alpha=0.2)
        return super().prob(token)

    def nll(self, row: dict, **kwargs) -> float:
        vals: list[float] = []
        prev = -1
        for tok in row["tokens"]:
            vals.append(-math.log(self.prob(tok, prev=prev)))
            prev = tok
        return sum(vals) / max(1, len(vals))


@dataclass
class PlanGenModel:
    access_mode: str = "block_hidden"
    gate: float = 0.92
    vocab_size: int = 1
    local: LocalWindowModel | None = None
    state_counts: dict[int, Counter[int]] | None = None
    state_totals: Counter[int] | None = None

    def fit(self, rows: list[dict]) -> "PlanGenModel":
        self.local = LocalWindowModel().fit(rows)
        self.vocab_size = self.local.vocab_size
        counts: dict[int, Counter[int]] = defaultdict(Counter)
        totals: Counter[int] = Counter()
        for row in rows:
            block = int(row.get("block_size", 32))
            states = row.get("block_states", [])
            for pos, tok in enumerate(row["tokens"]):
                b = min(len(states) - 1, pos // block) if states else 0
                sid = int(states[b]) if states else 0
                if self.access_mode == "previous_block":
                    sid = int(states[max(0, b - 1)]) if states else 0
                counts[sid][tok] += 1
                totals[sid] += 1
        self.state_counts = dict(counts)
        self.state_totals = totals
        return self

    def _state_prob(self, sid: int | None, tok: int) -> float:
        if sid is None or self.state_counts is None or sid not in self.state_counts:
            return self.local.prob(tok) if self.local else 1.0 / self.vocab_size
        return _safe_prob(self.state_counts[sid][tok], self.state_totals[sid], self.vocab_size, alpha=0.05)

    def nll(self, row: dict, intervention: str | None = None, seed: int = 0, long_only: bool = False) -> float:
        assert self.local is not None
        block = int(row.get("block_size", 32))
        states = list(row.get("block_states", []))
        if intervention:
            states = apply_plan_change(states, intervention, seed=seed)
        long_positions = set()
        if long_only:
            for edge in row.get("dependency_edges", []):
                if edge.get("is_long_range"):
                    p = int(edge.get("use_token_index", 0))
                    long_positions.update(range(max(0, p - 3), min(len(row["tokens"]), p + 1)))
        vals: list[float] = []
        for pos, tok in enumerate(row["tokens"]):
            if long_only and pos not in long_positions:
                continue
            b = min(len(states) - 1, pos // block) if states else 0
            sid = states[b] if states else None
            if self.access_mode == "previous_block" and states:
                sid = states[max(0, b - 1)]
            lp = self.local.prob(tok)
            sp = self._state_prob(None if sid is None else int(sid), tok)
            prob = (1.0 - self.gate) * lp + self.gate * sp
            vals.append(-math.log(max(prob, 1e-12)))
        return sum(vals) / max(1, len(vals))

    def plan_bank(self, row: dict) -> list[int]:
        return list(row.get("block_states", []))
