from __future__ import annotations

import random


def apply_plan_change(states: list[int], kind: str | None, seed: int = 0, p: float = 0.5, shift: int = 1, other: list[int] | None = None) -> list[int | None]:
    out: list[int | None] = list(states)
    rng = random.Random(seed)
    if kind in (None, "clean"):
        return out
    if kind == "swap":
        src = other if other is not None else list(reversed(states))
        return list(src[: len(states)])
    if kind == "scramble":
        rng.shuffle(out)
        return out
    if kind == "dropout":
        return [s if rng.random() >= p else None for s in out]
    if kind == "boundary_shift":
        if not out:
            return out
        shift = shift % len(out)
        return out[-shift:] + out[:-shift]
    raise ValueError(f"unknown plan change: {kind}")
