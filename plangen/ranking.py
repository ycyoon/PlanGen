from __future__ import annotations

from statistics import mean

from .models import LocalWindowModel, PlanGenModel


def gold_at_one(local: LocalWindowModel, plan: PlanGenModel, rows: list[dict], k: int = 4) -> dict:
    local_hits: list[float] = []
    plan_hits: list[float] = []
    for row in rows:
        states = row.get("block_states", [])
        if not states:
            continue
        gold_state = int(states[len(states) // 2])
        candidates = [gold_state] + [((gold_state + i + 1) % max(2, max(states) + 1)) for i in range(k - 1)]
        scores_local = []
        scores_plan = []
        fake = dict(row)
        for cand in candidates:
            fake["block_states"] = [cand for _ in states]
            scores_local.append(local.nll(fake))
            scores_plan.append(plan.nll(fake))
        local_hits.append(1.0 if scores_local.index(min(scores_local)) == 0 else 0.0)
        plan_hits.append(1.0 if scores_plan.index(min(scores_plan)) == 0 else 0.0)
    return {"gold_at_1_local": mean(local_hits) if local_hits else 0.0, "gold_at_1_plangen": mean(plan_hits) if plan_hits else 0.0}
