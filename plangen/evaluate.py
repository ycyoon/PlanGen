from __future__ import annotations

from statistics import mean

from .models import EqualParamLocalControl, LocalWindowModel, PlanGenModel


def mean_nll(model, rows: list[dict], **kwargs) -> float:
    return mean(model.nll(row, **kwargs) for row in rows) if rows else 0.0


def train_models(train_rows: list[dict], plan_mode: str) -> dict[str, object]:
    local = LocalWindowModel().fit(train_rows)
    control = EqualParamLocalControl().fit(train_rows)
    plan = PlanGenModel(access_mode=plan_mode).fit(train_rows)
    return {"local_window": local, "equal_param_local": control, "plangen": plan}


def evaluate_suite(train_rows: list[dict], test_rows: list[dict], plan_mode: str, seed: int) -> dict:
    models = train_models(train_rows, plan_mode)
    local = models["local_window"]
    control = models["equal_param_local"]
    plan = models["plangen"]
    local_nll = mean_nll(local, test_rows)
    control_nll = mean_nll(control, test_rows)
    plan_nll = mean_nll(plan, test_rows)
    out = {
        "plan_mode": plan_mode,
        "nll": {
            "local_window": local_nll,
            "equal_param_local": control_nll,
            "plangen": plan_nll,
            "local_minus_plangen": local_nll - plan_nll,
            "equal_param_minus_plangen": control_nll - plan_nll,
            "relative_reduction_vs_local": (local_nll - plan_nll) / max(1e-12, local_nll),
        },
        "interventions": {},
    }
    for kind in ["swap", "scramble", "dropout", "boundary_shift"]:
        changed = mean_nll(plan, test_rows, intervention=kind, seed=seed)
        out["interventions"][kind] = {"changed_minus_clean": changed - plan_nll, "changed_nll": changed}
    if any(row.get("dependency_edges") for row in test_rows):
        local_lr = mean_nll(local, test_rows)
        control_lr = mean_nll(control, test_rows)
        plan_lr = mean_nll(plan, test_rows, long_only=True)
        out["long_range"] = {
            "local_window_nll": local_lr,
            "equal_param_local_nll": control_lr,
            "plangen_nll": plan_lr,
            "local_minus_plangen": local_lr - plan_lr,
            "equal_param_minus_plangen": control_lr - plan_lr,
        }
        for kind in ["swap", "scramble", "dropout", "boundary_shift"]:
            changed_lr = mean_nll(plan, test_rows, intervention=kind, seed=seed, long_only=True)
            out["interventions"][kind]["long_changed_minus_clean"] = changed_lr - plan_lr
    return out
