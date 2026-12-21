"""Earlier two-score model, with or without an auxiliary shared-vector score.
This sensitivity analysis selects a checkpoint under a timing budget. The
direct gain experiments in fit.py use a separate MSE selection rule.
"""

import json
import math

import numpy as np
import torch

from qa.core import RUN, read, save, sha
from qa.popqa.metrics import primary_score

from .compare import BUDGETS
from .data import ARCHS, SEEDS
from .prepare import A, inputs

FRACTIONS = [i / 40 for i in range(41)]


def model():
    return torch.nn.Sequential(
        torch.nn.Linear(394, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 5),
    )


def predict(weights, x, method):
    for i in [0, 2, 4]:
        x = x @ weights[f"{i}.weight"].T + weights[f"{i}.bias"]
        if i < 4:
            x = np.maximum(x, 0)
    return x[:, 0] if method == "direct_gain" else x[:, 0] - x[:, 1]


def allocation(scores, fraction):
    selected = np.zeros(len(scores), dtype=bool)
    selected[np.argsort(-scores, kind="stable")[: math.floor(fraction * len(scores))]] = True
    return selected


def candidate(scores, observed, fraction, overhead, budget):
    chosen = allocation(scores, fraction)
    costs = np.where(chosen, observed["doc_cost"], observed["closed_cost"]) + (
        overhead if 0 < fraction < 1 else 0
    )
    if costs.mean() > budget:
        return None
    return dict(
        fraction=fraction,
        f1=float(100 * np.where(chosen, observed["document"], observed["closed"]).mean()),
        seconds=float(costs.mean()),
    )


def best_fraction(scores, observed, overhead, budget):
    candidates = [
        c for f in FRACTIONS if (c := candidate(scores, observed, f, overhead, budget)) is not None
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda r: (-r["f1"], r["seconds"], r["fraction"]))


def observations(architecture, seed, role):
    phase = "confirmation" if role == "confirmation" else "development"
    rows = inputs(role)
    out = {}
    for arm in ["document", "closed"] + (["constant"] if phase == "development" else []):
        folder = A / "evaluations" / phase / f"{architecture}_{arm}_{seed}"
        c = read(folder / "COMPLETED.json")
        assert sha(folder / "PREDICTIONS.jsonl") == c["predictions_sha256"]
        records = [json.loads(line) for line in (folder / "PREDICTIONS.jsonl").read_text().splitlines()]
        lookup = {(r["index"], r["mode"]): r for r in records if r["role"] == role}
        modes = (
            ["normal", "zero", "donor"] if arm == "document" and phase == "development" else ["normal"]
        )
        assert len(lookup) == len(rows) * len(modes)
        for mode in modes:
            name = arm if mode == "normal" else mode
            selected = [lookup[r["index"], mode] for r in rows]
            values = [
                primary_score(pred["answer"], r["aliases"])["f1"] for pred, r in zip(selected, rows)
            ]
            assert all(abs(v - p["score"]["f1"]) < 1e-12 for v, p in zip(values, selected))
            out[name] = np.array(values)
            if mode == "normal" and arm in ["document", "closed"]:
                out["doc_cost" if arm == "document" else "closed_cost"] = np.array(
                    [
                        p["generation_seconds"]
                        + (p["document_encoding_seconds"] if arm == "document" else 0)
                        for p in selected
                    ]
                )
    return out


def run():
    torch.set_num_threads(2)
    base = RUN / "selection/inputs"
    f = np.load(A / "features/FEATURES.npz")
    roles = {
        r: np.flatnonzero(np.load(base / "features.npz")["roles"] == r)
        for r in ["router_train", "router_tune", "confirmation"]
    }
    tr, tu, te = roles.values()
    matrix = np.load(base / "features.npz")["features"]
    center = matrix[tr].mean(0)
    scale = matrix[tr].std(0)
    scale[scale < 1e-5] = 1
    matrix = (matrix - center) / scale
    x = torch.tensor(matrix[tr])
    tune_x = matrix[tu]
    tuning_cost = f["seconds"][tu - len(f["old"])]
    results = {}
    for architecture in ARCHS:
        data = np.load(base / (architecture + ".npz"))
        results[architecture] = {}
        for j, seed in enumerate(SEEDS):
            observed = {"router_tune": observations(architecture, seed, "router_tune")}
            y = torch.tensor(
                np.stack([data[a][j, tr] for a in ["document", "closed", "constant"]], 1),
                dtype=torch.float32,
            )
            budget = float(
                (
                    observed["router_tune"]["doc_cost"].mean()
                    + observed["router_tune"]["closed_cost"].mean()
                )
                / 2
            )
            selected = {}
            for method in ("direct_heads", "constant_aux"):
                best = None
                best_weights = None
                for lr in [0.001, 0.003]:
                    for decay in [0.001, 0.1]:
                        torch.manual_seed(seed + 2800)
                        net = model()
                        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
                        for epoch in range(1, 129):
                            opt.zero_grad(set_to_none=True)
                            pred = net(x)
                            loss = ((pred[:, :2] - y[:, :2]) ** 2).mean()
                            if method == "constant_aux":
                                loss = loss + ((pred[:, 2] - y[:, 2]) ** 2).mean()
                            assert torch.isfinite(loss)
                            loss.backward()
                            opt.step()
                            if epoch % 32:
                                continue
                            weights = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
                            c = best_fraction(
                                predict(weights, tune_x, method),
                                observed["router_tune"],
                                tuning_cost,
                                budget,
                            )
                            assert c is not None
                            c.update(lr=lr, decay=decay, epoch=epoch)

                            if best is None or (-c["f1"], c["seconds"], lr, decay, epoch) < (
                                -best["f1"],
                                best["seconds"],
                                best["lr"],
                                best["decay"],
                                best["epoch"],
                            ):
                                best, best_weights = c, weights

                scores = predict(best_weights, matrix[te], method)
                selected[method] = dict(tuning=best, f1={})
                order = np.argsort(-scores, kind="stable")
                for k in BUDGETS[architecture]:
                    chosen = np.zeros(len(te), dtype=bool)
                    chosen[order[:k]] = True
                    selected[method]["f1"][k] = float(
                        100 * np.where(chosen, data["document"][j, te], data["closed"][j, te]).mean()
                    )
            results[architecture][seed] = selected
    save(RUN / "selection/auxiliary.json", results)


if __name__ == "__main__":
    run()
