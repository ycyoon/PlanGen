"""Fit paired gain regressors. Keep the test outcomes out of model selection."""

import argparse
from pathlib import Path

import numpy as np
import torch

from qa.core import RUN, lines, read, save, sha
from qa.popqa.metrics import primary_score

from .data import ARCHS, SEEDS


def unadapted(base, arch, shards):
    source = base / "inputs/questions.jsonl"
    questions = list(lines(source))
    assert len(set(r["key"] for r in questions)) == len(questions)
    scores = {}
    audit = []
    for j in range(shards):
        folder = base / "jobs" / f"{arch}_{j}"
        r = read(folder / "COMPLETED.json")
        assert (r["arch"], r["shard"], r["shards"]) == (arch, j, shards)
        assert r["source"] == sha(source) and r["answers"] == sha(folder / "answers.jsonl")
        assert r["rows"] == len(questions[j::shards])
        audit.extend(v["equal"] for v in r["audit"].values())
        expected = {r["key"]: r for r in questions[j::shards]}
        for row in lines(folder / "answers.jsonl"):
            q = expected.pop(row["key"])
            assert row["score"] == primary_score(row["answer"], q["aliases"])
            scores[row["key"]] = row["score"]["f1"]
        assert not expected
    return np.array([scores[r["key"]] for r in questions]), audit


def fit(train_x, train_y, tune_x, tune_y, test_x, seed):
    loss_fn = torch.nn.MSELoss()
    trials = []
    best = None
    for lr in (0.001, 0.003):
        for decay in (0.001, 0.1):
            torch.manual_seed(seed + 2800)
            net = torch.nn.Sequential(
                torch.nn.Linear(394, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 32),
                torch.nn.ReLU(),
                torch.nn.Linear(32, 5),
            )
            # Reuse the first output of the original direct-gain network.
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
            for epoch in range(1, 129):
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(train_x)[:, 0], train_y)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                if epoch % 32:
                    continue
                with torch.no_grad():
                    mse = float(loss_fn(net(tune_x)[:, 0], tune_y))
                trials.append([mse, lr, decay, epoch])
                if best is None or trials[-1] < best:
                    best = trials[-1]
                    weights = {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}
    net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    with torch.no_grad():
        pred = net(test_x)[:, 0].numpy().copy()
    return pred, weights, dict(selected=best, trials=trials)


def run(base, arch, shards):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for k, h in read(base / "inputs/INPUTS.json").items():
        assert sha(base / "inputs" / k) == h
    f = np.load(base / "inputs/features.npz")
    x = f["features"]
    train, tune, test = [f["roles"] == role for role in ["router_train", "router_tune", "confirmation"]]
    assert tuple(int(z.sum()) for z in (train, tune, test)) == (6379, 600, 4000)
    assert list(f["keys"]) == [r["key"] for r in lines(base / "inputs/questions.jsonl")]
    center = x[train].mean(0)
    scale = x[train].std(0)
    scale[scale < 1e-5] = 1
    x = torch.tensor((x - center) / scale, dtype=torch.float32)
    data = np.load(base / "inputs" / (arch + ".npz"))
    native, audit = unadapted(base, arch, shards)
    out = base / "predictions" / arch
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    selections = {}
    for method in ("unadapted", "closed", "constant"):
        rankings = []
        for j, seed in enumerate(SEEDS):
            ref = native if method == "unadapted" else data[method][j]
            y = torch.tensor(data["document"][j] - ref, dtype=torch.float32)
            assert torch.isfinite(y[train | tune]).all()
            pred, params, choice = fit(x[train], y[train], x[tune], y[tune], x[test], seed)
            rankings.append(pred)
            selections[f"{method}_{seed}"] = choice
            np.savez(out / f"{method}_{seed}.npz", center=center, scale=scale, **params)
            print(arch, method, seed, choice["selected"], flush=True)
        results[method] = np.stack(rankings)
    np.savez(out / "scores.npz", **results, native_f1=native[test], keys=f["keys"][test])
    save(
        out / "SELECTION.json",
        dict(
            choices=selections,
            audit=dict(equal=sum(audit), total=len(audit)),
            scores=sha(out / "scores.npz"),
            code=sha(Path(__file__)),
            torch=torch.__version__,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=ARCHS)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--base", type=Path, default=RUN / "selection")
    a = p.parse_args()
    run(a.base, a.arch, a.shards)
