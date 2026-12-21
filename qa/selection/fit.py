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


def single_labels(base, arch, shards):
    path = base / "inputs/questions.jsonl"
    qs = list(lines(path))
    counts = np.zeros(len(qs), dtype=int)
    columns = ("unadapted", "short")
    stats = {name: np.full((len(qs), 3), np.nan) for name in columns}
    digests = []
    script = sha(Path(__file__).with_name("single.py"))
    for j in range(shards):
        d = base / "single" / f"{arch}_{j:02d}"
        info = read(d / "COMPLETED.json")
        assert (info["code"], info["arch"], info["batch_size"], info["shard"], info["shards"]) == (
            script,
            arch,
            1,
            j,
            shards,
        )
        assert info["source"] == sha(path) and info["rows"] == len(qs[j::shards])
        assert info["answers"] == sha(d / "answers.jsonl")
        digests.append(sha(d / "COMPLETED.json"))
        for i, r in zip(range(j, len(qs), shards), lines(d / "answers.jsonl"), strict=True):
            assert r["key"] == qs[i]["key"] and r["code"] == script
            counts[i] += 1
            for name in columns:
                row = r[name]
                res = primary_score(row["answer"], qs[i]["aliases"])
                assert row["score"] == res and len(row["tokens"]) <= 64
                stats[name][i] = [res["f1"], res["match"], len(row["tokens"])]
    assert (counts == 1).all() and all(np.isfinite(a).all() for a in stats.values())
    ref = read(base / "references.json")
    assert ref["data"] == sha(base / "references.npz") and ref["inputs"] == sha(
        base / "inputs/INPUTS.json"
    )
    y = np.load(base / "references.npz")[arch]
    return (
        stats,
        y,
        dict(receipts=digests, reference_sha256=sha(base / "references.json"), questions=len(qs)),
    )


def run(base, arch, shards, single=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for k, h in read(base / "inputs/INPUTS.json").items():
        assert sha(base / "inputs" / k) == h
    f = np.load(base / "inputs/features.npz")
    x = f["features"]
    train, tune, test = [
        f["roles"] == role for role in ["router_train", "router_tune", "confirmation"]
    ]
    assert tuple(int(z.sum()) for z in (train, tune, test)) == (6379, 600, 4000)
    assert list(f["keys"]) == [r["key"] for r in lines(base / "inputs/questions.jsonl")]
    center = x[train].mean(0)
    scale = x[train].std(0)
    scale[scale < 1e-5] = 1
    x = torch.tensor((x - center) / scale, dtype=torch.float32)
    data = np.load(base / "inputs" / (arch + ".npz"))
    if single:
        stats, doc_match, audit = single_labels(base, arch, shards)
        native = stats["unadapted"][:, 0]
    else:
        native, replays = unadapted(base, arch, shards)
        audit = dict(equal=sum(replays), total=len(replays))
    out = base / ("single_predictions" if single else "predictions") / arch
    out.mkdir(exist_ok=True, parents=True)
    results = {}
    selections = {}
    targets = {
        "unadapted": data["document"] - native,
        "closed": data["document"] - data["closed"],
        "constant": data["document"] - data["constant"],
    }
    if single:
        targets["short"] = data["document"] - stats["short"][:, 0]
        targets["match"] = doc_match - stats["unadapted"][:, 1]
        for label in stats:
            results[label + "_scores"] = stats[label][test]
        results["document_match"] = doc_match[:, test]
    for method, target in targets.items():
        rankings = []
        for j, seed in enumerate(SEEDS):
            y = torch.tensor(target[j], dtype=torch.float32)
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
            audit=audit,
            scores=sha(out / "scores.npz"),
            code=sha(Path(__file__)),
            torch=torch.__version__,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=ARCHS)
    p.add_argument("--shards", type=int)
    p.add_argument("--single", action="store_true")
    p.add_argument("--base", type=Path, default=RUN / "selection")
    a = p.parse_args()
    run(a.base, a.arch, a.shards or (32 if a.single else 1), a.single)
