import math

from qa.core import ROOT, RUN, read, save, sha

OUT = RUN / "qasper"
ARMS = ("remote", "question", "constant")
SEEDS = tuple(range(501, 511))
CELLS = {"lr1e-5": 1e-5, "lr5e-5": 5e-5, "lr2e-4": 2e-4}
SHARDS = 4


def jobs():
    j = {f"cache--{s}": dict(stage="cache", shard=s, seed=491) for s in range(SHARDS)}
    j["preflight--reference"] = dict(stage="preflight", arm="reference", seed=491)
    j["preflight--released"] = dict(stage="preflight", arm="released", seed=491)
    for arm in ARMS:
        for cell, lr in CELLS.items():
            j[f"screen--{arm}--{cell}"] = dict(
                stage="screen", arm=arm, cell=cell, lr=lr, seed=491, updates=128
            )
        for seed in SEEDS:
            j[f"confirm--{arm}--{seed}"] = dict(stage="confirm", arm=arm, seed=seed, updates=512)
    j["reference--test"] = dict(stage="reference", arm="reference", seed=491)
    return j


def verify():
    for rel, h in read(OUT / "SOURCE_MANIFEST.json")["files"].items():
        assert sha(ROOT / rel) == h, ("Frozen source changed", rel)
    return sha(OUT / "SOURCE_MANIFEST.json")


def verify_inputs():
    for rel, h in read(OUT / "INPUTS.json")["files"].items():
        assert sha(ROOT / rel) == h, ("Input changed", rel)
    return sha(OUT / "INPUTS.json")


def ready(name, done):
    j = jobs()[name]
    if j["stage"] == "cache" or name == "preflight--reference":
        return True
    if not all(f"cache--{s}" in done for s in range(SHARDS)):
        return False
    if j["stage"] == "preflight":
        return True
    if (
        not (OUT / "PREFLIGHT_DECISION.json").exists()
        or not read(OUT / "PREFLIGHT_DECISION.json")["continue"]
    ):
        return False
    return j["stage"] == "screen" or (OUT / "SELECTION.json").exists()


def select():
    pre = [OUT / "jobs" / f"preflight--{a}" / "COMPLETED.json" for a in ("reference", "released")]
    if all(p.exists() for p in pre):
        r = read(pre[0])
        s = read(pre[1])
        full = r["summaries"]["full"]["f1"]
        closed = r["summaries"]["closed"]["f1"]
        # Development-only solvability gate; no required sign for compressed memory.
        body = dict(
            rule="Full text development F1 >= 20 and >= closed-book F1 + 5; no remote/constant utility gate",
            full_f1=full,
            closed_f1=closed,
            released_remote_f1=s["summaries"]["intact"]["f1"],
            **{"continue": full >= 20 and full - closed >= 5},
            receipts={p.parent.name: sha(p) for p in pre},
            test_used=False,
        )
        p = OUT / "PREFLIGHT_DECISION.json"
        if p.exists():
            assert read(p) == body
        else:
            save(p, body)
    screens = {n: j for n, j in jobs().items() if j["stage"] == "screen"}
    if not all((OUT / "jobs" / n / "COMPLETED.json").exists() for n in screens):
        return
    records = {n: read(OUT / "jobs" / n / "COMPLETED.json") for n in screens}
    selected = {}
    for arm in ARMS:
        _, lr, _, name = min(
            (records[n]["selected"]["nll"], j["lr"], records[n]["selected"]["step"], n)
            for n, j in screens.items()
            if j["arm"] == arm
        )
        selected[arm] = dict(lr=lr, screen=name, selected=records[name]["selected"])
    body = dict(
        selected=selected,
        rule="Independent arm minimum canonical-answer development NLL; ties lower LR then earlier checkpoint",
        test_used=False,
        receipts={n: sha(OUT / "jobs" / n / "COMPLETED.json") for n in screens},
    )
    p = OUT / "SELECTION.json"
    if p.exists():
        assert read(p) == body
    else:
        save(p, body)


def rate(lr, step, budget):
    return lr * (
        (step + 1) / 8
        if step < 8
        else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - 8) / (budget - 8)))
    )
