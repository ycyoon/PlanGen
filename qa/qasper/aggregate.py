"""Reconstruct raw scores, fit provenance and a crossed-seed/paper family."""

import argparse
import hashlib
import json
import math

import numpy as np

from qa.core import now, read, save, sha

from .common import ARMS, OUT, SEEDS, SHARDS, jobs, rate, select, verify, verify_inputs


def records(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def bootstrap(a, groups, check=False, draws=50000):
    a = np.asarray(a, dtype=float)
    ns, ni, ne = a.shape
    labels = sorted(set(groups))
    lookup = {x: i for i, x in enumerate(labels)}
    sums = np.zeros((ns, len(labels), ne))
    counts = np.zeros(len(labels))
    for i, g in enumerate(groups):
        sums[:, lookup[g]] += a[:, i]
        counts[lookup[g]] += 1
    rng = np.random.default_rng(202610115)
    means = []
    for start in range(0, draws, 100):
        n = min(100, draws - start)
        ss = rng.integers(ns, size=(n, ns))
        dd = rng.integers(len(labels), size=(n, len(labels)))
        if check:
            s = sums[ss].sum(1)
            num = s[np.arange(n)[:, None], dd].sum(1)
            den = ns * counts[dd].sum(1)
        else:
            sw = np.array([np.bincount(x, minlength=ns) for x in ss])
            dw = np.array([np.bincount(x, minlength=len(labels)) for x in dd])
            num = (np.einsum("bs,sdj->bdj", sw, sums) * dw[:, :, None]).sum(1)
            den = ns * (dw * counts).sum(1)
        means.append(num / den[:, None])
    b = np.concatenate(means)
    point = a.mean((0, 1))
    se = b.std(0, ddof=1)
    active = se > 1e-12
    q = (
        float(np.quantile(np.max(np.abs((b[:, active] - point[active]) / se[active]), axis=1), 0.95))
        if active.any()
        else 0.0
    )
    return point, np.column_stack((point - q * se, point + q * se)), q


def receipt(name):
    d = OUT / "jobs" / name
    r = read(d / "COMPLETED.json")
    assert (
        r["job"] == jobs()[name]
        and r["source_sha256"] == sha(OUT / "SOURCE_MANIFEST.json")
        and r["inputs_sha256"] == sha(OUT / "INPUTS.json")
    )
    for c, h in r.get("raw_sha256", {}).items():
        assert sha(d / f"{c}.jsonl") == h
    if r["job"]["stage"] == "cache":
        assert r["cache_sha256"] == sha(d / "encoder.safetensors") and r["index_sha256"] == sha(
            d / "INDEX.json"
        )
    return r


def integrity():
    import torch
    from safetensors.torch import load_file

    from .experiment import cache_load, rows

    verify()
    verify_inputs()
    select()
    initials = []
    train = rows("train")
    dev = rows("dev")[:128]
    cached, prov = cache_load()
    for name, j in jobs().items():
        r = receipt(name)
        d = OUT / "jobs" / name
        if j["stage"] not in ("screen", "confirm"):
            continue
        cfg = read(d / "CONFIG.json")
        assert (
            cfg["job"] == j and cfg["batch"] == 16 and cfg["wd"] == 0 and cfg["updates"] == j["updates"]
        )
        assert cfg["train_only_mean_sha256"] == prov["train_only_mean_sha256"]
        assert sha(d / "INITIAL.json") == r["initial_sha256"]
        initials.append(read(d / "INITIAL.json")["trainable_sha256"])
        assert sha(d / "TRAINED.json") == r["trained_sha256"]
        t = read(d / "TRAINED.json")
        assert (
            sha(d / "training.jsonl") == r["training_sha256"] == t["training_sha256"]
            and sha(d / "final.safetensors") == t["final_sha256"]
        )
        lines = records(d / "training.jsonl")
        assert len(lines) == j["updates"]
        rng = np.random.default_rng(j["seed"])
        pool = []
        for i, x in enumerate(lines):
            while len(pool) < 16:
                pool.extend(rng.permutation(len(train)).tolist())
            batch, pool = pool[:16], pool[16:]
            assert (
                x["step"] == i + 1
                and x["input_indices"] == batch
                and abs(x["lr"] - rate(r["lr"], i, j["updates"])) < 1e-12
            )
            assert (
                x["input_keys_sha256"]
                == hashlib.sha256(json.dumps([train[k]["key"] for k in batch]).encode()).hexdigest()
            )
            assert math.isfinite(x["loss"]) and math.isfinite(x["grad_norm"])
        ds = read(d / "DEVELOPMENT.json")
        assert sha(d / "DEVELOPMENT.json") == r["development_sha256"]
        for x in ds:
            p = d / f"dev_{x['step']}.jsonl"
            assert sha(p) == x["raw_sha256"]
            raw = records(p)
            assert len(raw) == 128
            for y, z in zip(raw, dev):
                assert (
                    y["key"] == z["key"]
                    and y["paper_id"] == z["paper_id"]
                    and y["target_ids"] == z["target_ids"]
                )
            assert abs(sum(y["nll"] for y in raw) / 128 - x["nll"]) < 1e-10
        selected = read(d / "SELECTED.json")
        best = min(ds, key=lambda x: (x["nll"], x["step"]))
        assert (
            selected == r["selected"]
            and selected["step"] == best["step"]
            and selected["nll"] == best["nll"]
            and sha(d / "selected.safetensors") == selected["checkpoint_sha256"]
        )
        for fn in ("selected.safetensors", "final.safetensors"):
            tensors = load_file(str(d / fn))
            assert all(
                n.startswith("projector.") and torch.isfinite(v).all() for n, v in tensors.items()
            )
            assert sum(v.numel() for v in tensors.values()) == 33562624
    assert len(set(initials)) == 1
    # Read the actual public initialization, rather than trusting equal labels.
    from qa.core import model_dir

    model = model_dir("Hannibal046/xrag-7b")
    mapping = read(model / "pytorch_model.bin.index.json")["weight_map"]
    names = [
        "projector.projector.0.weight",
        "projector.projector.0.bias",
        "projector.projector.2.weight",
        "projector.projector.2.bias",
    ]
    weights = {}
    for shard in {mapping[n] for n in names}:
        state = torch.load(model / shard, map_location="cpu", weights_only=True, mmap=True)
        for n in names:
            if n in state:
                weights[n] = state[n].to(torch.bfloat16).float().clone()
        del state
    initial = hashlib.sha256()
    for n in names:
        initial.update(n.encode())
        initial.update(weights[n].numpy().tobytes())
    assert initials[0] == initial.hexdigest()
    # Direct cache text identity verification includes actual encoder tokenization.
    from transformers import AutoTokenizer

    from qa.core import model_dir

    tok = AutoTokenizer.from_pretrained(
        str(model_dir("Salesforce/SFR-Embedding-Mistral")), local_files_only=True
    )
    for shard in range(SHARDS):
        idx = read(OUT / "jobs" / f"cache--{shard}" / "INDEX.json")
        for key, items in idx.items():
            split, arm = key.split("_")
            rr = rows(split)
            for x in items:
                row = rr[x["index"]]
                text = row["evidence"] if arm == "remote" else row["question"]
                ids = tok(text, add_special_tokens=True).input_ids
                assert (
                    x["text_sha256"] == hashlib.sha256(text.encode()).hexdigest()
                    and x["visible_ids_sha256"]
                    == hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()
                )
    return dict(
        fits=len(initials),
        initial_sha256=initials[0],
        train_only_mean_sha256=prov["train_only_mean_sha256"],
    )


def analysis(check=False):
    from .experiment import metrics, rows

    labels = rows("test")
    values = []
    absolute = {}
    names = [
        f"{n}_{metric}"
        for metric in ("F1", "NLL")
        for n in ("U", "C", "D_zero", "D_swap", "D_constant_zero", "U_constant")
    ]
    for seed in SEEDS:
        data = {}
        absolute[str(seed)] = {}
        for arm in ARMS:
            name = f"confirm--{arm}--{seed}"
            r = receipt(name)
            data[arm] = {}
            for c in r["raw_sha256"]:
                arr = records(OUT / "jobs" / name / f"{c}.jsonl")
                assert len(arr) == len(labels)
                for i, (x, y) in enumerate(zip(arr, labels)):
                    assert (
                        x["key"] == y["key"]
                        and x["paper_id"] == y["paper_id"]
                        and x["target_ids"] == y["target_ids"]
                        and x["evidence_sha256"] == y["evidence_sha256"]
                        and math.isfinite(x["nll"])
                    )
                    assert (
                        x["f1"] == metrics(x["prediction"], y["aliases"])["f1"]
                        and x["em"] == metrics(x["prediction"], y["aliases"])["em"]
                    )
                    if c == "swap":
                        assert (
                            next(z for z in labels if z["key"] == x["partner"])["paper_id"]
                            != y["paper_id"]
                        )
                data[arm][c] = arr
                absolute[str(seed)][arm + "/" + c] = {
                    k: float(np.mean([x[k] for x in arr])) for k in ("nll", "f1", "em")
                }
        a = []
        for i in range(len(labels)):
            rr = data["remote"]["intact"][i]
            qq = data["question"]["intact"][i]
            cc = data["constant"]["intact"][i]
            rz = data["remote"]["zeroed"][i]
            rs = data["remote"]["swap"][i]
            cz = data["constant"]["zeroed"][i]
            a.append(
                [
                    rr["f1"] - qq["f1"],
                    rr["f1"] - cc["f1"],
                    rr["f1"] - rz["f1"],
                    rr["f1"] - rs["f1"],
                    cc["f1"] - cz["f1"],
                    cc["f1"] - qq["f1"],
                    qq["nll"] - rr["nll"],
                    cc["nll"] - rr["nll"],
                    rz["nll"] - rr["nll"],
                    rs["nll"] - rr["nll"],
                    cz["nll"] - cc["nll"],
                    qq["nll"] - cc["nll"],
                ]
            )
        values.append(a)
    point, ci, q = bootstrap(values, [x["paper_id"] for x in labels], check)
    return dict(
        effects={
            n: dict(
                estimate=float(point[i]),
                simultaneous_ci95=ci[i].tolist(),
                margin=2 if n.endswith("F1") else 0.01,
            )
            for i, n in enumerate(names)
        },
        absolute=absolute,
        per_seed={str(s): dict(zip(names, np.mean(a, axis=0).tolist())) for s, a in zip(SEEDS, values)},
        reference=receipt("reference--test")["summaries"],
        family=12,
        draws=50000,
        critical_value=q,
        items=len(labels),
        papers=len({x["paper_id"] for x in labels}),
        scope="Oracle-evidence QA, fixed public initialization and independently dev-selected finite recipe; crossed training-order/paper uncertainty. Existing public test source.",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    proof = integrity()
    result = analysis(a.check)
    if a.check:
        old = read(OUT / "RESULTS.json")
        for n, r in result["effects"].items():
            assert (
                abs(r["estimate"] - old["effects"][n]["estimate"]) < 1e-10
                and np.max(
                    np.abs(np.asarray(r["simultaneous_ci95"]) - old["effects"][n]["simultaneous_ci95"])
                )
                < 1e-8
            )
        save(
            OUT / "INDEPENDENT_CHECK.json",
            dict(
                time=now(),
                status="passed",
                results_sha256=sha(OUT / "RESULTS.json"),
                alternative_computation="Indexed versus multiplicity-weighted crossed bootstrap, raw F1/EM rescoring, data/cache/fit/order/selection/tensor verification",
                **proof,
            ),
        )
    else:
        save(
            OUT / "RESULTS.json",
            dict(
                time=now(),
                source_sha256=verify(),
                inputs_sha256=sha(OUT / "INPUTS.json"),
                **result,
                integrity=proof,
            ),
        )


if __name__ == "__main__":
    main()
