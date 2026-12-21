"""Adapt the decoder on QASPER with memory fixed. Run after qa.qasper.run evidence."""

import argparse
import gc
import hashlib
import json
import math
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from qa.core import RUN, freeze, lines, now, owned, read, save, sha, sources

from .common import CELLS, SEEDS, rate
from .experiment import Predictor, cache_load, metrics, prompt, rows
from .optimizer import Optimizer

OUT = RUN / "qasper_decoder"
ARMS = ("document", "wrong", "closed", "full")
CHECKPOINTS = (0, 16, 32, 64, 128, 256, 384, 512)


def donor_indices(rows):
    return [
        next(
            (i + d) % len(rows)
            for d in range(1, len(rows))
            if rows[(i + d) % len(rows)]["paper_id"] != r["paper_id"]
        )
        for i, r in enumerate(rows)
    ]


class LoRALinear(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = torch.nn.Parameter(
            torch.empty(16, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.B = torch.nn.Parameter(
            torch.zeros(
                base.out_features,
                16,
                device=base.weight.device,
                dtype=base.weight.dtype,
            )
        )
        torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * 2.0


def attach(p):
    # All ten seeds vary data order only; paired arms share the exact public and LoRA initialization.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20261011)
        torch.cuda.manual_seed_all(20261011)
        for layer in p.model.model.layers:
            for part, names in [
                (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ]:
                for name in names:
                    setattr(part, name, LoRALinear(getattr(part, name)))


def tensor_digest(params):
    h = hashlib.sha256()
    for n, v in sorted(params.items()):
        h.update(n.encode())
        h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def params_load(params, path):
    state = load_file(str(path), device="cuda")
    assert set(state) == set(params)
    with torch.no_grad():
        for n, v in params.items():
            v.copy_(state[n])
    del state


def params_save(params, path):
    save_file({n: v.detach().cpu().contiguous() for n, v in params.items()}, str(path))


def digest(v):
    return hashlib.sha256(v.detach().float().cpu().numpy().tobytes()).hexdigest()


class Reader(Predictor):
    def embeddings(self, row, vector=None, zeroed=False, mode="compressed", with_answer=False):
        if mode != "compressed":
            return super().embeddings(row, None, zeroed, mode, with_answer)
        assert vector is not None
        key = (row["key"], mode)
        if key not in self.prompt_cache:
            self.prompt_cache[key] = self.tok(prompt(row, mode), add_special_tokens=True).input_ids
        pids = self.prompt_cache[key]
        assert pids.count(self.xid) == 1
        ids = pids + (row["target_ids"] if with_answer else [])
        e = self.model.model.embed_tokens(torch.tensor([ids], device="cuda")).clone()
        v = vector.to(device="cuda", dtype=e.dtype)
        e[:, pids.index(self.xid), :] = v * 0 if zeroed else v
        return e, len(pids)


def build_memory(p, dest, status):
    cache, prov = cache_load()
    vals = {}
    index = {}
    checks = []
    projector = {n: v for n, v in p.model.named_parameters() if n.startswith("projector.")}
    with torch.no_grad():
        for split in ("train", "dev", "test"):
            out = []
            idx = []
            for i, row in enumerate(rows(split)):
                v = p.model.projector(cache[split + "_remote"][i : i + 1].cuda())[0].detach().cpu()
                out.append(v)
                idx.append(
                    dict(
                        key=row["key"],
                        paper_id=row["paper_id"],
                        memory_sha256=digest(v),
                        evidence_sha256=row["evidence_sha256"],
                    )
                )
                if i % 64 == 0:
                    status(
                        "materializing_immutable_memory",
                        condition=split,
                        completed=i + 1,
                        total=len(rows(split)),
                    )
            vals[split] = torch.stack(out).contiguous()
            index[split] = idx
        vals["mean"] = (
            p.model.projector(cache["train_constant"][0:1].cuda())[0].detach().cpu().contiguous()
        )
        # Exact projected vectors and identical decoder inputs, not approximate semantic identity.
        for i, row in enumerate(rows("dev")[:4]):
            old, _ = Predictor.embeddings(p, row, cache["dev_remote"][i], with_answer=True)
            new, _ = p.embeddings(row, vals["dev"][i], with_answer=True)
            assert torch.equal(old, new)
            checks.append(dict(key=row["key"], decoder_inputs_bitwise_equal=True))
    save_file(vals, str(dest / "memory.safetensors"))
    save(dest / "INDEX.json", index)
    return dict(
        memory_sha256=sha(dest / "memory.safetensors"),
        index_sha256=sha(dest / "INDEX.json"),
        public_projector_tensor_sha256=tensor_digest(projector),
        mean_tensor_sha256=digest(vals["mean"]),
        equivalence=checks,
        stored_dtype="bfloat16",
        document_memory_shape=[4096],
        **prov,
    )


def memory_load():
    d = OUT / "jobs/cache"
    r = read(d / "COMPLETED.json")
    assert r["job"]["stage"] == "cache" and r["source_sha256"] == sha(OUT / "sources.json")
    assert (
        sha(d / "memory.safetensors") == r["memory_sha256"]
        and sha(d / "INDEX.json") == r["index_sha256"]
    )
    v = load_file(str(d / "memory.safetensors"))
    idx = read(d / "INDEX.json")
    for s in ("train", "dev", "test"):
        assert v[s].shape == (len(rows(s)), 4096) and v[s].dtype == torch.bfloat16
        for i, y in enumerate(rows(s)):
            assert idx[s][i]["key"] == y["key"] and idx[s][i]["memory_sha256"] == digest(v[s][i])
    assert v["mean"].shape == (4096,)
    return v, dict(
        memory_sha256=r["memory_sha256"],
        memory_index_sha256=r["index_sha256"],
        mean_tensor_sha256=r["mean_tensor_sha256"],
        cache_receipt_sha256=sha(d / "COMPLETED.json"),
    )


def evaluate(p, job, dest, mem, status):
    cond = job["condition"]
    allrows = rows("test")
    panel = allrows
    vectors = mem["test"] if cond == "intact" else None
    mode = "compressed" if cond == "intact" else cond
    vals = []
    start = time.monotonic()
    path = dest / (cond + ".jsonl")
    with torch.no_grad(), path.open("x", buffering=1) as f:
        for i, row in enumerate(panel):
            v = None if vectors is None else vectors[i]
            loss = float(p.loss(row, v, mode=mode))
            pred, ids = p.generate(row, v, mode=mode)
            assert math.isfinite(loss)
            rec = dict(
                key=row["key"],
                paper_id=row["paper_id"],
                canonical=row["canonical"],
                target_ids=row["target_ids"],
                evidence_sha256=row["evidence_sha256"],
                nll=loss,
                prediction=pred,
                prediction_ids=ids,
                **metrics(pred, row["aliases"]),
            )
            if v is not None:
                rec["input_vector_sha256"] = digest(v)
            f.write(json.dumps(rec) + "\n")
            vals.append(rec)
            if i % 4 == 0:
                status(
                    "evaluation",
                    condition=cond,
                    completed=i + 1,
                    total=len(panel),
                    seconds_per_item=(time.monotonic() - start) / (i + 1),
                )
    return dict(
        raw_sha256={cond: sha(path)},
        summaries={
            cond: dict(
                items=len(vals),
                **{k: statistics.mean(v[k] for v in vals) for k in ("f1", "em", "nll")},
            )
        },
    )


def execute(job, dest, status):
    p = Reader()
    if job["stage"] == "cache":
        return build_memory(p, dest, status)
    stage, arm = job["stage"], job["arm"]
    mem, prov = memory_load()
    projector = {n: v for n, v in p.model.named_parameters() if n.startswith("projector.")}
    public_phash = tensor_digest(projector)
    assert public_phash == read(OUT / "jobs/cache/COMPLETED.json")["public_projector_tensor_sha256"]
    attach(p)
    p.model.requires_grad_(False)
    params = {n: v for n, v in p.model.named_parameters() if n.endswith((".A", ".B"))}
    frozen_versions = {n: int(v._version) for n, v in p.model.named_parameters() if n not in params}

    def check_frozen():
        assert all(
            int(v._version) == frozen_versions[n] and not v.requires_grad and v.grad is None
            for n, v in p.model.named_parameters()
            if n in frozen_versions
        )
        assert tensor_digest(projector) == public_phash
        return dict(
            all_base_parameter_versions_unchanged=True,
            projector_tensor_sha256=tensor_digest(projector),
            original_memory_sha256=prov["memory_sha256"],
        )

    if stage == "eval":
        d = OUT / "jobs" / job["parent"]
        r = read(d / "COMPLETED.json")
        assert r["source_sha256"] == sha(OUT / "sources.json")
        assert sha(d / "selected.safetensors") == r["selected"]["checkpoint_sha256"]
        params_load(params, d / "selected.safetensors")
        result = evaluate(p, job, dest, mem, status)
        save(dest / "FROZEN_CHECK.json", check_frozen())
        return dict(
            **result,
            **prov,
            parent=dict(
                path=d.name,
                receipt_sha256=sha(d / "COMPLETED.json"),
                selected_sha256=sha(d / "selected.safetensors"),
            ),
            frozen_check_sha256=sha(dest / "FROZEN_CHECK.json"),
        )
    for v in params.values():
        v.requires_grad_(True)
    count = sum(v.numel() for v in params.values())
    assert count == 41943040
    train = rows("train")
    dev = rows("dev")[:128]
    wrongdev = donor_indices(dev)
    donor_rng = np.random.default_rng(job["seed"] + 20261013)
    last_donor = {}

    def training_donor(i):
        while True:
            k = int(donor_rng.integers(len(train)))
            if train[k]["paper_id"] != train[i]["paper_id"] and k != last_donor.get(i):
                last_donor[i] = k
                return k

    mode = arm if arm in ("closed", "full") else "compressed"

    def vector(split, i, donor=None):
        if arm in ("closed", "full"):
            return None
        if arm == "wrong":
            return mem[split][wrongdev[i] if split == "dev" else donor]
        return mem[split][i]

    # Full-text gradients can require checkpointing; use it for all four new
    # decoder arms so training implementations are symmetric. Dropout remains0.
    p.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    p.model.train()
    params_save(params, dest / "initial.safetensors")
    save(
        dest / "INITIAL.json",
        dict(
            time=now(),
            parameters=count,
            trainable_sha256=tensor_digest(params),
            initial_file_sha256=sha(dest / "initial.safetensors"),
            fixed_initialization_seed=20261011,
            **prov,
        ),
    )
    pre_v = vector("train", 0, donor=training_donor(0) if arm == "wrong" else None)
    loss = p.loss(train[0], pre_v, mode=mode)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        v.grad is not None and torch.isfinite(v.grad).all() for v in params.values()
    ) and any(v.grad.abs().max() > 0 for v in params.values())
    for v in params.values():
        v.grad = None
    # The technical gradient check must not consume the scientific donor stream.
    donor_rng = np.random.default_rng(job["seed"] + 20261013)
    last_donor = {}
    check_frozen()
    save(
        dest / "PREFLIGHT_PASSED.json",
        dict(
            time=now(),
            finite_gradients=True,
            trainable_parameters=count,
            frozen_base_no_grad=True,
        ),
    )
    selpath = OUT / f"ARM_SELECTION.{arm}.json"
    lr = read(selpath)["lr"] if stage == "fit" else job.get("lr", 5e-5)
    budget = job["updates"]
    steps = [0, 2] if stage == "preflight" else [x for x in CHECKPOINTS if x <= budget]
    panel = dev[:4] if stage == "preflight" else dev
    cfg = dict(
        job=job,
        lr=lr,
        wd=0,
        batch=16,
        updates=budget,
        dev_steps=steps,
        dev_items=len(panel),
        train_items=len(train),
        parameters=count,
        mode=mode,
        gradient_checkpointing=True,
        lora=dict(rank=16, alpha=32, dropout=0),
        selection_sha256=sha(selpath) if stage == "fit" else None,
        wrong_training="Changing real vectors from a different paper on each presentation",
        dev_panel_keys_sha256=hashlib.sha256(
            json.dumps([r["key"] for r in panel]).encode()
        ).hexdigest(),
        **prov,
    )
    save(dest / "CONFIG.json", cfg)
    selected = None
    records = []

    def development(step):
        nonlocal selected
        vals = []
        path = dest / f"dev_{step}.jsonl"
        p.model.eval()
        with torch.no_grad(), path.open("x", buffering=1) as f:
            for i, row in enumerate(panel):
                nll = float(p.loss(row, vector("dev", i), mode=mode))
                assert math.isfinite(nll)
                vals.append(nll)
                f.write(
                    json.dumps(
                        dict(
                            key=row["key"],
                            paper_id=row["paper_id"],
                            target_ids=row["target_ids"],
                            nll=nll,
                            donor=dev[wrongdev[i]]["key"] if arm == "wrong" else None,
                        )
                    )
                    + "\n"
                )
                if i % 16 == 0:
                    status("development", step=step, completed=i + 1, total=len(panel))
        rec = dict(step=step, nll=statistics.mean(vals), raw_sha256=sha(path))
        records.append(rec)
        if selected is None or (rec["nll"], step) < (selected["nll"], selected["step"]):
            params_save(params, dest / "selected.safetensors")
            selected = dict(rec, checkpoint_sha256=sha(dest / "selected.safetensors"))
            save(dest / "SELECTED.json", selected)
        save(dest / "DEVELOPMENT.json", records)
        p.model.train()

    development(0)
    opt = Optimizer(params.values())
    rng = np.random.default_rng(job["seed"])
    pool = []
    with (dest / "training.jsonl").open("x", buffering=1) as f:
        for step in range(budget):
            while len(pool) < 16:
                pool.extend(rng.permutation(len(train)).tolist())
            batch, pool = pool[:16], pool[16:]
            begin = time.monotonic()
            opt.zero()
            total = 0.0
            donors = []
            for j, i in enumerate(batch):
                k = training_donor(i) if arm == "wrong" else None
                donors.append(k)
                loss = p.loss(train[i], vector("train", i, k), mode=mode)
                assert torch.isfinite(loss)
                total += float(loss.detach())
                (loss / 16).backward()
                opt.accumulate()
                if j % 4 == 0:
                    status(
                        "training",
                        steps_completed=step,
                        total_steps=budget,
                        microbatch=j,
                    )
            learning_rate = rate(lr, step, budget)
            grad = opt.step(learning_rate)
            torch.cuda.synchronize()
            f.write(
                json.dumps(
                    dict(
                        time=now(),
                        step=step + 1,
                        loss=total / 16,
                        lr=learning_rate,
                        grad_norm=grad,
                        seconds=time.monotonic() - begin,
                        input_indices=batch,
                        donor_indices=donors,
                        input_keys_sha256=hashlib.sha256(
                            json.dumps([train[i]["key"] for i in batch]).encode()
                        ).hexdigest(),
                    )
                )
                + "\n"
            )
            if step + 1 in steps:
                development(step + 1)
    del opt
    gc.collect()
    p.model.requires_grad_(False)
    p.model.eval()
    torch.cuda.empty_cache()
    params_save(params, dest / "final.safetensors")
    check_frozen()
    save(
        dest / "TRAINED.json",
        dict(
            time=now(),
            updates=budget,
            training_sha256=sha(dest / "training.jsonl"),
            final_sha256=sha(dest / "final.safetensors"),
            selected=selected,
        ),
    )
    save(dest / "FROZEN_CHECK.json", check_frozen())
    return dict(
        lr=lr,
        parameters=count,
        selected=selected,
        initial_sha256=sha(dest / "INITIAL.json"),
        config_sha256=sha(dest / "CONFIG.json"),
        training_sha256=sha(dest / "training.jsonl"),
        trained_sha256=sha(dest / "TRAINED.json"),
        development_sha256=sha(dest / "DEVELOPMENT.json"),
        frozen_check_sha256=sha(dest / "FROZEN_CHECK.json"),
        **prov,
    )


def choose(root, arm):
    names = {f"screen--{arm}--{cell}": lr for cell, lr in CELLS.items()}
    scores = {}
    for name, lr in names.items():
        directory = root / "jobs" / name
        receipt = read(directory / "COMPLETED.json")
        best = receipt["selected"]
        assert receipt["lr"] == lr
        assert best["raw_sha256"] == sha(directory / f"dev_{best['step']}.jsonl")
        scores[name] = (best["nll"], lr, best["step"])
    name = min(names, key=scores.get)
    return dict(arm=arm, screen=name, lr=names[name], test_used=False)


def evaluate_name(arm, seed):
    cond = arm if arm in ("full", "closed") else "intact"
    return f"eval--{arm}--{seed}--{cond}", cond


def summarize(root=OUT):
    test = rows("test")
    result = {}
    for arm in ARMS:
        choice = choose(root, arm)
        assert all(read(root / f"ARM_SELECTION.{arm}.json")[k] == v for k, v in choice.items())
        runs = []
        for seed in SEEDS:
            name, condition = evaluate_name(arm, seed)
            dest = root / "jobs" / name
            receipt = read(dest / "COMPLETED.json")
            path = dest / (condition + ".jsonl")
            assert receipt["raw_sha256"][condition] == sha(path)
            assert receipt["job"]["seed"] == seed and receipt["job"]["arm"] == arm
            predictions = list(lines(path))
            assert len(predictions) == len(test) == 979
            for r, t in zip(predictions, test):
                assert t["key"] == r["key"]
                assert all(r[k] == v for k, v in metrics(r["prediction"], t["aliases"]).items())
            runs.append(
                {k: statistics.mean(x[k] for x in predictions) for k in ("f1", "em", "nll")}
            )
        result[arm] = dict(
            choice=choice,
            runs=runs,
            means={k: statistics.mean(v[k] for v in runs) for k in runs[0]},
        )
    return result


def run(name, stage, seed=491, **kw):
    dest = OUT / "jobs" / name
    job = dict(stage=stage, seed=seed, **kw)
    with owned(dest):
        done = dest / "COMPLETED.json"
        identity = sha(OUT / "sources.json")
        if done.exists():
            r = read(done)
            assert r["job"] == job and r["source_sha256"] == identity
            return
        if (dest / "progress.json").exists():
            raise RuntimeError(f"Inspect incomplete run at {dest} before using a fresh directory.")

        def status(phase, **detail):
            save(dest / "progress.json", dict(time=now(), phase=phase, **detail))

        status("starting")
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        result = execute(job, dest, status)
        save(done, dict(job=job, source_sha256=identity, time=now(), **result))
        status("complete")


def train():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parent = RUN / "qasper"
    with owned(OUT):
        freeze(
            OUT / "sources.json",
            sources()
            + [parent / "data" / f"{s}.json" for s in ("train", "dev", "test")]
            + [parent / "jobs" / f"cache--{i}" / "COMPLETED.json" for i in range(4)],
        )
        run("cache", "cache")
        for arm in ARMS:
            run("preflight--" + arm, "preflight", arm=arm, updates=2)
            for cell, lr in CELLS.items():
                run(f"screen--{arm}--{cell}", "screen", arm=arm, lr=lr, updates=128)
            save(OUT / f"ARM_SELECTION.{arm}.json", choose(OUT, arm))
        for arm in ARMS:
            for seed in SEEDS:
                parent = f"fit--{arm}--{seed}"
                run(parent, "fit", seed, arm=arm, updates=512)
                name, condition = evaluate_name(arm, seed)
                run(name, "eval", seed, arm=arm, condition=condition, parent=parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["train", "summarize"])
    if parser.parse_args().step == "train":
        train()
    result = summarize()
    save(OUT / "summary.json", result)
    print(json.dumps({k: v["means"] for k, v in result.items()}, indent=2))
