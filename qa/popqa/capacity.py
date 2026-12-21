"""Fixed donor and Gaussian capacity controls, trained on the existing QA splits."""

import functools
import json
import math
import random
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from qa.core import RUN, now, read, save, sha
from qa.jobs import progress, validate

OLD = RUN / "popqa"
OUT = RUN / "extensions"


def receipt(name):
    return validate(OUT / "jobs" / name)


from qa.popqa.dataset import Data
from qa.popqa.evaluate import load_adapter
from qa.popqa.metrics import primary_score
from qa.popqa.reader import Reader


class Bank:
    def __init__(self):
        self.index = {}
        for shard in range(4):
            folder = OLD / "cache" / f"icae_{shard}"
            c = read(folder / "COMPLETED.json")
            assert sha(folder / "INDEX.json") == c["index_sha256"]
            for chunk in read(folder / "INDEX.json"):
                for j, row in enumerate(chunk["items"]):
                    self.index[row["index"]] = (chunk["path"], chunk["sha256"], j)

    @functools.lru_cache(maxsize=None)
    def block(self, path, digest):
        assert sha(path) == digest
        with safe_open(path, framework="pt", device="cpu") as handle:
            return handle.get_tensor("document")

    def get(self, index):
        path, digest, j = self.index[index]
        return self.block(path, digest)[j]


def prepare(folder):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    data = Data()
    pool = read(OLD / "controls/DONORS.json")
    mapping = {}
    counts = {}
    for role in ["train", "model_dev", "confirmation"]:
        indices = [r["index"] for r in data.role(role)]
        lookup = {v: i for i, v in enumerate(indices)}
        rows = []
        cols = []
        for i, value in enumerate(indices):
            for donor in pool[str(value)]:
                if donor in lookup:
                    rows.append(i)
                    cols.append(lookup[donor])
        graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(indices), len(indices)))
        match = maximum_bipartite_matching(graph, perm_type="column")
        assert len(match) == len(indices) and (match >= 0).all(), ("No complete fixed derangement", role)
        assert len(set(match.tolist())) == len(indices)
        for i, j in enumerate(match):
            source = indices[int(j)]
            assert source != indices[i] and source in pool[str(indices[i])]
            mapping[str(indices[i])] = source
        counts[role] = len(indices)
    save(folder / "DERANGEMENT.json", mapping)
    bank = Bank()
    mean = torch.zeros(4096, dtype=torch.float64)
    second = torch.zeros_like(mean)
    n = 0
    for i, row in enumerate(data.role("train")):
        value = bank.get(row["index"]).double()
        mean += value.sum(0)
        second += value.square().sum(0)
        n += len(value)
        if i % 64 == 0:
            progress(
                folder, "train_only_gaussian_statistics", completed=i + 1, total=len(data.role("train"))
            )
    mean /= n
    std = (second / n - mean.square()).clamp_min(1e-12).sqrt()
    save_file(dict(mean=mean.float(), std=std.float()), str(folder / "GAUSSIAN.safetensors"))
    save(
        folder / "DEFINITION.json",
        dict(
            time=now(),
            counts=counts,
            fixed_donor="Complete within-role one-to-one derangement using the original answer-alias-excluded donor graph, fixed for every update and seed.",
            gaussian="Question-index-keyed fixed Gaussian draw, 256x4096 slots, train-only per-feature mean/std; no text, label or model output used in the draw.",
            inference="Primary: each control retains its own donor/Gaussian input on development and confirmation. Correct-document transfer is separately reported. Neither should be conflated with the old rotating-donor training / correct-document testing arm.",
            matching="Original architecture, FP32 decoder LoRA and slot delta, paired seeds, objective, example order, 3-rate256-update search and4096-update final training retained.",
        ),
    )
    return dict(
        files={
            str(folder / n): sha(folder / n)
            for n in ["DERANGEMENT.json", "GAUSSIAN.safetensors", "DEFINITION.json"]
        }
    )


class Control:
    def __init__(self, arm):
        prep = OUT / "jobs/F_prepare"
        receipt = read(prep / "COMPLETED.json")
        for p, h in receipt["files"].items():
            assert sha(p) == h
        self.arm = arm
        self.bank = Bank()
        self.donors = read(prep / "DERANGEMENT.json")
        self.stats = load_file(str(prep / "GAUSSIAN.safetensors"))

    def memory(self, row, correct=False):
        if correct:
            return self.bank.get(row["index"])
        if self.arm == "fixed_donor":
            return self.bank.get(self.donors[str(row["index"])])
        g = torch.Generator(device="cpu").manual_seed(113000000 + row["index"])
        return (torch.randn((256, 4096), generator=g) * self.stats["std"] + self.stats["mean"]).to(
            torch.bfloat16
        )


@torch.no_grad()
def dev_loss(model, rows, control):
    model.model.eval()
    total = 0
    for begin in range(0, len(rows), 4):
        batch = rows[begin : begin + 4]
        value = model.batch_loss([(row, control.memory(row), "document") for row in batch])
        assert torch.isfinite(value)
        total += float(value) * len(batch)
    model.model.train()
    return total / len(rows)


def fit(folder, config):
    arm, seed = config["arm"], config["seed"]
    lr = config.get("lr")
    if lr is None:
        lr = read(OUT / "jobs/F3_select/SELECTION.json")[arm]["lr"]
    data = Data()
    train = data.role("train")
    dev = data.role("model_dev")
    control = Control(arm)
    model = Reader("icae", arm, seed, adapt=True)
    model.model.train()
    opt = torch.optim.AdamW(
        list(model.parameters.values()), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    )
    steps = config["steps"]
    order = []
    epoch = 0
    while len(order) < steps * 16:
        indices = list(range(len(train)))
        random.Random(seed + 1000003 * epoch).shuffle(indices)
        order += indices
        epoch += 1
    np.save(folder / "ORDER.npy", np.array(order[: steps * 16], dtype=np.int64))

    def checkpoint():
        save_file(
            {n: p.detach().cpu().contiguous() for n, p in model.parameters.items()},
            str(folder / "best.safetensors"),
        )

    best = dev_loss(model, dev, control)
    best_step = 0
    checkpoint()
    history = [dict(step=0, nll=best, best=best)]
    start = time.monotonic()
    warmup = 16 if steps == 256 else 128
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        scale = (
            min(1.0, step / warmup)
            * 0.5
            * (1 + math.cos(math.pi * max(0, step - warmup) / max(1, steps - warmup)))
        )
        for group in opt.param_groups:
            group["lr"] = lr * scale
        total = 0
        for b in range(0, 16, 4):
            batch = [train[i] for i in order[(step - 1) * 16 + b : (step - 1) * 16 + b + 4]]
            loss = model.batch_loss([(r, control.memory(r), "document") for r in batch]) / 4
            assert torch.isfinite(loss)
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(list(model.parameters.values()), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 128 == 0:
            value = dev_loss(model, dev, control)
            if value < best:
                best = value
                best_step = step
                checkpoint()
            history.append(dict(step=step, nll=value, best=best))
            save(folder / "HISTORY.json", history)
            model.check_frozen()
        if step % 8 == 0:
            progress(
                folder,
                "capacity_control_training",
                step=step,
                total=steps,
                loss=total,
                best_dev=best,
                seconds_per_step=(time.monotonic() - start) / step,
                remaining_seconds=(time.monotonic() - start) / step * (steps - step),
            )
    save(folder / "HISTORY.json", history)
    save(
        folder / "FIT.json",
        dict(
            architecture="icae",
            arm=arm,
            seed=seed,
            lr=lr,
            steps=steps,
            best_dev=best,
            best_step=best_step,
            checkpoint=str(folder / "best.safetensors"),
            checkpoint_sha256=sha(folder / "best.safetensors"),
            check=model.check_frozen(),
        ),
    )
    return dict(
        files={
            str(folder / n): sha(folder / n)
            for n in ["best.safetensors", "HISTORY.json", "ORDER.npy", "FIT.json"]
        },
        best_dev=best,
        lr=lr,
    )


def select(folder):
    choices = {}
    for arm in ["fixed_donor", "gaussian"]:
        candidates = []
        for i, lr in enumerate([1e-5, 5e-5, 2e-4]):
            source = OUT / "jobs" / f"F3_screen_{arm}_{i}"
            c = read(source / "COMPLETED.json")
            for p, h in c["files"].items():
                assert sha(p) == h
            candidates.append(
                dict(lr=lr, best_dev=c["best_dev"], receipt_sha256=sha(source / "COMPLETED.json"))
            )
        choices[arm] = min(candidates, key=lambda c: (c["best_dev"], c["lr"]))
    save(folder / "SELECTION.json", choices)
    return dict(files={str(folder / "SELECTION.json"): sha(folder / "SELECTION.json")})


def evaluate(folder, config):
    source = OUT / "jobs" / config["fit"]
    done = read(source / "COMPLETED.json")
    fit = read(source / "FIT.json")
    for p, h in done["files"].items():
        assert sha(p) == h
    model = Reader("icae", config["arm"], config["seed"], adapt=True)
    load_adapter(model, fit)
    model.model.gradient_checkpointing_disable()
    data = Data()
    control = Control(config["arm"])
    rows = data.role("confirmation")
    path = folder / "PREDICTIONS.jsonl"
    start = time.monotonic()
    count = 0
    with path.open("x") as f, torch.inference_mode():
        for row in rows:
            for mode in ["control_input", "correct_document_transfer"]:
                memory = control.memory(row, correct=mode == "correct_document_transfer")
                answer, tokens = model.generate(row["question"], memory)
                nll = float(model.loss(row["question"], row["canonical"], memory))
                f.write(
                    json.dumps(
                        dict(
                            index=row["index"],
                            key=row["key"],
                            arm=config["arm"],
                            seed=config["seed"],
                            mode=mode,
                            answer=answer,
                            tokens=tokens,
                            score=primary_score(answer, row["aliases"]),
                            nll=nll,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1
            if count % 32 == 0:
                f.flush()
                progress(
                    folder,
                    "capacity_control_evaluation",
                    completed=count,
                    total=2 * len(rows),
                    seconds_per_prediction=(time.monotonic() - start) / count,
                )
    return dict(files={str(path): sha(path)}, rows=count, fit_sha256=sha(source / "FIT.json"))


def run(folder, config):
    task = config["task"]
    return (
        prepare(folder)
        if task == "prepare"
        else select(folder)
        if task == "select"
        else fit(folder, config)
        if task == "fit"
        else evaluate(folder, config)
    )
