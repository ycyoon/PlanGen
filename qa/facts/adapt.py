"""Task-matched adaptation on newly generated paired fictional bindings."""

import functools
import json
import math
import random
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from qa.core import RUN, read, save, sha
from qa.jobs import progress, validate

OLD = RUN / "popqa"
OUT = RUN / "extensions"


def receipt(name):
    return validate(OUT / "jobs" / name)


from qa.core import ASSETS
from qa.popqa.bootstrap import interval
from qa.popqa.evaluate import load_adapter
from qa.popqa.metrics import primary_score
from qa.popqa.modeling import NativeQA
from qa.popqa.reader import Reader

ARMS = ["document", "constant", "closed"]


def prepare(folder, c):
    tokenizer = AutoTokenizer.from_pretrained(
        str(ASSETS / "models/mistral-7b-instruct-v0.2"), use_fast=False, local_files_only=True
    )
    enc = lambda text: tokenizer(text, add_special_tokens=False).input_ids
    colors = ["red", "blue", "green", "white", "black", "yellow", "orange", "purple"]
    assert len({len(enc(" " + v)) for v in colors}) == 1
    first = [
        "Maya",
        "Liam",
        "Nora",
        "Owen",
        "Ella",
        "Noah",
        "Lena",
        "Evan",
        "Aria",
        "Finn",
        "Iris",
        "Milo",
        "Cora",
        "Theo",
        "Vera",
        "Leo",
    ]
    last = [
        "Brooks",
        "Hayes",
        "Reed",
        "Morgan",
        "Parker",
        "Collins",
        "Bennett",
        "Foster",
        "Lane",
        "Palmer",
        "Wells",
        "Stone",
        "Clark",
        "Davis",
        "Miller",
        "Wood",
    ]
    filler = enc(
        " This bulletin describes temporary administrative assignments. It records the present assignments only and does not describe earlier or later schedules."
        * 100
    )
    original = read(OLD / "facts/INPUTS.json")
    seen = {tuple(w["context_ids"]) for p in original for w in p["worlds"]}
    rows = []
    rng = random.Random(2026113017)
    for pair in range(1088):
        names = rng.sample([f + " " + l for f in first for l in last], 8)
        assigned = rng.sample(colors, 8)
        target = pair % 8
        other = (target + 1 + rng.randrange(7)) % 8
        changed = list(assigned)
        changed[target], changed[other] = changed[other], changed[target]
        question = (
            "According to this bulletin, what is the color code assigned to " + names[target] + "?"
        )
        prefix = [0, 256, 512, 768][(pair // 8) % 4]
        worlds = []
        for world, mapping in enumerate([assigned, changed]):
            statement = " The following color codes were assigned randomly for this fictional bulletin. These are the complete current assignments. "
            statement += " ".join(
                name + " has the color code " + color + "." for name, color in zip(names, mapping)
            )
            ids = [1] + filler[:prefix] + enc(statement)
            assert len(ids) < 1024
            ids += filler[: 1024 - len(ids)]
            assert tuple(ids) not in seen
            seen.add(tuple(ids))
            worlds.append(
                dict(
                    index=len(rows) + len(worlds),
                    pair=pair,
                    world=world,
                    role="train" if pair < 1024 else "development",
                    question=question,
                    context_ids=ids,
                    canonical=mapping[target],
                    aliases=[mapping[target]],
                    alternative=(changed if world == 0 else assigned)[target],
                    prefix_tokens=prefix,
                )
            )
        assert sorted(worlds[0]["context_ids"]) == sorted(worlds[1]["context_ids"])
        rows += worlds
    for pair in original:
        if pair["role"] != "confirmation":
            continue
        for w in pair["worlds"]:
            rows.append(
                dict(
                    w,
                    index=len(rows),
                    pair=pair["pair"],
                    role="confirmation",
                    prefix_tokens=pair["prefix_tokens"],
                )
            )
    assert len(rows) == 2688
    save(folder / "INPUTS.json", rows)
    save(
        folder / "DATA_CHECK.json",
        dict(
            train_pairs=1024,
            development_pairs=64,
            confirmation_pairs=256,
            new_generator_seed=2026113017,
            full_document_overlap=False,
            templates_and_name_vocabulary_shared=True,
            confirmation="Original fixed256paired cases unchanged; no performance-dependent exclusion.",
            scope="Random fact bindings, not a quantitative pretraining-contamination test. New training and development documents differ from all original documents.",
        ),
    )
    return dict(files={str(folder / n): sha(folder / n) for n in ["INPUTS.json", "DATA_CHECK.json"]})


def encode(folder, c):
    receipt("T17_prepare")
    rows = read(OUT / "jobs/T17_prepare/INPUTS.json")[c["shard"] :: 4]
    model = NativeQA("icae")
    chunks = []
    start = time.monotonic()
    with torch.inference_mode():
        for begin in range(0, len(rows), 32):
            batch = rows[begin : begin + 32]
            values = [model.encode_token_ids(r["context_ids"]) for r in batch]
            assert all(v.shape == (256, 4096) for v in values)
            path = folder / f"chunk_{begin:04d}.safetensors"
            save_file({"document": torch.stack(values)}, str(path))
            chunks.append(dict(path=str(path), sha256=sha(path), indices=[r["index"] for r in batch]))
            done = begin + len(batch)
            progress(
                folder,
                "fictional_memory_encoding",
                completed=done,
                total=len(rows),
                remaining_seconds=(time.monotonic() - start) / done * (len(rows) - done),
            )
    save(folder / "INDEX.json", chunks)
    return dict(
        files={
            str(folder / "INDEX.json"): sha(folder / "INDEX.json"),
            **{r["path"]: r["sha256"] for r in chunks},
        }
    )


class Bank:
    def __init__(self):
        self.index = {}
        for s in range(4):
            receipt(f"T17_encode_{s}")
            for r in read(OUT / "jobs" / f"T17_encode_{s}" / "INDEX.json"):
                for j, i in enumerate(r["indices"]):
                    self.index[i] = (r["path"], r["sha256"], j)

    @functools.lru_cache(maxsize=None)
    def block(self, p, h):
        assert sha(p) == h
        return load_file(p)["document"]

    def get(self, i):
        p, h, j = self.index[i]
        return self.block(p, h)[j]


def constant(folder, c):
    bank = Bank()
    rows = [r for r in read(OUT / "jobs/T17_prepare/INPUTS.json") if r["role"] == "train"]
    total = torch.zeros(256, 4096, dtype=torch.float64)
    for r in rows:
        total += bank.get(r["index"]).double()
    save_file({"constant": (total / len(rows)).to(torch.bfloat16)}, str(folder / "CONSTANT.safetensors"))
    return dict(
        files={str(folder / "CONSTANT.safetensors"): sha(folder / "CONSTANT.safetensors")},
        train_worlds=len(rows),
    )


def fit(folder, c):
    receipt("T17_constant")
    rows = read(OUT / "jobs/T17_prepare/INPUTS.json")
    train = [r for r in rows if r["role"] == "train"]
    dev = [r for r in rows if r["role"] == "development"]
    bank = Bank() if c["arm"] == "document" else None
    const = load_file(str(OUT / "jobs/T17_constant/CONSTANT.safetensors"))["constant"]
    memory = lambda r: bank.get(r["index"]) if bank else const if c["arm"] == "constant" else None
    lr = c.get("lr")
    if lr is None:
        receipt("T17_select")
        lr = read(OUT / "jobs/T17_select/SELECTION.json")[c["arm"]]["lr"]
    model = Reader("icae", c["arm"], c["seed"], adapt=True)
    model.model.train()
    opt = torch.optim.AdamW(
        model.parameters.values(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    )
    steps = c["steps"]
    order = []
    epoch = 0
    while len(order) < steps * 16:
        indices = list(range(len(train)))
        random.Random(c["seed"] + 1000003 * epoch).shuffle(indices)
        order += indices
        epoch += 1
    np.save(folder / "ORDER.npy", np.array(order[: steps * 16], dtype=np.int64))

    @torch.no_grad()
    def validation():
        model.model.eval()
        total = 0
        for start in range(0, len(dev), 4):
            batch = dev[start : start + 4]
            value = model.batch_loss([(r, memory(r), c["arm"]) for r in batch])
            assert torch.isfinite(value)
            total += float(value) * len(batch)
        model.model.train()
        return total / len(dev)

    best = math.inf
    best_step = None
    history = []
    start = time.monotonic()
    warmup = 16 if steps == 256 else 128
    for step in range(steps + 1):
        if step % 128 == 0:
            value = validation()
            history.append(dict(step=step, nll=value))
            if value < best:
                best = value
                best_step = step
                save_file(
                    {n: p.detach().cpu().contiguous() for n, p in model.parameters.items()},
                    str(folder / "best.safetensors"),
                )
            save(folder / "HISTORY.json", history)
            model.check_frozen()
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        s = step + 1
        scale = (
            min(1.0, s / warmup)
            * 0.5
            * (1 + math.cos(math.pi * max(0, s - warmup) / max(1, steps - warmup)))
        )
        for g in opt.param_groups:
            g["lr"] = lr * scale
        total = 0
        for b in range(0, 16, 4):
            batch = [train[i] for i in order[step * 16 + b : step * 16 + b + 4]]
            loss = model.batch_loss([(r, memory(r), c["arm"]) for r in batch]) / 4
            assert torch.isfinite(loss)
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters.values(), 1.0, error_if_nonfinite=True)
        opt.step()
        if s % 8 == 0:
            progress(
                folder,
                "fictional_task_adaptation",
                step=s,
                total=steps,
                loss=total,
                best_dev=best,
                remaining_seconds=(time.monotonic() - start) / s * (steps - s),
            )
    save(
        folder / "FIT.json",
        dict(
            **c,
            lr_selected=lr,
            checkpoint=str(folder / "best.safetensors"),
            checkpoint_sha256=sha(folder / "best.safetensors"),
            best_dev=best,
            best_step=best_step,
            check=model.check_frozen(),
        ),
    )
    return dict(
        files={
            str(folder / n): sha(folder / n)
            for n in ["ORDER.npy", "HISTORY.json", "FIT.json", "best.safetensors"]
        },
        best_dev=best,
        lr=lr,
    )


def select(folder, c):
    choices = {}
    for arm in ARMS:
        candidates = [receipt(f"T17_screen_{arm}_{i}") for i in range(3)]
        v = min(candidates, key=lambda r: (r["best_dev"], r["lr"]))
        choices[arm] = dict(lr=v["lr"], best_dev=v["best_dev"])
    save(folder / "SELECTION.json", choices)
    return dict(files={str(folder / "SELECTION.json"): sha(folder / "SELECTION.json")})


def evaluate(folder, c):
    receipt(c["fit"])
    fit = read(OUT / "jobs" / c["fit"] / "FIT.json")
    rows = [r for r in read(OUT / "jobs/T17_prepare/INPUTS.json") if r["role"] == "confirmation"]
    model = Reader("icae", c["arm"], 112601, adapt=True)
    load_adapter(model, fit)
    model.model.gradient_checkpointing_disable()
    bank = Bank() if c["arm"] == "document" else None
    const = load_file(str(OUT / "jobs/T17_constant/CONSTANT.safetensors"))["constant"]
    path = folder / "PREDICTIONS.jsonl"
    start = time.monotonic()
    with path.open("x") as f, torch.inference_mode():
        for i, r in enumerate(rows):
            memory = bank.get(r["index"]) if bank else const if c["arm"] == "constant" else None
            answer, tokens = model.generate(r["question"], memory)
            own = float(model.loss(r["question"], r["canonical"], memory))
            other = float(model.loss(r["question"], r["alternative"], memory))
            lengths = [
                len(model.tokenizer(v, add_special_tokens=False).input_ids)
                for v in [r["canonical"], r["alternative"]]
            ]
            f.write(
                json.dumps(
                    dict(
                        index=r["index"],
                        pair=r["pair"],
                        world=r["world"],
                        arm=c["arm"],
                        answer=answer,
                        tokens=tokens,
                        nll=own,
                        score=primary_score(answer, r["aliases"]),
                        emits_either=primary_score(answer, [r["canonical"], r["alternative"]])["em"],
                        summed_log_likelihood_margin=other * lengths[1] - own * lengths[0],
                    ),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            if i % 16 == 0:
                f.flush()
                progress(
                    folder,
                    "fictional_confirmation",
                    completed=i + 1,
                    total=len(rows),
                    remaining_seconds=(time.monotonic() - start) / (i + 1) * (len(rows) - i - 1),
                )
    model.check_frozen()
    return dict(files={str(path): sha(path)}, rows=len(rows))


def analyze(folder, c):
    arrays = {}
    absolute = {}
    for arm in ARMS:
        name = f"T17_final_{arm}_eval"
        receipt(name)
        rows = [
            json.loads(l) for l in (OUT / "jobs" / name / "PREDICTIONS.jsonl").read_text().splitlines()
        ]
        pairs = sorted({r["pair"] for r in rows})
        assert len(rows) == 512 and len(pairs) == 256
        lookup = {(r["pair"], r["world"]): r for r in rows}
        arrays[arm] = np.array(
            [[100 * lookup[p, 0]["score"]["em"] * lookup[p, 1]["score"]["em"] for p in pairs]]
        )
        absolute[arm] = dict(
            both_world_exact=float(arrays[arm].mean()),
            world_em=100 * float(np.mean([r["score"]["em"] for r in rows])),
            emits_either_color=100 * float(np.mean([r["emits_either"] for r in rows])),
            nll=float(np.mean([r["nll"] for r in rows])),
        )
    effects = {
        arm: interval(arrays["document"] - arrays[arm], pairs, comparisons=2)
        for arm in ["constant", "closed"]
    }
    save(
        folder / "RESULTS.json",
        dict(
            seed=112601,
            pairs=256,
            absolute=absolute,
            document_minus_control_both_world_exact=effects,
            scope="Conditional fixed-seed task adaptation; paired new bindings. Low scores do not uniquely locate the bottleneck and high scores do not quantify pretraining contamination.",
        ),
    )
    return dict(files={str(folder / "RESULTS.json"): sha(folder / "RESULTS.json")})


def run(folder, c):
    return {
        "prepare": prepare,
        "encode": encode,
        "constant": constant,
        "fit": fit,
        "select": select,
        "evaluate": evaluate,
        "analyze": analyze,
    }[c["task"]](folder, c)
