"""Randomized paired fact bindings with identical token multisets and fixed length."""

import random
import time

import torch
from transformers import AutoTokenizer

from qa.core import ASSETS, identity, now, owned, read, save, sha

from .dataset import OUT
from .evaluate import load_adapter
from .fit import verify_freeze as check
from .modeling import NativeQA
from .reader import Reader
from .scoring import score


def run_name(architecture, arm, seed):
    spec = read(OUT / "EXPERIMENT.json")
    if spec["shared_references"] and arm in ["closed", "full"]:
        architecture = "xrag"
    return f"final_{architecture}_{arm}_seed{seed}"


def prepare():
    path = OUT / "facts/INPUTS.json"
    assert not path.exists()
    tokenizer = AutoTokenizer.from_pretrained(
        str(ASSETS / "models/mistral-7b-instruct-v0.2"), use_fast=False, local_files_only=True
    )

    def tokens(text):
        return tokenizer(text, add_special_tokens=False).input_ids

    colors = ["red", "blue", "green", "white", "black", "yellow", "orange", "purple"]
    lengths = [len(tokens(" " + c)) for c in colors]
    assert len(set(lengths)) == 1, lengths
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
    filler = tokens(
        " This bulletin describes temporary administrative assignments. It records the present assignments only and does not describe earlier or later schedules."
        * 100
    )
    rng = random.Random(11262617)
    pairs = []
    for pair in range(320):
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
            ids = [1] + filler[:prefix] + tokens(statement)
            assert len(ids) < 1024, (pair, len(ids))
            ids += filler[: 1024 - len(ids)]
            worlds.append(
                dict(
                    world=world,
                    question=question,
                    context_ids=ids,
                    canonical=mapping[target],
                    aliases=[mapping[target]],
                    alternative=(changed if world == 0 else assigned)[target],
                )
            )
        assert sorted(worlds[0]["context_ids"]) == sorted(worlds[1]["context_ids"])
        assert worlds[0]["canonical"] != worlds[1]["canonical"]
        pairs.append(
            dict(
                pair=pair,
                role="development" if pair < 64 else "confirmation",
                prefix_tokens=prefix,
                worlds=worlds,
            )
        )
    save(path, pairs)
    save(
        OUT / "facts/PROTOCOL.json",
        dict(
            time=now(),
            input_sha256=sha(path),
            pairs=320,
            development_pairs=64,
            confirmation_pairs=256,
            intervention="Swap two person-color assignments while keeping question, all tokens as a multiset, length and interface fixed; randomized new bindings, no manual labels.",
            primary="Five matched seeds. Both-world exact correctness and corresponding answer change; signed summed log-likelihood margin for the two gold codes. Paired intervention, not a unique fraction of all information.",
            full_text_control="Report all cases. Development both-world exact accuracy >=80% is required to describe the task as a successful positive control; failure does not filter questions or change assignments.",
            scope="Controlled fictional bindings, not evidence of natural-task generalization or pretraining decontamination.",
            confirmation_outcomes_accessed=False,
        ),
    )


def evaluate(architecture, arm, seed):
    folder = OUT / "facts" / f"{architecture}_{arm}_{seed}"
    if (folder / "COMPLETED.json").exists():
        return
    with owned(folder), torch.no_grad():
        check()
        torch.set_num_threads(2)
        protocol = read(OUT / "facts/PROTOCOL.json")
        assert sha(OUT / "facts/INPUTS.json") == protocol["input_sha256"]
        receipt = read(OUT / "runs" / run_name(architecture, arm, seed) / "COMPLETED.json")
        actual_architecture = receipt["config"]["architecture"]
        model = Reader(actual_architecture, arm, seed, adapt=True)
        load_adapter(model, receipt)
        constant = None
        if arm == "constant":
            from safetensors.torch import load_file

            constant = load_file(str(OUT / "controls" / f"{architecture}_constant.safetensors"))[
                "constant"
            ]
        encoder = NativeQA(architecture) if arm == "document" else None
        records = []
        pairs = read(OUT / "facts/INPUTS.json")
        start = time.monotonic()
        for pair in pairs:
            for row in pair["worlds"]:
                memory = constant
                if encoder is not None:
                    ids = row["context_ids"] + (
                        [encoder.encoder_tokenizer.eos_token_id] if architecture == "xrag" else []
                    )
                    memory = encoder.encode_token_ids(ids)
                full = {"token_ids": row["context_ids"][1:]} if arm == "full" else None
                answer, tokens = model.generate(row["question"], memory, full)
                own = float(model.loss(row["question"], row["canonical"], memory, full))
                other = float(model.loss(row["question"], row["alternative"], memory, full))
                own_total = own * len(
                    model.tokenizer(row["canonical"], add_special_tokens=False).input_ids
                )
                other_total = other * len(
                    model.tokenizer(row["alternative"], add_special_tokens=False).input_ids
                )
                records.append(
                    dict(
                        pair=pair["pair"],
                        role=pair["role"],
                        prefix_tokens=pair["prefix_tokens"],
                        world=row["world"],
                        architecture=architecture,
                        arm=arm,
                        answer=answer,
                        tokens=tokens,
                        gold=row["canonical"],
                        alternative=row["alternative"],
                        score=score(answer, row["aliases"]),
                        summed_log_likelihood_margin=other_total - own_total,
                    )
                )
            if len(records) % 16 == 0:
                save(
                    folder / "progress.json",
                    dict(
                        time=now(),
                        completed=len(records),
                        total=2 * len(pairs),
                        seconds_per_world=(time.monotonic() - start) / len(records),
                    ),
                )
        save(folder / "PREDICTIONS.json", records)
        check()
        save(
            folder / "COMPLETED.json",
            dict(
                time=now(),
                status="paired_fact_predictions_complete",
                rows=len(records),
                predictions_sha256=sha(folder / "PREDICTIONS.json"),
                checkpoint_sha256=receipt["checkpoint_sha256"],
                protocol_sha256=sha(OUT / "facts/PROTOCOL.json"),
                **identity(),
            ),
        )
