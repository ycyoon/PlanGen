"""Test both people under each color assignment and shorten the xRAG input."""

import argparse
import re
import torch
from safetensors.torch import load_file, save_file
from qa.core import RUN, ASSETS, sha, read, save, owned
from qa.popqa.modeling import NativeQA
from qa.popqa.reader import Reader
from .decode import run

W = RUN / "cross"
J = RUN / "popqa"
T = RUN / "extensions/jobs"


def prepare():
    from transformers import AutoTokenizer

    a = ASSETS / "models"
    t = AutoTokenizer.from_pretrained(
        a / "mistral-7b-instruct-v0.2", use_fast=False, local_files_only=True
    )
    u = AutoTokenizer.from_pretrained(
        a / "Salesforce--SFR-Embedding-Mistral", local_files_only=True
    )
    assert (
        sha(J / "facts/INPUTS.json") == read(J / "facts/PROTOCOL.json")["input_sha256"]
    )
    data = [x for x in read(J / "facts/INPUTS.json") if x["role"] == "confirmation"]
    old = {
        (x["pair"], x["world"]): x
        for x in read(T / "T17_prepare/INPUTS.json")
        if x["role"] == "confirmation"
    }
    chunks = {}
    for i in range(4):
        d = (T / f"T17_encode_{i}").resolve()
        idx = d / "INDEX.json"
        assert sha(idx) == read(d / "COMPLETED.json")["files"][str(idx)]
        for c in read(idx):
            for j, n in enumerate(c["indices"]):
                chunks[n] = dict(path=c["path"], hash=c["sha256"], offset=j)
    out = []
    for x in data:
        q = []
        for y in x["worlds"]:
            z = old[x["pair"], y["world"]]
            assert all(
                y[k] == z[k]
                for k in ("question", "context_ids", "canonical", "alternative")
            )
            text = t.decode(y["context_ids"], skip_special_tokens=True)
            line = re.findall(
                r"([A-Z][a-z]+ [A-Z][a-z]+) has the color code (\w+)\.", text
            )
            assert len(line) == 8
            persons = [
                next(n for n, c in line if c == y[key])
                for key in ("canonical", "alternative")
            ]
            questions = [
                "According to this bulletin, what is the color code assigned to "
                + n
                + "?"
                for n in persons
            ]
            assert questions[0] == y["question"]
            statement = (
                "The following color codes were assigned randomly for this fictional bulletin. These are the complete current assignments. "
                + " ".join(n + " has the color code " + c + "." for n, c in line)
            )
            assert statement in text
            short = [1] + t(" " + statement, add_special_tokens=False).input_ids
            off = 1 + x["prefix_tokens"]
            assert (
                short[1:] == y["context_ids"][off : off + len(short) - 1]
                and len(short) + 1 <= 180
            )
            q.append(
                dict(
                    pair=x["pair"],
                    world=y["world"],
                    prefix=x["prefix_tokens"],
                    questions=questions,
                    colors=[y["canonical"], y["alternative"]],
                    long=y["context_ids"],
                    short=short,
                    cache=chunks[z["index"]],
                )
            )
        assert (
            q[0]["questions"] == q[1]["questions"]
            and q[0]["colors"] == q[1]["colors"][::-1]
        )
        assert (
            sum(a != b for a, b in zip(q[0]["short"], q[1]["short"], strict=True)) == 2
        )
        out += q
    assert len(out) == 512
    save(W / "inputs/bulletin.json", out)
    print(
        "bulletin",
        len(out),
        min(len(x["short"]) for x in out),
        max(len(x["short"]) for x in out),
        flush=True,
    )
    raw = read(ASSETS / "raw/popqa.json")
    rows = {r["index"]: r for r in read(J / "data/encoder_inputs.json")}
    pp = []
    for n in read(J / "controls/ELIGIBLE_ROLES.json")["roles"]["confirmation"]:
        x = rows[n]
        p0 = raw[n]["passages"][0]
        assert x["context"].startswith(p0) and raw[n]["question"] == x["question"]
        ids = u(p0, max_length=180, truncation=True, add_special_tokens=True).input_ids
        assert ids[0] == 1 and ids[-1] == 2
        pp.append(
            dict(key=x["key"], question=x["question"], aliases=x["aliases"], ids=ids)
        )
    assert len(pp) == 3560
    save(W / "inputs/pop.json", pp)
    print("pop", len(pp))
    save(
        W / "inputs/sha.json",
        {k: sha(W / "inputs" / k) for k in ("bulletin.json", "pop.json")},
    )


def status(**values):
    print(values, flush=True)


@torch.inference_mode()
def encode():
    d = W
    (d / "mem").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    status(phase="loading")
    inputs = read(d / "inputs/sha.json")
    for p, h in inputs.items():
        assert sha(d / "inputs" / p) == h
    rows = read(d / "inputs/bulletin.json")
    model = NativeQA("xrag")
    status(phase="ready", model=torch.cuda.memory_allocated())
    for mode in ("short", "long", "pop"):
        output = d / "mem" / f"{mode}.safetensors"
        if output.with_suffix(".json").exists():
            assert sha(output) == read(output.with_suffix(".json"))["sha"]
            continue
        if mode == "pop":
            seq = [x["ids"] for x in read(d / "inputs/pop.json")]
        else:
            seq = [x[mode] + [model.encoder_tokenizer.eos_token_id] for x in rows]
        b = 8 if mode == "long" else 32
        order = sorted(range(len(seq)), key=lambda k: len(seq[k]))
        out = torch.empty(len(seq), 1, 4096, dtype=torch.bfloat16)
        for a in range(0, len(seq), b):
            sub = order[a : a + b]
            toks = [torch.tensor(seq[i]) for i in sub]
            batch = torch.nn.utils.rnn.pad_sequence(
                toks, batch_first=True, padding_value=0
            ).cuda()
            mask = (
                (
                    torch.arange(batch.size(1))[None, :]
                    < torch.tensor([len(z) for z in toks])[:, None]
                )
                .long()
                .cuda()
            )
            enc = model.encoder.get_doc_embedding(input_ids=batch, attention_mask=mask)
            v = model.model.projector(enc).view(len(sub), 1, 4096)
            assert torch.isfinite(v).all()
            out[sub] = v.cpu()
            if a == 0:
                check = model.encode_token_ids(seq[sub[0]])
                sim = torch.nn.functional.cosine_similarity(
                    check.float().flatten(), v[0].cpu().flatten().float(), dim=0
                ).item()
                print("one vs batch", mode, sim)
                assert sim > 0.99
            if a % (8 * b) == 0:
                status(phase=mode, count=a + len(sub), total=len(seq))
        save_file({"memory": out}, str(output))
        save(
            output.with_suffix(".json"),
            dict(sha=sha(output), n=len(seq), inputs=inputs, code=sha(__file__)),
        )
        status(phase=mode, count=len(seq), total=len(seq))
    status(phase="complete", peak=torch.cuda.max_memory_allocated())


def load(tag, model):
    f = (
        T / "T17_final_document/FIT.json"
        if tag == "icae_bulletin"
        else J / "runs" / tag / "COMPLETED.json"
    )
    r = read(f)
    assert sha(r["checkpoint"]) == r["checkpoint_sha256"]
    w = load_file(r["checkpoint"])
    assert w.keys() == model.parameters.keys()
    with torch.no_grad():
        for k, v in w.items():
            model.parameters[k].copy_(v)
    model.model.eval()
    return r["checkpoint_sha256"]


def tasks(arch, arm):
    seeds = list(range(112601, 112606))
    if arch == "icae" and arm == "document":
        yield "long", "icae_bulletin"
    for mode in ["long"] if arch == "icae" else ["short", "long", "pop"]:
        for i in seeds:
            yield mode, f"final_{arch}_{arm}_seed{i}"


def mem(mode, arch, arm, facts, source):
    if arm == "full":
        return None
    if arch == "icae":
        index = {}
        for i, rec in enumerate(facts):
            f = rec["cache"]
            index.setdefault(f["path"], []).append((i, f["offset"], f["hash"]))
        v = torch.empty((512, 256, 4096), dtype=torch.bfloat16)
        for path, rows in index.items():
            assert sha(path) == rows[0][2]
            block = load_file(path)["document"]
            for idx, off, h in rows:
                v[idx] = block[off]
        return v.cuda()
    p = W / "mem" / f"{mode}.safetensors"
    receipt = read(p.with_suffix(".json"))
    assert sha(p) == receipt["sha"] and receipt["inputs"] == source
    return load_file(p, device="cuda")["memory"]


def evaluate(arch, arm):
    torch.set_num_threads(2)
    source = read(W / "inputs/sha.json")
    for p, h in source.items():
        assert sha(W / "inputs" / p) == h
    facts = read(W / "inputs/bulletin.json")
    pop = read(W / "inputs/pop.json")
    model = Reader(arch, arm, 112601, adapt=True)
    model.model.gradient_checkpointing_disable()
    model.model.eval()
    mode0 = None
    for mode, tag in tasks(arch, arm):
        out = W / "results" / (mode + "_" + tag)
        with owned(out):
            if (out / "COMPLETED.json").exists():
                r = read(out / "COMPLETED.json")
                assert r["inputs"] == source and sha(out / "rows.json") == r["sha"]
                continue
            if mode != mode0:
                values = mem(mode, arch, arm, facts, source)
                mode0 = mode
            h = load(tag, model)
            size = (
                10
                if mode == "long" and arm == "full"
                else (20 if arch == "icae" else (48 if arm == "full" else 96))
            )
            results = run(
                model, values, mode, arm, pop if mode == "pop" else facts, size, status
            )
            assert len(results) == (3560 if mode == "pop" else 1024)
            save(out / "rows.json", results)
            save(
                out / "COMPLETED.json",
                dict(
                    sha=sha(out / "rows.json"),
                    inputs=source,
                    checkpoint=h,
                    n=len(results),
                    size=size,
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "encode", "evaluate"))
    args = p.parse_args()
    if args.stage == "prepare":
        prepare()
    if args.stage == "encode":
        encode()
    if args.stage == "evaluate":
        for arch in ("xrag", "icae"):
            for arm in ("document", "full"):
                evaluate(arch, arm)
