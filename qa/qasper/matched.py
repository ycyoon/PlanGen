"""Frozen QASPER reader. Use the same row order for every projection at each instruction."""

import json, time, hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file
from transformers import DynamicCache
import qa.qasper.experiment as qa
import qa.retrieval.experiment as retrieval
from qa.retrieval.common import donor_indices
from qa.xrag.native import adjust_prompt, SHORT_INSTRUCTION
from qa.core import read, save, now, sha
from .refit import loss, groups, encoded
from qa.core import RUN, owned, lines
from .common import SEEDS
import math
import argparse

ROOT = RUN / "qasper_matched"
ARMS = ("remote", "constant", "question")
POL = ["tfidf_k1", "sfr_k1", "tfidf_k3", "sfr_k3"]


def decode(p, batch, vec, zero):
    eos = p.tok.eos_token_id
    lengths = torch.tensor([len(x) for x in batch], device="cuda")
    n = max(len(x) for x in batch)
    b = len(batch)
    padded = torch.tensor([[0] * (n - len(x)) + x for x in batch], device="cuda")
    e = p.model.model.embed_tokens(padded)
    if vec is not None:
        assert all(x.count(p.xid) == 1 for x in batch)
        projected = p.model.projector(vec) if not zero else torch.zeros_like(vec)
        e[
            torch.arange(b, device="cuda"), [n - len(x) + x.index(p.xid) for x in batch]
        ] = projected
    mask = (torch.arange(n, device="cuda")[None, :] >= n - lengths[:, None]).long()
    step = p.model.model
    out = step(
        inputs_embeds=e,
        attention_mask=mask,
        position_ids=(mask.cumsum(1) - 1).clamp_min(0),
        past_key_values=DynamicCache(),
        use_cache=True,
        return_dict=True,
    )
    scores = p.model.lm_head(out.last_hidden_state[:, -1])
    kv = out.past_key_values
    del out, e
    generated = mask.new_full((b, 96), eos)
    finished = torch.zeros(b, device="cuda", dtype=torch.bool)
    for s in range(96):
        token = scores.argmax(-1)
        finished |= token == eos
        token.masked_fill_(finished, eos)
        generated[:, s] = token
        if s == 95 or (s % 4 == 3 and finished.all().item()):
            break
        mask = torch.cat([mask, mask.new_ones(b, 1)], dim=1)
        out = step(
            input_ids=token[:, None],
            attention_mask=mask,
            position_ids=lengths[:, None] + s,
            past_key_values=kv,
            use_cache=True,
            return_dict=True,
        )
        scores = p.model.lm_head(out.last_hidden_state[:, -1])
        kv = out.past_key_values
        del out
    results = []
    for ids in generated.tolist():
        results.append(ids[: ids.index(eos)] if eos in ids else ids)
    return results


def jobs():
    for label in ("closed", "closed_short", "zero"):
        yield label, 0, "fixed"
    for seed in SEEDS:
        for k in ("constant", "question", "remote", *POL):
            for suffix in ("", "_short"):
                yield k + suffix, seed, k if k in ARMS else "remote"
        for k in ("remote", *POL):
            yield k + "_swap", seed, "remote"
        yield "mean", seed, "remote"


work = ROOT
source = ROOT
note = print


def checkpoint(arm, seed, series):
    if series == "earlier":
        fit = qa.OUT / "jobs" / f"confirm--{arm}--{seed}"
        meta = read(fit / "COMPLETED.json")
        assert (meta["job"]["seed"], meta["job"]["arm"], meta["lr"]) == (
            seed,
            arm,
            0.0002,
        )
        cp = fit / "selected.safetensors"
        selected = meta["selected"]
    else:
        fit = source / "fits" / f"{arm}_{seed}"
        meta = read(fit / "COMPLETED.json")
        assert (meta["seed"], meta["arm"], meta["lr"]) == (
            seed,
            arm,
            read(source / "rates.json")[arm]["lr"],
        )
        cp = fit / "best.safetensors"
        selected = meta["best"]
    assert sha(cp) == selected["checkpoint_sha256"]
    return cp, dict(
        arm=arm,
        seed=seed,
        series=series,
        lr=meta["lr"],
        checkpoint=selected["checkpoint_sha256"],
        step=selected["step"],
    )


@torch.inference_mode()
def development(p, cache):
    rows = qa.rows("dev")
    assert len(rows) == 667 and len(set(r["paper_id"] for r in rows)) == 260
    texts = [qa.prompt(r, "compressed") for r in rows]
    inputs = p.tok(texts, add_special_tokens=True).input_ids
    meta = dict(
        dev=sha(qa.OUT / "data/dev.json"),
        prompt=hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
        code=sha(Path(__file__)),
    )
    seq = sorted(range(len(inputs)), key=lambda i: -len(inputs[i]))
    batches = []
    while seq:
        size = min(96, 5632 // len(inputs[seq[0]]))
        assert size > 0
        batches.append(seq[:size])
        seq = seq[size:]
    for seed in SEEDS:
        for arm in ARMS:
            d = work / "dev" / f"{arm}_{seed}"
            if (d / "COMPLETED.json").is_file():
                continue
            with owned(d):
                if (d / "COMPLETED.json").is_file():
                    continue
                vectors = cache["dev_" + arm].cuda()
                recs = {}
                for series in ("earlier", "expanded"):
                    cp, m = checkpoint(arm, seed, series)
                    file = d / (series + ".jsonl")
                    stamp = d / (series + ".json")
                    if stamp.exists():
                        h = read(stamp)
                        assert sha(file) == h["answers"] and all(
                            h[k] == v for k, v in m.items()
                        )
                        recs[series] = h
                        continue
                    p.model.projector.load_state_dict(
                        {
                            k.removeprefix("projector."): v
                            for k, v in load_file(str(cp)).items()
                        },
                        strict=True,
                    )
                    pred = [None] * len(inputs)
                    t = time.monotonic()
                    note(arm, seed, series, 0)
                    for j, index in enumerate(batches):
                        for i, tokens in zip(
                            index,
                            decode(
                                p, [inputs[i] for i in index], vectors[index], False
                            ),
                        ):
                            answer = p.tok.decode(
                                tokens, skip_special_tokens=True
                            ).strip()
                            pred[i] = dict(
                                index=i,
                                key=rows[i]["key"],
                                ids=tokens,
                                answer=answer,
                                **qa.metrics(answer, rows[i]["aliases"]),
                            )
                        if j % 3 == 0 or j + 1 == len(batches):
                            note(
                                arm,
                                seed,
                                series,
                                index and sum(len(b) for b in batches[: j + 1]),
                                round(time.monotonic() - t, 2),
                                torch.cuda.max_memory_reserved() // 1048576,
                            )
                    assert all(pred)
                    file.write_text(
                        "".join(
                            json.dumps(r, allow_nan=False, ensure_ascii=False) + "\n"
                            for r in pred
                        )
                    )
                    recs[series] = dict(
                        **meta, **m, count=len(pred), answers=sha(file), end=now()
                    )
                    save(stamp, recs[series])
                save(d / "COMPLETED.json", recs)


def select():
    # Select one rate per input. No test scores enter this calculation.
    chosen = {}
    gold = qa.rows("dev")
    assert len(gold) == 667
    for arm in ARMS:
        options = []
        for series in ("earlier", "expanded"):
            scores = []
            hashes = {}
            for seed in SEEDS:
                d = ROOT / "dev" / f"{arm}_{seed}"
                m = read(d / "COMPLETED.json")[series]
                path = d / (series + ".jsonl")
                assert m["answers"] == sha(path) and m["dev"] == sha(
                    qa.OUT / "data/dev.json"
                )
                _, expected = checkpoint(arm, seed, series)
                assert all(m[k] == v for k, v in expected.items())
                hashes[str(seed)] = m["checkpoint"]
                per = []
                for i, (row, ref) in enumerate(zip(lines(path), gold, strict=True)):
                    assert row["index"] == i and row["key"] == ref["key"]
                    f = qa.metrics(row["answer"], ref["aliases"])["f1"]
                    assert abs(row["f1"] - f) < 1e-8
                    per.append(f)
                scores.append(math.fsum(per) / len(per))
            options.append(
                dict(
                    series=series,
                    lr=m["lr"],
                    mean=math.fsum(scores) / len(scores),
                    per_seed=scores,
                    checkpoints=hashes,
                )
            )
        chosen[arm] = dict(
            **max(options, key=lambda r: (r["mean"], -r["lr"])), candidates=options
        )
    save(ROOT / "SELECTED.json", chosen)
    return chosen


@torch.inference_mode()
def evaluate(p, cache):
    choices = read(ROOT / "SELECTED.json")
    panel = qa.rows("test")
    partners = donor_indices(panel)
    assert len(panel) == 979 and len(set(x["paper_id"] for x in panel)) == 388
    assert all(
        panel[i]["paper_id"] != panel[j]["paper_id"] for i, j in enumerate(partners)
    )
    assert (
        SHORT_INSTRUCTION
        == "Answer with only the shortest correct answer. Do not explain or repeat the question."
    )

    vecs = {k: cache["test_" + k] for k in ("remote", "question", "constant")}
    vecs["mean"] = vecs["constant"]
    vecs["zero"] = vecs["constant"]
    inputs = encoded(p, panel)
    provenance = dict(
        code=sha(Path(__file__)),
        test=sha(qa.OUT / "data/test.json"),
    )
    context = read(retrieval.OUT / "RETRIEVAL.json")["contexts"]
    for policy in POL:
        assert [r["key"] for r in context[policy]] == [r["key"] for r in panel]
        vecs[policy], provenance[policy] = retrieval.load_context(policy)
    prompts = {}
    for mode in ("closed", "compressed"):
        for style in ("original", "short"):
            texts = [adjust_prompt(qa.prompt(row, mode), style) for row in panel]
            prompts[mode, style] = p.tok(texts, add_special_tokens=True).input_ids
    note("test inputs verified")

    def measure(d, label, seed, arm, series):
        start = time.monotonic()
        v = label.removesuffix("_short").removesuffix("_swap")
        meta = dict(label=label, arm=arm, seed=seed, started=now(), **provenance)
        if seed:
            cp, stamp = checkpoint(arm, seed, series)
            meta["checkpoint"] = stamp["checkpoint"]
            meta["fit"] = sha(cp.parent / "COMPLETED.json")
            state = {
                k.removeprefix("projector."): v for k, v in load_file(str(cp)).items()
            }
            p.model.projector.load_state_dict(state, strict=True)
        vectors = None if v == "closed" else vecs[v].cuda()
        if label.endswith("_swap"):
            vectors = vectors[partners]
        mode = "closed" if v == "closed" else "compressed"
        style = "short" if label.endswith("_short") else "original"
        ids = prompts[mode, style]
        meta["prompt_ids"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        meta["instruction"] = style
        save(d / "setup.json", meta)
        nll = [None] * len(panel)
        if label in ("remote", "constant", "question", "remote_swap"):
            a = torch.empty(len(panel), device="cuda")
            for ix in groups(inputs, range(len(panel)), 1344):
                a[ix] = loss(p, inputs, vectors, ix)
            assert a.isfinite().all()
            nll = a.tolist()
        # Rows with the same prompt length are contiguous. Each row stops at its own EOS.
        todo = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        pred = [None] * len(ids)
        batch = 0
        while todo:
            b = min(96, 5632 // len(ids[todo[0]]))
            assert b > 0
            ix, todo = todo[:b], todo[b:]
            out = decode(
                p,
                [ids[i] for i in ix],
                None if vectors is None else vectors[ix],
                v == "zero",
            )
            for i, tokens in zip(ix, out):
                text = p.tok.decode(tokens, skip_special_tokens=True).strip()
                prefix = p.tok.decode(tokens[:16], skip_special_tokens=True).strip()
                pred[i] = dict(
                    index=i,
                    key=panel[i]["key"],
                    paper_id=panel[i]["paper_id"],
                    ids=tokens,
                    answer=text,
                    f16=qa.metrics(prefix, panel[i]["aliases"])["f1"],
                    nll=nll[i],
                    **qa.metrics(text, panel[i]["aliases"]),
                )
            batch += 1
            if batch == 1 or batch % 3 == 0 or not todo:
                note(
                    label,
                    seed,
                    len(panel) - len(todo),
                    round(time.monotonic() - start, 2),
                    *[
                        torch.cuda.max_memory_reserved(i) // 1048576
                        for i in range(torch.cuda.device_count())
                    ],
                )
        assert all(pred)
        path = d / "answers.jsonl"
        with path.open("w") as f:
            for row in pred:
                f.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
        save(
            d / "COMPLETED.json",
            dict(**meta, end=now(), answers=sha(path), count=len(pred), batches=batch),
        )

    for label, seed, arm in jobs():
        series = ["expanded"]
        if seed and choices[arm]["series"] == "earlier":
            series.append("earlier")
        for name in series:
            d = ROOT / name / f"{label}_{seed}"
            with owned(d):
                if (d / "COMPLETED.json").exists():
                    m = read(d / "COMPLETED.json")
                    assert m["answers"] == sha(d / "answers.jsonl")
                    if seed:
                        assert (
                            m["checkpoint"]
                            == checkpoint(arm, seed, name)[1]["checkpoint"]
                        )
                    continue
                measure(d, label, seed, arm, name)


def main():
    from .refit import screen, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("screen", "fit", "development", "select", "test")
    )
    stage = parser.parse_args().stage
    torch.set_num_threads(2)
    if stage == "screen":
        return screen(ROOT)
    if stage == "select":
        return select()
    cache, _ = qa.cache_load()
    p = qa.Predictor()
    if stage == "fit":
        return run(p, cache, ROOT)
    if stage == "development":
        return development(p, cache)
    return evaluate(p, cache)


if __name__ == "__main__":
    main()
