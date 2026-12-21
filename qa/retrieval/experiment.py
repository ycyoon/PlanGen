"""Frozen parent predictors; all new GPU work is encoding or inference."""

import hashlib
import json
import math
import statistics
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from qa.core import read, save, sha
from qa.qasper.experiment import Predictor, cache_load, metrics, rows

from .common import OUT, PARENT, SHARDS, donor_indices, verify
from .retrieval import QUERY_PREFIX


def text_hash(s):
    return hashlib.sha256(s.encode()).hexdigest()


def ids_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def encode(job, dest, status):
    from transformers import AutoTokenizer

    from qa.core import VENDOR, model_dir

    sys.path.insert(0, str(VENDOR / "xRAG/src/model/SFR"))
    from modeling_sfr import SFR

    tok = AutoTokenizer.from_pretrained(
        str(model_dir("Salesforce/SFR-Embedding-Mistral")), local_files_only=True
    )
    model = (
        SFR.from_pretrained(
            str(model_dir("Salesforce/SFR-Embedding-Mistral")),
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .cuda()
        .eval()
    )
    model.requires_grad_(False)
    if job["stage"] == "retrieval":
        data = read(OUT / "RETRIEVAL_INPUTS.json")
        panels = {k: data[k] for k in ("paragraphs", "questions")}
        dependency = None
    else:
        rec = read(OUT / "RETRIEVAL.json")
        assert rec["source_sha256"] == verify() and rec["inputs_sha256"] == sha(OUT / "INPUTS.json")
        panels = rec["contexts"]
        dependency = sha(OUT / "RETRIEVAL.json")
    values = {}
    indices = {}
    count = 0
    start = time.monotonic()
    with torch.no_grad():
        for name, panel in panels.items():
            vv = []
            ii = []
            for i in range(job["shard"], len(panel), SHARDS):
                row = panel[i]
                if name == "questions":
                    text = QUERY_PREFIX + row["question"]
                else:
                    text = row["text"]
                ids = tok(text, add_special_tokens=True).input_ids[
                    : 4096 if job["stage"] == "retrieval" else 2048
                ]
                if job["stage"] == "context":
                    assert ids == row["input_ids"] and ids_hash(ids) == row["visible_ids_sha256"]
                x = torch.tensor([ids], device="cuda")
                v = model.get_doc_embedding(input_ids=x, attention_mask=torch.ones_like(x))
                assert v.shape == (1, 4096) and torch.isfinite(v).all()
                if count == 0:
                    assert torch.equal(
                        v, model.get_doc_embedding(input_ids=x, attention_mask=torch.ones_like(x))
                    )
                # Float32 storage also supports independent CPU safetensors reading.
                vv.append(v[0].float().cpu())
                ii.append(
                    dict(
                        index=i,
                        paper_id=row["paper_id"],
                        key=row.get("key"),
                        text_sha256=text_hash(text),
                        visible_ids_sha256=ids_hash(ids),
                    )
                )
                count += 1
                if count % 4 == 0:
                    status(
                        "encoding",
                        condition=name,
                        completed=count,
                        seconds_per_item=(time.monotonic() - start) / count,
                    )
            values[name] = torch.stack(vv).contiguous()
            indices[name] = ii
    save_file(values, str(dest / "encoder.safetensors"))
    save(dest / "INDEX.json", indices)
    return dict(
        cache_sha256=sha(dest / "encoder.safetensors"),
        index_sha256=sha(dest / "INDEX.json"),
        embeddings=count,
        retrieval_sha256=dependency,
    )


def load_context(policy):
    contexts = read(OUT / "RETRIEVAL.json")["contexts"][policy]
    values = torch.empty((len(contexts), 4096), dtype=torch.bfloat16)
    seen = set()
    receipts = {}
    for s in range(SHARDS):
        dest = OUT / "jobs" / f"context--{s}"
        r = read(dest / "COMPLETED.json")
        assert r["source_sha256"] == sha(OUT / "SOURCE_MANIFEST.json")
        assert r["cache_sha256"] == sha(dest / "encoder.safetensors") and r["index_sha256"] == sha(
            dest / "INDEX.json"
        )
        assert r["retrieval_sha256"] == sha(OUT / "RETRIEVAL.json")
        receipts[str(s)] = sha(dest / "COMPLETED.json")
        v = load_file(str(dest / "encoder.safetensors"))[policy]
        idx = read(dest / "INDEX.json")[policy]
        for n, meta in enumerate(idx):
            i = meta["index"]
            assert i not in seen and i % SHARDS == s
            assert (
                meta["key"] == contexts[i]["key"]
                and meta["visible_ids_sha256"] == contexts[i]["visible_ids_sha256"]
            )
            seen.add(i)
            values[i] = v[n].to(torch.bfloat16)
    assert seen == set(range(len(contexts))) and torch.isfinite(values).all()
    return values, receipts


def parameter_hash(p):
    h = hashlib.sha256()
    for n, v in p.model.named_parameters():
        if n.startswith("projector."):
            h.update(n.encode())
            h.update(v.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def evaluate(p, panel, vectors, conditions, dest, status, context=None, meanhash=None):
    partners = donor_indices(panel)
    result = {}
    summaries = {}
    for condition in conditions:
        begin = time.monotonic()
        records = []
        path = dest / (condition + ".jsonl")
        with torch.no_grad(), path.open("x", buffering=1) as f:
            for i, row in enumerate(panel):
                j = partners[i] if condition == "swap" else i
                v = vectors[j]
                nll = float(p.loss(row, v))
                prediction, ids = p.generate(row, v)
                assert math.isfinite(nll)
                item = dict(
                    key=row["key"],
                    paper_id=row["paper_id"],
                    nll=nll,
                    prediction=prediction,
                    prediction_ids=ids,
                    **metrics(prediction, row["aliases"]),
                    canonical=row["canonical"],
                    target_ids=row["target_ids"],
                    evidence_sha256=row["evidence_sha256"],
                    condition=condition,
                    encoder_input_sha256=context[j]["visible_ids_sha256"] if context else meanhash,
                )
                if condition == "swap":
                    item["partner"] = panel[j]["key"]
                records.append(item)
                f.write(json.dumps(item) + "\n")
                if i % 4 == 0:
                    status(
                        "evaluation",
                        condition=condition,
                        completed=i + 1,
                        total=len(panel),
                        seconds_per_item=(time.monotonic() - begin) / (i + 1),
                    )
        result[condition] = sha(path)
        summaries[condition] = {k: statistics.mean(r[k] for r in records) for k in ("f1", "em", "nll")}
        summaries[condition].update(
            items=len(records),
            mean_generated_tokens=statistics.mean(len(r["prediction_ids"]) for r in records),
        )
    return dict(raw_sha256=result, summaries=summaries)


def execute(job, dest, status):
    if job["stage"] in ("retrieval", "context"):
        return encode(job, dest, status)
    parent = PARENT / "jobs" / f"confirm--remote--{job['seed']}"
    receipt = read(parent / "COMPLETED.json")
    selected = read(parent / "SELECTED.json")
    assert (
        receipt["selected"] == selected
        and sha(parent / "selected.safetensors") == selected["checkpoint_sha256"]
    )
    p = Predictor()
    sd = load_file(str(parent / "selected.safetensors"), device="cuda")
    params = {n: v for n, v in p.model.named_parameters() if n.startswith("projector.")}
    assert set(params) == set(sd)
    with torch.no_grad():
        for n, v in params.items():
            v.copy_(sd[n])
            assert torch.equal(v, sd[n])
    del sd
    before = parameter_hash(p)
    assert not any(v.requires_grad for v in p.model.parameters())
    panel = rows("test")
    assert len(panel) == 979
    if job["stage"] == "mean":
        cached, provenance = cache_load()
        vectors = cached["test_constant"]
        result = evaluate(
            p, panel, vectors, ["mean"], dest, status, meanhash=provenance["train_only_mean_sha256"]
        )
    else:
        vectors, caches = load_context(job["policy"])
        context = read(OUT / "RETRIEVAL.json")["contexts"][job["policy"]]
        assert all(x["key"] == y["key"] for x, y in zip(panel, context))
        provenance = dict(context_cache_receipts=caches, retrieval_sha256=sha(OUT / "RETRIEVAL.json"))
        result = evaluate(p, panel, vectors, ["intact", "swap"], dest, status, context=context)
    assert parameter_hash(p) == before
    return dict(
        **result,
        **provenance,
        checkpoint_sha256=sha(parent / "selected.safetensors"),
        parent_receipt_sha256=sha(parent / "COMPLETED.json"),
        parent_selected_sha256=sha(parent / "SELECTED.json"),
        loaded_parameters_sha256=before,
        parameters_unchanged=True,
        new_training=False,
    )
