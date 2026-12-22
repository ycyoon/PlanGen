import collections
import gc
import hashlib
import json
import math
import re
import statistics
import string
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from qa.core import now, read, save, sha

from .common import OUT, SHARDS, rate


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def metrics(pred, answers):
    p = normalize(pred)
    pt = p.split()
    f = []
    for answer in answers:
        a = normalize(answer)
        at = a.split()
        n = sum((collections.Counter(pt) & collections.Counter(at)).values())
        f.append(200 * n / (len(pt) + len(at)) if n else 0.0)
    return dict(f1=max(f), em=100 * float(any(p == normalize(a) for a in answers)))


def rows(split):
    return read(OUT / "data" / f"{split}.json")


def prompt(row, mode="compressed"):
    q = row["question"].rstrip("?").strip() + "?"
    if mode == "closed":
        text = "Answer the questions:\n\nQuestion: " + q + "\n"
    else:
        bg = "<xRAG>" if mode == "compressed" else row["evidence"]
        text = (
            "Refer to the background document and answer the questions:\n\nBackground: "
            + bg
            + "\n\nQuestion: "
            + q
            + "\n"
        )
    return "[INST] " + text + " [/INST] The answer is:"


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
    vals = {}
    indices = {}
    count = 0
    start = time.monotonic()
    with torch.no_grad():
        for split in ("train", "dev", "test"):
            panel = rows(split)
            for arm in ("remote", "question"):
                key = split + "_" + arm
                vv = []
                ii = []
                for i in range(job["shard"], len(panel), SHARDS):
                    row = panel[i]
                    text = row["evidence"] if arm == "remote" else row["question"]
                    ids = tok(text, add_special_tokens=True).input_ids
                    if arm == "remote":
                        assert ids == row["encoder_ids"]
                    x = torch.tensor([ids], device="cuda")
                    v = model.get_doc_embedding(input_ids=x, attention_mask=torch.ones_like(x))
                    assert v.shape == (1, 4096) and torch.isfinite(v).all()
                    if count == 0:
                        assert torch.equal(
                            v, model.get_doc_embedding(input_ids=x, attention_mask=torch.ones_like(x))
                        )
                    vv.append(v[0].cpu())
                    ii.append(
                        dict(
                            index=i,
                            key=row["key"],
                            paper_id=row["paper_id"],
                            visible_ids_sha256=hashlib.sha256(
                                np.asarray(ids, dtype=np.int64).tobytes()
                            ).hexdigest(),
                            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                        )
                    )
                    count += 1
                    if count % 8 == 0:
                        status(
                            "encoding",
                            condition=key,
                            completed=count,
                            seconds_per_item=(time.monotonic() - start) / count,
                        )
                vals[key] = torch.stack(vv).contiguous()
                indices[key] = ii
    save_file(vals, str(dest / "encoder.safetensors"))
    save(dest / "INDEX.json", indices)
    return dict(
        cache_sha256=sha(dest / "encoder.safetensors"),
        index_sha256=sha(dest / "INDEX.json"),
        embeddings=count,
    )


def cache_load():
    values = {
        f"{s}_{a}": torch.empty((len(rows(s)), 4096), dtype=torch.bfloat16)
        for s in ("train", "dev", "test")
        for a in ("remote", "question")
    }
    seen = {k: set() for k in values}
    receipts = {}
    data = {s: rows(s) for s in ("train", "dev", "test")}
    for shard in range(SHARDS):
        d = OUT / "jobs" / f"cache--{shard}"
        r = read(d / "COMPLETED.json")
        assert (
            r["source_sha256"] == sha(OUT / "SOURCE_MANIFEST.json")
            and r["cache_sha256"] == sha(d / "encoder.safetensors")
            and r["index_sha256"] == sha(d / "INDEX.json")
        )
        v = load_file(str(d / "encoder.safetensors"))
        idx = read(d / "INDEX.json")
        receipts[str(shard)] = sha(d / "COMPLETED.json")
        for k in values:
            for n, x in enumerate(idx[k]):
                i = x["index"]
                assert i not in seen[k] and data[k.split("_")[0]][i]["key"] == x["key"]
                values[k][i] = v[k][n]
                seen[k].add(i)
    assert all(seen[k] == set(range(len(v))) for k, v in values.items())
    mean = values["train_remote"].double().mean(0).float().to(torch.bfloat16)
    meanhash = hashlib.sha256(mean.float().numpy().tobytes()).hexdigest()
    for split in ("train", "dev", "test"):
        values[split + "_constant"] = mean.unsqueeze(0).expand(len(data[split]), -1)
    return values, dict(
        cache_receipts=receipts, train_only_mean_sha256=meanhash, training_items=len(data["train"])
    )


class Predictor:
    def __init__(self):
        from transformers import AutoTokenizer

        from qa.core import VENDOR, model_dir

        sys.path.insert(0, str(VENDOR / "xRAG/src/model/xMistral"))
        from modeling_xmistral import XMistralForCausalLM

        self.tok = AutoTokenizer.from_pretrained(
            str(model_dir("Hannibal046/xrag-7b")),
            local_files_only=True,
            use_fast=False,
            add_eos_token=False,
        )
        self.model = (
            XMistralForCausalLM.from_pretrained(
                str(model_dir("Hannibal046/xrag-7b")),
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .cuda()
            .eval()
        )
        self.model.requires_grad_(False)
        self.xid = self.tok.convert_tokens_to_ids("<xRAG>")
        assert self.xid != self.tok.unk_token_id
        self.model.set_xrag_token_id(self.xid)
        self.prompt_cache = {}

    def embeddings(self, row, vector=None, zeroed=False, mode="compressed", with_answer=False):
        key = (row["key"], mode)
        if key not in self.prompt_cache:
            self.prompt_cache[key] = self.tok(prompt(row, mode), add_special_tokens=True).input_ids
        pids = self.prompt_cache[key]
        ids = pids + (row["target_ids"] if with_answer else [])
        x = torch.tensor([ids], device="cuda")
        e = self.model.model.embed_tokens(x)
        if mode == "compressed":
            assert pids.count(self.xid) == 1
            v = self.model.projector(vector.view(1, -1).to(device="cuda", dtype=e.dtype))
            if zeroed:
                v = v * 0
            # Index assignment preserves gradient to projector and fixed prompt embeddings.
            e = e.clone()
            e[:, pids.index(self.xid), :] = v
        return e, len(pids)

    def loss(self, row, vector=None, zeroed=False, mode="compressed"):
        e, n = self.embeddings(row, vector, zeroed, mode, True)
        h = self.model.model(inputs_embeds=e, use_cache=False, return_dict=True).last_hidden_state[
            :, n - 1 : -1
        ]
        z = self.model.lm_head(h).float().reshape(-1, self.model.config.vocab_size)
        return F.cross_entropy(z, torch.tensor(row["target_ids"], device="cuda"))

    @torch.no_grad()
    def generate(self, row, vector=None, zeroed=False, mode="compressed"):
        e, _ = self.embeddings(row, vector, zeroed, mode)
        result = self.model.model(inputs_embeds=e, use_cache=True, return_dict=True)
        ids = []
        for i in range(96):
            token = int(self.model.lm_head(result.last_hidden_state[:, -1]).float().argmax(-1))
            if token == self.tok.eos_token_id:
                break
            ids.append(token)
            if i < 95:
                result = self.model.model(
                    input_ids=torch.tensor([[token]], device="cuda"),
                    past_key_values=result.past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
        return self.tok.decode(ids, skip_special_tokens=True).strip(), ids


def evaluate(p, panel, vectors, conditions, dest, prefix, status):
    raw = {}
    summaries = {}
    swap = {}
    for i, row in enumerate(panel):
        if "swap" in conditions:
            swap[i] = next(
                (i + j) % len(panel)
                for j in range(1, len(panel))
                if panel[(i + j) % len(panel)]["paper_id"] != row["paper_id"]
            )
    with torch.no_grad():
        for condition in conditions:
            vals = []
            start = time.monotonic()
            path = dest / f"{prefix}{condition}.jsonl"
            with path.open("x", buffering=1) as f:
                for i, row in enumerate(panel):
                    mode = condition if condition in ("full", "closed") else "compressed"
                    v = None if vectors is None else vectors[swap[i] if condition == "swap" else i]
                    nll = float(p.loss(row, v, condition == "zeroed", mode))
                    pred, ids = p.generate(row, v, condition == "zeroed", mode)
                    assert math.isfinite(nll)
                    r = dict(
                        key=row["key"],
                        paper_id=row["paper_id"],
                        nll=nll,
                        prediction=pred,
                        prediction_ids=ids,
                        **metrics(pred, row["aliases"]),
                        canonical=row["canonical"],
                        target_ids=row["target_ids"],
                        evidence_sha256=row["evidence_sha256"],
                    )
                    if condition == "swap":
                        r["partner"] = panel[swap[i]]["key"]
                    vals.append(r)
                    f.write(json.dumps(r) + "\n")
                    if i % 4 == 0:
                        status(
                            "evaluation",
                            condition=prefix + condition,
                            completed=i + 1,
                            total=len(panel),
                            seconds_per_item=(time.monotonic() - start) / (i + 1),
                        )
            raw[condition] = sha(path)
            summaries[condition] = {k: statistics.mean(r[k] for r in vals) for k in ("nll", "f1", "em")}
            summaries[condition]["items"] = len(vals)
    return dict(raw_sha256=raw, summaries=summaries)


def execute(job, dest, status):
    if job["stage"] == "cache":
        return encode(job, dest, status)
    stage = job["stage"]
    arm = job["arm"]
    p = Predictor()
    if arm == "reference":
        panel = rows("dev")[:128] if stage == "preflight" else rows("test")
        return evaluate(p, panel, None, ["full", "closed"], dest, "", status)
    cached, provenance = cache_load()
    if stage == "preflight":
        return dict(
            **evaluate(p, rows("dev")[:128], cached["dev_remote"][:128], ["intact"], dest, "", status),
            **provenance,
        )
    from qa.qasper.optimizer import Optimizer

    for v in p.model.projector.parameters():
        v.requires_grad_(True)
    params = {n: v for n, v in p.model.named_parameters() if v.requires_grad}
    assert (
        all(n.startswith("projector.") for n in params)
        and sum(v.numel() for v in params.values()) == 33562624
    )
    ih = hashlib.sha256()
    for n, v in params.items():
        ih.update(n.encode())
        ih.update(v.detach().float().cpu().numpy().tobytes())
    save(
        dest / "INITIAL.json",
        dict(trainable_sha256=ih.hexdigest(), parameters=33562624, seed=job["seed"]),
    )
    train = rows("train")
    dev = rows("dev")[:128]
    vectors = cached["train_" + arm]
    with torch.no_grad():
        a = p.loss(train[0], vectors[0])
        b = p.loss(train[0], vectors[0])
        assert torch.equal(a, b) and torch.isfinite(a)
        q = dict(train[0], evidence="This text is unavailable to compressed decoder.")
        assert torch.equal(a, p.loss(q, vectors[0]))
    p.loss(train[0], vectors[0]).backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params.values())
    assert any(v.grad.abs().max() > 0 for v in params.values())
    for v in params.values():
        v.grad = None
    save(
        dest / "PREFLIGHT_PASSED.json",
        dict(time=now(), finite_gradients=True, deterministic=True, no_direct_document_tokens=True),
    )
    lr = job["lr"] if stage == "screen" else read(OUT / "SELECTION.json")["selected"][arm]["lr"]
    budget = job["updates"]
    steps = (
        job.get("screen_steps", [0, 32, 64, 128])
        if stage == "screen"
        else [0, 128, 256, 384, 512]
    )
    save(
        dest / "CONFIG.json",
        dict(
            job=job,
            lr=lr,
            wd=0,
            batch=16,
            updates=budget,
            dev_steps=steps,
            train_items=len(train),
            dev_items=128,
            selection_sha256=sha(OUT / "SELECTION.json") if stage == "confirm" else None,
            **provenance,
        ),
    )
    selected = None
    records = []

    def development(step):
        nonlocal selected
        vals = []
        path = dest / f"dev_{step}.jsonl"
        with torch.no_grad(), path.open("x", buffering=1) as f:
            for i, row in enumerate(dev):
                nll = float(p.loss(row, cached["dev_" + arm][i]))
                assert math.isfinite(nll)
                vals.append(nll)
                f.write(
                    json.dumps(
                        dict(
                            key=row["key"],
                            paper_id=row["paper_id"],
                            target_ids=row["target_ids"],
                            nll=nll,
                        )
                    )
                    + "\n"
                )
                if i % 16 == 0:
                    status("development", step=step, completed=i + 1, total=len(dev))
        rec = dict(step=step, nll=statistics.mean(vals), raw_sha256=sha(path))
        records.append(rec)
        if selected is None or (rec["nll"], step) < (selected["nll"], selected["step"]):
            save_file(
                {n: v.detach().cpu().contiguous() for n, v in params.items()},
                str(dest / "selected.safetensors"),
            )
            selected = dict(rec, checkpoint_sha256=sha(dest / "selected.safetensors"))
            save(dest / "SELECTED.json", selected)
        save(dest / "DEVELOPMENT.json", records)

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
            total = 0
            for j, i in enumerate(batch):
                loss = p.loss(train[i], vectors[i])
                assert torch.isfinite(loss)
                total += float(loss.detach())
                (loss / 16).backward()
                opt.accumulate()
                if j % 4 == 0:
                    status("training", steps_completed=step, total_steps=budget, microbatch=j)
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
    torch.cuda.empty_cache()
    save_file(
        {n: v.detach().cpu().contiguous() for n, v in params.items()}, str(dest / "final.safetensors")
    )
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
    receipt = dict(
        lr=lr,
        wd=0,
        selected=selected,
        training_sha256=sha(dest / "training.jsonl"),
        trained_sha256=sha(dest / "TRAINED.json"),
        development_sha256=sha(dest / "DEVELOPMENT.json"),
        initial_sha256=sha(dest / "INITIAL.json"),
        **provenance,
    )
    if stage == "confirm":
        # No test until all nine LR screens are frozen in SELECTION.
        sd = load_file(str(dest / "selected.safetensors"), device="cuda")
        assert set(sd) == set(params)
        with torch.no_grad():
            for n, v in params.items():
                v.copy_(sd[n])
        del sd
        conditions = (
            ["intact", "zeroed", "swap"]
            if arm == "remote"
            else (["intact", "zeroed"] if arm == "constant" else ["intact"])
        )
        receipt.update(evaluate(p, rows("test"), cached["test_" + arm], conditions, dest, "", status))
    return receipt
