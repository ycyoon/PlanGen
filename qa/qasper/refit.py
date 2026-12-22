"""Expand the screening grid and fit ten paired orders using the original training schedule."""

import hashlib, json, time, math, numpy as np, torch
from pathlib import Path
from safetensors.torch import save_file
from qa.core import save, read, sha, now
import qa.qasper.experiment as qa
from qa.qasper.common import rate
from qa.qasper.optimizer import Optimizer


def encoded(p, rows):
    prompts = p.tok([qa.prompt(r) for r in rows], add_special_tokens=True).input_ids
    assert all(x.count(p.xid) == 1 for x in prompts)
    return [
        (x + r["target_ids"][:-1], x.index(p.xid), r["target_ids"])
        for x, r in zip(prompts, rows)
    ]


def groups(data, order, limit):
    # Group adjacent lengths. No real position attends to a trailing pad.
    ids = sorted(order, key=lambda i: -len(data[i][0]))
    while ids:
        size = max(1, limit // len(data[ids[0]][0]))
        yield ids[:size]
        ids = ids[size:]


def loss(p, inputs, vec, idx):
    rows = [inputs[i] for i in idx]
    n = max(len(x) for x, _, _ in rows)
    tok = torch.tensor([x + [0] * (n - len(x)) for x, _, _ in rows], device="cuda")
    h = p.model.model.embed_tokens(tok)
    q = [x[1] for x in rows]
    assert len(set(q)) == 1
    h[:, q[0], :] = p.model.projector(vec[list(idx)])
    h = p.model.model(
        inputs_embeds=h, use_cache=False, return_dict=True
    ).last_hidden_state
    pos = []
    labels = []
    lengths = []
    for j, (x, _, y) in enumerate(rows):
        pos.extend(range(j * n + len(x) - len(y), j * n + len(x)))
        labels.extend(y)
        lengths.append(len(y))
    logits = p.model.lm_head(h.flatten(0, 1)[pos]).float()
    ce = torch.nn.functional.cross_entropy(
        logits, torch.tensor(labels, device="cuda"), reduction="none"
    )
    return torch.stack([x.mean() for x in ce.split(lengths)])


def screen(out):
    from qa.core import owned

    grid = (0.0002, 0.0008, 0.0032)
    rates = {}
    for arm in ("remote", "constant", "question"):
        records = []
        for i, lr in enumerate(grid):
            job = dict(
                stage="screen",
                arm=arm,
                seed=491,
                updates=128,
                lr=lr,
                screen_steps=[0, 16, 32, 64, 128],
            )
            dest = out / "screen" / f"{arm}_{i}"
            with owned(dest):
                receipt = dest / "COMPLETED.json"
                if not receipt.exists():
                    torch.manual_seed(491)
                    result = qa.execute(
                        job,
                        dest,
                        lambda phase, **kw: save(
                            dest / "status.json", dict(phase=phase, **kw)
                        ),
                    )
                    save(receipt, dict(job=job, **result))
                record = read(receipt)
                assert (
                    record["lr"] == lr
                    and record["job"]["arm"] == arm
                    and record["job"]["seed"] == 491
                )
                history = read(dest / "DEVELOPMENT.json")
                assert [x["step"] for x in history] == job["screen_steps"]
                best = min(history, key=lambda x: (x["nll"], x["step"]))
                assert all(record["selected"][k] == v for k, v in best.items())
                records.append(dict(lr=lr, **best, receipt=sha(receipt)))
        rates[arm] = dict(
            lr=min(records, key=lambda r: (r["nll"], r["lr"]))["lr"], grid=records
        )
    save(out / "rates.json", rates)


def run(p, cache, U):
    from qa.core import owned

    note = print
    torch.manual_seed(491)
    rates = read(U / "rates.json")
    p.model.projector.requires_grad_(True)
    params = {n: v for n, v in p.model.named_parameters() if v.requires_grad}
    assert sum(v.numel() for v in params.values()) == 33562624
    start = {n: v.detach().cpu().clone() for n, v in params.items()}
    ih = hashlib.sha256()
    for n, v in start.items():
        ih.update(n.encode())
        ih.update(v.float().numpy().tobytes())
    train, dev = qa.rows("train"), qa.rows("dev")[:128]
    enc, denc = encoded(p, train), encoded(p, dev)
    cap = 496
    with torch.no_grad():
        v0 = cache["dev_remote"].cuda()
        a = torch.stack([p.loss(r, v) for r, v in zip(dev[:6], v0[:6])])
        b = loss(p, denc, v0, list(range(6)))
        note("loss check", a.tolist(), b.tolist(), cap)
        assert torch.max((a - b).abs()) < 0.04

    def fit(arm, seed, d):
        old = qa.OUT / "jobs" / f"confirm--{arm}--{seed}"
        assert ih.hexdigest() == read(old / "INITIAL.json")["trainable_sha256"]
        with torch.no_grad():
            for n, v in params.items():
                v.copy_(start[n])
        lr = rates[arm]["lr"]
        tr, ds = cache["train_" + arm].cuda(), cache["dev_" + arm].cuda()
        meta = dict(
            arm=arm,
            seed=seed,
            lr=lr,
            trainable_sha256=ih.hexdigest(),
            rate_selection=sha(U / "rates.json"),
            source=sha(Path(__file__)),
            order=sha(old / "training.jsonl"),
            time=now(),
            cap=cap,
        )
        save(d / "setup.json", meta)
        best = None
        results = []

        @torch.no_grad()
        def validate(step):
            nonlocal best
            ls = torch.empty(len(dev), device="cuda")
            for ix in groups(denc, range(len(dev)), 1536):
                ls[ix] = loss(p, denc, ds, ix)
            score = float(ls.double().mean())
            assert math.isfinite(score)
            results.append(dict(step=step, nll=score, losses=ls.tolist()))
            if best is None or score < best["nll"]:
                tmp = d / "best.tmp"
                save_file(
                    {n: v.detach().cpu().contiguous() for n, v in params.items()},
                    str(tmp),
                )
                tmp.replace(d / "best.safetensors")
                best = dict(
                    step=step, nll=score, checkpoint_sha256=sha(d / "best.safetensors")
                )
            save(d / "development.json", dict(records=results, best=best))
            note(arm, seed, "dev", step, score)

        order = [
            json.loads(x) for x in (old / "training.jsonl").read_text().splitlines()
        ]
        assert len(order) == 512
        rng = np.random.default_rng(seed)
        seq = np.concatenate([rng.permutation(len(train)) for _ in range(6)])[
            :8192
        ].reshape(512, 16)
        assert seq.tolist() == [x["input_indices"] for x in order]
        validate(0)
        opt = Optimizer(params.values())
        t0 = time.monotonic()
        with (d / "steps.jsonl").open("w", buffering=1) as fp:
            for i, item in enumerate(order):
                batch = item["input_indices"]
                assert (
                    hashlib.sha256(
                        json.dumps([train[j]["key"] for j in batch]).encode()
                    ).hexdigest()
                    == item["input_keys_sha256"]
                )
                step = i + 1
                opt.zero()
                tot = torch.zeros((), device="cuda")
                for ids in groups(enc, batch, cap):
                    l = loss(p, enc, tr, ids).sum() / 16
                    l.backward()
                    tot += l.detach()
                    opt.accumulate()
                cur = rate(lr, i, 512)
                norm = opt.step(cur)
                elapsed = time.monotonic() - t0
                row = dict(
                    step=step,
                    loss=float(tot),
                    lr=cur,
                    norm=norm,
                    seconds=elapsed,
                    time=now(),
                    input_indices=batch,
                )
                fp.write(json.dumps(row, allow_nan=False) + "\n")
                if step in (1, 4) or step % 16 == 0:
                    note(
                        arm,
                        seed,
                        "step",
                        step,
                        row["loss"],
                        round(elapsed / step, 3),
                        torch.cuda.max_memory_reserved() // 1048576,
                    )
                if step % 128 == 0:
                    validate(step)
        opt.zero()
        save(
            d / "COMPLETED.json",
            dict(
                **meta,
                best=best,
                development=sha(d / "development.json"),
                train=sha(d / "steps.jsonl"),
                end=now(),
            ),
        )

    for seed in range(501, 511):
        for arm in rates:
            d = U / "fits" / f"{arm}_{seed}"
            with owned(d):
                if (d / "COMPLETED.json").exists():
                    continue
                note(arm, seed, "begin")
                fit(arm, seed, d)
    p.model.requires_grad_(False)
