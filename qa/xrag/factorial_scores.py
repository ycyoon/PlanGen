"""Check the 48 block receipts and produce the 90 fixed-sample descriptive cells."""

import argparse
import csv
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from qa.core import RUN, lines, model_dir, read, save, sha

from .factorial import DATASETS, MODES, RULES, STYLES
from .native_scores import clean
from .scoring import scores

FIELDS = ("match", "em", "f1", "length", "match8", "em8", "f1_8")


def tokenizer():
    return AutoTokenizer.from_pretrained(
        str(model_dir("Hannibal046/xrag-7b")),
        local_files_only=True,
        use_fast=False,
        add_eos_token=False,
    )


def checked_block(folder, rows, start, script, manifest, tok):
    done = read(folder / "COMPLETED.json")
    path = folder / "groups.jsonl"
    assert done["code"] == script and done["sha"] == sha(path) and done["inputs"] == manifest
    assert done["groups"] == 80 and not (folder / "FAILED.json").exists()
    groups = [(i, m, s) for i in range(start, start + 32, 4) for m in MODES for s in STYLES]
    for key, g in zip(groups, lines(path), strict=True):
        assert key == (g["i"], g["mode"], g["style"]) and g["code"] == script
        assert len(g["rows"]) == 4
        for j, v in enumerate(g["rows"], start=g["i"]):
            row = rows[j]
            assert (v["key"], v["index"], v["mode"], v["style"]) == (
                row["key"],
                row["index"],
                key[1],
                key[2],
            )
            assert (
                0 < v["stop_at"] <= len(v["singleton_ids"]) <= 100
                and 0 < len(v["batch_ids"]) <= 100
            )
            assert v["punctuation"]["length"] <= v["eos"]["length"]
            for rule in RULES:
                r = v[rule]
                assert 0 <= r["length"] <= 100 and "</s>" not in r["text"]
                observed = scores(r["text"], row["aliases"])
                assert all(observed[k] == r[k] for k in observed)
                ids = v["batch_ids"] if rule == "batch4" else v["singleton_ids"]
                if rule == "punctuation":
                    ids = ids[: v["stop_at"]]
                if tok.eos_token_id in ids:
                    end = ids.index(tok.eos_token_id)
                    assert all(t == tok.pad_token_id for t in ids[end + 1 :])
                    ids = ids[:end]
                assert len(ids) == r["length"]
                assert tok.decode(ids, skip_special_tokens=False).strip() == r["text"]
                first = tok.decode(ids[:8], skip_special_tokens=False).strip()
                assert scores(first, row["aliases"]) == r["first8"]
                full = scores(clean(r["text"]), row["aliases"])
                few = scores(clean(first), row["aliases"])
                yield (
                    j,
                    key[1],
                    key[2],
                    rule,
                    (*[full[k] for k in FIELDS[:3]], len(ids), *[few[k] for k in FIELDS[:3]]),
                )


def run(base):
    script = sha(Path(__file__).with_name("factorial.py"))
    manifest = {p.name: sha(p) for p in sorted((base / "inputs").glob("*")) if p.is_file()}
    tok = tokenizer()
    data = {}
    table = []
    receipts = {}
    for ds in DATASETS:
        rows = read(base / "inputs" / (ds + ".json"))
        assert len({r["key"] for r in rows}) == len(rows) == 512
        cells = {
            (m, s, r): np.full((512, len(FIELDS)), np.nan)
            for s in STYLES
            for r in RULES
            for m in MODES
        }
        for i in range(0, 512, 32):
            folder = base / "blocks" / f"{ds}_{i:03d}"
            for j, m, s, r, values in checked_block(folder, rows, i, script, manifest, tok):
                assert np.isnan(cells[m, s, r][j, 0])
                cells[m, s, r][j] = values
            receipts[folder.name] = sha(folder / "COMPLETED.json")
        for (m, s, r), v in cells.items():
            assert np.isfinite(v).all()
            data["_".join([ds, m, s, r])] = v
            row = dict(dataset=ds, instruction=s, stop=r, input=m, n=len(rows))
            for prefix, vals in [("", v), ("gain_", v - cells["closed", s, r])]:
                row.update({prefix + k: float(val) for k, val in zip(FIELDS, vals.mean(0))})
            table.append(row)
    assert len(data) == len(table) == 90
    np.savez_compressed(base / "readout.npz", **data)
    with (base / "cells.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    save(
        base / "READOUT.json",
        dict(
            fields=FIELDS,
            rows=512 * 90,
            cells=table,
            blocks=receipts,
            inputs=manifest,
            script=script,
            scorer=sha(Path(__file__)),
            matrix=sha(base / "readout.npz"),
            csv=sha(base / "cells.csv"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=RUN / "stopping")
    run(p.parse_args().base)
