#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from plangen.harder_source import surface_summary, write_harder_corpus
from plangen.io import read_jsonl, write_json
from plangen.evaluate import evaluate_suite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--levels", default="0.75,0.5,0.25,0.0")
    ap.add_argument("--num-docs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    curve = []
    for raw in args.levels.split(","):
        refresh = float(raw)
        level_dir = args.out_dir / f"refresh_{int(round(refresh * 100)):03d}"
        write_harder_corpus(level_dir / "data", args.num_docs, args.seed, refresh, local_window=64)
        train = read_jsonl(level_dir / "data" / "train.jsonl")
        test = read_jsonl(level_dir / "data" / "test.jsonl")
        result = evaluate_suite(train, test, "previous_block", args.seed)
        stats = surface_summary(train + test)
        row = {
            "level": refresh,
            "x_nonlocal": stats["nonlocal_nonrefreshed_fraction"],
            "param_minus_plangen_long": result.get("long_range", {}).get("equal_param_minus_plangen", 0.0),
            "scramble_long_delta": result["interventions"]["scramble"].get("long_changed_minus_clean", 0.0),
            "boundary_long_delta": result["interventions"]["boundary_shift"].get("long_changed_minus_clean", 0.0),
        }
        curve.append(row)
        write_json({"result": result, "surface": stats, "curve_row": row}, level_dir / "summary.json")
    write_json({"curve": curve}, args.out_dir / "sweep_curve.json")
    print({"curve": curve})


if __name__ == "__main__":
    main()
