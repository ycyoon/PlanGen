#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import tarfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plangen.schema import read_jsonl_zst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/original_data_check"))
    ap.add_argument("--member", default="artifacts/naturalistic_scaling/small/splits/test.jsonl.zst")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.bundle, "r:gz") as tar:
        tar.extract(args.member, path=args.out_dir)
        tar.extract("artifacts/naturalistic_scaling/small/gates.json", path=args.out_dir)
        tar.extract("artifacts/naturalistic_scaling/small/recipe.json", path=args.out_dir)
    split_path = args.out_dir / args.member
    rows = []
    for i, rec in enumerate(read_jsonl_zst(split_path)):
        rows.append(rec)
        if i >= 4:
            break
    gates = json.loads((args.out_dir / "artifacts/naturalistic_scaling/small/gates.json").read_text())
    result = {
        "read_records": len(rows),
        "first_source": rows[0].get("meta", {}).get("source") if rows else None,
        "first_edge_count": len(rows[0].get("meta", {}).get("dependency_edges", [])) if rows else 0,
        "gate_overall_pass": gates.get("overall_pass"),
        "gate_nonlocal_fraction": gates.get("gate_a", {}).get("nonlocal_nonrefreshed_fraction"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
