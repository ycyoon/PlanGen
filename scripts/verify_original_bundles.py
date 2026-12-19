#!/usr/bin/env python
from __future__ import annotations

import argparse
import gzip
import json
import tarfile
from pathlib import Path


def gzip_ok(path: Path) -> bool:
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1024 * 1024):
                pass
        return True
    except Exception:
        return False


def list_members(path: Path, limit: int = 120) -> list[str]:
    out = []
    try:
        with tarfile.open(path, "r:gz") as tar:
            for m in tar:
                out.append(m.name)
                if len(out) >= limit:
                    break
    except Exception as exc:
        out.append(f"ERROR: {type(exc).__name__}: {exc}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard-bundle", type=Path, required=True)
    ap.add_argument("--easy-bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/original_bundle_check/summary.json"))
    args = ap.parse_args()
    result = {
        "hard_synthetic_bundle": {
            "gzip_ok": gzip_ok(args.hard_bundle),
            "first_members": list_members(args.hard_bundle),
        },
        "easy_bundle": {
            "gzip_ok": gzip_ok(args.easy_bundle),
            "first_members": list_members(args.easy_bundle),
        },
    }
    hard_members = result["hard_synthetic_bundle"]["first_members"]
    expected_levels = ["refresh_000", "refresh_025", "refresh_050", "refresh_075", "refresh_100"]
    result["hard_synthetic_bundle"]["can_read_hard_synthetic_data"] = bool(result["hard_synthetic_bundle"]["gzip_ok"] and all(any(level in m for m in hard_members) for level in expected_levels))
    result["easy_bundle"]["can_read_original_easy_data"] = bool(result["easy_bundle"]["gzip_ok"] and any("naturalistic_scaling" in m for m in result["easy_bundle"]["first_members"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
