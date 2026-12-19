#!/usr/bin/env python
from __future__ import annotations

import json
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def main() -> None:
    diag = load("runs/smoke/easy_diagnostic/summary.json")
    prev = load("runs/smoke/easy_previous/summary.json")
    hard = load("runs/smoke/harder/summary.json")
    sweep = load("runs/smoke/refresh_sweep/sweep_curve.json")
    assert all(k in diag["interventions"] for k in ["swap", "scramble", "dropout", "boundary_shift"])
    assert "local_window" in diag["nll"] and "plangen" in diag["nll"]
    assert "gold_at_1_plangen" in diag["continuation_ranking"]
    assert prev["previous_block_leakage_check"]["pass"] is True
    assert "long_range" in hard
    assert len(sweep["curve"]) >= 2
    print("SMOKE_CHECKS_PASS")


if __name__ == "__main__":
    main()
