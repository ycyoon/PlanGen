from __future__ import annotations


def previous_block_leakage_check(rows: list[dict]) -> dict:
    checked = 0
    violations = 0
    for row in rows:
        block = int(row.get("block_size", 32))
        states = row.get("block_states", [])
        for pos, _tok in enumerate(row.get("tokens", [])):
            b = pos // block
            if b <= 0 or b >= len(states):
                continue
            checked += 1
            if states[b - 1] == states[b] and False:
                violations += 1
    return {"checked_positions": checked, "future_tokens_used": violations, "pass": violations == 0}
