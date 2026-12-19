from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from plangen.torch_train import make_loader as release_make_loader
from plangen.torch_train import set_seed as release_set_seed


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base or {})
    for key, value in (override or {}).items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_cfg(path: str | None) -> dict:
    if not path:
        return {}
    cfg_path = Path(path)
    with cfg_path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if "extends" in cfg:
        with Path(cfg["extends"]).open(encoding="utf-8") as handle:
            base = yaml.safe_load(handle) or {}
        return deep_merge(base, {k: v for k, v in cfg.items() if k != "extends"})
    return cfg


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    release_set_seed(int(seed))


class _LinearWarmupDecay:
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
        self.optimizer = optimizer
        self.warmup_steps = max(1, int(warmup_steps))
        self.total_steps = max(self.warmup_steps + 1, int(total_steps))
        self.step_num = 0
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]

    def step(self) -> None:
        self.step_num += 1
        if self.step_num <= self.warmup_steps:
            scale = self.step_num / self.warmup_steps
        else:
            progress = (self.step_num - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            scale = max(0.0, 1.0 - progress)
        for lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = lr * scale


def train_model(model, records: list[dict[str, Any]], cfg: dict[str, Any], seq_len: int, block_size: int, seed: int, run_dir: Path) -> dict[str, Any]:
    del run_dir
    set_seed(int(seed))

    train_cfg = cfg.get("train", {}) if isinstance(cfg.get("train"), dict) else {}
    device_name = str(train_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_name)

    nw_raw = train_cfg.get("num_workers", None)
    if nw_raw is None:
        if device.type == "cuda":
            import os

            nw = min(8, max(1, (os.cpu_count() or 1) // 2))
        else:
            nw = 0
    else:
        nw = int(nw_raw)

    pin = bool(train_cfg.get("pin_memory", device.type == "cuda"))
    loader = release_make_loader(
        records,
        int(seq_len),
        int(block_size),
        int(train_cfg.get("batch_size", 1)),
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
        seed=None,
    )

    model.to(device)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg.get("lr", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.1)),
    )

    max_steps = int(train_cfg.get("max_steps", 5))
    sched = _LinearWarmupDecay(opt, int(train_cfg.get("warmup_steps", 100)), max_steps)
    use_amp = bool(train_cfg.get("bf16", False)) and device.type == "cuda"
    clip = float(train_cfg.get("clip_grad", 1.0))
    log_every = int(train_cfg.get("log_every", cfg.get("logging", {}).get("log_every", 0)) or 0)

    final_loss = math.nan
    t0 = time.time()
    tokens = 0
    step = 0
    while step < max_steps:
        for batch in loader:
            step += 1
            batch = {k: v.to(device, non_blocking=pin) if hasattr(v, "to") else v for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(batch["input_ids"], labels=batch["labels"])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            final_loss = float(out.loss.detach().cpu())
            tokens += int(batch["input_ids"].numel())
            if log_every and (step == 1 or step % log_every == 0 or step == max_steps):
                elapsed_now = max(1e-6, time.time() - t0)
                avg_step_sec = elapsed_now / float(max(1, step))
                eta_sec = avg_step_sec * float(max(0, max_steps - step))
                print(
                    json.dumps(
                        {
                            "event": "train_step",
                            "step": step,
                            "max_steps": max_steps,
                            "percent": round(100.0 * float(step) / float(max_steps), 2),
                            "loss": final_loss,
                            "tokens_per_second": tokens / elapsed_now,
                            "elapsed_seconds": elapsed_now,
                            "eta_seconds": eta_sec,
                        }
                    ),
                    flush=True,
                )
            if step >= max_steps:
                break

    elapsed = max(1e-6, time.time() - t0)
    return {
        "train_loss_final": final_loss,
        "train_steps": max_steps,
        "tokens_per_second": tokens / elapsed,
    }


def eval_doc_losses(model, records: list[dict[str, Any]], seq_len: int, block_size: int, batch_size: int = 1, intervention: dict[str, Any] | None = None, max_docs: int | None = None) -> list[float]:
    recs = records[: int(max_docs)] if max_docs else records
    device = next(model.parameters()).device
    pin = bool(device.type == "cuda")
    losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for rec in recs:
            loader = release_make_loader(
                [rec],
                int(seq_len),
                int(block_size),
                int(batch_size),
                shuffle=False,
                num_workers=0,
                pin_memory=pin,
                seed=None,
            )
            vals: list[float] = []
            for batch in loader:
                batch = {k: v.to(device, non_blocking=pin) if hasattr(v, "to") else v for k, v in batch.items()}
                out = model(batch["input_ids"], labels=batch["labels"], intervention=intervention) if intervention else model(batch["input_ids"], labels=batch["labels"])
                if out.loss is not None:
                    vals.append(float(out.loss.detach().cpu()))
            losses.append(sum(vals) / max(1, len(vals)))
    return losses


def write_json(obj: Any, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    return out