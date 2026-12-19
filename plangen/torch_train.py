from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .schema import read_jsonl_zst
from .torch_lm import LocalLM, PlanBankLM


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def block_items(records: list[dict[str, Any]], seq_len: int, block_size: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in records:
        ids = [int(x) % 256 for x in rec.get("input_ids", [])[: int(seq_len)]]
        starts = list(range(0, len(ids), int(block_size)))
        rows.append({"input_ids": ids, "labels": list(ids), "boundaries": starts})
    return rows


class PadBatch:
    def __init__(self, seq_len: int, pad_token_id: int = 0):
        self.seq_len = int(seq_len)
        self.pad_token_id = int(pad_token_id)

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        inputs: list[list[int]] = []
        labels: list[list[int]] = []
        marks: list[list[int]] = []
        for ex in examples:
            ids = list(ex["input_ids"])[: self.seq_len]
            pad = [self.pad_token_id] * (self.seq_len - len(ids))
            lab = list(ex.get("labels") or ids)[: self.seq_len]
            inputs.append(ids + pad)
            labels.append(lab + [-100] * (self.seq_len - len(ids)))
            row = [0] * self.seq_len
            for pos in ex.get("boundaries", [0]):
                if 0 <= int(pos) < self.seq_len:
                    row[int(pos)] = 1
            marks.append(row)
        return {
            "input_ids": torch.tensor(inputs, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "boundary_mask": torch.tensor(marks, dtype=torch.bool),
        }


def make_loader(
    records: list[dict[str, Any]],
    seq_len: int,
    block_size: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int | None = None,
) -> DataLoader:
    generator = None
    worker_init_fn = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        worker_init_fn = _seed_worker

    return DataLoader(
        block_items(records, seq_len, block_size),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        collate_fn=PadBatch(seq_len),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        worker_init_fn=worker_init_fn,
        generator=generator,
    )


def non_embed_params(model: torch.nn.Module) -> int:
    total = 0
    for name, p in model.named_parameters():
        if name.startswith("token_emb") or name.startswith("pos_emb"):
            continue
        total += int(p.numel())
    return total


def build_model(kind: str, cfg: dict[str, Any], plan_added: int = 0) -> torch.nn.Module:
    common = {
        "vocab_size": 256,
        "hidden_dim": int(cfg["hidden_dim"]),
        "n_layers": int(cfg["n_layers"]),
        "n_heads": int(cfg["n_heads"]),
        "max_seq_len": int(cfg["seq_len"]),
        "dropout": float(cfg["dropout"]),
        "attention_mode": "local_window",
        "local_window_size": int(cfg["local_window_k"]),
    }
    if kind == "local_window":
        return LocalLM(**common)
    if kind == "equal_param_local":
        base = LocalLM(**common, parameter_matched_local=True)
        need = max(1, int(plan_added) - non_embed_params(base))
        return LocalLM(**common, parameter_matched_local=True, local_extra_params_target=need)
    if kind == "plangen":
        return PlanBankLM(
            **common,
            plan_encoder_mode=str(cfg["plan_encoder_mode"]),
            block_size=int(cfg["plan_block_size"]),
            plan_dim=int(cfg["plan_dim"]),
            plan_fusion="gated",
        )
    raise ValueError(f"unknown model kind: {kind}")


def train_model(model: torch.nn.Module, records: list[dict[str, Any]], cfg: dict[str, Any], out_dir: Path, seed: int) -> dict[str, float]:
    del out_dir
    set_seed(seed)

    if bool(cfg.get("deterministic", False)):
        warn_only = bool(cfg.get("deterministic_warn_only", False))
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", False))
            torch.backends.cudnn.deterministic = True

    device = torch.device(str(cfg["device"]))
    pin = bool(device.type == "cuda")
    model.to(device)
    loader = make_loader(
        records,
        int(cfg["seq_len"]),
        int(cfg["plan_block_size"]),
        int(cfg["batch_size"]),
        True,
        int(cfg["num_workers"]),
        pin,
        seed=int(seed),
    )
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    warmup = max(1, int(cfg["warmup_steps"]))
    max_steps = int(cfg["max_steps"])
    base_lrs = [group["lr"] for group in opt.param_groups]
    use_amp = bool(cfg.get("bf16", False)) and device.type == "cuda"
    log_every = int(cfg.get("log_every", 0) or 0)
    step = 0
    last = math.nan
    t0 = time.time()
    tokens = 0
    while step < max_steps:
        for batch in loader:
            step += 1
            batch = {k: v.to(device, non_blocking=pin) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(batch["input_ids"], labels=batch["labels"])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step <= warmup:
                scale = step / warmup
            else:
                scale = max(0.0, 1.0 - ((step - warmup) / max(1, max_steps - warmup)))
            for lr, group in zip(base_lrs, opt.param_groups):
                group["lr"] = lr * scale
            opt.zero_grad(set_to_none=True)
            last = float(out.loss.detach().cpu())
            tokens += int(batch["input_ids"].numel())
            if log_every and (step == 1 or step % log_every == 0 or step == max_steps):
                elapsed_now = max(1e-6, time.time() - t0)
                avg_step_sec = elapsed_now / float(max(1, step))
                eta_sec = avg_step_sec * float(max(0, max_steps - step))
                print(
                    json.dumps(
                        {
                            "event": "train_step",
                            "step": int(step),
                            "max_steps": int(max_steps),
                            "percent": round(100.0 * float(step) / float(max_steps), 2),
                            "loss": float(last),
                            "tokens_per_second": float(tokens / elapsed_now),
                            "elapsed_seconds": float(elapsed_now),
                            "eta_seconds": float(eta_sec),
                        }
                    ),
                    flush=True,
                )
            if step >= max_steps:
                break
    return {"train_loss_final": float(last), "train_steps": float(max_steps)}


def load_split(root: Path, name: str, limit: int = 0) -> list[dict[str, Any]]:
    rows = list(read_jsonl_zst(root / "splits" / f"{name}.jsonl.zst"))
    return rows[: int(limit)] if int(limit) > 0 else rows


def eval_doc_losses(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    intervention: dict[str, Any] | None = None,
    limit: int = 0,
) -> list[float]:
    recs = records[: int(limit)] if int(limit) > 0 else records
    device = next(model.parameters()).device
    pin = bool(device.type == "cuda")
    out_vals: list[float] = []
    model.eval()
    with torch.no_grad():
        for rec in recs:
            vals: list[float] = []
            loader = make_loader([rec], int(cfg["seq_len"]), int(cfg["plan_block_size"]), 1, False, 0, pin)
            for batch in loader:
                batch = {k: v.to(device, non_blocking=pin) for k, v in batch.items()}
                out = model(batch["input_ids"], labels=batch["labels"], intervention=intervention) if intervention else model(batch["input_ids"], labels=batch["labels"])
                vals.append(float(out.loss.detach().cpu()))
            out_vals.append(float(sum(vals) / max(1, len(vals))))
    return out_vals


def _dist_bin(distance: int) -> str:
    d = int(distance)
    if d <= 512:
        return "0_512"
    if d <= 1024:
        return "513_1024"
    if d <= 1536:
        return "1025_1536"
    if d <= 2048:
        return "1537_2048"
    if d <= 4096:
        return "2049_4096"
    return "gt_4096"


def edge_metrics(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    cfg: dict[str, Any],
    intervention: dict[str, Any] | None = None,
    limit: int = 0,
) -> dict[str, Any]:
    recs = records[: int(limit)] if int(limit) > 0 else records
    device = next(model.parameters()).device
    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for doc_idx, rec in enumerate(recs):
            ids = [int(x) % 256 for x in rec.get("input_ids", [])[: int(cfg["seq_len"])]]
            if len(ids) < 2:
                continue
            x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
            out = model(x, labels=x, intervention=intervention) if intervention else model(x, labels=x)
            logits = out.logits[:, :-1, :]
            labels = x[:, 1:]
            losses = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="none").reshape_as(labels)
            pred = logits.argmax(dim=-1)
            ok = pred.eq(labels)
            for edge in rec.get("meta", {}).get("dependency_edges", []):
                use_idx = int(edge.get("use_token_index", -1))
                if use_idx <= 0 or use_idx >= len(ids):
                    continue
                loss_idx = use_idx - 1
                if loss_idx >= losses.shape[1]:
                    continue
                dist = int(edge.get("distance_tokens", 0))
                lr = bool(dist > int(cfg["local_window_k"]) and (not bool(edge.get("lexical_refresh_within_k", False))))
                rows.append(
                    {
                        "doc_idx": int(doc_idx),
                        "edge_id": str(edge.get("edge_id", f"{doc_idx}_{use_idx}")),
                        "distance_tokens": int(dist),
                        "distance_bin": _dist_bin(dist),
                        "is_long_range_nonrefresh": bool(lr),
                        "nll": float(losses[0, loss_idx].detach().cpu()),
                        "correct": int(ok[0, loss_idx].detach().cpu()),
                    }
                )
    long_rows = [r for r in rows if r["is_long_range_nonrefresh"]]
    return {
        "edge_rows": rows,
        "long_edge_rows": long_rows,
        "long_range_nll": float(np.mean([r["nll"] for r in long_rows])) if long_rows else math.nan,
        "long_range_acc": float(np.mean([r["correct"] for r in long_rows])) if long_rows else math.nan,
        "long_range_edges": int(len(long_rows)),
    }


def mean(xs: Iterable[float]) -> float:
    vals = [float(x) for x in xs if math.isfinite(float(x))]
    return float(sum(vals) / max(1, len(vals)))
