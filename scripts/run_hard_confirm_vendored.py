#!/usr/bin/env python
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import csv
import json
import math
import multiprocessing as mp
import os
import random
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plangen.schema import read_jsonl_zst
from plangen.torch_lm import LocalLM, PlanBankLM
from plangen.vendor_paper_exp_utils import deep_merge, eval_doc_losses, load_cfg, set_seed, train_model
from plangen.vendor_stats import paired_bootstrap_ci


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for row in rows for k in row}) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if fields:
            w.writeheader()
            w.writerows(rows)


def _rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _resolve_manifest_path(source_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidates = [ROOT / path, source_root / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return source_root / path


def _print_progress(stage: str, done: int, total: int, extra: dict[str, Any] | None = None) -> None:
    total_i = max(1, int(total))
    done_i = min(max(0, int(done)), total_i)
    pct = 100.0 * (float(done_i) / float(total_i))
    payload: dict[str, Any] = {
        "event": "progress",
        "stage": str(stage),
        "done": done_i,
        "total": total_i,
        "percent": round(pct, 2),
    }
    if extra:
        payload.update(extra)
    print(json.dumps(payload, sort_keys=True), flush=True)


def _install_termination_handlers() -> None:
    def _handler(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def _install_parent_death_signal() -> None:
    # Linux best-effort: if the parent shell/terminal dies, terminate this
    # process too so worker processes are not orphaned.
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        return


def _parse_csv_floats(text: str) -> list[float]:
    out: list[float] = []
    for t in text.split(","):
        tt = t.strip()
        if tt:
            out.append(float(tt))
    return out


def _parse_csv_ints(text: str) -> list[int]:
    out: list[int] = []
    for t in text.split(","):
        tt = t.strip()
        if tt:
            out.append(int(tt))
    return out


def _gpu_query() -> list[dict[str, int]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True)
    except Exception:
        return []
    rows: list[dict[str, int]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            idx = int(parts[0])
            free = int(parts[1])
            total = int(parts[2])
        except ValueError:
            continue
        rows.append({"index": idx, "free_mb": free, "total_mb": total})
    return rows


def _select_gpu_ids(min_free_mb: int, min_free_ratio: float) -> tuple[list[int], list[dict[str, Any]]]:
    details = _gpu_query()
    if not details:
        return ([], [])
    chosen: list[int] = []
    enriched: list[dict[str, Any]] = []
    for row in details:
        ratio = float(row["free_mb"]) / float(max(1, row["total_mb"]))
        keep = row["free_mb"] >= int(min_free_mb) and ratio >= float(min_free_ratio)
        enriched.append({**row, "free_ratio": ratio, "selected": keep})
        if keep:
            chosen.append(int(row["index"]))
    if not chosen:
        # Fallback to all visible GPUs rather than idling when thresholds are strict.
        chosen = [int(r["index"]) for r in details]
        for row in enriched:
            row["selected"] = True
    return (sorted(chosen), enriched)


def _maybe_wrap_data_parallel(model: torch.nn.Module, gpu_ids: list[int], batch_size: int) -> torch.nn.Module:
    del gpu_ids, batch_size
    # This project models return SimpleNamespace objects, which are not gatherable
    # by torch.nn.DataParallel. Keep single-device modules and schedule trials
    # across GPUs instead.
    return model


def _build_model(kind: str, cfg: dict[str, Any], trial: dict[str, Any], plan_added_target: int | None = None) -> torch.nn.Module:
    mc = dict(cfg.get("model", {}))
    # Normalize training-time model knobs from trial.
    mc["dropout"] = float(trial.get("dropout", mc.get("dropout", 0.1)))
    if kind == "local_window":
        mm = {k: v for k, v in mc.items() if k not in {"attention_mode", "local_window_size", "plan_dim", "plan_encoder_mode", "plan_fusion"}}
        mm["attention_mode"] = "local_window"
        mm["local_window_size"] = int(mc.get("local_window_size", 512))
        return LocalLM(**mm)
    if kind == "param_matched_local":
        mm = {k: v for k, v in mc.items() if k not in {"attention_mode", "local_window_size", "plan_dim", "plan_encoder_mode", "plan_fusion", "block_size"}}
        mm["attention_mode"] = "local_window"
        mm["local_window_size"] = int(cfg.get("data", {}).get("local_window_k", mc.get("local_window_size", 512)))
        mm["parameter_matched_local"] = True
        if plan_added_target is not None and plan_added_target > 0:
            base_local = LocalLM(**mm)
            base_non_emb = _non_embedding_params(base_local)
            mm["local_extra_params_target"] = int(max(1, plan_added_target - base_non_emb))
        return LocalLM(**mm)
    if kind == "plangen":
        mm = {k: v for k, v in mc.items() if k not in {"attention_mode", "local_window_size"}}
        mm["attention_mode"] = "local_window"
        mm["local_window_size"] = int(cfg.get("data", {}).get("local_window_k", mc.get("local_window_size", 512)))
        mm["plan_encoder_mode"] = str(trial["plan_encoder_mode"])
        mm["block_size"] = int(trial["block_size"])
        mm["plan_fusion"] = str(trial.get("plan_fusion", mm.get("plan_fusion", "gated")))
        mm["plan_dim"] = int(trial.get("plan_dim", mm.get("plan_dim", 256)))
        return PlanBankLM(**mm)
    raise ValueError(f"unknown model kind: {kind}")


def _non_embedding_params(model: torch.nn.Module) -> int:
    n = 0
    mod = model.module if hasattr(model, "module") else model
    for name, p in mod.named_parameters():
        if name.startswith("token_emb") or name.startswith("pos_emb"):
            continue
        n += int(p.numel())
    return n


def _total_params(model: torch.nn.Module) -> int:
    mod = model.module if hasattr(model, "module") else model
    return int(sum(p.numel() for p in mod.parameters()))


def _window_words(rec: dict[str, Any], use_idx: int, k: int) -> list[str]:
    ids = rec.get("input_ids", [])
    lo = max(0, int(use_idx) - int(k))
    snippet = bytes(int(x) % 256 for x in ids[lo:use_idx]).decode("utf-8", errors="ignore").lower()
    return snippet.split()


def _logsumexp(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _score_nb(model: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[float, float, int]:
    correct = 0
    total = 0
    nll_sum = 0.0
    for r in rows:
        attr = str(r["attribute"])
        label = str(r["value"]).lower()
        labels = sorted(model["doc"][attr].keys())
        if not labels:
            continue
        vocab_size = max(1, len(model["vocab"][attr]))
        total_docs = sum(model["doc"][attr].values())
        wc = Counter(r["window_words"])
        logps: dict[str, float] = {}
        for y in labels:
            prior = math.log((model["doc"][attr][y] + 1) / (total_docs + len(labels)))
            denom = model["total"][attr][y] + vocab_size
            lp = prior
            for w, c in wc.items():
                lp += c * math.log((model["word"][attr][y].get(w, 0) + 1) / denom)
            logps[y] = lp
        pred = max(logps.items(), key=lambda kv: kv[1])[0]
        if pred == label:
            correct += 1
        denom = _logsumexp(list(logps.values()))
        p_true = math.exp(logps.get(label, -100.0) - denom)
        nll_sum += -math.log(max(p_true, 1e-12))
        total += 1
    if total == 0:
        return (1.0, 0.0, 0)
    return (nll_sum / total, correct / total, total)


def _dependency_bins() -> list[tuple[str, int, int]]:
    return [
        ("0_512", 0, 512),
        ("513_1024", 513, 1024),
        ("1025_1536", 1025, 1536),
        ("1537_2048", 1537, 2048),
        ("2049_4096", 2049, 4096),
        ("gt_4096", 4097, 10**9),
    ]


def _distance_bin(distance: int) -> str:
    d = int(distance)
    for name, lo, hi in _dependency_bins():
        if lo <= d <= hi:
            return name
    return "gt_4096"


def _compute_doc_and_edge_metrics(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    seq_len: int,
    local_window_k: int,
    intervention: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Overall doc-level NLL (for summary parity).
    doc_losses = eval_doc_losses(model, records, seq_len, block_size=int(max(1, seq_len // 16)), intervention=intervention)

    device = next(model.parameters()).device
    edge_rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for doc_idx, rec in enumerate(records):
            ids = [int(x) for x in rec.get("input_ids", [])[:seq_len]]
            if len(ids) < 2:
                continue
            x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
            y = x.clone()
            out = model(x, labels=y, intervention=intervention) if intervention else model(x, labels=y)
            logits = out.logits[:, :-1, :]
            labels = y[:, 1:]
            token_losses = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                reduction="none",
            ).reshape_as(labels)
            pred = logits.argmax(dim=-1)
            correct = pred.eq(labels)

            for edge in rec.get("meta", {}).get("dependency_edges", []):
                use_idx = int(edge.get("use_token_index", -1))
                if use_idx <= 0 or use_idx >= len(ids):
                    continue
                loss_idx = use_idx - 1
                if loss_idx >= token_losses.shape[1]:
                    continue
                is_lr = bool(int(edge.get("distance_tokens", 0)) > int(local_window_k) and (not bool(edge.get("lexical_refresh_within_k", False))))
                edge_rows.append(
                    {
                        "doc_idx": doc_idx,
                        "edge_id": str(edge.get("edge_id", f"doc{doc_idx}_u{use_idx}")),
                        "distance_tokens": int(edge.get("distance_tokens", 0)),
                        "distance_bin": _distance_bin(int(edge.get("distance_tokens", 0))),
                        "is_long_range_nonrefresh": is_lr,
                        "nll": float(token_losses[0, loss_idx].detach().cpu()),
                        "correct": int(correct[0, loss_idx].detach().cpu()),
                    }
                )

    long_edges = [r for r in edge_rows if bool(r["is_long_range_nonrefresh"])]
    return {
        "doc_losses": [float(x) for x in doc_losses],
        "edge_rows": edge_rows,
        "long_edge_rows": long_edges,
        "overall_nll": float(np.mean(doc_losses)) if doc_losses else math.nan,
        "long_range_nll": float(np.mean([r["nll"] for r in long_edges])) if long_edges else math.nan,
        "long_range_acc": float(np.mean([r["correct"] for r in long_edges])) if long_edges else math.nan,
    }


def _reconfirm_gates(selected_scale_dir: Path, source_root: Path, local_window_k: int, tuple_cap: float) -> dict[str, Any]:
    manifest = _read_json(selected_scale_dir / "split_manifest.json")
    train_path = _resolve_manifest_path(source_root, manifest["paths"]["train"])
    val_path = _resolve_manifest_path(source_root, manifest["paths"]["val"])
    test_path = _resolve_manifest_path(source_root, manifest["paths"]["test"])
    train = list(read_jsonl_zst(train_path))
    val = list(read_jsonl_zst(val_path))
    test = list(read_jsonl_zst(test_path))
    all_records = train + val + test

    total_edges = 0
    long_nonrefresh = 0
    verb_counts: Counter[str] = Counter()
    template_counts: Counter[str] = Counter()
    global_words: Counter[str] = Counter()
    doc_ttrs: list[float] = []
    tuple_doc_freq: Counter[tuple[str, str, str]] = Counter()

    nb_model = {
        "word": defaultdict(lambda: defaultdict(Counter)),
        "total": defaultdict(Counter),
        "doc": defaultdict(Counter),
        "vocab": defaultdict(set),
    }
    test_long_rows: list[dict[str, Any]] = []

    for split_name, records in [("train", train), ("val", val), ("test", test)]:
        for rec in records:
            txt = str(rec.get("text", ""))
            words = [w.lower() for w in txt.replace("\n", " ").split()]
            if words:
                doc_ttrs.append(len(set(words)) / len(words))
            for w in words:
                global_words[w] += 1

            tuples_seen_doc: set[tuple[str, str, str]] = set()
            for ev in rec.get("meta", {}).get("surface_events", []):
                v = str(ev.get("verb", "")).strip().lower()
                t = str(ev.get("template_id", "")).strip().lower()
                if v:
                    verb_counts[v] += 1
                if t:
                    template_counts[t] += 1

            for edge in rec.get("meta", {}).get("dependency_edges", []):
                total_edges += 1
                dist = int(edge.get("distance_tokens", 0))
                non_refresh = not bool(edge.get("lexical_refresh_within_k", False))
                is_lr = bool(dist > int(local_window_k) and non_refresh)
                if is_lr:
                    long_nonrefresh += 1

                tup = (str(edge.get("entity", "")), str(edge.get("attribute", "")), str(edge.get("value", "")))
                tuples_seen_doc.add(tup)

                row = {
                    "attribute": str(edge.get("attribute", "")),
                    "value": str(edge.get("value", "")).lower(),
                    "window_words": _window_words(rec, int(edge.get("use_token_index", 0)), int(local_window_k)),
                    "is_long_nonrefresh": is_lr,
                }
                if split_name == "train":
                    attr = row["attribute"]
                    lab = row["value"]
                    nb_model["doc"][attr][lab] += 1
                    c = Counter(row["window_words"])
                    for ww, cc in c.items():
                        nb_model["word"][attr][lab][ww] += cc
                        nb_model["total"][attr][lab] += cc
                        nb_model["vocab"][attr].add(ww)
                elif split_name == "test" and is_lr:
                    test_long_rows.append(row)

            for t in tuples_seen_doc:
                tuple_doc_freq[t] += 1

    edge_nll, edge_acc, eval_edges = _score_nb(nb_model, test_long_rows)

    total_words = sum(global_words.values())
    mean_doc_ttr = float(sum(doc_ttrs) / max(1, len(doc_ttrs)))
    global_ttr = float(len(global_words) / max(1, total_words))

    top_verb_share = 0.0
    if verb_counts:
        top_verb_share = max(verb_counts.values()) / max(1, sum(verb_counts.values()))
    top_template_share = 0.0
    ent = 0.0
    if template_counts:
        den = sum(template_counts.values())
        top_template_share = max(template_counts.values()) / max(1, den)
        for c in template_counts.values():
            p = c / den
            ent -= p * math.log(p + 1e-12, 2)

    tuple_counts = sorted(tuple_doc_freq.values())
    top_tuple_doc_freq = max(tuple_counts) if tuple_counts else 0
    n_docs = len(all_records)
    top_tuple_doc_share = float(top_tuple_doc_freq / max(1, n_docs))

    sample_text = (selected_scale_dir / "sample_documents.txt").read_text(encoding="utf-8") if (selected_scale_dir / "sample_documents.txt").exists() else ""
    sample_count = sample_text.count("=== doc_id=")

    gate_a = {
        "pass": bool(total_edges > 0 and (long_nonrefresh / max(1, total_edges)) >= 0.30),
        "edge_count": int(total_edges),
        "non_empty_assertion": bool(total_edges > 0),
        "nonlocal_nonrefreshed_fraction": float(long_nonrefresh / max(1, total_edges)),
        "threshold": 0.30,
    }
    gate_b = {
        "pass": bool(eval_edges > 0 and edge_nll >= 0.30 and edge_acc <= 0.55),
        "evaluated_edge_count": int(eval_edges),
        "local_edge_nll": float(edge_nll),
        "local_edge_accuracy": float(edge_acc),
        "nll_threshold": 0.30,
        "accuracy_threshold": 0.55,
        "model": "local_window_multinomial_nb",
    }
    gate_c = {
        "pass": bool(
            top_verb_share < 0.25
            and top_template_share < 0.35
            and mean_doc_ttr >= 0.08
            and global_ttr >= 0.0002
            and ent >= 2.0
            and top_tuple_doc_share < tuple_cap
        ),
        "top_verb_share": float(top_verb_share),
        "top_template_share": float(top_template_share),
        "mean_document_ttr": float(mean_doc_ttr),
        "global_ttr": float(global_ttr),
        "template_entropy": float(ent),
        "top_tuple_doc_share": float(top_tuple_doc_share),
        "thresholds": {
            "top_verb_share_max": 0.25,
            "top_template_share_max": 0.35,
            "mean_document_ttr_min": 0.08,
            "global_ttr_min": 0.0002,
            "template_entropy_min": 2.0,
            "top_tuple_doc_share_max": float(tuple_cap),
        },
    }
    gate_d = {"pass": bool(sample_count >= 10), "sample_count": int(sample_count)}

    return {
        "scale": selected_scale_dir.name,
        "paths": {
            "train": _rel_or_abs(train_path),
            "val": _rel_or_abs(val_path),
            "test": _rel_or_abs(test_path),
        },
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "gate_a": gate_a,
        "gate_b": gate_b,
        "gate_c": gate_c,
        "gate_d": gate_d,
        "overall_pass": bool(gate_a["pass"] and gate_b["pass"] and gate_c["pass"] and gate_d["pass"]),
        "tuple_recurrence": {
            "distinct_long_range_tuples": int(len(tuple_doc_freq)),
            "top_tuple_doc_freq": int(top_tuple_doc_freq),
            "top_tuple_doc_share": float(top_tuple_doc_share),
        },
    }


@dataclass
class TrialResult:
    seed: int
    model_kind: str
    stage: str
    status: str
    trial_id: str
    trial_json: str
    train_loss_final: float
    val_nll: float
    val_long_range_nll: float
    test_nll: float
    test_long_range_nll: float
    peak_gpu_mem_mb: float
    error: str
    runtime_sec: float


def _run_validation_trial_worker(payload: dict[str, Any]) -> dict[str, Any]:
    seed = int(payload["seed"])
    kind = str(payload["model"])
    trial = dict(payload["trial"])
    trial_id = str(payload["trial_id"])
    seq_len = int(payload["seq_len"])
    local_window_k = int(payload["local_window_k"])
    train_path = Path(payload["train_path"])
    val_path = Path(payload["val_path"])
    max_docs_train = int(payload.get("max_docs_train", 0))
    max_docs_val = int(payload.get("max_docs_val", 0))
    max_steps = int(payload["max_steps"])
    plan_added_target = int(payload.get("plan_added_target", 0))
    gpu_id = payload.get("gpu_id")

    if gpu_id is not None and torch.cuda.is_available():
        trial_device = torch.device(f"cuda:{int(gpu_id)}")
    else:
        trial_device = torch.device("cpu")

    base_cfg = dict(payload["base_cfg"])
    cfg = _apply_train_overrides(base_cfg, trial, max_steps=max_steps, device_str=str(trial_device))
    cfg.setdefault("train", {})
    parallel_workers = int(payload.get("parallel_workers", 1))
    if parallel_workers > 1:
        # Hard-disable per-trial DataLoader subprocesses in parallel mode.
        # Otherwise worker_count x dataloader_workers causes process buildup.
        cfg["train"]["num_workers"] = 0
        cfg["train"]["persistent_workers"] = False
    set_seed(seed)

    train_records = list(read_jsonl_zst(train_path))
    val_records = list(read_jsonl_zst(val_path))
    if max_docs_train > 0:
        train_records = train_records[:max_docs_train]
    if max_docs_val > 0:
        val_records = val_records[:max_docs_val]

    model = _build_model(kind, cfg, trial, plan_added_target=plan_added_target)
    model = _maybe_wrap_data_parallel(model, [], batch_size=int(cfg.get("train", {}).get("batch_size", 1)))
    model.to(trial_device)

    status = "ok"
    err = ""
    train_loss = math.nan
    val_nll = math.nan
    val_lr_nll = math.nan
    peak_gpu_mem_mb = math.nan
    t0 = time.time()

    try:
        if trial_device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(trial_device)
        metrics = train_model(
            model,
            _seed_longrange_doc_records(train_records, local_window_k),
            cfg,
            seq_len=seq_len,
            block_size=int(trial.get("block_size", base_cfg.get("model", {}).get("block_size", 16))),
            seed=seed,
            run_dir=Path(payload["checkpoint_dir"]),
        )
        train_loss = float(metrics.get("train_loss_final", math.nan))
        vm = _compute_doc_and_edge_metrics(model, val_records, seq_len=seq_len, local_window_k=local_window_k)
        val_nll = float(vm["overall_nll"])
        val_lr_nll = float(vm["long_range_nll"])
        if trial_device.type == "cuda":
            peak_gpu_mem_mb = float(torch.cuda.max_memory_allocated(trial_device) / (1024**2))
    except Exception as exc:
        status = "failed"
        err = repr(exc)

    runtime_sec = float(time.time() - t0)
    return {
        "seed": seed,
        "model": kind,
        "trial_id": trial_id,
        "status": status,
        "trial": json.dumps(trial, sort_keys=True),
        "train_loss_final": train_loss,
        "val_nll": val_nll,
        "val_long_range_nll": val_lr_nll,
        "peak_gpu_mem_mb": peak_gpu_mem_mb,
        "runtime_sec": runtime_sec,
        "error": err,
        "gpu_id": int(gpu_id) if gpu_id is not None else -1,
    }


def _run_validation_batch_worker(payload: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = payload.get("gpu_id")
    jobs = list(payload.get("jobs", []))
    out: list[dict[str, Any]] = []
    for job in jobs:
        jj = dict(job)
        jj["gpu_id"] = gpu_id
        out.append(_run_validation_trial_worker(jj))
    return out


def _run_selected_retrain_trial_worker(payload: dict[str, Any]) -> dict[str, Any]:
    seed = int(payload["seed"])
    kind = str(payload["model"])
    trial = dict(payload["trial"])
    trial_id = str(payload["trial_id"])
    seq_len = int(payload["seq_len"])
    local_window_k = int(payload["local_window_k"])
    max_steps = int(payload["max_steps"])
    plan_added_target = int(payload.get("plan_added_target", 0))
    gpu_id = payload.get("gpu_id")

    if gpu_id is not None and torch.cuda.is_available():
        trial_device = torch.device(f"cuda:{int(gpu_id)}")
    else:
        trial_device = torch.device(str(payload.get("device", "cpu")))

    base_cfg = dict(payload["base_cfg"])
    cfg = _apply_train_overrides(base_cfg, trial, max_steps=max_steps, device_str=str(trial_device))
    cfg.setdefault("train", {})
    cfg["train"]["num_workers"] = 0
    cfg["train"]["persistent_workers"] = False

    # Ensure deterministic model initialization for this seed.
    set_seed(seed)

    model = _build_model(kind, cfg, trial, plan_added_target=plan_added_target)
    model = _maybe_wrap_data_parallel(model, payload.get("all_gpu_ids", []), batch_size=int(cfg.get("train", {}).get("batch_size", 1)))
    model.to(trial_device)

    metrics = train_model(
        model,
        _seed_longrange_doc_records(payload["train_records"], local_window_k),
        cfg,
        seq_len=seq_len,
        block_size=int(trial.get("block_size", base_cfg.get("model", {}).get("block_size", 16))),
        seed=seed,
        run_dir=Path(payload["checkpoint_dir"]),
    )

    return {
        "seed": seed,
        "model": kind,
        "trial_id": trial_id,
        "trial": trial,
        "val_nll": float(payload["val_nll"]),
        "val_long_range_nll": float(payload["val_long_range_nll"]),
        "train_loss_final": float(metrics.get("train_loss_final", math.nan)),
        "model_obj": model,
    }


def _run_selected_retrain_batch_worker(payload: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = payload.get("gpu_id")
    jobs = list(payload.get("jobs", []))
    out: list[dict[str, Any]] = []
    for job in jobs:
        jj = dict(job)
        jj["gpu_id"] = gpu_id
        out.append(_run_selected_retrain_trial_worker(jj))
    return out


def _trial_space(args: argparse.Namespace, model_kind: str, default_plan_dim: int) -> list[dict[str, Any]]:
    lrs = _parse_csv_floats(args.lrs)
    wds = _parse_csv_floats(args.weight_decays)
    warmups = _parse_csv_ints(args.warmup_steps)
    dps = _parse_csv_floats(args.dropouts)
    common = [
        {"lr": lr, "weight_decay": wd, "warmup_steps": wu, "dropout": dp}
        for lr in lrs
        for wd in wds
        for wu in warmups
        for dp in dps
    ]
    if model_kind in {"local_window", "param_matched_local"}:
        return common

    block_sizes = _parse_csv_ints(args.plan_block_sizes)
    plan_dims = _parse_csv_ints(args.plan_dims) if args.plan_dims.strip() else [int(default_plan_dim)]
    modes = [m.strip() for m in str(args.plan_encoder_modes).split(",") if m.strip()]
    if not modes:
        modes = ["prev_block", "prefix_online"]
    out: list[dict[str, Any]] = []
    for c in common:
        for r in block_sizes:
            for d in plan_dims:
                for mode in modes:
                    x = dict(c)
                    x["block_size"] = int(r)
                    x["plan_dim"] = int(d)
                    x["plan_encoder_mode"] = mode
                    x["plan_fusion"] = "gated"
                    out.append(x)
    return out


def _apply_train_overrides(cfg: dict[str, Any], trial: dict[str, Any], max_steps: int, device_str: str) -> dict[str, Any]:
    out = json.loads(json.dumps(cfg))
    out.setdefault("train", {})
    out["train"]["lr"] = float(trial.get("lr", out["train"].get("lr", 2e-4)))
    out["train"]["weight_decay"] = float(trial.get("weight_decay", out["train"].get("weight_decay", 0.1)))
    out["train"]["warmup_steps"] = int(trial.get("warmup_steps", out["train"].get("warmup_steps", 500)))
    out["train"]["max_steps"] = int(max_steps)
    out["train"]["device"] = str(device_str)
    out.setdefault("model", {})
    out["model"]["dropout"] = float(trial.get("dropout", out["model"].get("dropout", 0.1)))
    out["model"]["attention_mode"] = "local_window"
    out["model"]["local_window_size"] = int(out.get("data", {}).get("local_window_k", out["model"].get("local_window_size", 512)))
    return out


def _choose_scale(
    scaling_summary: dict[str, Any],
    tuple_cap: float,
    forced_scale: str | None = None,
    allow_failed_forced_scale: bool = False,
) -> dict[str, Any] | None:
    rows = []
    for s in scaling_summary.get("scales", []):
        gates = s.get("gates", {})
        passed = bool(gates.get("overall_pass", False))
        share = float(s.get("tuple_recurrence", {}).get("top_tuple_doc_share", 1.0))
        rows.append({
            "scale": str(s.get("scale")),
            "n_docs": int(s.get("n_docs", 0)),
            "passed": passed,
            "top_tuple_doc_share": share,
            "raw": s,
        })
    if forced_scale:
        for row in rows:
            if row["scale"] != str(forced_scale):
                continue
            if allow_failed_forced_scale:
                return row
            if row["passed"] and row["top_tuple_doc_share"] <= float(tuple_cap):
                return row
            return None
        return None
    cands = [r for r in rows if r["passed"] and r["top_tuple_doc_share"] <= float(tuple_cap)]
    if not cands:
        return None
    cands.sort(key=lambda x: (x["n_docs"], x["top_tuple_doc_share"]))
    return cands[0]


def _seed_longrange_doc_records(records: list[dict[str, Any]], local_window_k: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in records:
        # Keep all docs; long-range filtering happens at edge level in metric code.
        out.append(rec)
    return out


def _paired_ci(a: list[float], b: list[float], n_boot: int, seed: int) -> dict[str, Any]:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    finite = np.isfinite(aa) & np.isfinite(bb)
    if finite.sum() == 0:
        return {"mean_diff": math.nan, "ci_low": math.nan, "ci_high": math.nan, "n": 0}
    return paired_bootstrap_ci(aa[finite], bb[finite], n_boot=n_boot, seed=seed)


def _finite_mean(xs: list[float] | np.ndarray) -> float:
    arr = np.asarray(xs, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return math.nan
    return float(finite.mean())


def _make_report(path: Path, summary: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# Naturalistic PlanGen Honest Measurement")
    lines.append("")
    lines.append("## Chosen Scale")
    lines.append(f"- selected_scale: {summary['selected_scale']['scale']}")
    lines.append(f"- selected_n_docs: {summary['selected_scale']['n_docs']}")
    lines.append(f"- selection_reason: {summary['selected_scale']['reason']}")
    lines.append("")
    lines.append("## Gates Reconfirmed")
    gates = summary["gates_reconfirmed"]
    lines.append(f"- gate_a_pass: {gates['gate_a']['pass']}")
    lines.append(f"- gate_b_pass: {gates['gate_b']['pass']}")
    lines.append(f"- gate_c_pass: {gates['gate_c']['pass']}")
    lines.append(f"- gate_d_pass: {gates['gate_d']['pass']}")
    lines.append(f"- overall_pass: {gates['overall_pass']}")
    lines.append("")

    if not summary.get("locked_test_ran", False):
        lines.append("## Early Stop")
        lines.append(f"- reason: {summary.get('stop_reason', 'gates_failed')}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    lines.append("## Overall Locked-Test NLL")
    for model, metrics in summary["locked_test"]["per_model"].items():
        lines.append(f"- {model}: mean_test_nll={metrics['mean_test_nll']:.6f}, mean_train_loss={metrics['mean_train_loss']:.6f}, mean_train_val_gap={metrics['mean_train_val_gap']:.6f}")
    lines.append(f"- baseline_minus_plan_ci_overall_local: {summary['locked_test']['overall_ci_baseline_minus_plan']['local_window']}")
    lines.append(f"- baseline_minus_plan_ci_overall_param: {summary['locked_test']['overall_ci_baseline_minus_plan']['param_matched_local']}")
    lines.append("")

    lines.append("## Headline Long-Range Positions")
    for model, metrics in summary["locked_test"]["per_model"].items():
        lines.append(f"- {model}: mean_long_range_nll={metrics['mean_long_range_nll']:.6f}, long_range_edges={metrics['total_long_range_edges']}")
    lines.append(f"- plan_minus_local_ci: {summary['locked_test']['headline_ci_plan_minus_baseline']['local_window']}")
    lines.append(f"- plan_minus_param_ci: {summary['locked_test']['headline_ci_plan_minus_baseline']['param_matched_local']}")
    lines.append("")

    lines.append("## Distance Curve")
    for row in summary["locked_test"]["distance_curve"]:
        lines.append(
            f"- model={row['model']}, distance_bin={row['distance_bin']}, n_edges={row['n_edges']}, accuracy={row['accuracy']:.6f}, nll={row['mean_nll']:.6f}"
        )
    lines.append("")

    lines.append("## Interventions")
    for row in summary["interventions"]:
        lines.append(
            f"- intervention={row['intervention']}, mean_delta_nll={row['mean_delta_nll']:.6f}, ci=[{row['ci_low']:.6f}, {row['ci_high']:.6f}], mean_delta_long_range_nll={row['mean_delta_long_range_nll']:.6f}"
        )
    lines.append("")

    lines.append("## Memory Utilization")
    mem = summary.get("memory_utilization", {})
    for model, stats in mem.items():
        lines.append(
            f"- {model}: trials={stats.get('n_trials', 0)}, mean_peak_gpu_mem_mb={stats.get('mean_peak_gpu_mem_mb', float('nan')):.2f}, p95_peak_gpu_mem_mb={stats.get('p95_peak_gpu_mem_mb', float('nan')):.2f}, max_peak_gpu_mem_mb={stats.get('max_peak_gpu_mem_mb', float('nan')):.2f}"
        )
    lines.append("")

    lines.append("## Pre-Registered Interpretation")
    lines.append(f"- verdict: {summary['interpretation']['verdict']}")
    lines.append(f"- rationale: {summary['interpretation']['rationale']}")
    lines.append("")

    lines.append("## Attempt Log")
    lines.append(f"- attempted_runs: {summary['attempt_counts']['total']}")
    lines.append(f"- failed_runs: {summary['attempt_counts']['failed']}")
    lines.append("- exact_command:")
    lines.append(f"  - {' '.join(summary['command'])}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    _install_parent_death_signal()
    _install_termination_handlers()
    ap = argparse.ArgumentParser(description="Naturalistic long-range PlanGen honest measurement runner.")
    ap.add_argument("--config", default="configs/hard_confirm_base.yaml")
    ap.add_argument("--scaling-root", default="artifacts/naturalistic_scaling")
    ap.add_argument("--scale", default=None)
    ap.add_argument("--allow-failed-forced-scale", action="store_true")
    ap.add_argument("--out-dir", default="artifacts/naturalistic_planget")
    ap.add_argument("--report-path", default="reports/naturalistic_planget.md")
    ap.add_argument("--tuple-cap", type=float, default=0.005)
    ap.add_argument("--seeds", default="71,72,73,74,75")
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--train-batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--local-window-k", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--prefetch-factor", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=0)
    ap.add_argument("--max-docs-train", type=int, default=0)
    ap.add_argument("--max-docs-val", type=int, default=0)
    ap.add_argument("--max-docs-test", type=int, default=0)
    ap.add_argument("--lrs", default="8e-5")
    ap.add_argument("--weight-decays", default="0.03")
    ap.add_argument("--warmup-steps", default="200")
    ap.add_argument("--dropouts", default="0.08")
    ap.add_argument("--plan-block-sizes", default="16")
    ap.add_argument("--plan-dims", default="256")
    ap.add_argument("--plan-encoder-modes", default="prev_block")
    ap.add_argument("--bootstrap-iters", type=int, default=2000)
    ap.add_argument("--gpu-min-free-mb", type=int, default=1024)
    ap.add_argument("--gpu-min-free-ratio", type=float, default=0.05)
    ap.add_argument("--parallel-trial-workers", type=int, default=0)
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    full_gates_path = out_dir / "full_gates.json"
    results_csv_path = out_dir / "results.csv"
    summary_path = out_dir / "summary.json"
    report_path = ROOT / args.report_path

    if summary_path.exists() and not args.force:
        try:
            prev = _read_json(summary_path)
            if bool(prev.get("locked_test_evaluated_once", False)):
                raise SystemExit("locked_test_rerun_blocked: locked test already evaluated once; use --force for debugging")
        except Exception:
            pass

    scaling_summary = _read_json(ROOT / args.scaling_root / "scaling_summary.json")
    selected = _choose_scale(
        scaling_summary,
        tuple_cap=float(args.tuple_cap),
        forced_scale=args.scale,
        allow_failed_forced_scale=bool(args.allow_failed_forced_scale),
    )
    if selected is None:
        summary = {
            "status": "stopped",
            "stop_reason": "forced_scale_failed_gates_or_tuple_cap" if args.scale else "no_scale_passed_under_tuple_cap",
            "locked_test_ran": False,
            "locked_test_evaluated_once": False,
            "command": sys.argv,
        }
        _write_json(summary_path, summary)
        _make_report(report_path, summary)
        raise SystemExit("No passing scale found under tuple recurrence cap.")

    selected_scale = str(selected["scale"])
    selected_scale_dir = ROOT / args.scaling_root / selected_scale
    source_root = Path(args.scaling_root).resolve().parents[2]

    reconfirmed_gates = _reconfirm_gates(selected_scale_dir, source_root=source_root, local_window_k=int(args.local_window_k), tuple_cap=float(args.tuple_cap))
    _write_json(full_gates_path, reconfirmed_gates)

    if (not bool(reconfirmed_gates["overall_pass"])) and (not bool(args.allow_failed_forced_scale)):
        summary = {
            "status": "stopped",
            "stop_reason": "reconfirmed_gates_failed",
            "selected_scale": {
                "scale": selected_scale,
                "n_docs": int(selected["n_docs"]),
                "reason": "smallest passing scale from scaling sweep, then reconfirmed on exact splits",
            },
            "gates_reconfirmed": reconfirmed_gates,
            "locked_test_ran": False,
            "locked_test_evaluated_once": False,
            "command": sys.argv,
        }
        _write_json(summary_path, summary)
        _write_csv(results_csv_path, [{"status": "stopped", "reason": "reconfirmed_gates_failed"}])
        _make_report(report_path, summary)
        raise SystemExit("Reconfirmed gates failed; stopping before training.")

    gpu_ids, gpu_details = _select_gpu_ids(min_free_mb=int(args.gpu_min_free_mb), min_free_ratio=float(args.gpu_min_free_ratio))
    if torch.cuda.is_available() and gpu_ids:
        device = torch.device(f"cuda:{gpu_ids[0]}")
    else:
        device = torch.device("cpu")
        gpu_ids = []

    # Load selected split.
    manifest = _read_json(selected_scale_dir / "split_manifest.json")
    train_records = list(read_jsonl_zst(_resolve_manifest_path(source_root, manifest["paths"]["train"])))
    val_records = list(read_jsonl_zst(_resolve_manifest_path(source_root, manifest["paths"]["val"])))
    test_records = list(read_jsonl_zst(_resolve_manifest_path(source_root, manifest["paths"]["test"])))

    if int(args.max_docs_train) > 0:
        train_records = train_records[: int(args.max_docs_train)]
    if int(args.max_docs_val) > 0:
        val_records = val_records[: int(args.max_docs_val)]
    if int(args.max_docs_test) > 0:
        test_records = test_records[: int(args.max_docs_test)]

    loaded_cfg = load_cfg(args.config)
    base_cfg = deep_merge(
        loaded_cfg,
        {
            "data": {
                "seq_len": int(args.seq_len),
                "local_window_k": int(args.local_window_k),
            },
            "model": {
                "max_seq_len": int(args.seq_len),
                "attention_mode": "local_window",
                "local_window_size": int(args.local_window_k),
            },
            "train": {
                "batch_size": int(args.train_batch_size),
                "max_steps": int(args.max_steps),
                "bf16": bool(torch.cuda.is_available()),
                "device": str(device),
                "num_workers": int(args.num_workers),
                "pin_memory": bool(torch.cuda.is_available()),
                "prefetch_factor": int(args.prefetch_factor),
                "log_every": int(args.log_every),
            },
            "eval": {"num_docs": 0},
        },
    )

    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    if len(seeds) < 1:
        raise SystemExit("At least 1 seed is required.")

    seq_len = int(base_cfg.get("data", {}).get("seq_len", int(args.seq_len)))
    local_window_k = int(base_cfg.get("data", {}).get("local_window_k", int(args.local_window_k)))

    # Pre-register selection rule before locked test.
    prereg = {
        "selection_metric": "validation_long_range_nll_min",
        "tie_breaker": "validation_overall_nll_min",
        "locked_test_once": True,
        "interpretation_rules": {
            "strong_positive": "PlanGen beats local and param-matched with CI>0 on long-range positions, advantage grows with distance.",
            "non_mechanistic_positive": "Average gain only or no long-range gain / no win vs param-matched.",
            "important_negative": "No PlanGen win; templated-source advantage does not transfer.",
            "mixed": "Mixed outcomes with no overclaiming.",
        },
    }

    all_rows: list[dict[str, Any]] = []
    trial_logs: list[TrialResult] = []

    selected_trials: dict[tuple[str, int], dict[str, Any]] = {}
    selected_models_for_test: dict[tuple[str, int], torch.nn.Module] = {}
    train_val_gap_by_model_seed: dict[tuple[str, int], float] = {}
    train_loss_by_model_seed: dict[tuple[str, int], float] = {}

    # Parameter accounting reference.
    plan_ref = _build_model("plangen", base_cfg, {"plan_encoder_mode": "prev_block", "block_size": 16, "plan_dim": int(base_cfg["model"]["plan_dim"]), "dropout": 0.1})
    local_ref = _build_model("local_window", base_cfg, {"dropout": 0.1})
    plan_added_target = max(0, _non_embedding_params(plan_ref) - _non_embedding_params(local_ref))

    # Build validation jobs first, then execute them in parallel workers.
    train_path = _resolve_manifest_path(source_root, manifest["paths"]["train"])
    val_path = _resolve_manifest_path(source_root, manifest["paths"]["val"])
    jobs: list[dict[str, Any]] = []
    for seed_idx, seed in enumerate(seeds):
        del seed_idx
        for kind in ["local_window", "param_matched_local", "plangen"]:
            trials = _trial_space(args, kind, default_plan_dim=int(base_cfg["model"].get("plan_dim", 256)))
            for idx, trial in enumerate(trials):
                trial_id = f"{kind}_trial{idx:03d}_seed{seed}"
                jobs.append(
                    {
                        "seed": int(seed),
                        "model": kind,
                        "trial": dict(trial),
                        "trial_id": trial_id,
                        "seq_len": int(seq_len),
                        "local_window_k": int(local_window_k),
                        "train_path": str(train_path),
                        "val_path": str(val_path),
                        "max_docs_train": int(args.max_docs_train),
                        "max_docs_val": int(args.max_docs_val),
                        "max_steps": int(args.max_steps),
                        "plan_added_target": int(plan_added_target),
                        "parallel_workers": int(workers) if "workers" in locals() else int(args.parallel_trial_workers or 1),
                        "base_cfg": base_cfg,
                        "checkpoint_dir": str(out_dir / "checkpoints" / trial_id),
                    }
                )

    if gpu_ids:
        default_workers = len(gpu_ids) * max(1, int(args.workers_per_gpu))
    else:
        default_workers = max(1, min(4, os.cpu_count() or 1))
    workers = int(args.parallel_trial_workers) if int(args.parallel_trial_workers) > 0 else int(default_workers)

    # Pin each worker process to one GPU to avoid cross-GPU context buildup.
    batch_payloads: list[dict[str, Any]] = []
    if gpu_ids:
        workers_per_gpu = max(1, int(args.workers_per_gpu))
        gpu_slot_cap = max(1, len(gpu_ids) * workers_per_gpu)
        # Support worker counts greater than GPU count by creating multiple slots
        # per GPU. This lets several independent runs execute concurrently on the
        # same device while keeping each process pinned to one GPU.
        n_slots = max(1, min(int(workers), int(gpu_slot_cap), len(jobs) if jobs else 1))
        slot_gpu_ids = [int(gpu_ids[i % len(gpu_ids)]) for i in range(n_slots)]
        jobs_by_slot: list[list[dict[str, Any]]] = [[] for _ in range(n_slots)]
        for i, j in enumerate(jobs):
            jj = dict(j)
            jj["parallel_workers"] = int(n_slots)
            jobs_by_slot[i % n_slots].append(jj)
        batch_payloads = [
            {"gpu_id": int(slot_gpu_ids[i]), "jobs": jobs_by_slot[i]}
            for i in range(n_slots)
            if jobs_by_slot[i]
        ]
    else:
        # CPU fallback: split jobs into a few chunks.
        n_chunks = max(1, min(int(workers), len(jobs) if jobs else 1))
        chunks: list[list[dict[str, Any]]] = [[] for _ in range(n_chunks)]
        for i, j in enumerate(jobs):
            jj = dict(j)
            jj["parallel_workers"] = int(n_chunks)
            chunks[i % n_chunks].append(jj)
        batch_payloads = [{"gpu_id": None, "jobs": c} for c in chunks if c]

    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(batch_payloads), mp_context=ctx) as ex:
        futs = [ex.submit(_run_validation_batch_worker, b) for b in batch_payloads]
        val_total = len(futs)
        val_done = 0
        val_job_total = len(jobs)
        val_job_done = 0
        for fut in concurrent.futures.as_completed(futs):
            rows = list(fut.result())
            val_done += 1
            _print_progress("validation_batch", val_done, val_total, {"rows": int(len(rows))})
            for row in rows:
                val_job_done += 1
                seed = int(row["seed"])
                kind = str(row["model"])
                _print_progress(
                    "validation_search",
                    val_job_done,
                    val_job_total,
                    {
                        "seed": seed,
                        "model": kind,
                        "trial_id": str(row.get("trial_id", "")),
                        "status": str(row.get("status", "ok")),
                        "gpu_id": int(row.get("gpu_id", -1)),
                    },
                )
                trial_logs.append(
                    TrialResult(
                        seed=seed,
                        model_kind=kind,
                        stage="validation_search",
                        status=str(row["status"]),
                        trial_id=str(row["trial_id"]),
                        trial_json=str(row["trial"]),
                        train_loss_final=float(row["train_loss_final"]),
                        val_nll=float(row["val_nll"]),
                        val_long_range_nll=float(row["val_long_range_nll"]),
                        test_nll=math.nan,
                        test_long_range_nll=math.nan,
                        peak_gpu_mem_mb=float(row.get("peak_gpu_mem_mb", math.nan)),
                        error=str(row.get("error", "")),
                        runtime_sec=float(row.get("runtime_sec", math.nan)),
                    )
                )
                all_rows.append(
                    {
                        "stage": "validation_search",
                        "seed": seed,
                        "model": kind,
                        "trial_id": row["trial_id"],
                        "status": row["status"],
                        "trial": row["trial"],
                        "train_loss_final": row["train_loss_final"],
                        "val_nll": row["val_nll"],
                        "val_long_range_nll": row["val_long_range_nll"],
                        "peak_gpu_mem_mb": row.get("peak_gpu_mem_mb", math.nan),
                        "runtime_sec": row.get("runtime_sec", math.nan),
                        "gpu_id": row.get("gpu_id", -1),
                        "error": row.get("error", ""),
                    }
                )

    # Select validation winners and retrain selected models for locked test.
    retrain_jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for kind in ["local_window", "param_matched_local", "plangen"]:
            cand = [
                r for r in all_rows
                if str(r.get("stage")) == "validation_search"
                and int(r.get("seed", -1)) == int(seed)
                and str(r.get("model")) == kind
                and str(r.get("status")) == "ok"
            ]
            if not cand:
                raise SystemExit(f"No successful validation trial for {kind} seed {seed}")
            best: dict[str, Any] | None = None
            for r in cand:
                val_nll = float(r.get("val_nll", math.nan))
                val_lr = float(r.get("val_long_range_nll", math.nan))
                primary = val_lr if math.isfinite(val_lr) else val_nll
                score = (primary, val_nll)
                if best is None or score < (best["primary"], best["val_nll"]):
                    best = {
                        "row": r,
                        "primary": primary,
                        "val_nll": val_nll,
                    }
            assert best is not None
            row = best["row"]
            trial = json.loads(str(row["trial"]))
            trial_id = str(row["trial_id"])
            retrain_jobs.append(
                {
                    "seed": int(seed),
                    "model": kind,
                    "trial": trial,
                    "trial_id": trial_id,
                    "val_nll": float(best["val_nll"]),
                    "val_long_range_nll": float(best["primary"]),
                    "seq_len": int(seq_len),
                    "local_window_k": int(local_window_k),
                    "max_steps": int(args.max_steps),
                    "plan_added_target": int(plan_added_target),
                    "base_cfg": base_cfg,
                    "train_records": train_records,
                    "checkpoint_dir": out_dir / "checkpoints" / f"selected_{trial_id}",
                    "device": str(device),
                    "all_gpu_ids": list(gpu_ids),
                }
            )

    retrain_total = len(retrain_jobs)
    retrain_done = 0
    workers_per_gpu = max(1, int(args.workers_per_gpu))
    gpu_slot_cap = max(1, len(gpu_ids) * workers_per_gpu) if gpu_ids else 1
    retrain_workers = 1
    if int(args.parallel_trial_workers) > 0:
        retrain_workers = int(args.parallel_trial_workers)
    elif gpu_ids:
        retrain_workers = int(gpu_slot_cap)
    retrain_workers = max(1, min(retrain_workers, retrain_total))
    if gpu_ids:
        retrain_workers = min(retrain_workers, int(gpu_slot_cap))

    if retrain_workers <= 1:
        for job in retrain_jobs:
            if torch.cuda.is_available() and gpu_ids:
                seed = int(job["seed"])
                kind = str(job["model"])
                kind_offset = 0 if kind == "local_window" else 1 if kind == "param_matched_local" else 2
                job["gpu_id"] = int(gpu_ids[(seed + kind_offset) % len(gpu_ids)])
            row = _run_selected_retrain_trial_worker(job)
            kind = str(row["model"])
            seed = int(row["seed"])
            train_loss_final = float(row["train_loss_final"])
            selected_trials[(kind, seed)] = {
                "trial": dict(row["trial"]),
                "trial_id": str(row["trial_id"]),
                "val_nll": float(row["val_nll"]),
                "val_long_range_nll": float(row["val_long_range_nll"]),
                "train_loss_final": train_loss_final,
            }
            selected_models_for_test[(kind, seed)] = row["model_obj"]
            train_val_gap_by_model_seed[(kind, seed)] = float(float(row["val_nll"]) - train_loss_final)
            train_loss_by_model_seed[(kind, seed)] = train_loss_final
            retrain_done += 1
            _print_progress(
                "selected_retrain",
                retrain_done,
                retrain_total,
                {"seed": seed, "model": kind, "trial_id": str(row["trial_id"])},
            )
    else:
        slot_gpu_ids = [int(gpu_ids[i % len(gpu_ids)]) for i in range(retrain_workers)] if gpu_ids else [None] * retrain_workers
        jobs_by_slot: list[list[dict[str, Any]]] = [[] for _ in range(retrain_workers)]
        for idx, job in enumerate(retrain_jobs):
            jobs_by_slot[idx % retrain_workers].append(job)
        batch_payloads = [
            {"gpu_id": slot_gpu_ids[i], "jobs": jobs_by_slot[i]}
            for i in range(retrain_workers)
            if jobs_by_slot[i]
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch_payloads)) as ex:
            futs = [ex.submit(_run_selected_retrain_batch_worker, bp) for bp in batch_payloads]
            for fut in concurrent.futures.as_completed(futs):
                for row in fut.result():
                    kind = str(row["model"])
                    seed = int(row["seed"])
                    train_loss_final = float(row["train_loss_final"])
                    selected_trials[(kind, seed)] = {
                        "trial": dict(row["trial"]),
                        "trial_id": str(row["trial_id"]),
                        "val_nll": float(row["val_nll"]),
                        "val_long_range_nll": float(row["val_long_range_nll"]),
                        "train_loss_final": train_loss_final,
                    }
                    selected_models_for_test[(kind, seed)] = row["model_obj"]
                    train_val_gap_by_model_seed[(kind, seed)] = float(float(row["val_nll"]) - train_loss_final)
                    train_loss_by_model_seed[(kind, seed)] = train_loss_final
                    retrain_done += 1
                    _print_progress(
                        "selected_retrain",
                        retrain_done,
                        retrain_total,
                        {"seed": seed, "model": kind, "trial_id": str(row["trial_id"])},
                    )

    # Locked test exactly once using selected validation winners.
    locked_per_seed: list[dict[str, Any]] = []
    per_model_seed_overall: dict[str, list[float]] = {"local_window": [], "param_matched_local": [], "plangen": []}
    per_model_seed_longrange: dict[str, list[float]] = {"local_window": [], "param_matched_local": [], "plangen": []}
    per_model_edge_rows: dict[str, list[dict[str, Any]]] = {"local_window": [], "param_matched_local": [], "plangen": []}

    locked_total = len(seeds)
    locked_done = 0
    for seed in seeds:
        row: dict[str, Any] = {"seed": seed}
        for kind in ["local_window", "param_matched_local", "plangen"]:
            model = selected_models_for_test[(kind, seed)]
            tm = _compute_doc_and_edge_metrics(model, test_records, seq_len=seq_len, local_window_k=local_window_k)
            row[f"{kind}_test_nll"] = float(tm["overall_nll"])
            row[f"{kind}_test_long_range_nll"] = float(tm["long_range_nll"])
            row[f"{kind}_long_range_edges"] = int(len(tm["long_edge_rows"]))
            per_model_seed_overall[kind].append(float(tm["overall_nll"]))
            per_model_seed_longrange[kind].append(float(tm["long_range_nll"]))
            # Keep seed tag for distance curve.
            for er in tm["edge_rows"]:
                per_model_edge_rows[kind].append({**er, "seed": seed})

        row["seed_win_plangen_vs_local_window"] = int(row["plangen_test_nll"] < row["local_window_test_nll"])
        row["seed_win_plangen_vs_param_matched_local"] = int(row["plangen_test_nll"] < row["param_matched_local_test_nll"])
        locked_per_seed.append(row)
        all_rows.append({"stage": "locked_test", **row})
        locked_done += 1
        _print_progress("locked_test", locked_done, locked_total, {"seed": int(seed)})

    # Interventions on selected PlanGen checkpoints.
    iv_specs: dict[str, dict[str, Any]] = {
        "swap": {"type": "swap", "seed": 2026, "params": {}},
        "scramble": {"type": "scramble", "seed": 2026, "params": {}},
        "dropout": {"type": "dropout", "seed": 2026, "params": {"p": 0.5}},
        "boundary_shift": {"type": "boundary_shift", "seed": 2026, "params": {"delta_blocks": 1}},
    }
    intervention_rows: list[dict[str, Any]] = []
    iv_total = len(iv_specs) * len(seeds)
    iv_done = 0
    for iv_name, iv_spec in iv_specs.items():
        clean_overall: list[float] = []
        iv_overall: list[float] = []
        clean_lr: list[float] = []
        iv_lr: list[float] = []
        for seed in seeds:
            model = selected_models_for_test[("plangen", seed)]
            clean = _compute_doc_and_edge_metrics(model, test_records, seq_len=seq_len, local_window_k=local_window_k, intervention=None)
            corr = _compute_doc_and_edge_metrics(model, test_records, seq_len=seq_len, local_window_k=local_window_k, intervention=iv_spec)
            clean_overall.append(float(clean["overall_nll"]))
            iv_overall.append(float(corr["overall_nll"]))
            clean_lr.append(float(clean["long_range_nll"]))
            iv_lr.append(float(corr["long_range_nll"]))
            all_rows.append(
                {
                    "stage": "intervention_seed",
                    "seed": seed,
                    "intervention": iv_name,
                    "clean_nll": float(clean["overall_nll"]),
                    "intervened_nll": float(corr["overall_nll"]),
                    "delta_nll": float(corr["overall_nll"] - clean["overall_nll"]),
                    "clean_long_range_nll": float(clean["long_range_nll"]),
                    "intervened_long_range_nll": float(corr["long_range_nll"]),
                    "delta_long_range_nll": float(corr["long_range_nll"] - clean["long_range_nll"]),
                }
            )
            iv_done += 1
            _print_progress("intervention_eval", iv_done, iv_total, {"intervention": iv_name, "seed": int(seed)})

        ci_overall = _paired_ci(clean_overall, iv_overall, n_boot=int(args.bootstrap_iters), seed=2026)
        ci_lr = _paired_ci(clean_lr, iv_lr, n_boot=int(args.bootstrap_iters), seed=2027)
        intervention_rows.append(
            {
                "intervention": iv_name,
                "mean_delta_nll": _finite_mean(np.asarray(iv_overall, dtype=float) - np.asarray(clean_overall, dtype=float)),
                "ci_low": float(ci_overall["ci_low"]),
                "ci_high": float(ci_overall["ci_high"]),
                "mean_delta_long_range_nll": _finite_mean(np.asarray(iv_lr, dtype=float) - np.asarray(clean_lr, dtype=float)),
                "long_range_ci_low": float(ci_lr["ci_low"]),
                "long_range_ci_high": float(ci_lr["ci_high"]),
            }
        )

    # Distance curve.
    distance_curve_rows: list[dict[str, Any]] = []
    for model_name, rows in per_model_edge_rows.items():
        by_bin: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_bin[str(r["distance_bin"])].append(r)
        for dbin, vals in sorted(by_bin.items()):
            acc = float(np.mean([int(v["correct"]) for v in vals])) if vals else math.nan
            nll = float(np.mean([float(v["nll"]) for v in vals])) if vals else math.nan
            distance_curve_rows.append(
                {
                    "model": model_name,
                    "distance_bin": dbin,
                    "n_edges": int(len(vals)),
                    "accuracy": acc,
                    "mean_nll": nll,
                }
            )

    # CIs and wins.
    ci_overall_local = _paired_ci(per_model_seed_overall["plangen"], per_model_seed_overall["local_window"], n_boot=int(args.bootstrap_iters), seed=31)
    ci_overall_param = _paired_ci(per_model_seed_overall["plangen"], per_model_seed_overall["param_matched_local"], n_boot=int(args.bootstrap_iters), seed=37)
    # Headline: PLAN - BASELINE on long-range positions.
    ci_headline_plan_minus_local = _paired_ci(per_model_seed_longrange["local_window"], per_model_seed_longrange["plangen"], n_boot=int(args.bootstrap_iters), seed=41)
    ci_headline_plan_minus_param = _paired_ci(per_model_seed_longrange["param_matched_local"], per_model_seed_longrange["plangen"], n_boot=int(args.bootstrap_iters), seed=43)

    def _mean(xs: list[float]) -> float:
        arr = np.asarray(xs, dtype=float)
        if not np.isfinite(arr).any():
            return math.nan
        return float(np.nanmean(arr))

    # Interpretation.
    longrange_local_win = bool(math.isfinite(ci_headline_plan_minus_local["ci_low"]) and ci_headline_plan_minus_local["ci_low"] > 0.0)
    longrange_param_win = bool(math.isfinite(ci_headline_plan_minus_param["ci_low"]) and ci_headline_plan_minus_param["ci_low"] > 0.0)
    # Distance growth proxy: plan-local gap gets larger from nearest to farthest bin.
    plan_curve = {r["distance_bin"]: r for r in distance_curve_rows if r["model"] == "plangen"}
    local_curve = {r["distance_bin"]: r for r in distance_curve_rows if r["model"] == "local_window"}
    near = ["0_512", "513_1024"]
    far = ["1537_2048", "2049_4096", "gt_4096"]
    near_gap = []
    far_gap = []
    for b in near:
        if b in plan_curve and b in local_curve and math.isfinite(plan_curve[b]["mean_nll"]) and math.isfinite(local_curve[b]["mean_nll"]):
            near_gap.append(local_curve[b]["mean_nll"] - plan_curve[b]["mean_nll"])
    for b in far:
        if b in plan_curve and b in local_curve and math.isfinite(plan_curve[b]["mean_nll"]) and math.isfinite(local_curve[b]["mean_nll"]):
            far_gap.append(local_curve[b]["mean_nll"] - plan_curve[b]["mean_nll"])
    grows_with_distance = bool(np.mean(far_gap) > np.mean(near_gap)) if near_gap and far_gap else False

    if longrange_local_win and longrange_param_win and grows_with_distance:
        verdict = "STRONG positive"
        rationale = "PlanGen beats both baselines on long-range positions with CI above zero, and gains increase with distance."
    elif (_mean(per_model_seed_overall["local_window"]) > _mean(per_model_seed_overall["plangen"])) and not longrange_local_win:
        verdict = "average-only gain"
        rationale = "Any overall gain is not supported on long-range headline positions."
    elif (not longrange_local_win) and (not longrange_param_win):
        verdict = "IMPORTANT NEGATIVE"
        rationale = "PlanGen does not beat baselines on long-range positions; templated-source advantage likely does not transfer."
    else:
        verdict = "mixed"
        rationale = "Results are mixed and do not support a single strong directional claim."

    locked = {
        "per_seed": locked_per_seed,
        "per_model": {
            "local_window": {
                "mean_test_nll": _mean(per_model_seed_overall["local_window"]),
                "mean_long_range_nll": _mean(per_model_seed_longrange["local_window"]),
                "total_long_range_edges": int(sum(r["local_window_long_range_edges"] for r in locked_per_seed)),
                "seed_wins_vs_plangen": int(sum(1 for r in locked_per_seed if r["local_window_test_nll"] < r["plangen_test_nll"])),
                "mean_train_loss": _mean([train_loss_by_model_seed[("local_window", s)] for s in seeds]),
                "mean_train_val_gap": _mean([train_val_gap_by_model_seed[("local_window", s)] for s in seeds]),
            },
            "param_matched_local": {
                "mean_test_nll": _mean(per_model_seed_overall["param_matched_local"]),
                "mean_long_range_nll": _mean(per_model_seed_longrange["param_matched_local"]),
                "total_long_range_edges": int(sum(r["param_matched_local_long_range_edges"] for r in locked_per_seed)),
                "seed_wins_vs_plangen": int(sum(1 for r in locked_per_seed if r["param_matched_local_test_nll"] < r["plangen_test_nll"])),
                "mean_train_loss": _mean([train_loss_by_model_seed[("param_matched_local", s)] for s in seeds]),
                "mean_train_val_gap": _mean([train_val_gap_by_model_seed[("param_matched_local", s)] for s in seeds]),
            },
            "plangen": {
                "mean_test_nll": _mean(per_model_seed_overall["plangen"]),
                "mean_long_range_nll": _mean(per_model_seed_longrange["plangen"]),
                "total_long_range_edges": int(sum(r["plangen_long_range_edges"] for r in locked_per_seed)),
                "seed_wins_vs_local_window": int(sum(r["seed_win_plangen_vs_local_window"] for r in locked_per_seed)),
                "seed_wins_vs_param_matched_local": int(sum(r["seed_win_plangen_vs_param_matched_local"] for r in locked_per_seed)),
                "mean_train_loss": _mean([train_loss_by_model_seed[("plangen", s)] for s in seeds]),
                "mean_train_val_gap": _mean([train_val_gap_by_model_seed[("plangen", s)] for s in seeds]),
            },
        },
        "overall_ci_baseline_minus_plan": {
            "local_window": {
                "mean_diff": float(ci_overall_local["mean_diff"]),
                "ci_low": float(ci_overall_local["ci_low"]),
                "ci_high": float(ci_overall_local["ci_high"]),
                "n": int(ci_overall_local["n"]),
            },
            "param_matched_local": {
                "mean_diff": float(ci_overall_param["mean_diff"]),
                "ci_low": float(ci_overall_param["ci_low"]),
                "ci_high": float(ci_overall_param["ci_high"]),
                "n": int(ci_overall_param["n"]),
            },
        },
        "headline_ci_plan_minus_baseline": {
            "local_window": {
                "mean_diff": float(ci_headline_plan_minus_local["mean_diff"]),
                "ci_low": float(ci_headline_plan_minus_local["ci_low"]),
                "ci_high": float(ci_headline_plan_minus_local["ci_high"]),
                "n": int(ci_headline_plan_minus_local["n"]),
            },
            "param_matched_local": {
                "mean_diff": float(ci_headline_plan_minus_param["mean_diff"]),
                "ci_low": float(ci_headline_plan_minus_param["ci_low"]),
                "ci_high": float(ci_headline_plan_minus_param["ci_high"]),
                "n": int(ci_headline_plan_minus_param["n"]),
            },
        },
        "distance_curve": distance_curve_rows,
    }

    param_local_model = _build_model("param_matched_local", base_cfg, {"dropout": 0.1}, plan_added_target=plan_added_target)
    plan_model = _build_model("plangen", base_cfg, {"plan_encoder_mode": "prev_block", "block_size": 16, "plan_dim": int(base_cfg["model"]["plan_dim"]), "dropout": 0.1})
    local_model = _build_model("local_window", base_cfg, {"dropout": 0.1})

    param_counts = {
        "local_window_total": _total_params(local_model),
        "local_window_non_embedding": _non_embedding_params(local_model),
        "param_matched_total": _total_params(param_local_model),
        "param_matched_non_embedding": _non_embedding_params(param_local_model),
        "plangen_total": _total_params(plan_model),
        "plangen_non_embedding": _non_embedding_params(plan_model),
    }
    param_counts["plangen_added_non_embedding_vs_local"] = int(param_counts["plangen_non_embedding"] - param_counts["local_window_non_embedding"])
    param_counts["param_added_non_embedding_vs_local"] = int(param_counts["param_matched_non_embedding"] - param_counts["local_window_non_embedding"])
    param_counts["param_matched_meets_target"] = bool(param_counts["param_added_non_embedding_vs_local"] >= param_counts["plangen_added_non_embedding_vs_local"])

    status = "ok"

    mem_by_model: dict[str, list[float]] = defaultdict(list)
    for row in all_rows:
        if str(row.get("stage")) != "validation_search":
            continue
        m = str(row.get("model", ""))
        v = row.get("peak_gpu_mem_mb")
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            mem_by_model[m].append(fv)

    mem_summary: dict[str, Any] = {}
    for m, vals in mem_by_model.items():
        arr = np.asarray(vals, dtype=float)
        mem_summary[m] = {
            "n_trials": int(arr.size),
            "mean_peak_gpu_mem_mb": float(arr.mean()) if arr.size else math.nan,
            "p95_peak_gpu_mem_mb": float(np.quantile(arr, 0.95)) if arr.size else math.nan,
            "max_peak_gpu_mem_mb": float(arr.max()) if arr.size else math.nan,
        }

    summary = {
        "status": status,
        "selected_scale": {
            "scale": selected_scale,
            "n_docs": int(selected["n_docs"]),
            "reason": "smallest scale passing A-D with low tuple recurrence cap",
        },
        "gates_reconfirmed": reconfirmed_gates,
        "preregistered": prereg,
        "gpu_policy": {
            "aggressive_all_available": True,
            "min_free_mb": int(args.gpu_min_free_mb),
            "min_free_ratio": float(args.gpu_min_free_ratio),
            "selected_gpu_ids": gpu_ids,
            "queried": gpu_details,
            "device": str(device),
        },
        "attempt_counts": {
            "total": int(len(all_rows)),
            "failed": int(sum(1 for r in all_rows if str(r.get("status", "ok")) == "failed")),
        },
        "selected_trials": {
            f"{kind}_seed{seed}": {
                "trial": selected_trials[(kind, seed)]["trial"],
                "trial_id": selected_trials[(kind, seed)]["trial_id"],
                "val_nll": selected_trials[(kind, seed)]["val_nll"],
                "val_long_range_nll": selected_trials[(kind, seed)]["val_long_range_nll"],
            }
            for (kind, seed) in selected_trials
        },
        "locked_test": locked,
        "interventions": intervention_rows,
        "memory_utilization": mem_summary,
        "param_counts": param_counts,
        "interpretation": {"verdict": verdict, "rationale": rationale},
        "locked_test_ran": True,
        "locked_test_evaluated_once": True,
        "command": sys.argv,
    }

    _write_csv(results_csv_path, all_rows)
    _write_json(summary_path, summary)
    _make_report(report_path, summary)

    print(json.dumps({"status": status, "out_dir": str(out_dir), "report": str(report_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
