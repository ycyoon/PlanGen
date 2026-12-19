#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from plangen.evaluate import evaluate_suite, train_models
from plangen.io import read_jsonl, write_json
from plangen.leakage import previous_block_leakage_check
from plangen.ranking import gold_at_one
from plangen.schema import read_jsonl_zst
from plangen.torch_train import build_model, edge_metrics, eval_doc_losses, mean, non_embed_params, set_seed, train_model


ROOT = Path(__file__).resolve().parents[1]


def _load_paper_setting(mode: str) -> tuple[str, dict]:
    mode_key = "harder" if mode == "easy_long_range" else mode
    settings_by_mode = {
        "diagnostic": ROOT / "configs" / "easy_diagnostic.json",
        "previous_block": ROOT / "configs" / "easy_previous_block.json",
        "harder": ROOT / "configs" / "harder_most_longrange.json",
    }
    setting_path = settings_by_mode[mode_key]
    payload = json.loads(setting_path.read_text(encoding="utf-8"))
    return (setting_path.name, payload)


def load_split(data_dir: Path, name: str, limit: int = 0) -> list[dict]:
    jsonl_path = data_dir / f"{name}.jsonl"
    zst_path = data_dir / f"{name}.jsonl.zst"
    if jsonl_path.exists():
        rows = read_jsonl(jsonl_path)
    elif zst_path.exists():
        rows = list(read_jsonl_zst(zst_path))
    else:
        raise FileNotFoundError(f"split not found: {jsonl_path} or {zst_path}")
    if int(limit) > 0:
        return rows[: int(limit)]
    return rows


def _safe_float(value: Any) -> float:
    if value is None:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _build_easy_train_cfg(setting: dict, seed: int) -> dict[str, Any]:
    hp = setting.get("paper_hparams", {}) if isinstance(setting.get("paper_hparams"), dict) else {}
    raw_plan_mode = str(hp.get("plan_encoder_mode", "block_hidden"))
    if raw_plan_mode == "previous_block":
        plan_mode = "prev_block"
    elif raw_plan_mode == "block_hidden":
        plan_mode = "block_hidden_upper"
    else:
        plan_mode = raw_plan_mode
    return {
        "seed": int(seed),
        "seq_len": int(hp.get("seq_len", 2048)),
        "local_window_k": int(hp.get("local_window_k", 512) or 512),
        "hidden_dim": int(hp.get("hidden_dim", 1024)),
        "n_layers": int(hp.get("n_layers", 24)),
        "n_heads": int(hp.get("n_heads", 16)),
        "dropout": float(hp.get("dropout", 0.0) or 0.0),
        "plan_dim": int(hp.get("plan_dim", 256)),
        "plan_block_size": int(hp.get("plan_block_size", 16)),
        "plan_encoder_mode": plan_mode,
        "batch_size": int(hp.get("batch_size", 1)),
        "max_steps": int(hp.get("max_steps", 4000)),
        "lr": float(hp.get("lr", 2e-4)),
        "weight_decay": float(hp.get("weight_decay", 0.1)),
        "warmup_steps": int(hp.get("warmup_steps", 1000)),
        "log_every": 0,
        "num_workers": 0,
        "device": "cuda" if __import__("torch").cuda.is_available() else "cpu",
        "bf16": bool(hp.get("bf16", True)),
        "deterministic": False,
        "deterministic_warn_only": False,
        "cudnn_benchmark": False,
    }


def _run_easy_torch(train: list[dict], val: list[dict], test: list[dict], setting: dict, seed: int, out_dir: Path) -> dict[str, Any]:
    cfg = _build_easy_train_cfg(setting, seed)
    model_order = ["local_window", "equal_param_local", "plangen"]
    selected_models = setting.get("models") if isinstance(setting.get("models"), list) else ["local_window", "plangen"]
    train_names = [name for name in model_order if name in set(selected_models + ["equal_param_local"])]

    set_seed(int(seed))
    plan_ref = build_model("plangen", cfg)
    set_seed(int(seed))
    local_ref = build_model("local_window", cfg)
    plan_added = max(0, non_embed_params(plan_ref) - non_embed_params(local_ref))

    trained: dict[str, Any] = {}
    per_model: dict[str, Any] = {}
    for name in train_names:
        set_seed(int(seed))
        model = build_model(name, cfg, plan_added=plan_added)
        train_out = train_model(model, train, cfg, out_dir / "checkpoints" / name, int(seed))
        val_losses = eval_doc_losses(model, val, cfg) if val else []
        test_losses = eval_doc_losses(model, test, cfg)
        edge = edge_metrics(model, test, cfg)
        per_model[name] = {
            "train": train_out,
            "val_nll": mean(val_losses) if val_losses else math.nan,
            "test_nll": mean(test_losses),
            "edge": edge,
        }
        trained[name] = model

    local_nll = _safe_float(per_model.get("local_window", {}).get("test_nll"))
    control_nll = _safe_float(per_model.get("equal_param_local", {}).get("test_nll"))
    plan_nll = _safe_float(per_model.get("plangen", {}).get("test_nll"))
    out: dict[str, Any] = {
        "plan_mode": "block_hidden" if str(setting.get("plan_access")) == "block_hidden" else "previous_block",
        "nll": {
            "local_window": local_nll,
            "equal_param_local": control_nll,
            "plangen": plan_nll,
            "local_minus_plangen": local_nll - plan_nll,
            "equal_param_minus_plangen": control_nll - plan_nll,
            "relative_reduction_vs_local": (local_nll - plan_nll) / max(1e-12, local_nll),
        },
        "interventions": {},
        "torch_training": {
            "config": cfg,
            "counts": {"train": len(train), "val": len(val), "test": len(test)},
        },
    }

    if "plangen" in trained:
        clean_doc = eval_doc_losses(trained["plangen"], test, cfg)
        clean_edge = edge_metrics(trained["plangen"], test, cfg)
        clean_doc_nll = mean(clean_doc)
        clean_lr = float(clean_edge["long_range_nll"])
        iv = {
            "swap": {"type": "swap", "seed": 2026, "params": {}},
            "scramble": {"type": "scramble", "seed": 2026, "params": {}},
            "dropout": {"type": "dropout", "seed": 2026, "params": {"p": 0.5}},
            "boundary_shift": {"type": "boundary_shift", "seed": 2026, "params": {"delta_blocks": 1}},
        }
        for name, spec in iv.items():
            doc_losses = eval_doc_losses(trained["plangen"], test, cfg, intervention=spec)
            edge = edge_metrics(trained["plangen"], test, cfg, intervention=spec)
            out["interventions"][name] = {
                "changed_minus_clean": mean(doc_losses) - clean_doc_nll,
                "changed_nll": mean(doc_losses),
            }
            if math.isfinite(clean_lr):
                out["interventions"][name]["long_changed_minus_clean"] = float(edge["long_range_nll"]) - clean_lr

    if "plangen" in per_model and "local_window" in per_model:
        local_lr = float(per_model["local_window"]["edge"]["long_range_nll"])
        plan_lr = float(per_model["plangen"]["edge"]["long_range_nll"])
        control_lr = float(per_model.get("equal_param_local", {}).get("edge", {}).get("long_range_nll", math.nan))
        if math.isfinite(plan_lr):
            out["long_range"] = {
                "local_window_nll": local_lr,
                "equal_param_local_nll": control_lr,
                "plangen_nll": plan_lr,
                "local_minus_plangen": local_lr - plan_lr,
                "equal_param_minus_plangen": control_lr - plan_lr,
            }

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["diagnostic", "previous_block", "harder", "easy_long_range"], required=True)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lightweight", action="store_true", help="use legacy lightweight evaluator instead of torch training")
    ap.add_argument("--max-docs-train", type=int, default=0)
    ap.add_argument("--max-docs-val", type=int, default=0)
    ap.add_argument("--max-docs-test", type=int, default=0)
    args = ap.parse_args()

    setting_name, setting = _load_paper_setting(str(args.mode))

    train_limit = int(args.max_docs_train)
    val_limit = int(args.max_docs_val)
    test_limit = int(args.max_docs_test)
    if train_limit <= 0:
        train_limit = int(setting.get("paper_hparams", {}).get("train_docs", 0) or 0)
    if val_limit <= 0:
        val_limit = int(setting.get("paper_hparams", {}).get("val_docs", 0) or 0)
    if test_limit <= 0:
        test_limit = int(setting.get("paper_hparams", {}).get("test_docs", 0) or 0)

    train = load_split(args.data_dir, "train", limit=train_limit)
    test = load_split(args.data_dir, "test", limit=test_limit)
    val_jsonl = args.data_dir / "val.jsonl"
    val_zst = args.data_dir / "val.jsonl.zst"
    val = load_split(args.data_dir, "val", limit=val_limit) if (val_jsonl.exists() or val_zst.exists()) else []
    plan_access = str(setting.get("plan_access", "block_hidden" if args.mode == "diagnostic" else "previous_block"))
    if plan_access in {"block_hidden", "block_hidden_upper"}:
        plan_mode = "block_hidden"
    else:
        plan_mode = "previous_block"

    if (str(args.mode) in {"diagnostic", "previous_block"}) and (not bool(args.lightweight)):
        summary = _run_easy_torch(train, val, test, setting, int(args.seed), args.out_dir)
    else:
        summary = evaluate_suite(train, test, plan_mode, args.seed)
    models = train_models(train, plan_mode)
    summary["continuation_ranking"] = gold_at_one(models["local_window"], models["plangen"], test)
    summary["previous_block_leakage_check"] = previous_block_leakage_check(test)
    summary["mode"] = args.mode
    summary["paper_setting"] = {
        "config": setting_name,
        "mode": setting.get("mode", args.mode),
        "plan_access": plan_access,
        "paper_hparams": setting.get("paper_hparams", {}),
    }
    write_json(summary, args.out_dir / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
