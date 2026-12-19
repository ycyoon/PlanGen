#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import tarfile
from pathlib import Path
from typing import Any

from plangen.io import write_json
from plangen.torch_train import build_model, edge_metrics, eval_doc_losses, load_split, mean, non_embed_params, set_seed, train_model


LEVEL_ROOT = "artifacts/longrange_sweep_paper_data/scaling"


def find_level_prefix(bundle: Path, level: str) -> str:
    expected_prefix = f"{LEVEL_ROOT}/{level}/"
    with tarfile.open(bundle, "r:gz") as tf:
        for member in tf.getmembers():
            if member.name.startswith(expected_prefix):
                return expected_prefix
        marker = f"/{level}/"
        for member in tf.getmembers():
            idx = member.name.find(marker)
            if idx >= 0:
                return member.name[: idx + len(marker)]
    raise SystemExit(f"level not found in bundle: {level}")


def extract_level(bundle: Path, level: str, out_dir: Path) -> Path:
    data_root = out_dir / "data" / level
    marker = data_root / "splits" / "train.jsonl.zst"
    if marker.exists():
        return data_root
    prefix = find_level_prefix(bundle, level)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.name.startswith(prefix)]
        for m in members:
            rel = Path(m.name).relative_to(prefix)
            dest = data_root / rel
            if m.isdir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            with dest.open("wb") as f:
                f.write(src.read())
    return data_root


def default_cfg(args: argparse.Namespace) -> dict[str, Any]:
    if bool(args.deterministic) and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        # Required by cuBLAS for deterministic algorithms on CUDA >= 10.2.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    return {
        "seed": int(args.seed),
        "seq_len": int(args.seq_len),
        "local_window_k": int(args.local_window_k),
        "hidden_dim": int(args.hidden_dim),
        "n_layers": int(args.n_layers),
        "n_heads": int(args.n_heads),
        "dropout": float(args.dropout),
        "plan_dim": int(args.plan_dim),
        "plan_block_size": int(args.plan_block_size),
        "plan_encoder_mode": str(args.plan_encoder_mode),
        "batch_size": int(args.batch_size),
        "max_steps": int(args.max_steps),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "warmup_steps": int(args.warmup_steps),
        "log_every": int(args.log_every),
        "num_workers": int(args.num_workers),
        "device": str(device),
        "bf16": bool(args.bf16),
        "deterministic": bool(args.deterministic),
        "deterministic_warn_only": bool(args.deterministic_warn_only),
        "cudnn_benchmark": bool(args.cudnn_benchmark),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard-bundle", type=Path, required=True)
    ap.add_argument("--level", default="refresh_000")
    ap.add_argument("--out-dir", type=Path, default=Path("runs/harder_train"))
    ap.add_argument("--seed", type=int, default=71)
    ap.add_argument("--models", default="local_window,equal_param_local,plangen")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--local-window-k", type=int, default=512)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.08)
    ap.add_argument("--plan-dim", type=int, default=256)
    ap.add_argument("--plan-block-size", type=int, default=16)
    ap.add_argument("--plan-encoder-mode", default="prev_block")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=480)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--weight-decay", type=float, default=0.03)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=60)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--deterministic-warn-only", action="store_true")
    ap.add_argument("--cudnn-benchmark", action="store_true")
    ap.add_argument("--max-docs-train", type=int, default=0)
    ap.add_argument("--max-docs-val", type=int, default=0)
    ap.add_argument("--max-docs-test", type=int, default=0)
    args = ap.parse_args()

    cfg = default_cfg(args)
    out_dir = args.out_dir
    data_root = extract_level(args.hard_bundle, args.level, out_dir)
    train = load_split(data_root, "train", args.max_docs_train)
    val = load_split(data_root, "val", args.max_docs_val)
    test = load_split(data_root, "test", args.max_docs_test)

    # Seed before model init so weight initialization is reproducible.
    set_seed(int(args.seed))
    plan_ref = build_model("plangen", cfg)
    set_seed(int(args.seed))
    local_ref = build_model("local_window", cfg)
    plan_added = max(0, non_embed_params(plan_ref) - non_embed_params(local_ref))

    results: dict[str, Any] = {
        "level": args.level,
        "seed": int(args.seed),
        "config": cfg,
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "models": {},
    }
    trained: dict[str, Any] = {}
    for name in [x.strip() for x in args.models.split(",") if x.strip()]:
        # Re-seed each model build to keep initialization deterministic across reruns.
        set_seed(int(args.seed))
        model = build_model(name, cfg, plan_added=plan_added)
        train_out = train_model(model, train, cfg, out_dir / "checkpoints" / name, int(args.seed))
        val_losses = eval_doc_losses(model, val, cfg)
        test_losses = eval_doc_losses(model, test, cfg)
        edges = edge_metrics(model, test, cfg)
        results["models"][name] = {
            "train": train_out,
            "val_nll": mean(val_losses),
            "test_nll": mean(test_losses),
            "long_range_nll": edges["long_range_nll"],
            "long_range_acc": edges["long_range_acc"],
            "long_range_edges": edges["long_range_edges"],
            "param_count": int(sum(p.numel() for p in model.parameters())),
            "non_embedding_param_count": non_embed_params(model),
        }
        trained[name] = model

    if "plangen" in trained:
        clean_doc = eval_doc_losses(trained["plangen"], test, cfg)
        clean_edge = edge_metrics(trained["plangen"], test, cfg)
        iv = {
            "swap": {"type": "swap", "seed": 2026, "params": {}},
            "scramble": {"type": "scramble", "seed": 2026, "params": {}},
            "dropout": {"type": "dropout", "seed": 2026, "params": {"p": 0.5}},
            "boundary_shift": {"type": "boundary_shift", "seed": 2026, "params": {"delta_blocks": 1}},
        }
        results["interventions"] = {}
        clean_doc_nll = mean(clean_doc)
        clean_lr = float(clean_edge["long_range_nll"])
        for name, spec in iv.items():
            doc_losses = eval_doc_losses(trained["plangen"], test, cfg, intervention=spec)
            edge = edge_metrics(trained["plangen"], test, cfg, intervention=spec)
            results["interventions"][name] = {
                "delta_nll": mean(doc_losses) - clean_doc_nll,
                "delta_long_range_nll": float(edge["long_range_nll"]) - clean_lr,
            }

    if "plangen" in results["models"] and "local_window" in results["models"]:
        results["deltas"] = {
            "local_minus_plangen": results["models"]["local_window"]["test_nll"] - results["models"]["plangen"]["test_nll"],
            "local_minus_plangen_long_range": results["models"]["local_window"]["long_range_nll"] - results["models"]["plangen"]["long_range_nll"],
        }
        if "equal_param_local" in results["models"]:
            results["deltas"]["equal_param_minus_plangen"] = results["models"]["equal_param_local"]["test_nll"] - results["models"]["plangen"]["test_nll"]
            results["deltas"]["equal_param_minus_plangen_long_range"] = results["models"]["equal_param_local"]["long_range_nll"] - results["models"]["plangen"]["long_range_nll"]

    write_json(results, out_dir / "summary.json")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
