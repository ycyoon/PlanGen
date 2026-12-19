#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from plangen.easy_source import write_easy_corpus
from plangen.harder_source import write_harder_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["easy", "harder"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-docs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--blocks-per-doc", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--refresh-rate", type=float, default=0.0)
    ap.add_argument("--local-window", type=int, default=64)
    args = ap.parse_args()
    if args.source == "easy":
        write_easy_corpus(args.out_dir, args.num_docs, args.seed, args.blocks_per_doc, args.block_size)
    else:
        write_harder_corpus(args.out_dir, args.num_docs, args.seed, args.refresh_rate, args.local_window)


if __name__ == "__main__":
    main()
