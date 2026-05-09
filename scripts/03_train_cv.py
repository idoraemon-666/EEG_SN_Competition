from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stratified-Normalization MLP with subject-level CV.")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--method", type=str, default="multitaper")
    parser.add_argument("--window-sec", type=int, default=10)
    parser.add_argument("--feature-file", type=str, default=None)

    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--lr-decay-epoch", type=int, default=40)
    parser.add_argument("--lr-after-decay", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--norm", type=str, default="stratified", choices=["stratified", "batch", "none"])
    parser.add_argument("--pre-norm", type=str, default="subject_minmax", choices=["subject_minmax", "global_zscore", "none"])
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if args.feature_file is None:
        args.feature_file = str(Path("data") / "features" / f"train_{args.method}_{args.window_sec}s.npz")
    args.root = str(root)
    return args


def main():
    args = parse_args()
    root = Path(args.root)
    sys.path.insert(0, str(root))

    from src.training.train_cv import run_cv

    run_cv(args)


if __name__ == "__main__":
    main()
