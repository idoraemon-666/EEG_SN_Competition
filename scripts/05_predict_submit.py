from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Predict test trials and create competition submission xlsx.")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--method", type=str, default="multitaper")
    parser.add_argument("--window-sec", type=int, default=10)
    parser.add_argument("--norm", type=str, default="stratified")
    parser.add_argument("--pre-norm", type=str, default="subject_minmax")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--feature-file", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if args.checkpoint is None:
        args.checkpoint = str(Path("outputs") / "checkpoints" / f"final_{args.method}_{args.window_sec}s_{args.norm}_{args.pre_norm}.pt")
    if args.feature_file is None:
        args.feature_file = str(Path("data") / "features" / f"test_{args.method}_{args.window_sec}s.npz")
    if args.output is None:
        args.output = str(Path("outputs") / "submissions" / f"submission_{args.method}_{args.window_sec}s_{args.norm}_{args.pre_norm}.xlsx")
    args.root = str(root)
    return args


def main():
    args = parse_args()
    root = Path(args.root)
    sys.path.insert(0, str(root))

    from src.inference.make_submission import run_make_submission
    from src.inference.predict_test import run_predict_test

    summary = run_predict_test(args)
    args.prediction_csv = summary["prediction_csv"]
    run_make_submission(args)


if __name__ == "__main__":
    main()
