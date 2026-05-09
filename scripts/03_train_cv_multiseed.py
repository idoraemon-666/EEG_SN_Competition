from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


METRIC_KEYS = [
    "window_acc",
    "trial_acc",
    "auc",
    "neu_acc",
    "pos_acc",
    "DEP_trial_acc",
    "HC_trial_acc",
]


def parse_seed_list(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        seeds.append(int(part))
    if not seeds:
        raise ValueError("No valid seeds found. Example: --seeds 1,2,3")
    return seeds


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run subject-level cross-validation multiple times with different random seeds, "
            "then summarize the mean/std across all seed-fold results. This script does not "
            "overwrite the original 03_train_cv.py or existing CV outputs because it appends "
            "a timestamped multiseed tag to output names."
        )
    )
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--method", type=str, default="de")
    parser.add_argument("--window-sec", type=int, default=5)
    parser.add_argument("--feature-file", type=str, default=None)

    parser.add_argument("--seeds", type=str, default="1,2,3", help="Comma-separated seeds, e.g. 1,2,3")
    parser.add_argument("--n-splits", type=int, default=5)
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
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Optional output tag. If omitted, a timestamp tag is generated automatically.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    args.root = str(root)
    args.seed_list = parse_seed_list(args.seeds)

    if args.feature_file is None:
        args.feature_file = str(Path("data") / "features" / f"train_{args.method}_{args.window_sec}s.npz")

    if args.run_tag is None:
        args.run_tag = datetime.now().strftime("ms%Y%m%d_%H%M%S")

    return args


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    values = [float(v) for v in values if v is not None]
    if not values:
        return None, None
    arr = np.array(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def summarize_all_folds(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in METRIC_KEYS:
        vals: list[float] = []
        for sr in seed_results:
            for fold in sr.get("folds", []):
                best_val = fold.get("best_val") or {}
                val = best_val.get(key)
                if val is not None:
                    vals.append(float(val))
        m, s = mean_std(vals)
        if m is not None:
            summary[f"mean_{key}"] = m
            summary[f"std_{key}"] = s
            summary[f"n_{key}"] = len(vals)
    return summary


def summarize_per_seed(seed_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sr in seed_results:
        row: dict[str, Any] = {
            "seed": sr["seed"],
            "method_output_tag": sr["method_output_tag"],
        }
        seed_summary = sr.get("summary", {})
        for key in METRIC_KEYS:
            row[f"mean_{key}"] = seed_summary.get(f"mean_{key}")
            row[f"std_{key}"] = seed_summary.get(f"std_{key}")
        rows.append(row)
    return rows


def write_per_seed_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    sys.path.insert(0, str(root))

    from src.training.train_cv import run_cv

    try:
        import torch
    except Exception:
        torch = None

    base_method = args.method
    seeds = args.seed_list
    run_tag = args.run_tag

    print("=" * 90)
    print("[INFO] Multi-seed subject-level CV")
    print(f"[INFO] root        : {root}")
    print(f"[INFO] base method : {base_method}")
    print(f"[INFO] feature file: {args.feature_file}")
    print(f"[INFO] window_sec  : {args.window_sec}")
    print(f"[INFO] seeds       : {seeds}")
    print(f"[INFO] run_tag     : {run_tag}")
    print("=" * 90)

    seed_results: list[dict[str, Any]] = []

    for seed in seeds:
        run_args = copy.copy(args)
        run_args.seed = int(seed)
        run_args.method = f"{base_method}_{run_tag}_seed{seed}"

        print("\n" + "#" * 90)
        print(f"[SEED {seed}] start | output method tag = {run_args.method}")
        print("#" * 90)

        result = run_cv(run_args)
        result["seed"] = int(seed)
        result["base_method"] = base_method
        result["method_output_tag"] = run_args.method
        result["cv_json_path"] = str(
            root
            / "outputs"
            / "cv_results"
            / f"cv_{run_args.method}_{args.window_sec}s_{args.norm}_{args.pre_norm}.json"
        )
        seed_results.append(result)

        if torch is not None and getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    overall_summary = summarize_all_folds(seed_results)
    per_seed_rows = summarize_per_seed(seed_results)

    out_dir = root / "outputs" / "cv_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_text = "-".join(map(str, seeds))
    out_json = out_dir / f"cv_multiseed_{base_method}_{args.window_sec}s_{args.norm}_{args.pre_norm}_seeds{seed_text}_{run_tag}.json"
    out_csv = out_dir / f"cv_multiseed_{base_method}_{args.window_sec}s_{args.norm}_{args.pre_norm}_seeds{seed_text}_{run_tag}_per_seed.csv"

    payload = {
        "base_args": {
            k: v for k, v in vars(args).items()
            if k not in {"seed_list"}
        },
        "base_method": base_method,
        "seeds": seeds,
        "run_tag": run_tag,
        "feature_file": args.feature_file,
        "per_seed": per_seed_rows,
        "overall_summary_across_all_seed_folds": overall_summary,
        "seed_result_files": [sr.get("cv_json_path") for sr in seed_results],
    }

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    write_per_seed_csv(out_csv, per_seed_rows)

    print("\n" + "=" * 90)
    print(f"[OK] saved multi-seed CV summary: {out_json}")
    print(f"[OK] saved per-seed CSV         : {out_csv}")
    print("[SUMMARY] Mean/std across all seed-fold validation results:")
    print(json.dumps(overall_summary, ensure_ascii=False, indent=2))
    print("=" * 90)


if __name__ == "__main__":
    main()
