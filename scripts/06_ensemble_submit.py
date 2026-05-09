from __future__ import annotations

import argparse
import glob
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Average multiple prediction CSV files and create one submission xlsx.")
    p.add_argument("--root", type=str, default=".")
    p.add_argument("--pattern", type=str, required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--output", type=str, default="outputs/submissions/submission_ensemble.xlsx")
    p.add_argument("--output-prob", type=str, default=None)
    return p.parse_args()


def normalize_pred_csv(path: str | Path, model_idx: int) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_csv(path)

    required = ["user_id", "trial_id", "prob_pos"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{path} missing columns: {missing}; existing columns: {df.columns.tolist()}")

    out = df[required].copy()
    out["user_id"] = (
        out["user_id"]
        .astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )
    out["trial_id"] = out["trial_id"].astype(int)
    out["prob_pos"] = out["prob_pos"].astype(float)

    # If a file accidentally contains duplicate trial rows, average them first.
    out = (
        out.groupby(["user_id", "trial_id"], as_index=False)
        .agg(prob_pos=("prob_pos", "mean"))
        .sort_values(["user_id", "trial_id"])
        .reset_index(drop=True)
    )
    out = out.rename(columns={"prob_pos": f"prob_model_{model_idx}"})
    return out


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    pattern_path = Path(args.pattern)
    pattern = str(pattern_path if pattern_path.is_absolute() else root / pattern_path)

    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No prediction CSV matched pattern: {pattern}")

    merged = None
    prob_cols = []
    for i, path in enumerate(paths, start=1):
        cur = normalize_pred_csv(path, i)
        col = f"prob_model_{i}"
        prob_cols.append(col)
        if merged is None:
            merged = cur
        else:
            merged = merged.merge(cur, on=["user_id", "trial_id"], how="outer")

    assert merged is not None
    merged = merged.sort_values(["user_id", "trial_id"]).reset_index(drop=True)

    missing_mask = merged[prob_cols].isna().any(axis=1)
    if missing_mask.any():
        print("[ERROR] Prediction keys are not identical across files.")
        print("[INFO] matched prediction files:")
        for p in paths:
            print("  ", p)
        print("[INFO] rows per model:")
        for i, path in enumerate(paths, start=1):
            cur = normalize_pred_csv(path, i)
            print(f"  model_{i}: {len(cur)} rows | {path}")
        print("[INFO] example mismatched rows:")
        print(merged.loc[missing_mask, ["user_id", "trial_id"] + prob_cols].head(30).to_string(index=False))
        raise ValueError("Prediction CSV files contain different user_id/trial_id keys. Regenerate the missing seed predictions.")

    merged["prob_pos"] = merged[prob_cols].mean(axis=1)
    merged["Emotion_label"] = (merged["prob_pos"] >= float(args.threshold)).astype(int)
    merged["n_models"] = len(paths)

    out_xlsx = Path(args.output)
    if not out_xlsx.is_absolute():
        out_xlsx = root / out_xlsx
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)

    if args.output_prob is None:
        out_prob = out_xlsx.with_name(out_xlsx.stem + "_prob.csv")
    else:
        out_prob = Path(args.output_prob)
        if not out_prob.is_absolute():
            out_prob = root / out_prob
    out_prob.parent.mkdir(parents=True, exist_ok=True)

    merged.to_csv(out_prob, index=False, encoding="utf-8-sig")
    submission = merged[["user_id", "trial_id", "Emotion_label"]].copy()
    submission.to_excel(out_xlsx, index=False)

    print("[INFO] matched prediction files:")
    for p in paths:
        print("  ", p)
    print(f"[INFO] n_models : {len(paths)}")
    print(f"[INFO] rows     : {len(submission)}")
    print(f"[INFO] threshold: {args.threshold}")
    print("[INFO] label count:")
    print(submission["Emotion_label"].value_counts().sort_index().to_string())
    print("[INFO] rows per user:")
    print(submission.groupby("user_id").size().to_string())
    print("[INFO] trial check:")
    print(submission.groupby("user_id")["trial_id"].agg(["min", "max", "nunique"]).to_string())
    print("[OK] saved probability csv:", out_prob)
    print("[OK] saved submission xlsx:", out_xlsx)
    print(submission.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
