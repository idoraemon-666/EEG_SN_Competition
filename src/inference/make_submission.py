from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["user_id", "trial_id", "Emotion_label"]


def run_make_submission(args) -> Path:
    root = Path(args.root).resolve()
    pred_path = Path(args.prediction_csv)
    if not pred_path.is_absolute():
        pred_path = root / pred_path
    if not pred_path.exists():
        raise FileNotFoundError(f"Prediction CSV not found: {pred_path}")

    df = pd.read_csv(pred_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in prediction CSV: {missing}")

    sub = df[REQUIRED_COLUMNS].copy()
    sub["user_id"] = sub["user_id"].astype(str)
    sub["trial_id"] = sub["trial_id"].astype(int)
    sub["Emotion_label"] = sub["Emotion_label"].astype(int)
    sub = sub.sort_values(["user_id", "trial_id"]).reset_index(drop=True)

    if not sub["Emotion_label"].isin([0, 1]).all():
        raise ValueError("Emotion_label must only contain 0 or 1")

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sub.to_excel(out_path, index=False)

    print(f"[OK] saved submission xlsx: {out_path}")
    print(f"[INFO] rows: {len(sub)}")
    print(sub.head(20).to_string(index=False))
    return out_path
