from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.mlp import StratifiedMLP
from src.training.train_cv import clean_features, subject_minmax_normalize


@dataclass
class TestFeatureBundle:
    X: np.ndarray
    user_id: np.ndarray
    trial_id: np.ndarray
    start_sample: np.ndarray
    end_sample: np.ndarray


def load_test_feature_bundle(feature_path: str | Path) -> TestFeatureBundle:
    feature_path = Path(feature_path)
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")

    d = np.load(feature_path, allow_pickle=True)
    required = ["X", "user_id", "trial_id", "start_sample", "end_sample"]
    missing = [k for k in required if k not in d.files]
    if missing:
        raise KeyError(f"Missing keys in {feature_path}: {missing}. Existing keys: {d.files}")

    return TestFeatureBundle(
        X=d["X"].astype(np.float32),
        user_id=d["user_id"].astype(str),
        trial_id=d["trial_id"].astype(np.int64),
        start_sample=d["start_sample"].astype(np.int64),
        end_sample=d["end_sample"].astype(np.int64),
    )


def factorize_users(user_id: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    unique = sorted(set(map(str, user_id.tolist())))
    mapping = {uid: i for i, uid in enumerate(unique)}
    encoded = np.array([mapping[str(uid)] for uid in user_id], dtype=np.int64)
    return encoded, mapping


def apply_test_pre_norm(X: np.ndarray, user_id: np.ndarray, pre_norm_state: dict[str, Any]) -> np.ndarray:
    mode = str(pre_norm_state.get("mode", "none")).lower()
    if mode == "subject_minmax":
        return subject_minmax_normalize(X, user_id)
    if mode == "global_zscore":
        mean = np.asarray(pre_norm_state["mean"], dtype=np.float32)
        std = np.asarray(pre_norm_state["std"], dtype=np.float32)
        std[std < 1e-6] = 1.0
        return ((clean_features(X) - mean) / std).astype(np.float32)
    if mode == "none":
        return clean_features(X)
    raise ValueError(f"Unknown pre_norm mode in checkpoint: {mode}")


def aggregate_trial_predictions(
    user_id: np.ndarray,
    trial_id: np.ndarray,
    prob_pos: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "user_id": user_id.astype(str),
            "trial_id": trial_id.astype(int),
            "prob_pos_window": prob_pos.astype(float),
        }
    )
    out = (
        df.groupby(["user_id", "trial_id"], as_index=False)
        .agg(prob_pos=("prob_pos_window", "mean"), n_windows=("prob_pos_window", "size"))
        .sort_values(["user_id", "trial_id"])
        .reset_index(drop=True)
    )
    out["Emotion_label"] = (out["prob_pos"] >= threshold).astype(int)
    return out[["user_id", "trial_id", "prob_pos", "Emotion_label", "n_windows"]]


def run_predict_test(args) -> dict[str, Any]:
    root = Path(args.root).resolve()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = root / ckpt_path
    feature_path = Path(args.feature_file)
    if not feature_path.is_absolute():
        feature_path = root / feature_path

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device)
    bundle = load_test_feature_bundle(feature_path)

    X_test = apply_test_pre_norm(bundle.X, bundle.user_id, checkpoint.get("pre_norm", {"mode": "none"}))
    user_idx, user_mapping = factorize_users(bundle.user_id)

    model = StratifiedMLP(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        num_classes=2,
        dropout=float(checkpoint.get("dropout", 0.25)),
        norm=str(checkpoint.get("norm", "stratified")),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    with torch.no_grad():
        xt = torch.as_tensor(X_test, dtype=torch.float32, device=device)
        st = torch.as_tensor(user_idx, dtype=torch.long, device=device)
        logits = model(xt, st)
        prob = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()

    pred_df = aggregate_trial_predictions(bundle.user_id, bundle.trial_id, prob, args.threshold)

    out_dir = root / "outputs" / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"pred_test_{args.method}_{args.window_sec}s_{checkpoint.get('norm', args.norm)}_{checkpoint.get('pre_norm', {}).get('mode', args.pre_norm)}.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

    summary = {
        "checkpoint": str(ckpt_path),
        "feature_path": str(feature_path),
        "prediction_csv": str(pred_path),
        "n_windows": int(bundle.X.shape[0]),
        "n_trials": int(pred_df.shape[0]),
        "n_users": int(len(user_mapping)),
        "threshold": float(args.threshold),
        "label_count": {str(k): int(v) for k, v in pred_df["Emotion_label"].value_counts().sort_index().items()},
        "user_mapping": user_mapping,
    }

    summary_path = out_dir / f"pred_test_{args.method}_{args.window_sec}s_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[INFO] device      : {device}")
    print(f"[INFO] checkpoint  : {ckpt_path}")
    print(f"[INFO] feature file: {feature_path}")
    print(f"[INFO] test X      : {bundle.X.shape}")
    print(f"[OK] saved prediction csv: {pred_path}")
    print(pred_df.head(20).to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    return summary
