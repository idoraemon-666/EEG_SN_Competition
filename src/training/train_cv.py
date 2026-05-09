from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models.mlp import StratifiedMLP
from src.training.dataset import factorize_subjects, load_train_feature_bundle


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def clean_features(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def subject_minmax_normalize(X: np.ndarray, subject_id: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    X = clean_features(X)
    out = np.empty_like(X, dtype=np.float32)
    for sid in sorted(set(map(str, subject_id.tolist()))):
        mask = subject_id.astype(str) == sid
        xs = X[mask]
        mn = xs.min(axis=0, keepdims=True)
        mx = xs.max(axis=0, keepdims=True)
        out[mask] = (xs - mn) / (mx - mn + eps)
    return out.astype(np.float32)


def global_zscore_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = clean_features(X)
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def apply_pre_norm(
    X_train: np.ndarray,
    X_val: np.ndarray,
    sid_train: np.ndarray,
    sid_val: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mode = mode.lower()
    if mode == "subject_minmax":
        return (
            subject_minmax_normalize(X_train, sid_train),
            subject_minmax_normalize(X_val, sid_val),
            {"mode": mode},
        )
    if mode == "global_zscore":
        mean, std = global_zscore_fit(X_train)
        return ((clean_features(X_train) - mean) / std, (clean_features(X_val) - mean) / std, {"mode": mode})
    if mode == "none":
        return clean_features(X_train), clean_features(X_val), {"mode": mode}
    raise ValueError("pre_norm must be one of: subject_minmax, global_zscore, none")


def make_subject_splits(subject_id: np.ndarray, group: np.ndarray, n_splits: int, seed: int):
    subjects = np.array(sorted(set(subject_id.astype(str).tolist())))
    subject_group = []
    for sid in subjects:
        g = group[subject_id.astype(str) == sid][0]
        subject_group.append(g)
    subject_group = np.array(subject_group)

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_idx, (train_sub_idx, val_sub_idx) in enumerate(splitter.split(subjects, subject_group), start=1):
        train_subjects = set(subjects[train_sub_idx].tolist())
        val_subjects = set(subjects[val_sub_idx].tolist())
        train_mask = np.array([sid in train_subjects for sid in subject_id.astype(str)], dtype=bool)
        val_mask = np.array([sid in val_subjects for sid in subject_id.astype(str)], dtype=bool)
        yield fold_idx, subjects[train_sub_idx], subjects[val_sub_idx], train_mask, val_mask


def window_metrics(y_true: np.ndarray, prob_pos: np.ndarray) -> dict[str, Any]:
    pred = (prob_pos >= 0.5).astype(np.int64)
    out: dict[str, Any] = {
        "window_acc": float(accuracy_score(y_true, pred)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }
    try:
        out["auc"] = float(roc_auc_score(y_true, prob_pos))
    except Exception:
        out["auc"] = None
    return out


def trial_metrics(
    y_true: np.ndarray,
    prob_pos: np.ndarray,
    subject_id: np.ndarray,
    class_name: np.ndarray,
    class_trial_id: np.ndarray,
    group: np.ndarray,
) -> dict[str, Any]:
    buckets: dict[tuple[str, str, int], dict[str, Any]] = {}
    for i in range(len(y_true)):
        key = (str(subject_id[i]), str(class_name[i]), int(class_trial_id[i]))
        if key not in buckets:
            buckets[key] = {
                "y": int(y_true[i]),
                "group": str(group[i]),
                "probs": [],
            }
        buckets[key]["probs"].append(float(prob_pos[i]))

    trial_y = []
    trial_prob = []
    trial_group = []
    for item in buckets.values():
        trial_y.append(item["y"])
        trial_prob.append(float(np.mean(item["probs"])))
        trial_group.append(item["group"])

    trial_y = np.array(trial_y, dtype=np.int64)
    trial_prob = np.array(trial_prob, dtype=np.float32)
    trial_pred = (trial_prob >= 0.5).astype(np.int64)
    trial_group = np.array(trial_group, dtype=str)

    out: dict[str, Any] = {
        "trial_acc": float(accuracy_score(trial_y, trial_pred)),
        "n_trials": int(len(trial_y)),
        "trial_confusion_matrix": confusion_matrix(trial_y, trial_pred, labels=[0, 1]).tolist(),
    }
    for label_name, label_value in [("neu_acc", 0), ("pos_acc", 1)]:
        m = trial_y == label_value
        out[label_name] = float(accuracy_score(trial_y[m], trial_pred[m])) if m.any() else None
    for g in sorted(set(trial_group.tolist())):
        m = trial_group == g
        out[f"{g}_trial_acc"] = float(accuracy_score(trial_y[m], trial_pred[m])) if m.any() else None
    return out


def evaluate(model, X, y, subject_idx, meta, device) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        xt = torch.as_tensor(X, dtype=torch.float32, device=device)
        st = torch.as_tensor(subject_idx, dtype=torch.long, device=device)
        logits = model(xt, st)
        prob = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()

    out = window_metrics(y, prob)
    out.update(trial_metrics(
        y_true=y,
        prob_pos=prob,
        subject_id=meta["subject_id"],
        class_name=meta["class_name"],
        class_trial_id=meta["class_trial_id"],
        group=meta["group"],
    ))
    return out


def train_one_fold(args, bundle, subject_idx_all, fold_idx, train_subjects, val_subjects, train_mask, val_mask, device):
    X_train_raw = bundle.X[train_mask]
    X_val_raw = bundle.X[val_mask]
    y_train = bundle.y[train_mask]
    y_val = bundle.y[val_mask]
    sid_train = bundle.subject_id[train_mask]
    sid_val = bundle.subject_id[val_mask]

    X_train, X_val, norm_info = apply_pre_norm(
        X_train_raw, X_val_raw, sid_train, sid_val, args.pre_norm
    )

    s_train = subject_idx_all[train_mask]
    s_val = subject_idx_all[val_mask]

    model = StratifiedMLP(
        input_dim=X_train.shape[1],
        hidden_dim=args.hidden_dim,
        num_classes=2,
        dropout=args.dropout,
        norm=args.norm,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()

    xt = torch.as_tensor(X_train, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_train, dtype=torch.long, device=device)
    st = torch.as_tensor(s_train, dtype=torch.long, device=device)

    best_state = None
    best_score = -1.0
    best_epoch = 0
    best_val = None

    for epoch in range(1, args.epochs + 1):
        if epoch == args.lr_decay_epoch:
            for pg in optimizer.param_groups:
                pg["lr"] = args.lr_after_decay

        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(xt, st)
        loss = criterion(logits, yt)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % args.print_every == 0 or epoch == args.epochs:
            train_pred = logits.detach().argmax(dim=1).cpu().numpy()
            train_acc = float(accuracy_score(y_train, train_pred))
            val_meta = {
                "subject_id": bundle.subject_id[val_mask],
                "class_name": bundle.class_name[val_mask],
                "class_trial_id": bundle.class_trial_id[val_mask],
                "group": bundle.group[val_mask],
            }
            val_m = evaluate(model, X_val, y_val, s_val, val_meta, device)
            score = val_m["trial_acc"]
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_val = val_m
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"[fold {fold_idx}] epoch {epoch:03d}/{args.epochs} "
                f"loss={loss.item():.4f} train_acc={train_acc:.4f} "
                f"val_window_acc={val_m['window_acc']:.4f} val_trial_acc={val_m['trial_acc']:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    out_dir = Path(args.root) / "outputs" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"fold{fold_idx}_{args.method}_{args.window_sec}s_{args.norm}.pt"
    torch.save({
        "model_state": model.state_dict(),
        "input_dim": int(X_train.shape[1]),
        "hidden_dim": int(args.hidden_dim),
        "dropout": float(args.dropout),
        "norm": args.norm,
        "pre_norm": norm_info,
        "train_subjects": train_subjects.tolist(),
        "val_subjects": val_subjects.tolist(),
        "best_epoch": int(best_epoch),
        "best_val": best_val,
    }, ckpt_path)

    return {
        "fold": int(fold_idx),
        "checkpoint": str(ckpt_path),
        "train_subjects": train_subjects.tolist(),
        "val_subjects": val_subjects.tolist(),
        "best_epoch": int(best_epoch),
        "best_val": best_val,
    }


def summarize_folds(folds: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["window_acc", "trial_acc", "auc", "neu_acc", "pos_acc", "DEP_trial_acc", "HC_trial_acc"]
    summary: dict[str, Any] = {}
    for key in keys:
        vals = [f["best_val"].get(key) for f in folds if f.get("best_val") and f["best_val"].get(key) is not None]
        if vals:
            summary[f"mean_{key}"] = float(np.mean(vals))
            summary[f"std_{key}"] = float(np.std(vals))
    return summary


def run_cv(args) -> dict[str, Any]:
    set_seed(args.seed)
    root = Path(args.root).resolve()
    feature_path = Path(args.feature_file)
    if not feature_path.is_absolute():
        feature_path = root / feature_path

    bundle = load_train_feature_bundle(feature_path)
    subject_idx_all, subject_mapping = factorize_subjects(bundle.subject_id)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[INFO] root        : {root}")
    print(f"[INFO] feature file: {feature_path}")
    print(f"[INFO] X           : {bundle.X.shape}")
    print(f"[INFO] subjects    : {len(subject_mapping)}")
    print(f"[INFO] device      : {device}")
    print(f"[INFO] norm        : {args.norm}")
    print(f"[INFO] pre_norm    : {args.pre_norm}")

    folds = []
    for fold_idx, train_subjects, val_subjects, train_mask, val_mask in make_subject_splits(
        bundle.subject_id, bundle.group, args.n_splits, args.seed
    ):
        print("=" * 80)
        print(f"[fold {fold_idx}] train_samples={int(train_mask.sum())} val_samples={int(val_mask.sum())}")
        print(f"[fold {fold_idx}] train_subjects={len(train_subjects)} val_subjects={len(val_subjects)}")
        result = train_one_fold(
            args=args,
            bundle=bundle,
            subject_idx_all=subject_idx_all,
            fold_idx=fold_idx,
            train_subjects=train_subjects,
            val_subjects=val_subjects,
            train_mask=train_mask,
            val_mask=val_mask,
            device=device,
        )
        folds.append(result)

    summary = summarize_folds(folds)
    result = {
        "args": vars(args),
        "feature_path": str(feature_path),
        "subject_mapping": subject_mapping,
        "folds": folds,
        "summary": summary,
    }

    out_dir = root / "outputs" / "cv_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"cv_{args.method}_{args.window_sec}s_{args.norm}_{args.pre_norm}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print(f"[OK] saved CV result: {out_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return result
