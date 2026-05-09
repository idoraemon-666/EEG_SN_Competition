from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score

from src.models.mlp import StratifiedMLP
from src.training.dataset import factorize_subjects, load_train_feature_bundle
from src.training.train_cv import (
    clean_features,
    global_zscore_fit,
    set_seed,
    subject_minmax_normalize,
    trial_metrics,
    window_metrics,
)


def apply_full_pre_norm(
    X: np.ndarray,
    subject_id: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    mode = mode.lower()
    if mode == "subject_minmax":
        return subject_minmax_normalize(X, subject_id), {"mode": mode}
    if mode == "global_zscore":
        mean, std = global_zscore_fit(X)
        Xn = (clean_features(X) - mean) / std
        return Xn.astype(np.float32), {"mode": mode, "mean": mean, "std": std}
    if mode == "none":
        return clean_features(X), {"mode": mode}
    raise ValueError("pre_norm must be one of: subject_minmax, global_zscore, none")


def run_train_full(args) -> dict[str, Any]:
    set_seed(args.seed)
    root = Path(args.root).resolve()
    feature_path = Path(args.feature_file)
    if not feature_path.is_absolute():
        feature_path = root / feature_path

    bundle = load_train_feature_bundle(feature_path)
    subject_idx_all, subject_mapping = factorize_subjects(bundle.subject_id)
    X_train, pre_norm_state = apply_full_pre_norm(bundle.X, bundle.subject_id, args.pre_norm)
    y_train = bundle.y.astype(np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[INFO] root        : {root}")
    print(f"[INFO] feature file: {feature_path}")
    print(f"[INFO] X           : {X_train.shape}")
    print(f"[INFO] subjects    : {len(subject_mapping)}")
    print(f"[INFO] device      : {device}")
    print(f"[INFO] norm        : {args.norm}")
    print(f"[INFO] pre_norm    : {args.pre_norm}")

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
    st = torch.as_tensor(subject_idx_all, dtype=torch.long, device=device)

    history: list[dict[str, float]] = []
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
            with torch.no_grad():
                prob = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
                pred = (prob >= 0.5).astype(np.int64)
                train_acc = float(accuracy_score(y_train, pred))
            item = {"epoch": float(epoch), "loss": float(loss.item()), "train_window_acc": train_acc}
            history.append(item)
            print(
                f"[full] epoch {epoch:03d}/{args.epochs} "
                f"loss={loss.item():.4f} train_window_acc={train_acc:.4f}"
            )

    model.eval()
    with torch.no_grad():
        logits = model(xt, st)
        prob = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()

    meta = {
        "subject_id": bundle.subject_id,
        "class_name": bundle.class_name,
        "class_trial_id": bundle.class_trial_id,
        "group": bundle.group,
    }
    final_metrics = window_metrics(y_train, prob)
    final_metrics.update(trial_metrics(y_train, prob, **meta))

    out_dir = root / "outputs" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"final_{args.method}_{args.window_sec}s_{args.norm}_{args.pre_norm}.pt"

    torch.save(
        {
            "model_state": model.state_dict(),
            "input_dim": int(X_train.shape[1]),
            "hidden_dim": int(args.hidden_dim),
            "dropout": float(args.dropout),
            "norm": args.norm,
            "pre_norm": pre_norm_state,
            "subject_mapping": subject_mapping,
            "args": vars(args),
            "feature_path": str(feature_path),
            "history": history,
            "final_train_metrics": final_metrics,
        },
        ckpt_path,
    )

    result = {
        "checkpoint": str(ckpt_path),
        "feature_path": str(feature_path),
        "n_samples": int(X_train.shape[0]),
        "input_dim": int(X_train.shape[1]),
        "n_subjects": int(len(subject_mapping)),
        "final_train_metrics": final_metrics,
    }

    result_dir = root / "outputs" / "cv_results"
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"final_train_{args.method}_{args.window_sec}s_{args.norm}_{args.pre_norm}.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print(f"[OK] saved final checkpoint: {ckpt_path}")
    print(f"[OK] saved train summary    : {result_path}")
    print(json.dumps(final_metrics, ensure_ascii=False, indent=2))
    return result
