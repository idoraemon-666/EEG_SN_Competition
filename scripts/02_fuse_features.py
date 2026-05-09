from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TRAIN_META_KEYS = [
    "y",
    "subject_id",
    "group",
    "class_name",
    "class_trial_id",
    "window_id",
    "start_sample",
    "end_sample",
]

TEST_META_KEYS = [
    "user_id",
    "trial_id",
    "start_sample",
    "end_sample",
]


def load_npz(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Feature file not found: {path}")
    return np.load(path, allow_pickle=True)


def check_same_rows(a, b, keys, name: str) -> None:
    for key in keys:
        if key not in a.files:
            raise KeyError(f"Missing key `{key}` in first {name} feature file. Existing keys: {a.files}")
        if key not in b.files:
            raise KeyError(f"Missing key `{key}` in second {name} feature file. Existing keys: {b.files}")
        va = a[key]
        vb = b[key]
        if va.shape != vb.shape or not np.array_equal(va, vb):
            raise ValueError(
                f"Row metadata mismatch for `{key}` in {name} features. "
                f"This usually means the two feature files were built from different manifests or row orders. "
                f"Rebuild both source features after regenerating manifest."
            )


def fuse_one(a_path: Path, b_path: Path, out_path: Path, meta_keys: list[str], name: str, overwrite: bool) -> dict:
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {out_path}. Add --overwrite to replace it.")

    a = load_npz(a_path)
    b = load_npz(b_path)

    if "X" not in a.files or "X" not in b.files:
        raise KeyError("Both feature files must contain key `X`.")
    if a["X"].shape[0] != b["X"].shape[0]:
        raise ValueError(f"Row count mismatch: {a_path} has {a['X'].shape[0]}, {b_path} has {b['X'].shape[0]}")

    check_same_rows(a, b, meta_keys, name)

    X = np.concatenate([a["X"].astype(np.float32), b["X"].astype(np.float32)], axis=1)
    save_dict = {"X": X}
    for key in meta_keys:
        save_dict[key] = a[key]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **save_dict)

    return {
        "output": str(out_path),
        "source_a": str(a_path),
        "source_b": str(b_path),
        "source_a_X_shape": list(a["X"].shape),
        "source_b_X_shape": list(b["X"].shape),
        "fused_X_shape": list(X.shape),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Fuse two existing EEG feature caches by concatenating feature dimensions.")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--method-a", type=str, default="multitaper")
    parser.add_argument("--method-b", type=str, default="de")
    parser.add_argument("--out-method", type=str, default="mt_de")
    parser.add_argument("--window-sec", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    feat_dir = root / "data" / "features"

    train_a = feat_dir / f"train_{args.method_a}_{args.window_sec}s.npz"
    train_b = feat_dir / f"train_{args.method_b}_{args.window_sec}s.npz"
    test_a = feat_dir / f"test_{args.method_a}_{args.window_sec}s.npz"
    test_b = feat_dir / f"test_{args.method_b}_{args.window_sec}s.npz"

    train_out = feat_dir / f"train_{args.out_method}_{args.window_sec}s.npz"
    test_out = feat_dir / f"test_{args.out_method}_{args.window_sec}s.npz"
    summary_out = feat_dir / f"summary_{args.out_method}_{args.window_sec}s.json"

    print(f"[INFO] root       : {root}")
    print(f"[INFO] method A   : {args.method_a}")
    print(f"[INFO] method B   : {args.method_b}")
    print(f"[INFO] out method : {args.out_method}")
    print(f"[INFO] window sec : {args.window_sec}")

    train_info = fuse_one(train_a, train_b, train_out, TRAIN_META_KEYS, "train", args.overwrite)
    test_info = fuse_one(test_a, test_b, test_out, TEST_META_KEYS, "test", args.overwrite)

    summary = {
        "out_method": args.out_method,
        "method_a": args.method_a,
        "method_b": args.method_b,
        "window_sec": args.window_sec,
        "fusion": "concatenate feature dimension: X_fused = [X_method_a, X_method_b]",
        "train": train_info,
        "test": test_info,
    }
    with summary_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[OK] saved train fused features: {train_out}")
    print(f"[OK] saved test fused features : {test_out}")
    print(f"[OK] saved summary            : {summary_out}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
