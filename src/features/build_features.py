from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import time

import numpy as np
import pandas as pd

from src.data.io_mat import load_test_eeg, load_train_eeg
from src.data.segment import split_test_eeg, split_train_class_eeg
from src.features.spectral import DEFAULT_BANDS, band_names, extract_bandpower_features


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}. Run scripts/01_build_manifest.py first.")
    return pd.read_csv(path)


def build_train_features(
    train_df: pd.DataFrame,
    *,
    fs: int,
    method: str,
    video_sec: int,
    window_sec: int,
    stride_sec: int | None,
    n_channels: int,
) -> dict[str, np.ndarray]:
    X: list[np.ndarray] = []
    y: list[int] = []
    subject_id: list[str] = []
    group: list[str] = []
    class_name: list[str] = []
    class_trial_id: list[int] = []
    window_id: list[int] = []
    start_sample: list[int] = []
    end_sample: list[int] = []

    t0 = time()
    for idx, row in train_df.iterrows():
        sid = str(row["subject_id"])
        grp = str(row.get("group", "UNK"))
        mat_path = Path(str(row["file_path"]))
        eegs = load_train_eeg(mat_path, n_channels=n_channels)

        for cname, label in [("neu", 0), ("pos", 1)]:
            items = split_train_class_eeg(
                eegs[cname],
                fs=fs,
                video_sec=video_sec,
                window_sec=window_sec,
                stride_sec=stride_sec,
                expected_trials=4,
            )
            for item in items:
                feat = extract_bandpower_features(item.eeg, fs=fs, method=method, bands=DEFAULT_BANDS)
                X.append(feat)
                y.append(label)
                subject_id.append(sid)
                group.append(grp)
                class_name.append(cname)
                class_trial_id.append(item.trial_id)
                window_id.append(item.window_id)
                start_sample.append(item.start)
                end_sample.append(item.end)

        if (idx + 1) % 5 == 0 or (idx + 1) == len(train_df):
            print(f"[TRAIN] {idx + 1:>3}/{len(train_df)} subjects | samples={len(X)} | elapsed={time() - t0:.1f}s")

    return {
        "X": np.asarray(X, dtype=np.float32),
        "y": np.asarray(y, dtype=np.int64),
        "subject_id": np.asarray(subject_id),
        "group": np.asarray(group),
        "class_name": np.asarray(class_name),
        "class_trial_id": np.asarray(class_trial_id, dtype=np.int64),
        "window_id": np.asarray(window_id, dtype=np.int64),
        "start_sample": np.asarray(start_sample, dtype=np.int64),
        "end_sample": np.asarray(end_sample, dtype=np.int64),
    }


def build_test_features(
    test_df: pd.DataFrame,
    *,
    fs: int,
    method: str,
    trial_sec: int,
    n_channels: int,
) -> dict[str, np.ndarray]:
    X: list[np.ndarray] = []
    user_id: list[str] = []
    trial_id: list[int] = []
    start_sample: list[int] = []
    end_sample: list[int] = []

    t0 = time()
    for idx, row in test_df.iterrows():
        uid = str(row["user_id"])
        mat_path = Path(str(row["file_path"]))
        eeg = load_test_eeg(mat_path, n_channels=n_channels)
        items = split_test_eeg(eeg, fs=fs, trial_sec=trial_sec, expected_trials=8)

        for item in items:
            feat = extract_bandpower_features(item.eeg, fs=fs, method=method, bands=DEFAULT_BANDS)
            X.append(feat)
            user_id.append(uid)
            trial_id.append(item.trial_id)
            start_sample.append(item.start)
            end_sample.append(item.end)

        print(f"[TEST ] {idx + 1:>3}/{len(test_df)} users | samples={len(X)} | elapsed={time() - t0:.1f}s")

    return {
        "X": np.asarray(X, dtype=np.float32),
        "user_id": np.asarray(user_id),
        "trial_id": np.asarray(trial_id, dtype=np.int64),
        "start_sample": np.asarray(start_sample, dtype=np.int64),
        "end_sample": np.asarray(end_sample, dtype=np.int64),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build EEG spectral feature caches for the competition.")
    parser.add_argument("--root", type=str, default=".", help="Project root")
    parser.add_argument("--method", type=str, default="multitaper", choices=["multitaper", "welch", "de"])
    parser.add_argument("--fs", type=int, default=250)
    parser.add_argument("--n-channels", type=int, default=30)
    parser.add_argument("--train-video-sec", type=int, default=50)
    parser.add_argument("--window-sec", type=int, default=10)
    parser.add_argument("--stride-sec", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = root / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_csv = root / "data" / "interim" / "manifest_train.csv"
    test_csv = root / "data" / "interim" / "manifest_test.csv"
    train_df = _read_csv(train_csv)
    test_df = _read_csv(test_csv)

    if len(train_df) == 0:
        raise RuntimeError(f"Train manifest is empty: {train_csv}")
    if len(test_df) == 0:
        raise RuntimeError(f"Test manifest is empty: {test_csv}")

    tag = f"{args.method}_{args.window_sec}s"
    train_out = out_dir / f"train_{tag}.npz"
    test_out = out_dir / f"test_{tag}.npz"
    summary_out = out_dir / f"summary_{tag}.json"

    if not args.overwrite and train_out.exists() and test_out.exists():
        print(f"[SKIP] Feature files already exist: {train_out}, {test_out}")
        print("       Use --overwrite to rebuild.")
        return

    print(f"[INFO] root       : {root}")
    print(f"[INFO] method     : {args.method}")
    print(f"[INFO] bands      : {band_names(DEFAULT_BANDS)}")
    print(f"[INFO] train files: {len(train_df)}")
    print(f"[INFO] test files : {len(test_df)}")

    train_data = build_train_features(
        train_df,
        fs=args.fs,
        method=args.method,
        video_sec=args.train_video_sec,
        window_sec=args.window_sec,
        stride_sec=args.stride_sec,
        n_channels=args.n_channels,
    )
    np.savez_compressed(train_out, **train_data)

    test_data = build_test_features(
        test_df,
        fs=args.fs,
        method=args.method,
        trial_sec=args.window_sec,
        n_channels=args.n_channels,
    )
    np.savez_compressed(test_out, **test_data)

    summary = {
        "method": args.method,
        "fs": args.fs,
        "n_channels": args.n_channels,
        "bands": [list(x) for x in DEFAULT_BANDS],
        "window_sec": args.window_sec,
        "stride_sec": args.stride_sec if args.stride_sec is not None else args.window_sec,
        "train_video_sec": args.train_video_sec,
        "train_subject_files": int(len(train_df)),
        "test_subject_files": int(len(test_df)),
        "train_X_shape": list(train_data["X"].shape),
        "test_X_shape": list(test_data["X"].shape),
        "train_label_count": {
            "neu_0": int((train_data["y"] == 0).sum()),
            "pos_1": int((train_data["y"] == 1).sum()),
        },
        "feature_order": "ch1_theta,ch1_alpha,ch1_beta,ch1_gamma,ch2_theta,...,ch30_gamma",
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] train features: {train_out} | X={train_data['X'].shape} y={train_data['y'].shape}")
    print(f"[OK] test features : {test_out} | X={test_data['X'].shape}")
    print(f"[OK] summary       : {summary_out}")


if __name__ == "__main__":
    main()
