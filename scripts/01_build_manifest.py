# -*- coding: utf-8 -*-
"""
Build train/test manifest files for EEG_SN_Competition.

Supported raw data layouts:
1) data/raw/train/抑郁症患者/*.mat
   data/raw/train/正常人/*.mat
   data/raw/test/*.mat

2) raw/train/抑郁症患者/*.mat
   raw/train/正常人/*.mat
   raw/test/*.mat

3) data/raw/抑郁症患者/*.mat
   data/raw/正常人/*.mat
   data/raw/test/*.mat

Outputs:
- data/interim/manifest_train.csv
- data/interim/manifest_test.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


DEP_NAMES = ["抑郁症患者", "抑郁症", "depression", "dep", "DEP", "train_DEP"]
HC_NAMES = ["正常人", "健康被试", "healthy", "hc", "HC", "train_HC"]
TEST_NAMES = ["test", "Test", "TEST"]


def find_raw_dir(root: Path) -> Path:
    """Prefer data/raw, then raw."""
    candidates = [root / "data" / "raw", root / "raw"]
    for p in candidates:
        if p.exists() and p.is_dir():
            return p
    # fallback: return preferred path for clearer warning
    return root / "data" / "raw"


def mat_files(folder: Path) -> list[Path]:
    if not folder.exists() or not folder.is_dir():
        return []
    files = []
    for pattern in ("*.mat", "*.MAT"):
        files.extend(folder.rglob(pattern))
    # remove temporary/hidden files and sort deterministically
    files = [p for p in files if not p.name.startswith(("~", "."))]
    return sorted(set(files), key=lambda x: str(x).lower())


def first_existing_dir(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists() and p.is_dir():
            return p
    return None


def guess_subject_id(path: Path) -> str:
    # examples: DEP1003timedata.mat -> DEP1003timedata; HC1003timedata.mat -> HC1003timedata
    return path.stem


def build_train_manifest(root: Path, raw_dir: Path) -> pd.DataFrame:
    train_dir = raw_dir / "train"

    dep_candidates = [train_dir / name for name in DEP_NAMES] + [raw_dir / name for name in DEP_NAMES]
    hc_candidates = [train_dir / name for name in HC_NAMES] + [raw_dir / name for name in HC_NAMES]

    dep_dir = first_existing_dir(dep_candidates)
    hc_dir = first_existing_dir(hc_candidates)

    rows = []
    for group, group_dir in [("DEP", dep_dir), ("HC", hc_dir)]:
        if group_dir is None:
            continue
        for fp in mat_files(group_dir):
            subject_id = guess_subject_id(fp)
            rows.append(
                {
                    "split": "train",
                    "subject_id": subject_id,
                    "user_id": subject_id,
                    "group": group,
                    "filename": fp.name,
                    "file_path": str(fp.resolve()),
                    "abs_path": str(fp.resolve()),
                    "rel_path": str(fp.resolve().relative_to(root.resolve())) if fp.resolve().is_relative_to(root.resolve()) else str(fp),
                }
            )

    columns = ["split", "subject_id", "user_id", "group", "filename", "file_path", "abs_path", "rel_path"]
    return pd.DataFrame(rows, columns=columns)


def build_test_manifest(root: Path, raw_dir: Path) -> pd.DataFrame:
    test_candidates = [raw_dir / name for name in TEST_NAMES] + [raw_dir / "test"]
    test_dir = first_existing_dir(test_candidates)

    rows = []
    if test_dir is not None:
        for idx, fp in enumerate(mat_files(test_dir), start=1):
            user_id = guess_subject_id(fp)
            rows.append(
                {
                    "split": "test",
                    "subject_id": user_id,
                    "user_id": user_id,
                    "group": "TEST",
                    "filename": fp.name,
                    "file_path": str(fp.resolve()),
                    "abs_path": str(fp.resolve()),
                    "rel_path": str(fp.resolve().relative_to(root.resolve())) if fp.resolve().is_relative_to(root.resolve()) else str(fp),
                }
            )

    columns = ["split", "subject_id", "user_id", "group", "filename", "file_path", "abs_path", "rel_path"]
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".", help="Project root, e.g. D:/projects/EEG_SN_Competition")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    raw_dir = find_raw_dir(root)
    out_dir = root / "data" / "interim"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = build_train_manifest(root, raw_dir)
    test_df = build_test_manifest(root, raw_dir)

    train_csv = out_dir / "manifest_train.csv"
    test_csv = out_dir / "manifest_test.csv"

    train_df.to_csv(train_csv, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_csv, index=False, encoding="utf-8-sig")

    n_dep = int((train_df["group"] == "DEP").sum()) if "group" in train_df.columns else 0
    n_hc = int((train_df["group"] == "HC").sum()) if "group" in train_df.columns else 0

    print(f"[INFO] project root: {root}")
    print(f"[INFO] raw dir     : {raw_dir}")
    print(f"[OK] train manifest: {train_csv}")
    print(f"     subjects/files: {len(train_df)} | DEP: {n_dep} | HC: {n_hc}")
    if len(train_df) == 0:
        print("[WARN] No train .mat files found. Expected: data/raw/train/抑郁症患者 and data/raw/train/正常人")

    print(f"[OK] test manifest : {test_csv}")
    print(f"     subjects/files: {len(test_df)}")
    if len(test_df) == 0:
        print("[WARN] No test .mat files found. Expected: data/raw/test")


if __name__ == "__main__":
    main()
