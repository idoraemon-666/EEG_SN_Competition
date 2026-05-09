from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .io_mat import list_mat_fields, subject_id_from_path


DEP_ALIASES = ("抑郁症患者", "depression", "DEP", "dep", "train_DEP")
HC_ALIASES = ("正常人", "healthy", "HC", "hc", "train_HC")


def _first_existing(parent: Path, names: Iterable[str]) -> Path | None:
    for name in names:
        p = parent / name
        if p.exists() and p.is_dir():
            return p
    return None


def find_train_group_dirs(train_dir: str | Path) -> dict[str, Path]:
    train_dir = Path(train_dir)
    dep = _first_existing(train_dir, DEP_ALIASES)
    hc = _first_existing(train_dir, HC_ALIASES)

    missing = []
    if dep is None:
        missing.append("抑郁症患者/DEP")
    if hc is None:
        missing.append("正常人/HC")
    if missing:
        children = [p.name for p in train_dir.iterdir()] if train_dir.exists() else []
        raise FileNotFoundError(f"Missing train group dirs: {missing}; found={children}")

    return {"DEP": dep, "HC": hc}


def build_train_manifest(train_dir: str | Path) -> pd.DataFrame:
    rows = []
    for group, folder in find_train_group_dirs(train_dir).items():
        for path in sorted(folder.glob("*.mat")):
            fields = list_mat_fields(path)
            rows.append(
                {
                    "split": "train",
                    "subject_id": subject_id_from_path(path),
                    "group": group,
                    "path": str(path.as_posix()),
                    "has_neutral": "EEG_data_neu" in fields,
                    "has_positive": "EEG_data_pos" in fields,
                }
            )
    return pd.DataFrame(rows)


def build_test_manifest(test_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(test_dir).glob("*.mat")):
        fields = list_mat_fields(path)
        rows.append(
            {
                "split": "test",
                "subject_id": subject_id_from_path(path),
                "group": "TEST",
                "path": str(path.as_posix()),
                "has_test_eeg_c": "test_eeg_c" in fields,
            }
        )
    return pd.DataFrame(rows)


def save_manifests(raw_dir: str | Path, out_dir: str | Path) -> tuple[Path, Path]:
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = build_train_manifest(raw_dir / "train")
    test_df = build_test_manifest(raw_dir / "test")

    train_csv = out_dir / "manifest_train.csv"
    test_csv = out_dir / "manifest_test.csv"
    train_df.to_csv(train_csv, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_csv, index=False, encoding="utf-8-sig")
    return train_csv, test_csv
