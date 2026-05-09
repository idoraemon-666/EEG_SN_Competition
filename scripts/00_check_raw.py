from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.build_manifest import find_train_group_dirs
from src.data.io_mat import load_test_subject, load_train_subject


def check_one_train(path: Path) -> dict:
    data = load_train_subject(path)
    return {k: list(v.shape) for k, v in data.items()}


def check_one_test(path: Path) -> list[int]:
    x = load_test_subject(path)
    return list(x.shape)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".", help="Project root, default current directory.")
    parser.add_argument("--raw-dir", type=str, default="raw", help="Raw data directory under root.")
    parser.add_argument("--out", type=str, default="outputs/dataset_check.json")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    raw = root / args.raw_dir
    train = raw / "train"
    test = raw / "test"

    report = {
        "root": str(root),
        "raw_dir": str(raw),
        "raw_exists": raw.exists(),
        "train_exists": train.exists(),
        "test_exists": test.exists(),
        "groups": {},
        "test_count": 0,
        "example_train_shapes": {},
        "example_test_shape": None,
        "errors": [],
    }

    try:
        group_dirs = find_train_group_dirs(train)
        for group, folder in group_dirs.items():
            files = sorted(folder.glob("*.mat"))
            report["groups"][group] = {
                "folder": str(folder),
                "count": len(files),
                "first_file": files[0].name if files else None,
            }
            if files:
                report["example_train_shapes"][group] = check_one_train(files[0])
    except Exception as e:
        report["errors"].append(f"train_check_failed: {type(e).__name__}: {e}")

    try:
        test_files = sorted(test.glob("*.mat"))
        report["test_count"] = len(test_files)
        report["first_test_file"] = test_files[0].name if test_files else None
        if test_files:
            report["example_test_shape"] = check_one_test(test_files[0])
    except Exception as e:
        report["errors"].append(f"test_check_failed: {type(e).__name__}: {e}")

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n[OK] report saved to: {out_path}")


if __name__ == "__main__":
    main()
