from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class FeatureBundle:
    X: np.ndarray
    y: np.ndarray
    subject_id: np.ndarray
    group: np.ndarray
    class_name: np.ndarray
    class_trial_id: np.ndarray
    window_id: np.ndarray
    start_sample: np.ndarray
    end_sample: np.ndarray


def load_train_feature_bundle(feature_path: str | Path) -> FeatureBundle:
    feature_path = Path(feature_path)
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature file not found: {feature_path}")

    d = np.load(feature_path, allow_pickle=True)
    required = [
        "X", "y", "subject_id", "group", "class_name", "class_trial_id",
        "window_id", "start_sample", "end_sample",
    ]
    missing = [k for k in required if k not in d.files]
    if missing:
        raise KeyError(f"Missing keys in {feature_path}: {missing}. Existing keys: {d.files}")

    return FeatureBundle(
        X=d["X"].astype(np.float32),
        y=d["y"].astype(np.int64),
        subject_id=d["subject_id"].astype(str),
        group=d["group"].astype(str),
        class_name=d["class_name"].astype(str),
        class_trial_id=d["class_trial_id"].astype(np.int64),
        window_id=d["window_id"].astype(np.int64),
        start_sample=d["start_sample"].astype(np.int64),
        end_sample=d["end_sample"].astype(np.int64),
    )


def factorize_subjects(subject_id: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    unique = sorted(set(map(str, subject_id.tolist())))
    mapping = {sid: i for i, sid in enumerate(unique)}
    encoded = np.array([mapping[str(sid)] for sid in subject_id], dtype=np.int64)
    return encoded, mapping


class FeatureDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, subject_idx: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.subject_idx = torch.as_tensor(subject_idx, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx], self.subject_idx[idx]
