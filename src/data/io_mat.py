from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


TRAIN_NEU_KEYS = ["EEG_data_neu", "eeg_data_neu", "neu", "neutral"]
TRAIN_POS_KEYS = ["EEG_data_pos", "eeg_data_pos", "pos", "positive"]
TEST_KEYS = ["test_eeg_c", "Test_eeg_c", "TEST_EEG_C", "eeg", "EEG", "data"]


def _load_with_scipy(path: Path) -> dict[str, Any]:
    from scipy.io import loadmat

    raw = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    return {k: v for k, v in raw.items() if not k.startswith("__")}


def _load_with_h5py(path: Path) -> dict[str, Any]:
    import h5py

    out: dict[str, Any] = {}
    with h5py.File(str(path), "r") as f:
        for key in f.keys():
            obj = f[key]
            try:
                arr = np.array(obj)
                out[key] = arr
            except Exception:
                continue
    return out


def load_mat_dict(path: str | Path) -> dict[str, Any]:
    """Load MATLAB .mat file.

    Supports both ordinary v5 mat files through scipy.io.loadmat and v7.3/HDF5
    mat files through h5py. Only numeric array-like variables are kept.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"MAT file not found: {p}")

    try:
        data = _load_with_scipy(p)
    except Exception:
        data = _load_with_h5py(p)

    clean: dict[str, np.ndarray] = {}
    for k, v in data.items():
        try:
            arr = np.asarray(v)
        except Exception:
            continue
        if arr.size == 0:
            continue
        if not np.issubdtype(arr.dtype, np.number):
            continue
        clean[k] = arr
    return clean


def orient_eeg_array(x: np.ndarray, n_channels: int = 30) -> np.ndarray:
    """Return EEG as float32 array with shape [channels, samples]."""
    arr = np.asarray(x)
    arr = np.squeeze(arr)

    if arr.ndim != 2:
        raise ValueError(f"EEG array must be 2D after squeeze, got shape={arr.shape}")

    # MATLAB v7.3/HDF5 often exposes arrays transposed compared with MATLAB view.
    if arr.shape[0] == n_channels:
        eeg = arr
    elif arr.shape[1] == n_channels:
        eeg = arr.T
    else:
        # Fallback: assume the smaller dimension is channels if it is plausible.
        if arr.shape[0] < arr.shape[1]:
            eeg = arr
        else:
            eeg = arr.T
        if eeg.shape[0] != n_channels:
            raise ValueError(
                f"Cannot orient EEG array to [{n_channels}, T], original shape={arr.shape}, oriented shape={eeg.shape}"
            )

    eeg = np.asarray(eeg, dtype=np.float32)
    eeg = np.nan_to_num(eeg, nan=0.0, posinf=0.0, neginf=0.0)
    return eeg


def _find_key(data: dict[str, np.ndarray], candidates: list[str]) -> str | None:
    lower_map = {k.lower(): k for k in data.keys()}
    for c in candidates:
        if c in data:
            return c
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def load_train_eeg(path: str | Path, n_channels: int = 30) -> dict[str, np.ndarray]:
    """Load one train subject file.

    Returns:
        {"neu": [30, 50000], "pos": [30, 50000]}
    """
    data = load_mat_dict(path)
    neu_key = _find_key(data, TRAIN_NEU_KEYS)
    pos_key = _find_key(data, TRAIN_POS_KEYS)

    if neu_key is None or pos_key is None:
        keys = ", ".join(data.keys())
        raise KeyError(f"Cannot find EEG_data_neu / EEG_data_pos in {path}. Available keys: {keys}")

    return {
        "neu": orient_eeg_array(data[neu_key], n_channels=n_channels),
        "pos": orient_eeg_array(data[pos_key], n_channels=n_channels),
    }


def load_test_eeg(path: str | Path, n_channels: int = 30) -> np.ndarray:
    """Load one test subject file and return EEG as [30, 20000]."""
    data = load_mat_dict(path)
    key = _find_key(data, TEST_KEYS)

    if key is not None:
        return orient_eeg_array(data[key], n_channels=n_channels)

    # Fallback: choose the first 2D numeric array that can be oriented to [30, T].
    errors: list[str] = []
    for k, v in data.items():
        try:
            return orient_eeg_array(v, n_channels=n_channels)
        except Exception as e:
            errors.append(f"{k}: {e}")
            continue

    keys = ", ".join(data.keys())
    detail = " | ".join(errors[:5])
    raise KeyError(f"Cannot find test EEG array in {path}. Available keys: {keys}. Tried: {detail}")
