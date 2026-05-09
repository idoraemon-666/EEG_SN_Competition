from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowItem:
    eeg: np.ndarray
    trial_id: int
    window_id: int
    start: int
    end: int


def split_train_class_eeg(
    eeg: np.ndarray,
    *,
    fs: int = 250,
    video_sec: int = 50,
    window_sec: int = 10,
    stride_sec: int | None = None,
    expected_trials: int = 4,
) -> list[WindowItem]:
    """Split one train class array [C, T] into trial/window items.

    Competition train variable EEG_data_neu / EEG_data_pos is expected to contain
    4 videos x 50 seconds = 50000 samples at 250 Hz. We further split every
    50-second train video into 10-second windows to match the test trial length.
    """
    if eeg.ndim != 2:
        raise ValueError(f"Expected EEG [C,T], got shape={eeg.shape}")

    video_len = int(fs * video_sec)
    win_len = int(fs * window_sec)
    stride_len = int(fs * (stride_sec if stride_sec is not None else window_sec))

    if win_len <= 0 or stride_len <= 0 or video_len <= 0:
        raise ValueError("Invalid fs/video_sec/window_sec/stride_sec")

    n_samples = eeg.shape[1]
    n_trials = min(expected_trials, n_samples // video_len)
    if n_trials <= 0:
        raise ValueError(f"Not enough samples for one train video: shape={eeg.shape}, video_len={video_len}")

    out: list[WindowItem] = []
    for trial_idx in range(n_trials):
        base = trial_idx * video_len
        trial = eeg[:, base : base + video_len]
        window_id = 0
        for s in range(0, video_len - win_len + 1, stride_len):
            e = s + win_len
            out.append(
                WindowItem(
                    eeg=trial[:, s:e],
                    trial_id=trial_idx + 1,
                    window_id=window_id,
                    start=base + s,
                    end=base + e,
                )
            )
            window_id += 1
    return out


def split_test_eeg(
    eeg: np.ndarray,
    *,
    fs: int = 250,
    trial_sec: int = 10,
    expected_trials: int = 8,
) -> list[WindowItem]:
    """Split one test subject array [C,T] into 8 trial items."""
    if eeg.ndim != 2:
        raise ValueError(f"Expected EEG [C,T], got shape={eeg.shape}")

    trial_len = int(fs * trial_sec)
    n_samples = eeg.shape[1]
    n_trials = min(expected_trials, n_samples // trial_len)
    if n_trials <= 0:
        raise ValueError(f"Not enough samples for one test trial: shape={eeg.shape}, trial_len={trial_len}")

    out: list[WindowItem] = []
    for trial_idx in range(n_trials):
        s = trial_idx * trial_len
        e = s + trial_len
        out.append(
            WindowItem(
                eeg=eeg[:, s:e],
                trial_id=trial_idx + 1,
                window_id=0,
                start=s,
                end=e,
            )
        )
    return out
