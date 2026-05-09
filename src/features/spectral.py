from __future__ import annotations

from collections.abc import Sequence

import numpy as np


DEFAULT_BANDS: tuple[tuple[str, float, float], ...] = (
    ("theta", 4.0, 7.0),
    ("alpha", 8.0, 13.0),
    ("beta", 14.0, 30.0),
    ("gamma", 31.0, 50.0),
)


def band_names(bands: Sequence[tuple[str, float, float]] = DEFAULT_BANDS) -> list[str]:
    return [b[0] for b in bands]


def _band_power_from_psd(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs <= hi)
    if mask.sum() < 2:
        return 0.0
    return float(np.trapz(psd[mask], freqs[mask]))


def _welch_psd_1d(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    from scipy.signal import welch

    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    nperseg = min(len(x), max(64, int(0.5 * fs)))
    noverlap = min(nperseg - 1, int(0.25 * fs))
    freqs, psd = welch(x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, detrend="constant")
    return freqs, psd


def _multitaper_psd_1d(x: np.ndarray, fs: int, nw: float = 3.0, kmax: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    from scipy.signal.windows import dpss

    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    if n < 8:
        raise ValueError(f"Window too short for multitaper PSD: n={n}")

    if kmax is None:
        kmax = max(1, int(2 * nw - 1))
    tapers, eigvals = dpss(n, NW=nw, Kmax=kmax, return_ratios=True)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    psds = []
    weights = []
    for taper, eig in zip(tapers, eigvals):
        tapered = x * taper
        denom = fs * np.sum(taper**2)
        spec = np.fft.rfft(tapered)
        psd = (np.abs(spec) ** 2) / max(denom, 1e-12)
        psds.append(psd)
        weights.append(float(eig))

    psd_avg = np.average(np.stack(psds, axis=0), axis=0, weights=np.asarray(weights))
    return freqs, psd_avg


def _bandpass_1d(x: np.ndarray, fs: int, lo: float, hi: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    x = np.asarray(x, dtype=np.float64)
    nyq = fs / 2.0
    lo_n = max(lo / nyq, 1e-5)
    hi_n = min(hi / nyq, 0.999)
    sos = butter(4, [lo_n, hi_n], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x)


def extract_bandpower_features(
    eeg_window: np.ndarray,
    *,
    fs: int = 250,
    method: str = "multitaper",
    bands: Sequence[tuple[str, float, float]] = DEFAULT_BANDS,
    log_power: bool = True,
) -> np.ndarray:
    """Extract [channels x bands] spectral features from one EEG window.

    Args:
        eeg_window: array with shape [channels, samples].
        method: welch, multitaper, or de.
    Returns:
        float32 vector with shape [channels * len(bands)]. Order is
        ch1_theta, ch1_alpha, ..., ch30_gamma.
    """
    x = np.asarray(eeg_window, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected EEG window [C,T], got shape={x.shape}")

    method = method.lower()
    feats: list[float] = []

    if method in {"welch", "multitaper"}:
        for ch in range(x.shape[0]):
            if method == "welch":
                freqs, psd = _welch_psd_1d(x[ch], fs=fs)
            else:
                freqs, psd = _multitaper_psd_1d(x[ch], fs=fs)
            for _, lo, hi in bands:
                val = _band_power_from_psd(freqs, psd, lo, hi)
                if log_power:
                    val = float(np.log(val + 1e-12))
                feats.append(val)

    elif method in {"de", "differential_entropy", "differential-entropy"}:
        for ch in range(x.shape[0]):
            sig = np.asarray(x[ch], dtype=np.float64)
            for _, lo, hi in bands:
                filtered = _bandpass_1d(sig, fs=fs, lo=lo, hi=hi)
                var = float(np.var(filtered, ddof=1))
                feats.append(float(0.5 * np.log(2.0 * np.pi * np.e * max(var, 1e-12))))
    else:
        raise ValueError(f"Unknown feature method: {method}. Choose welch, multitaper, or de.")

    return np.asarray(feats, dtype=np.float32)
