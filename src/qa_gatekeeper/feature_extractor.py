"""Извлечение 8 спектрально-временных DSP-признаков и расчёт задержко-компенсированной когерентности."""

from __future__ import annotations

import numpy as np
from scipy import signal

FEATURE_NAMES: list[str] = [
    "rms_dbfs",
    "crest_factor_db",
    "zcr_mean",
    "zcr_cv",
    "spectral_centroid_hz",
    "spectral_flatness",
    "spectral_rolloff_85_hz",
    "coherence_mean",
]


def _compute_channel_spectral_features(sig: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Вычисляет спектральный центроид, плоскостность Винера и частоту 85%-энергии по PSD Уэлча."""
    nperseg = min(1024, max(64, len(sig) // 4))
    freqs, psd = signal.welch(sig, fs=sr, nperseg=nperseg)
    psd = np.maximum(psd, 1e-18)
    total = float(np.sum(psd))
    centroid = float(np.sum(freqs * psd) / total)
    geo_mean = float(np.exp(np.mean(np.log(psd))))
    arith_mean = float(np.mean(psd))
    flatness = float(geo_mean / (arith_mean + 1e-18))
    cum = np.cumsum(psd) / total
    roll_idx = int(np.searchsorted(cum, 0.85))
    rolloff = float(freqs[min(roll_idx, len(freqs) - 1)])
    return centroid, flatness, rolloff


def compute_delay_compensated_coherence(
    audio: np.ndarray, sr: int, f_lo: float = 50.0, f_hi: float = 4000.0
) -> tuple[float, float]:
    """
    Вычисляет задержко-компенсированную межканальную когерентность L/R.
    Перед оценкой взаимного спектра Уэлча компенсирует гидроакустическую задержку ТДОА,
    исключая ложную декогерентность на протяжённых участках трубопровода.
    """
    if audio.ndim != 2 or audio.shape[1] < 2 or len(audio) < 512:
        return 0.0, 0.0

    left = audio[:, 0].astype(np.float64)
    right = audio[:, 1].astype(np.float64)
    max_shift = min(int(0.20 * sr), len(left) // 4)
    if max_shift < 8:
        return 0.0, 0.0

    corr = signal.correlate(left, right, mode="full", method="fft")
    lags = signal.correlation_lags(len(left), len(right), mode="full")
    mask = np.abs(lags) <= max_shift
    best_lag = int(lags[mask][int(np.argmax(np.abs(corr[mask])))])

    r_aligned = np.roll(right, best_lag)
    cut = abs(best_lag)
    if cut > 0 and len(left) > 2 * cut + 512:
        l_trim = left[cut:-cut]
        r_trim = r_aligned[cut:-cut]
    else:
        l_trim, r_trim = left, r_aligned

    nperseg = min(1024, max(256, len(l_trim) // 4))
    freqs, pxx = signal.welch(l_trim, fs=sr, nperseg=nperseg)
    _, pyy = signal.welch(r_trim, fs=sr, nperseg=nperseg)
    _, pxy = signal.csd(l_trim, r_trim, fs=sr, nperseg=nperseg)

    denom = pxx * pyy
    coh = np.divide(np.abs(pxy) ** 2, denom, out=np.zeros_like(denom), where=denom > 1e-24)
    band = (freqs >= f_lo) & (freqs <= min(f_hi, sr * 0.48))
    if not np.any(band):
        return 0.0, 0.0

    bins = (coh[band] >= 0.30).astype(int)
    edges = np.diff(np.pad(bins, (1, 1)))
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    widths = (np.where(edges == -1)[0] - np.where(edges == 1)[0]) * df
    bw_hz = float(np.max(widths)) if len(widths) else 0.0
    return bw_hz, float(np.mean(coh[band]))


def extract_dsp_features(audio: np.ndarray, sr: int) -> np.ndarray:
    """Извлекает 8 инвариантных спектрально-временных признаков сигнала (без чтения заголовков файла)."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    ch0 = x[:, 0]

    rms = float(np.sqrt(np.mean(ch0 ** 2)) + 1e-12)
    rms_dbfs = float(20.0 * np.log10(rms))
    peak = float(np.max(np.abs(ch0)) + 1e-12)
    crest_db = float(20.0 * np.log10(peak / rms))

    win = max(64, int(0.10 * sr))
    n_wins = max(1, len(ch0) // win)
    zcrs = []
    for i in range(n_wins):
        seg = ch0[i * win : (i + 1) * win]
        crossings = np.sum(np.abs(np.diff(np.signbit(seg))))
        zcrs.append(float(crossings) / max(1, len(seg) - 1))
    zcr_arr = np.asarray(zcrs, dtype=np.float64)
    zcr_mean = float(np.mean(zcr_arr))
    zcr_cv = float(np.std(zcr_arr) / (zcr_mean + 1e-12))

    centroid, flatness, rolloff = _compute_channel_spectral_features(ch0, sr)
    _, coh_mean = compute_delay_compensated_coherence(x, sr)

    return np.array(
        [rms_dbfs, crest_db, zcr_mean, zcr_cv, centroid, flatness, rolloff, coh_mean],
        dtype=np.float64,
    )
