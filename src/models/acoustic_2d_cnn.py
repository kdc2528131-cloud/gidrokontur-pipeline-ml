"""
Двухканальная модель 2D-CNN на частотно-временной карте [лог-STFT + межканальная когерентность]
и модуль субдискретной кросс-корреляционной локализации утечки ТДОА по скорости Кортевега–Жуковского.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy import signal


def compute_log_spectrogram_patch(
    audio: np.ndarray, sr: int = 16000, target_size: tuple[int, int] = (64, 64)
) -> np.ndarray:
    """Формирует 2-канальный спектральный тензор [2, 64, 64]: (лог-мощность STFT, когерентность L/R)."""
    x = np.asarray(audio, dtype=np.float64)
    ch0 = x[:, 0] if x.ndim == 2 else x
    ch1 = x[:, 1] if (x.ndim == 2 and x.shape[1] >= 2) else ch0

    max_shift = min(int(0.20 * sr), len(ch0) // 4)
    if max_shift >= 8 and ch1 is not ch0:
        cc = signal.correlate(ch0, ch1, mode="full", method="fft")
        lags = signal.correlation_lags(len(ch0), len(ch1), mode="full")
        m = np.abs(lags) <= max_shift
        best_lag = int(lags[m][int(np.argmax(np.abs(cc[m])))])
        ch1 = np.roll(ch1, best_lag)

    _, _, z0 = signal.stft(ch0, fs=sr, nperseg=256, noverlap=192)
    _, _, z1 = signal.stft(ch1, fs=sr, nperseg=256, noverlap=192)
    p0 = np.abs(z0) ** 2
    p1 = np.abs(z1) ** 2
    s_log = np.log1p(0.5 * (p0 + p1) * 500.0)

    k = np.ones((1, 5), dtype=np.float64) / 5.0
    pxx = signal.convolve2d(p0, k, mode="same", boundary="symm")
    pyy = signal.convolve2d(p1, k, mode="same", boundary="symm")
    pxy = signal.convolve2d(z0 * np.conj(z1), k, mode="same", boundary="symm")
    coh_map = np.divide(np.abs(pxy) ** 2, pxx * pyy + 1e-18)
    coh_map = np.clip(coh_map, 0.0, 1.0)

    f_bins = min(s_log.shape[0], target_size[0])
    s_log = s_log[:f_bins, :]
    coh_map = coh_map[:f_bins, :]
    if f_bins < target_size[0]:
        s_log = np.pad(s_log, ((0, target_size[0] - f_bins), (0, 0)))
        coh_map = np.pad(coh_map, ((0, target_size[0] - f_bins), (0, 0)))

    t_idx = np.linspace(0, s_log.shape[1] - 1, target_size[1]).astype(int)
    s_log = s_log[:, t_idx]
    coh_map = coh_map[:, t_idx]

    s_norm = (s_log - float(np.mean(s_log))) / (float(np.std(s_log)) + 1e-6)
    return np.stack([s_norm, coh_map], axis=0).astype(np.float32)


class Acoustic2DNetRef(nn.Module):
    """Двухканальная 2D-CNN с GroupNorm на частотно-когерентном патче [B, 2, 64, 64]."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, kernel_size=3, padding=1),
            nn.GroupNorm(6, 48),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48 * 16, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def run_cross_correlation_tdoa(
    audio: np.ndarray,
    sr: int,
    pipe_length_m: float,
    wave_speed_mps: float,
    band_hz: tuple[float, float] = (200.0, 4000.0),
) -> dict[str, Any]:
    """
    Полосовая кросс-корреляция ТДОА с параболической субдискретной интерполяцией пика:
        x_leak = (L - c_K * tau_R_minus_L) / 2
    """
    if audio.ndim != 2 or audio.shape[1] < 2:
        return {"leak_x_m": None, "tau_ms": None, "z_score": 0.0, "verdict": "MONO_NO_TDOA"}

    nyq = 0.5 * sr
    lo = max(40.0, band_hz[0]) / nyq
    hi = min(0.92, band_hz[1] / nyq)
    sos = signal.butter(4, [lo, hi], btype="band", output="sos")

    left = signal.sosfiltfilt(sos, audio[:, 0].astype(np.float64))
    right = signal.sosfiltfilt(sos, audio[:, 1].astype(np.float64))

    corr = signal.correlate(left, right, mode="full", method="fft")
    lags = signal.correlation_lags(len(left), len(right), mode="full")

    max_phys_tau = float(pipe_length_m / max(150.0, wave_speed_mps))
    max_lag_samples = max(4, int(np.ceil(max_phys_tau * sr * 1.15)))
    mask = np.abs(lags) <= max_lag_samples
    corr_win = corr[mask]
    lags_win = lags[mask]

    env = np.abs(signal.hilbert(corr_win))
    peak_idx = int(np.argmax(env))
    # Параболическая интерполяция субдискретного смещения вокруг пика огибающей
    frac = 0.0
    if 0 < peak_idx < len(env) - 1:
        y0, y1, y2 = float(env[peak_idx - 1]), float(env[peak_idx]), float(env[peak_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            frac = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

    best_lag_samples = float(lags_win[peak_idx]) + frac
    # В signal.correlate(left, right) задержка правого канала относительно левого даёт отрицательный lag
    tau_r_minus_l_sec = -best_lag_samples / float(sr)

    peak_val = float(env[peak_idx])
    guard = max(3, int(0.002 * sr))
    bg_mask = np.ones(len(env), dtype=bool)
    bg_mask[max(0, peak_idx - guard) : min(len(env), peak_idx + guard + 1)] = False
    bg = env[bg_mask] if np.any(bg_mask) else env
    z_score = float((peak_val - np.mean(bg)) / (np.std(bg) + 1e-9))

    x_est = 0.5 * (float(pipe_length_m) - float(wave_speed_mps) * tau_r_minus_l_sec)
    x_clamped = float(np.clip(x_est, 0.0, float(pipe_length_m)))
    verdict = "CONFIDENT_PEAK" if z_score >= 4.5 else "WEAK_CORRELATION"

    return {
        "leak_x_m": round(x_clamped, 2),
        "tau_ms": round(tau_r_minus_l_sec * 1000.0, 3),
        "z_score": round(z_score, 2),
        "verdict": verdict,
    }
