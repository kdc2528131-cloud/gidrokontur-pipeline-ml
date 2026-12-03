"""
Двухканальная модель 1D-CNN + BiLSTM с предварительным фазовым выравниванием каналов (FFT-align)
и нормализацией GroupNorm для классификации режимов трубопровода (Locate) и оценки тренда Monitor.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

CLASS_LABELS: list[str] = ["normal", "corrosion_or_interference", "active_leak"]


def prepare_stereo_tensor(audio: np.ndarray, target_len: int = 24000) -> np.ndarray:
    """Формирует тензор [2, target_len] с компенсацией относительного сдвига ТДОА второго канала."""
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    elif x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    else:
        x = x[:, :2]

    cur_len = x.shape[0]
    if cur_len >= target_len:
        x = x[:target_len, :]
    else:
        reps = int(np.ceil(target_len / max(1, cur_len)))
        x = np.tile(x, (reps, 1))[:target_len, :]

    ch0 = x[:, 0].astype(np.float64)
    ch1 = x[:, 1].astype(np.float64)
    n_fft = 1 << int(np.ceil(np.log2(target_len * 2)))
    cc = np.fft.irfft(np.fft.rfft(ch0, n=n_fft) * np.conj(np.fft.rfft(ch1, n=n_fft)), n=n_fft)
    max_lag = min(3200, target_len // 4)
    pos_part = cc[: max_lag + 1]
    neg_part = cc[-max_lag:]
    comb = np.concatenate([neg_part, pos_part])
    lags = np.arange(-max_lag, max_lag + 1)
    best_lag = int(lags[int(np.argmax(np.abs(comb)))])
    x_aligned = np.vstack([x[:, 0], np.roll(x[:, 1], best_lag)])

    peak = float(np.max(np.abs(x_aligned)) + 1e-6)
    return (x_aligned / peak).astype(np.float32)


class Acoustic1DNetRef(nn.Module):
    """Компактная свёрточно-рекуррентная архитектура 1D-CNN + BiLSTM (3 класса состояния)."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.fe = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=15, stride=4, padding=7),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=9, stride=2, padding=4),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 48, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(6, 48),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(24),
        )
        self.bilstm = nn.LSTM(
            input_size=48,
            hidden_size=32,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fe(x)
        z = z.permute(0, 2, 1)
        out, _ = self.bilstm(z)
        pooled = out.mean(dim=1)
        return self.classifier(pooled)


def evaluate_monitor_night_trend(
    night_min_db_series: list[float] | np.ndarray,
    baseline_threshold_db: float = 4.5,
) -> dict[str, Any]:
    """Оценивает 14-суточный тренд ночного минимума шума стационарного логгера Monitor."""
    arr = np.asarray(night_min_db_series, dtype=np.float64)
    if len(arr) < 3:
        return {"status": "INSUFFICIENT_HISTORY", "delta_db": 0.0, "alert": False}

    baseline_slice = arr[:-2] if len(arr) >= 5 else arr[: max(1, len(arr) - 1)]
    recent_slice = arr[-2:] if len(arr) >= 4 else arr[-1:]
    base_med = float(np.median(baseline_slice))
    rec_mean = float(np.mean(recent_slice))
    delta_db = round(rec_mean - base_med, 2)

    if delta_db >= baseline_threshold_db:
        status = "ALERT_LEAK_SUSPECTED"
        alert = True
    elif delta_db >= baseline_threshold_db * 0.6:
        status = "WARNING_NOISE_DRIFT"
        alert = False
    else:
        status = "NORMAL_BACKGROUND"
        alert = False

    return {
        "status": status,
        "baseline_median_db": round(base_med, 2),
        "recent_mean_db": round(rec_mean, 2),
        "delta_db": delta_db,
        "alert": alert,
    }
