"""
Двухветвевая модель PyTorch DualBranchLSTM для двухгоризонтного прогноза отказов (3 и 12 мес.).
Формирует честную историческую последовательность из реальных прошлых срезов feat_predict_dataset
(строго <= as_of_date) и обучается с неискажённой функцией потерь BCEWithLogitsLoss + Platt-калибровкой.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SEQ_FEATURE_COLS: list[str] = [
    "events_prev_12m",
    "repairs_total_hist",
    "residual_margin_ratio",
    "hoop_stress_mpa",
    "latest_leak_detected",
    "night_noise_delta_db",
    "zone_freeze_cycles_12m",
]


class DualBranchLSTM(nn.Module):
    """
    Двухветвевая нейросетевая архитектура:
    - Ветвь 1 (Temporal LSTM): реальная последовательность из T=4 годовых срезов участка [B, 4, 7]
    - Ветвь 2 (Static MLP): актуальный паспортно-диагностический вектор среза [B, F_static]
    - Выход: 2 логита [logit_3m, logit_12m].
    """

    def __init__(self, seq_feat_dim: int = len(SEQ_FEATURE_COLS), static_feat_dim: int = 25, hidden_dim: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=seq_feat_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.static_mlp = nn.Sequential(
            nn.Linear(static_feat_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 32, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x_seq)
        temporal_vec = h_n.squeeze(0)
        static_vec = self.static_mlp(x_static)
        return self.head(torch.cat([temporal_vec, static_vec], dim=1))


def build_historical_sequences(
    target_df: pd.DataFrame,
    history_df: pd.DataFrame | None = None,
    seq_len: int = 4,
) -> np.ndarray:
    """
    Собирает реальную историческую последовательность длиной seq_len=4 из прошлых срезов БД
    для каждой строки target_df (строго с датой среза <= target_row.as_of_date, без утечки будущего).
    Если у участка на раннем году меньше 4 прошлых срезов, начало дополняется самым ранним доступным срезом.
    """
    if history_df is None or len(history_df) == 0:
        history_df = target_df

    hist = history_df[["sys_id", "as_of_date", *SEQ_FEATURE_COLS]].copy()
    hist["as_of_date"] = hist["as_of_date"].astype(str)
    for col in SEQ_FEATURE_COLS:
        hist[col] = hist[col].fillna(0.0).astype(np.float32)
    # Нормируем масштаб кольцевого напряжения и циклов замерзания для устойчивости градиентов LSTM
    hist["hoop_stress_mpa"] = hist["hoop_stress_mpa"] / 30.0
    hist["zone_freeze_cycles_12m"] = hist["zone_freeze_cycles_12m"] / 35.0
    hist["night_noise_delta_db"] = hist["night_noise_delta_db"] / 10.0

    # Индексируем историю по (sys_id) с отсортированными датами
    hist_sorted = hist.sort_values(["sys_id", "as_of_date"])
    grouped_dates: dict[str, list[str]] = {}
    grouped_vals: dict[str, np.ndarray] = {}
    for sid, grp in hist_sorted.groupby("sys_id", sort=False):
        grouped_dates[str(sid)] = grp["as_of_date"].tolist()
        grouped_vals[str(sid)] = grp[SEQ_FEATURE_COLS].to_numpy(dtype=np.float32)

    n = len(target_df)
    f_dim = len(SEQ_FEATURE_COLS)
    out_seq = np.zeros((n, seq_len, f_dim), dtype=np.float32)

    tgt_sids = target_df["sys_id"].astype(str).tolist()
    tgt_dates = target_df["as_of_date"].astype(str).tolist()
    cur_fallback = target_df[SEQ_FEATURE_COLS].fillna(0.0).copy()
    cur_fallback["hoop_stress_mpa"] = cur_fallback["hoop_stress_mpa"] / 30.0
    cur_fallback["zone_freeze_cycles_12m"] = cur_fallback["zone_freeze_cycles_12m"] / 35.0
    cur_fallback["night_noise_delta_db"] = cur_fallback["night_noise_delta_db"] / 10.0
    cur_arr = cur_fallback.to_numpy(dtype=np.float32)

    for i in range(n):
        sid = tgt_sids[i]
        d_cut = tgt_dates[i]
        cur_vec = cur_arr[i]
        if sid in grouped_dates:
            dates_list = grouped_dates[sid]
            vals_mat = grouped_vals[sid]
            # Берём строго прошлые срезы (< d_cut), а последним шагом ставим актуальный вектор cur_vec (включая Online Store!)
            past_idx = [k for k, d_str in enumerate(dates_list) if d_str < d_cut]
            steps = [vals_mat[k] for k in past_idx[-(seq_len - 1) :]] + [cur_vec]
        else:
            steps = [cur_vec]

        while len(steps) < seq_len:
            steps.insert(0, steps[0])
        out_seq[i] = np.stack(steps[-seq_len:], axis=0)

    return out_seq
