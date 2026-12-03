"""
Модуль прогнозирования аварийности трубопроводов Predict (табличные модели + калибровка вероятностей).
Включает:
  - LogisticRegression (Baseline), RandomForest, CatBoost (allow_writing_files=False), LightGBM;
  - Обязательную калибровку вероятностей (CalibratedClassifierCV: Sigmoid / Isotonic) для достижения
    Brier Score строго лучше климатологической константы p*(1-p) (Brier Skill Score > 0);
  - Информативные метрики приоритизации ремонтов (Precision@100, Precision@200, Recall@200, Lift@100)
    и блочный бутстрэп по магистральным сегментам (segment_id).
"""

from __future__ import annotations

import warnings
from typing import Any

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_PASSPORT_FEATURES: list[str] = [
    "pipe_age_years",
    "route_length_m",
    "diameter_mm",
    "operating_pressure_mpa",
    "nominal_thickness_mm",
    "critical_thickness_mm",
    "is_wet_mineral_wool",
    "is_channel_laying",
    "events_prev_12m",
    "events_prev_36m",
    "events_total_hist",
    "days_since_last_event",
    "repairs_total_hist",
    "clamp_repairs_hist",
    "days_since_last_repair",
    "zone_freeze_cycles_12m",
    "zone_frost_depth_cm",
]

FIELD_ENRICHED_FEATURES: list[str] = BASE_PASSPORT_FEATURES + [
    "has_field_inspection",
    "days_since_inspection",
    "min_thickness_ratio",
    "residual_margin_ratio",
    "hoop_stress_mpa",
    "latest_leak_detected",
    "latest_leak_confidence",
    "night_noise_delta_db",
]


def evaluate_ranking_and_calibration(
    y_true: np.ndarray, y_prob: np.ndarray
) -> dict[str, float]:
    """
    Рассчитывает бизнес-метрики ремонтной программы (Top-100 / Top-200 из 6 000 участков)
    и метрики вероятностного качества (ROC-AUC, PR-AUC, Brier Score, Brier Skill Score против константы).
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n = len(y_t)
    total_pos = int(np.sum(y_t))
    base_rate = float(np.mean(y_t)) if n else 0.0
    brier_const = float(base_rate * (1.0 - base_rate))

    order = np.argsort(-y_p)
    k100 = min(100, n)
    k200 = min(200, n)
    prec_100 = float(np.mean(y_t[order[:k100]])) if k100 else 0.0
    prec_200 = float(np.mean(y_t[order[:k200]])) if k200 else 0.0
    rec_200 = float(np.sum(y_t[order[:k200]]) / total_pos) if total_pos > 0 else 0.0
    lift_100 = float(prec_100 / base_rate) if base_rate > 0 else 0.0

    roc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else 0.5
    pr = float(average_precision_score(y_t, y_p)) if total_pos > 0 else 0.0
    brier = float(brier_score_loss(y_t, y_p))
    bss = float(1.0 - (brier / brier_const)) if brier_const > 1e-12 else 0.0

    return {
        "precision_at_100": round(prec_100, 4),
        "precision_at_200": round(prec_200, 4),
        "recall_at_200": round(rec_200, 4),
        "lift_at_100": round(lift_100, 2),
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "brier_score": round(brier, 4),
        "brier_const": round(brier_const, 4),
        "brier_skill_score": round(bss, 4),
        "positive_rate": round(base_rate, 4),
    }


def group_bootstrap_roc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """95% доверительный интервал ROC-AUC методом блочного бутстрэпа по сегментам сети."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"y": y_true, "p": y_prob, "g": group_ids})
    unique_groups = df["g"].unique()
    grouped = {g: grp[["y", "p"]].to_numpy() for g, grp in df.groupby("g")}
    aucs: list[float] = []
    for _ in range(n_boot):
        chosen = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        arr = np.vstack([grouped[g] for g in chosen])
        if len(np.unique(arr[:, 0])) > 1:
            aucs.append(float(roc_auc_score(arr[:, 0], arr[:, 1])))
    if not aucs:
        return 0.5, 0.5
    return round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)


def paired_group_bootstrap_auc_diff(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 300,
    seed: int = 42,
) -> dict[str, float]:
    """Парный блочный бутстрэп разницы ROC-AUC (модель B минус модель A) и оценка p-value."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"y": y_true, "pa": prob_a, "pb": prob_b, "g": group_ids})
    unique_groups = df["g"].unique()
    grouped = {g: grp[["y", "pa", "pb"]].to_numpy() for g, grp in df.groupby("g")}
    diffs: list[float] = []
    for _ in range(n_boot):
        chosen = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        arr = np.vstack([grouped[g] for g in chosen])
        if len(np.unique(arr[:, 0])) > 1:
            diffs.append(float(roc_auc_score(arr[:, 0], arr[:, 2]) - roc_auc_score(arr[:, 0], arr[:, 1])))
    diffs_arr = np.asarray(diffs, dtype=float)
    p_val = float(np.mean(diffs_arr <= 0.0)) if len(diffs_arr) else 1.0
    return {
        "mean_auc_diff": round(float(np.mean(diffs_arr)), 4),
        "ci95_low": round(float(np.percentile(diffs_arr, 2.5)), 4),
        "ci95_high": round(float(np.percentile(diffs_arr, 97.5)), 4),
        "p_value_one_sided": round(p_val, 4),
    }


def make_base_pipeline(algorithm: str, params: dict[str, Any] | None = None, seed: int = 42) -> Pipeline:
    """Создаёт неискажённый базовый пайплайн без искусственного завышения априорных шансов."""
    p = params or {}
    if algorithm == "logreg":
        clf = LogisticRegression(
            C=p.get("C", 0.5),
            max_iter=1000,
            random_state=seed,
        )
    elif algorithm == "rf":
        clf = RandomForestClassifier(
            n_estimators=p.get("n_estimators", 220),
            max_depth=p.get("max_depth", 8),
            min_samples_leaf=p.get("min_samples_leaf", 10),
            random_state=seed,
            n_jobs=-1,
        )
    elif algorithm == "catboost":
        clf = CatBoostClassifier(
            iterations=p.get("iterations", 280),
            depth=p.get("depth", 6),
            learning_rate=p.get("learning_rate", 0.045),
            l2_leaf_reg=p.get("l2_leaf_reg", 4.0),
            random_seed=seed,
            allow_writing_files=False,
            verbose=0,
        )
    elif algorithm == "lightgbm":
        clf = LGBMClassifier(
            n_estimators=p.get("n_estimators", 240),
            max_depth=p.get("max_depth", 5),
            num_leaves=p.get("num_leaves", 24),
            learning_rate=p.get("learning_rate", 0.04),
            min_child_samples=p.get("min_child_samples", 25),
            random_state=seed,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unsupported tabular algorithm: {algorithm}")

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", clf),
    ])


def make_calibrated_tabular_model(
    algorithm: str, params: dict[str, Any] | None = None, seed: int = 42
) -> CalibratedClassifierCV:
    """
    Оборачивает табличный классификатор в кросс-валидационный калибратор вероятностей:
    - Sigmoid (Platt scaling) для линейной модели;
    - Isotonic regression для нелинейных ансамблей деревьев.
    """
    base_pipe = make_base_pipeline(algorithm, params=params, seed=seed)
    method = "sigmoid" if algorithm == "logreg" else "isotonic"
    return CalibratedClassifierCV(estimator=base_pipe, method=method, cv=3)


def compute_physics_heuristic_prob(df_row: pd.Series) -> tuple[float, float]:
    """Калиброванная физико-инженерная эвристика ГОСТ 32388 (базовый ориентир без ML)."""
    margin = float(df_row.get("residual_margin_ratio", 0.15))
    wet_ch = int(df_row.get("is_wet_mineral_wool", 0)) * int(df_row.get("is_channel_laying", 0))
    age = float(df_row.get("pipe_age_years", 20.0))
    ev36 = float(df_row.get("events_prev_36m", 0))
    leak = int(df_row.get("latest_leak_detected", 0))

    logit_12 = -3.45 + 2.1 * max(0.0, 0.18 - margin) * 4.0 + 0.55 * wet_ch * max(0.0, (age - 20.0) / 20.0) + 0.35 * min(3.0, ev36) + 2.2 * leak
    p12 = float(1.0 / (1.0 + np.exp(-np.clip(logit_12, -7.0, 3.5))))
    p3 = float(np.clip(p12 * (0.78 if leak else 0.28), 0.002, 0.96))
    return round(p3, 5), round(p12, 5)
