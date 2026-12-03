"""
Единый воспроизводимый пайплайн обучения и валидации всех моделей «ГидроКонтур-МЛ»:
  1. QA Gatekeeper (IsolationForest + RandomForest) — полный 4-fold StratifiedGroupKFold OOF (N=160);
  2. Locate (1D-CNN+BiLSTM, 2D-CNN, ансамбль + ТДОА) — полный 4-fold StratifiedGroupKFold OOF (N=135);
  3. Diagnose (Ridge с опорами УЗТ и абляция чисто по акустике) — 4-fold GroupKFold OOF (N=135);
  4. Predict (LogReg, RF, CatBoost, LightGBM + Optuna HPO 25 trials + CalibratedClassifierCV + DualBranchLSTM)
     со строгим разделением Validation 2024-01-01 и Blind Holdout 2024-12-31 (исходы 2025 г., N=6 000).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

from src.config import MODELS_DIR, PROCESSED_DIR, SAMPLES_DIR, WAV_SAMPLES_DIR
from src.etl_pipeline import get_db_engine, run_full_etl
from src.models.acoustic_1d_cnn import Acoustic1DNetRef, prepare_stereo_tensor
from src.models.acoustic_2d_cnn import (
    Acoustic2DNetRef,
    compute_log_spectrogram_patch,
    run_cross_correlation_tdoa,
)
from src.models.diagnose_mechanics import compute_korteweg_speed, extract_flexural_band_features
from src.models.predict_lstm import DualBranchLSTM, build_historical_sequences
from src.models.predict_tabular import (
    BASE_PASSPORT_FEATURES,
    FIELD_ENRICHED_FEATURES,
    compute_physics_heuristic_prob,
    evaluate_ranking_and_calibration,
    group_bootstrap_roc_ci,
    make_calibrated_tabular_model,
    paired_group_bootstrap_auc_diff,
)
from src.qa_gatekeeper.feature_extractor import FEATURE_NAMES, extract_dsp_features
from src.qa_gatekeeper.waveform_qa import read_wav_pcm

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def train_qa_gatekeeper(manifest: pd.DataFrame) -> dict[str, Any]:
    """Обучает входной QA-шлюз с честной out-of-fold оценкой по всем 160 WAV-записям."""
    X_list, y_bad, X_phys, groups = [], [], [], []
    for row in manifest.itertuples():
        audio, sr, _, _, _ = read_wav_pcm(WAV_SAMPLES_DIR / row.file_name)
        feats = extract_dsp_features(audio, sr)
        X_list.append(feats)
        is_anomaly = 0 if row.signal_origin == "physical_model" else 1
        y_bad.append(is_anomaly)
        groups.append(str(row.group_id))
        if row.signal_origin == "physical_model":
            X_phys.append(feats)

    X = np.vstack(X_list)
    y = np.asarray(y_bad, dtype=int)
    g = np.asarray(groups)

    # Полный 4-fold StratifiedGroupKFold out-of-fold прогноз (без заглядывания в обучающую выборку!)
    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y), dtype=int)
    for tr_idx, va_idx in sgkf.split(X, y, groups=g):
        fold_clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
        fold_clf.fit(X[tr_idx], y[tr_idx])
        oof_preds[va_idx] = fold_clf.predict(X[va_idx])

    oof_acc = float(accuracy_score(y, oof_preds))
    oof_f1 = float(f1_score(y, oof_preds, average="macro"))

    # Финальное обучение артефакта на полном корпусе
    iso = IsolationForest(contamination=0.06, random_state=42)
    iso.fit(np.vstack(X_phys))
    clf_full = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    clf_full.fit(X, y)

    out_path = MODELS_DIR / "qa_gatekeeper.joblib"
    joblib.dump({"iso_forest": iso, "classifier": clf_full, "feature_names": FEATURE_NAMES}, out_path)
    return {
        "artifact": out_path.name,
        "sha256": _sha256_file(out_path),
        "oof_accuracy": round(oof_acc, 4),
        "oof_f1_macro": round(oof_f1, 4),
        "oof_samples": int(len(y)),
    }


def train_acoustic_1d_and_2d(manifest: pd.DataFrame) -> dict[str, Any]:
    """Обучает 1D-CNN+BiLSTM и 2D-CNN с полным 4-фолдовым out-of-fold прогнозом (N=135) и проверкой ТДОА."""
    torch.manual_seed(42)
    np.random.seed(42)

    valid_df = manifest[manifest["signal_origin"] == "physical_model"].reset_index(drop=True)
    x1d_list, x2d_list, labels, groups = [], [], [], []
    tdoa_errors_m: list[float] = []

    for row in valid_df.itertuples():
        audio, sr, _, _, _ = read_wav_pcm(WAV_SAMPLES_DIR / row.file_name)
        x1d_list.append(prepare_stereo_tensor(audio, target_len=24000))
        x2d_list.append(compute_log_spectrogram_patch(audio, sr, target_size=(64, 64)))
        labels.append(int(row.acoustic_class))
        groups.append(str(row.group_id))

        if int(row.has_leak) == 1 and pd.notna(row.true_leak_x_m):
            c_k = compute_korteweg_speed(float(row.diameter_mm), float(row.nominal_thickness_mm), str(row.material), float(row.water_temp_c))
            tdoa = run_cross_correlation_tdoa(audio, sr, pipe_length_m=float(row.pipe_length_m), wave_speed_mps=c_k)
            if tdoa["leak_x_m"] is not None:
                tdoa_errors_m.append(abs(float(tdoa["leak_x_m"]) - float(row.true_leak_x_m)))

    X1 = np.stack(x1d_list)
    X2 = np.stack(x2d_list)
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups)

    sgkf = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)

    def _cv_and_fit_full(model_cls: type[nn.Module], x_all: np.ndarray, epochs: int = 45, lr: float = 2.5e-3) -> tuple[nn.Module, np.ndarray, dict[str, Any]]:
        loss_fn = nn.CrossEntropyLoss()
        oof_probs = np.zeros((len(y), 3), dtype=np.float32)

        for fold_i, (tr_idx, va_idx) in enumerate(sgkf.split(x_all, y, groups=g)):
            torch.manual_seed(42 + fold_i)
            m = model_cls()
            opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
            xt = torch.from_numpy(x_all[tr_idx])
            yt = torch.from_numpy(y[tr_idx])
            m.train()
            for _ in range(epochs):
                opt.zero_grad()
                loss = loss_fn(m(xt), yt)
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                oof_probs[va_idx] = torch.softmax(m(torch.from_numpy(x_all[va_idx])), dim=1).numpy()

        oof_pred = oof_probs.argmax(axis=1)
        metrics = {
            "oof_accuracy": round(float(accuracy_score(y, oof_pred)), 4),
            "oof_f1_macro": round(float(f1_score(y, oof_pred, average="macro")), 4),
            "oof_samples": int(len(y)),
        }

        torch.manual_seed(42)
        full_m = model_cls()
        opt_f = torch.optim.Adam(full_m.parameters(), lr=lr, weight_decay=1e-4)
        xt_f = torch.from_numpy(x_all)
        yt_f = torch.from_numpy(y)
        full_m.train()
        for _ in range(epochs):
            opt_f.zero_grad()
            loss = loss_fn(full_m(xt_f), yt_f)
            loss.backward()
            opt_f.step()
        full_m.eval()
        return full_m, oof_probs, metrics

    m1d, oof_p1, m1d_metrics = _cv_and_fit_full(Acoustic1DNetRef, X1, epochs=45, lr=2.5e-3)
    p1d = MODELS_DIR / "acoustic_1d.pt"
    torch.save(m1d.state_dict(), p1d)

    m2d, oof_p2, m2d_metrics = _cv_and_fit_full(Acoustic2DNetRef, X2, epochs=45, lr=2.5e-3)
    p2d = MODELS_DIR / "acoustic_2d.pt"
    torch.save(m2d.state_dict(), p2d)

    ens_pred = (0.5 * oof_p1 + 0.5 * oof_p2).argmax(axis=1)
    ens_metrics = {
        "oof_accuracy": round(float(accuracy_score(y, ens_pred)), 4),
        "oof_f1_macro": round(float(f1_score(y, ens_pred, average="macro")), 4),
        "oof_samples": int(len(y)),
        "tdoa_median_error_m": round(float(np.median(tdoa_errors_m)), 3) if tdoa_errors_m else None,
        "tdoa_mae_m": round(float(np.mean(tdoa_errors_m)), 3) if tdoa_errors_m else None,
        "tdoa_leak_samples": len(tdoa_errors_m),
    }

    return {
        "acoustic_1d": {"artifact": p1d.name, "sha256": _sha256_file(p1d), **m1d_metrics},
        "acoustic_2d": {"artifact": p2d.name, "sha256": _sha256_file(p2d), **m2d_metrics},
        "locate_ensemble": ens_metrics,
    }


def train_diagnose_regressor(manifest: pd.DataFrame) -> dict[str, Any]:
    """
    Обучает два варианта регрессии оценки толщины стенки (с 4-fold GroupKFold OOF, N=135):
      1. Чисто акустическая дисперсионная модель (абляция без опор УЗТ);
      2. Комплексная модель (дисперсионная полоса 200–4500 Гц + контактные опоры УЗТ).
    """
    valid_df = manifest[manifest["signal_origin"] == "physical_model"].reset_index(drop=True)
    X_ac_list, X_ut_list, y_ratio, nom_arr, true_mm_arr, groups = [], [], [], [], [], []
    for row in valid_df.itertuples():
        audio, sr, _, _, _ = read_wav_pcm(WAV_SAMPLES_DIR / row.file_name)
        band_f = extract_flexural_band_features(audio, sr)
        nthk = float(row.nominal_thickness_mm)
        h_ref = 0.5 * (float(row.ut_a_mm) + float(row.ut_b_mm))
        X_ac_list.append(np.concatenate([band_f, [nthk]]))
        X_ut_list.append(np.concatenate([band_f, [nthk, h_ref]]))
        y_ratio.append(float(row.true_min_thickness_mm) / nthk)
        nom_arr.append(nthk)
        true_mm_arr.append(float(row.true_min_thickness_mm))
        groups.append(str(row.group_id))

    X_ac = np.vstack(X_ac_list)
    X_ut = np.vstack(X_ut_list)
    y = np.asarray(y_ratio, dtype=np.float64)
    nom_v = np.asarray(nom_arr, dtype=np.float64)
    true_mm = np.asarray(true_mm_arr, dtype=np.float64)
    g = np.asarray(groups)

    gkf = GroupKFold(n_splits=4)
    oof_ac_mm = np.zeros_like(true_mm)
    oof_ut_mm = np.zeros_like(true_mm)

    for tr_idx, va_idx in gkf.split(X_ut, y, groups=g):
        r_ac = Pipeline_Ridge(alpha=2.0)
        r_ac.fit(X_ac[tr_idx], y[tr_idx])
        oof_ac_mm[va_idx] = np.clip(r_ac.predict(X_ac[va_idx]), 0.30, 1.0) * nom_v[va_idx]

        r_ut = Pipeline_Ridge(alpha=2.0)
        r_ut.fit(X_ut[tr_idx], y[tr_idx])
        oof_ut_mm[va_idx] = np.clip(r_ut.predict(X_ut[va_idx]), 0.30, 1.0) * nom_v[va_idx]

    mae_ac = float(mean_absolute_error(true_mm, oof_ac_mm))
    mae_ut = float(mean_absolute_error(true_mm, oof_ut_mm))
    mae_naive = float(mean_absolute_error(true_mm, nom_v * float(np.mean(y))))

    full_ac = Pipeline_Ridge(alpha=2.0).fit(X_ac, y)
    full_ut = Pipeline_Ridge(alpha=2.0).fit(X_ut, y)
    out_p = MODELS_DIR / "diagnose_reg.joblib"
    joblib.dump({"model_acoustic_only": full_ac, "model_with_ut": full_ut}, out_p)

    return {
        "artifact": out_p.name,
        "sha256": _sha256_file(out_p),
        "oof_samples": int(len(true_mm)),
        "ablation_naive_nominal_mae_mm": round(mae_naive, 3),
        "ablation_acoustic_only_mae_mm": round(mae_ac, 3),
        "calibrated_with_ut_mae_mm": round(mae_ut, 3),
    }


def Pipeline_Ridge(alpha: float = 2.0):
    from sklearn.pipeline import Pipeline
    return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def _suggest_optuna_params(trial: optuna.Trial, algorithm: str) -> dict[str, Any]:
    if algorithm == "rf":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 160, 360),
            "max_depth": trial.suggest_int("max_depth", 5, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 4, 22),
        }
    if algorithm == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 140, 360),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "num_leaves": trial.suggest_int("num_leaves", 12, 48),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 50),
        }
    if algorithm == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 180, 400),
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        }
    return {"C": trial.suggest_float("C", 0.02, 5.0, log=True)}


def _fit_and_eval_calibrated(
    algorithm: str,
    features: list[str],
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    params: dict[str, Any] | None = None,
    with_ci: bool = False,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    mdl = make_calibrated_tabular_model(algorithm, params=params, seed=42)
    x_tr = train_df[features].to_numpy(dtype=np.float64)
    y_tr = train_df["target_12m"].astype(int).to_numpy()
    x_ev = eval_df[features].to_numpy(dtype=np.float64)
    y_ev = eval_df["target_12m"].astype(int).to_numpy()

    mdl.fit(x_tr, y_tr)
    prob = mdl.predict_proba(x_ev)[:, 1]
    metrics: dict[str, Any] = evaluate_ranking_and_calibration(y_ev, prob)
    if with_ci and "segment_id" in eval_df.columns:
        ci_lo, ci_hi = group_bootstrap_roc_ci(y_ev, prob, eval_df["segment_id"].to_numpy(), n_boot=200)
        metrics["roc_auc_ci95"] = [ci_lo, ci_hi]
    return mdl, prob, metrics


def train_predict_models(engine) -> dict[str, Any]:
    """
    Двухэтапное обучение и оценка моделей Predict без временных утечек:
      - Этап A (Validation 2024-01-01): отбор признаков, Optuna HPO (20 trials) и калибровка вероятностей;
      - Этап B (Blind Holdout 2024-12-31, исходы 2025 г., N=6 000): однократная проверка замороженных моделей
        против климатологической константы и физической эвристики ГОСТ 32388.
    """
    feat_df = pd.read_sql_table("feat_predict_dataset", engine)
    pipes_seg = pd.read_sql_table("clean_pipes", engine)[["sys_id", "segment_id"]]
    feat_df = feat_df.merge(pipes_seg, on="sys_id", how="left")
    feat_df.columns = pd.Index([str(c) for c in feat_df.columns], dtype="object")
    feat_df["as_of_date"] = feat_df["as_of_date"].astype(str).str.slice(0, 10)

    train_v1 = feat_df[feat_df["as_of_date"].isin(["2021-01-01", "2022-01-01"])].dropna(subset=["target_12m"])
    val_v1 = feat_df[feat_df["as_of_date"] == "2023-01-01"].dropna(subset=["target_12m"])
    train_sel = feat_df[feat_df["as_of_date"].isin(["2021-01-01", "2022-01-01", "2023-01-01"])].dropna(subset=["target_12m"])
    val_selection = feat_df[feat_df["as_of_date"] == "2024-01-01"].dropna(subset=["target_12m"])
    train_final = feat_df[feat_df["as_of_date"].isin(["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"])].dropna(subset=["target_12m"])
    holdout_2025 = feat_df[feat_df["as_of_date"] == "2024-12-31"].dropna(subset=["target_12m"])

    # 1. Baseline v1 (LogReg с калибровкой Платта, обученная на истории <= 2022)
    m_v1, _, val_v1_metrics = _fit_and_eval_calibrated("logreg", FIELD_ENRICHED_FEATURES, train_v1, val_v1)
    p_v1 = MODELS_DIR / "predict_v1_2023.joblib"
    joblib.dump({"model": m_v1, "features": FIELD_ENRICHED_FEATURES, "version": "predict_v1_2023", "algorithm": "logreg"}, p_v1)

    # 2. Этап A: сравнение 4 алгоритмов и подбор гиперпараметров Optuna на Validation 2024-01-01
    x_sel_tr = train_sel[FIELD_ENRICHED_FEATURES].to_numpy(dtype=np.float64)
    y_sel_tr = train_sel["target_12m"].astype(int).to_numpy()
    x_sel_va = val_selection[FIELD_ENRICHED_FEATURES].to_numpy(dtype=np.float64)
    y_sel_va = val_selection["target_12m"].astype(int).to_numpy()

    selection_candidates: dict[str, Any] = {}
    selection_rows: list[dict[str, Any]] = []

    for algo in ["logreg", "rf", "catboost", "lightgbm"]:
        _, _, m_pass = _fit_and_eval_calibrated(algo, BASE_PASSPORT_FEATURES, train_sel, val_selection)
        _, _, m_def = _fit_and_eval_calibrated(algo, FIELD_ENRICHED_FEATURES, train_sel, val_selection, with_ci=True)

        def _optuna_obj(trial: optuna.Trial, _algo: str = algo) -> float:
            params = _suggest_optuna_params(trial, _algo)
            mdl = make_calibrated_tabular_model(_algo, params=params, seed=42)
            mdl.fit(x_sel_tr, y_sel_tr)
            p_va = mdl.predict_proba(x_sel_va)[:, 1]
            # Целевая функция HPO: взвешенная комбинация PR-AUC и ROC-AUC (чувствительна к верхушке списка)
            return 0.55 * float(average_precision_score(y_sel_va, p_va)) + 0.45 * float(sklearn.metrics.roc_auc_score(y_sel_va, p_va))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(_optuna_obj, n_trials=16)
        best_p = dict(study.best_params)
        _, _, m_opt = _fit_and_eval_calibrated(algo, FIELD_ENRICHED_FEATURES, train_sel, val_selection, params=best_p, with_ci=True)

        # Защита от переобучения HPO: если дефолт не уступает тюнингу по PR-AUC + ROC-AUC, фиксируем лучший из двух
        if (m_def["pr_auc"] + m_def["roc_auc"]) > (m_opt["pr_auc"] + m_opt["roc_auc"]):
            best_p = {}
            m_opt = m_def

        selection_candidates[algo] = {
            "passport_only": m_pass,
            "with_field_default": m_def,
            "with_field_optuna": {"best_params": best_p, "metrics": m_opt},
        }
        for var_name, fset_name, p_json, met in [
            ("default", "passport_only", "{}", m_pass),
            ("default", "with_field_features", "{}", m_def),
            ("optuna_calibrated", "with_field_features", json.dumps(best_p, ensure_ascii=False), m_opt),
        ]:
            selection_rows.append({
                "split_role": "validation_selection_2024_01_01",
                "algorithm": algo,
                "variant": var_name,
                "feature_set": fset_name,
                "selected_as_winner": False,
                "best_params_json": p_json,
                **{k: v for k, v in met.items() if k != "roc_auc_ci95"},
            })

    best_algo = max(
        selection_candidates.keys(),
        key=lambda a: (
            selection_candidates[a]["with_field_optuna"]["metrics"]["pr_auc"]
            + selection_candidates[a]["with_field_optuna"]["metrics"]["roc_auc"]
        ),
    )
    locked_params = dict(selection_candidates[best_algo]["with_field_optuna"]["best_params"])
    for row in selection_rows:
        if row["algorithm"] == best_algo and row["variant"] == "optuna_calibrated":
            row["selected_as_winner"] = True

    sel_csv = PROCESSED_DIR / "predict_model_selection_val_2024.csv"
    pd.DataFrame(selection_rows).to_csv(sel_csv, index=False)

    # 3. Этап B: дообучение замороженного победителя v2 на train_final (<= 2024-01-01) и однократная проверка на Holdout 2025
    best_v2_model, v2_holdout_prob, holdout_v2_metrics = _fit_and_eval_calibrated(
        best_algo, FIELD_ENRICHED_FEATURES, train_final, holdout_2025, params=locked_params, with_ci=True
    )
    p_v2 = MODELS_DIR / "predict_v2_2024_closed_loop.joblib"
    joblib.dump({
        "model": best_v2_model,
        "features": FIELD_ENRICHED_FEATURES,
        "version": "predict_v2_2024_closed_loop",
        "algorithm": best_algo,
        "locked_params": locked_params,
    }, p_v2)

    y_hold_12 = holdout_2025["target_12m"].astype(int).to_numpy()
    y_hold_3 = holdout_2025["target_3m"].astype(int).to_numpy()
    seg_hold = holdout_2025["segment_id"].to_numpy()

    # Константный климатологический прогноз (ориентир для Brier Score)
    train_base_rate = float(train_final["target_12m"].astype(int).mean())
    const_probs = np.full(len(holdout_2025), train_base_rate, dtype=np.float64)
    holdout_const_metrics = evaluate_ranking_and_calibration(y_hold_12, const_probs)

    # Физическая эвристика ГОСТ 32388
    heur_probs = np.array([compute_physics_heuristic_prob(r)[1] for _, r in holdout_2025.iterrows()], dtype=np.float64)
    holdout_heur_metrics = evaluate_ranking_and_calibration(y_hold_12, heur_probs)

    # Baseline v1 (LogReg) на слепом Holdout 2025 + также честный LogReg на том же train_final для чистой проверки H1
    v1_holdout_prob = m_v1.predict_proba(holdout_2025[FIELD_ENRICHED_FEATURES].to_numpy(dtype=np.float64))[:, 1]
    holdout_v1_metrics: dict[str, Any] = evaluate_ranking_and_calibration(y_hold_12, v1_holdout_prob)
    holdout_v1_metrics["roc_auc_ci95"] = list(group_bootstrap_roc_ci(y_hold_12, v1_holdout_prob, seg_hold, n_boot=200))

    _, lr_same_prob, holdout_lr_same_metrics = _fit_and_eval_calibrated(
        "logreg", FIELD_ENRICHED_FEATURES, train_final, holdout_2025, with_ci=True
    )
    paired_h1_test = paired_group_bootstrap_auc_diff(y_hold_12, lr_same_prob, v2_holdout_prob, seg_hold, n_boot=300)

    # Абляция синтетики: модель v2 без признака has_field_inspection и days_since_inspection
    feats_no_insp_flag = [c for c in FIELD_ENRICHED_FEATURES if c not in ("has_field_inspection", "days_since_inspection")]
    _, _, ablation_no_insp_flag_metrics = _fit_and_eval_calibrated(
        best_algo, feats_no_insp_flag, train_final, holdout_2025, params=locked_params
    )

    # 4. Двухветвевая PyTorch DualBranchLSTM на реальных 4-шаговых исторических рядах + Platt-калибровка на val_selection
    torch.manual_seed(42)
    tr_seq_s = build_historical_sequences(train_sel, feat_df)
    va_seq_s = build_historical_sequences(val_selection, feat_df)
    te_seq = build_historical_sequences(holdout_2025, feat_df)

    scaler = StandardScaler()
    tr_stat_s = scaler.fit_transform(train_sel[FIELD_ENRICHED_FEATURES].fillna(0.0).to_numpy(dtype=np.float32))
    va_stat_s = scaler.transform(val_selection[FIELD_ENRICHED_FEATURES].fillna(0.0).to_numpy(dtype=np.float32))
    te_stat = scaler.transform(holdout_2025[FIELD_ENRICHED_FEATURES].fillna(0.0).to_numpy(dtype=np.float32))

    y_tr_3 = train_sel["target_3m"].fillna(0).to_numpy(dtype=np.float32)
    y_tr_12 = train_sel["target_12m"].fillna(0).to_numpy(dtype=np.float32)
    y_tr_mat = np.stack([y_tr_3, y_tr_12], axis=1)

    lstm_net = DualBranchLSTM(static_feat_dim=len(FIELD_ENRICHED_FEATURES), hidden_dim=32)
    opt = torch.optim.Adam(lstm_net.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    x_s_t = torch.from_numpy(tr_seq_s)
    x_st_t = torch.from_numpy(tr_stat_s.astype(np.float32))
    y_t = torch.from_numpy(y_tr_mat)

    lstm_net.train()
    for _ in range(45):
        opt.zero_grad()
        out = lstm_net(x_s_t, x_st_t)
        loss = loss_fn(out, y_t)
        loss.backward()
        opt.step()

    lstm_net.eval()
    with torch.no_grad():
        va_logits = lstm_net(torch.from_numpy(va_seq_s), torch.from_numpy(va_stat_s.astype(np.float32))).numpy()
        te_logits = lstm_net(torch.from_numpy(te_seq), torch.from_numpy(te_stat.astype(np.float32))).numpy()

    # Калибровка Платта для обоих выходов LSTM строго на Validation 2024-01-01 (без контакта с Holdout 2025!)
    cal_3m = LogisticRegression().fit(va_logits[:, [0]], val_selection["target_3m"].astype(int).to_numpy())
    cal_12m = LogisticRegression().fit(va_logits[:, [1]], val_selection["target_12m"].astype(int).to_numpy())

    probs_3m = cal_3m.predict_proba(te_logits[:, [0]])[:, 1]
    probs_12m = cal_12m.predict_proba(te_logits[:, [1]])[:, 1]

    lstm_3m = evaluate_ranking_and_calibration(y_hold_3, probs_3m)
    lstm_12m = evaluate_ranking_and_calibration(y_hold_12, probs_12m)
    p_lstm = MODELS_DIR / "predict_lstm_v2.pt"
    torch.save({
        "state_dict": lstm_net.state_dict(),
        "scaler": scaler,
        "cal_3m": cal_3m,
        "cal_12m": cal_12m,
        "features": FIELD_ENRICHED_FEATURES,
    }, p_lstm)

    holdout_rows = [
        {"split_role": "blind_holdout_2025", "model_name": "constant_climatology", "horizon": "12m", **holdout_const_metrics},
        {"split_role": "blind_holdout_2025", "model_name": "gost_physics_heuristic", "horizon": "12m", **holdout_heur_metrics},
        {"split_role": "blind_holdout_2025", "model_name": "predict_v1_2023 (logreg_calibrated)", "horizon": "12m", **{k: v for k, v in holdout_v1_metrics.items() if k != "roc_auc_ci95"}},
        {"split_role": "blind_holdout_2025", "model_name": "logreg_retrained_2024 (calibrated)", "horizon": "12m", **{k: v for k, v in holdout_lr_same_metrics.items() if k != "roc_auc_ci95"}},
        {"split_role": "blind_holdout_2025", "model_name": f"predict_v2_2024_closed_loop ({best_algo}_optuna_calibrated)", "horizon": "12m", **{k: v for k, v in holdout_v2_metrics.items() if k != "roc_auc_ci95"}},
        {"split_role": "blind_holdout_2025", "model_name": "predict_lstm_v2 (DualBranchLSTM_calibrated)", "horizon": "3m", **lstm_3m},
        {"split_role": "blind_holdout_2025", "model_name": "predict_lstm_v2 (DualBranchLSTM_calibrated)", "horizon": "12m", **lstm_12m},
    ]
    holdout_csv = PROCESSED_DIR / "predict_final_holdout_2025.csv"
    pd.DataFrame(holdout_rows).to_csv(holdout_csv, index=False)

    is_pg = (engine.dialect.name == "postgresql")
    now_dt = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    reg_df = pd.DataFrame([
        {
            "model_version": "predict_v1_2023",
            "module": "Predict",
            "algorithm": "logreg_calibrated",
            "trained_at": now_dt if is_pg else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "train_cutoff_date": dt.date(2023, 1, 1) if is_pg else "2023-01-01",
            "metrics_json": json.dumps(holdout_v1_metrics),
            "artifact_path": str(p_v1),
            "is_active": True,
        },
        {
            "model_version": "predict_v2_2024_closed_loop",
            "module": "Predict",
            "algorithm": f"{best_algo}_optuna_calibrated",
            "trained_at": now_dt if is_pg else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "train_cutoff_date": dt.date(2024, 1, 1) if is_pg else "2024-01-01",
            "metrics_json": json.dumps(holdout_v2_metrics),
            "artifact_path": str(p_v2),
            "is_active": False,
        },
        {
            "model_version": "predict_lstm_v2",
            "module": "Predict",
            "algorithm": "DualBranchLSTM_calibrated",
            "trained_at": now_dt if is_pg else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "train_cutoff_date": dt.date(2024, 1, 1) if is_pg else "2024-01-01",
            "metrics_json": json.dumps({"3m": lstm_3m, "12m": lstm_12m}),
            "artifact_path": str(p_lstm),
            "is_active": False,
        },
    ])
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM model_registry"))
    reg_df.to_sql("model_registry", engine, if_exists="append", index=False)

    return {
        "predict_v1_2023": {
            "artifact": p_v1.name,
            "sha256": _sha256_file(p_v1),
            "val_2023_metrics": val_v1_metrics,
            "holdout_2025_metrics": holdout_v1_metrics,
        },
        "predict_v2_best": {
            "artifact": p_v2.name,
            "sha256": _sha256_file(p_v2),
            "algorithm": best_algo,
            "locked_params": locked_params,
            "paired_test_vs_logreg_2024": paired_h1_test,
            "ablation_without_inspection_flag": ablation_no_insp_flag_metrics,
        },
        "validation_selection_2024_01_01": {
            "candidates": selection_candidates,
            "winner_algorithm": best_algo,
        },
        "final_holdout_2024_12_31_outcomes_2025": {
            "constant_climatology": holdout_const_metrics,
            "gost_physics_heuristic": holdout_heur_metrics,
            "predict_v1_2023": holdout_v1_metrics,
            "logreg_retrained_2024": holdout_lr_same_metrics,
            "predict_v2_2024_closed_loop": holdout_v2_metrics,
            "predict_lstm_v2": {"artifact": p_lstm.name, "3m": lstm_3m, "12m": lstm_12m},
        },
    }


def train_all_models() -> dict[str, Any]:
    """Полный цикл ETL + обучения и кросс-валидации всех моделей платформы."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    etl_summary = run_full_etl()
    engine = get_db_engine()
    manifest = pd.read_csv(SAMPLES_DIR / "wav_manifest.csv")

    qa_info = train_qa_gatekeeper(manifest)
    ac_info = train_acoustic_1d_and_2d(manifest)
    diag_info = train_diagnose_regressor(manifest)
    pred_info = train_predict_models(engine)

    registry = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "python_version": sys.version.split()[0],
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "etl_summary": etl_summary,
        "models": {
            "qa_gatekeeper": qa_info,
            **ac_info,
            "diagnose_reg": diag_info,
            "predict": pred_info,
        },
    }
    reg_path = MODELS_DIR / "model_registry.json"
    reg_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return registry


if __name__ == "__main__":
    res = train_all_models()
    print("=== ALL MODELS TRAINED & VALIDATED ===")
    print(json.dumps(res["models"], ensure_ascii=False, indent=2))
