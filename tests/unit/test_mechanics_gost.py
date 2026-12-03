"""Модульные тесты механики ГОСТ 32388-2013, скорости Кортевега–Жуковского и режимов Diagnose."""

from __future__ import annotations

import numpy as np

from src.models.diagnose_mechanics import (
    compute_gost_critical_thickness,
    compute_hoop_stress_mpa,
    compute_korteweg_speed,
    compute_remaining_useful_life_months,
    extract_flexural_band_features,
    run_diagnose_assessment,
)
from src.models.predict_tabular import (
    evaluate_ranking_and_calibration,
    group_bootstrap_roc_ci,
    make_calibrated_tabular_model,
    paired_group_bootstrap_auc_diff,
)


def test_korteweg_speed_material_hierarchy():
    c_steel = compute_korteweg_speed(250.0, 7.0, material="steel", water_temp_c=80.0)
    c_cast = compute_korteweg_speed(250.0, 7.0, material="cast_iron", water_temp_c=80.0)
    c_hdpe = compute_korteweg_speed(250.0, 22.7, material="hdpe", water_temp_c=25.0)  # ПНД SDR 11
    assert c_steel > c_cast > c_hdpe
    assert 1150.0 <= c_steel <= 1450.0
    assert 250.0 <= c_hdpe <= 550.0


def test_ranking_calibration_and_bootstrap_metrics():
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(240, 4))
    logits = 1.6 * X[:, 0] - 1.1 * X[:, 1] - 1.5
    y = (rng.random(240) < (1.0 / (1.0 + np.exp(-logits)))).astype(int)
    groups = np.array([f"G{i % 20}" for i in range(240)])

    mdl_lr = make_calibrated_tabular_model("logreg", params={"C": 1.0})
    mdl_rf = make_calibrated_tabular_model("rf", params={"n_estimators": 40, "max_depth": 4})
    mdl_lr.fit(X[:160], y[:160])
    mdl_rf.fit(X[:160], y[:160])

    p_lr = mdl_lr.predict_proba(X[160:])[:, 1]
    p_rf = mdl_rf.predict_proba(X[160:])[:, 1]
    m = evaluate_ranking_and_calibration(y[160:], p_lr)
    assert m["roc_auc"] > 0.65 and m["brier_skill_score"] > -0.2
    ci_lo, ci_hi = group_bootstrap_roc_ci(y[160:], p_lr, groups[160:], n_boot=40)
    assert ci_lo <= m["roc_auc"] <= ci_hi
    diff = paired_group_bootstrap_auc_diff(y[160:], p_lr, p_rf, groups[160:], n_boot=40)
    assert "p_value_one_sided" in diff

    t = np.linspace(0, 1.0, 16000, endpoint=False)
    feats = extract_flexural_band_features(np.sin(2 * np.pi * 800 * t), 16000)
    assert feats.shape == (6,)


def test_gost_32388_critical_thickness_and_rul():
    h_low_p = compute_gost_critical_thickness(0.8, 250.0, material="steel")
    h_high_p = compute_gost_critical_thickness(1.6, 250.0, material="steel")
    assert h_high_p > h_low_p > 1.5

    sigma = compute_hoop_stress_mpa(1.25, 250.0, 4.0)
    assert sigma > 30.0

    rul_ppu = compute_remaining_useful_life_months(5.0, h_low_p, insulation_type="ppu_foam", pipe_age_years=15.0)
    rul_mw = compute_remaining_useful_life_months(5.0, h_low_p, insulation_type="mineral_wool", pipe_age_years=25.0)
    assert rul_ppu > rul_mw > 0.0


def test_diagnose_mode_degradation_stereo_mono_ut_only():
    sr = 16000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    sig = 0.2 * np.sin(2 * np.pi * 650.0 * t)
    stereo = np.column_stack([sig, sig])
    mono = sig.reshape(-1, 1)

    r_stereo = run_diagnose_assessment(250.0, 7.0, 1.25, audio=stereo, sr=sr, ut_a_mm=4.2, ut_b_mm=4.5, coherence_mean=0.8)
    assert r_stereo["mode"] == "STEREO_FULL"
    assert r_stereo["confidence"]["location"] > 0.5

    r_mono = run_diagnose_assessment(250.0, 7.0, 1.25, audio=mono, sr=sr, ut_a_mm=4.2)
    assert r_mono["mode"] == "INTEGRAL_ONLY"
    assert len(r_mono["warnings"]) == 1

    r_ut = run_diagnose_assessment(250.0, 7.0, 1.25, audio=None, ut_a_mm=4.1, ut_b_mm=4.4)
    assert r_ut["mode"] == "ONLY_UT"
    assert r_ut["min_thickness_mm"] == 4.1
