"""
Инженерно-механические расчёты модуля Diagnose (в соответствии с ГОСТ 32388-2013 и СП 124.13330.2012):
1. Гидроупругая скорость волны давления в трубе по формуле Кортевега–Жуковского c_K(D, h, E, T).
2. Расчётная отбраковочная толщина стенки под внутренним давлением по ГОСТ 32388-2013.
3. Кольцевые мембранные напряжения растяжения стенки и остаточный ресурс (RUL).
4. Спектральные признаки дисперсионных изгибных мод (200–5 000 Гц) и деградация режимов УЗТ/WAV.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal

MATERIAL_MECHANICS = {
    "steel": {"youngs_pa": 206e9, "allowable_stress_mpa": 145.0, "c_default": 1280.0},
    "galvanized_steel": {"youngs_pa": 200e9, "allowable_stress_mpa": 140.0, "c_default": 1265.0},
    "cast_iron": {"youngs_pa": 170e9, "allowable_stress_mpa": 95.0, "c_default": 1130.0},
    "hdpe": {"youngs_pa": 1.25e9, "allowable_stress_mpa": 22.0, "c_default": 420.0},
    "unknown": {"youngs_pa": 206e9, "allowable_stress_mpa": 145.0, "c_default": 1280.0},
}


def compute_korteweg_speed(
    diameter_mm: float,
    thickness_mm: float,
    material: str = "steel",
    water_temp_c: float = 75.0,
) -> float:
    """
    Формула Кортевега–Жуковского для гидроупругой скорости волны давления в трубопроводе:
        c_K = c_0(T) / sqrt(1 + (K_w(T) / E_pipe) * (D / h))
    """
    mat = MATERIAL_MECHANICS.get(material, MATERIAL_MECHANICS["steel"])
    e_pipe = mat["youngs_pa"]

    t_clamped = float(np.clip(water_temp_c, 5.0, 115.0))
    c0 = 1403.0 + 4.9 * t_clamped - 0.048 * (t_clamped ** 2) + 0.00013 * (t_clamped ** 3)
    rho_w = 1000.0 - 0.004 * ((t_clamped - 4.0) ** 2)
    k_water = rho_w * (c0 ** 2)

    ratio = max(2.0, float(diameter_mm) / max(0.8, float(thickness_mm)))
    c_k = c0 / math.sqrt(1.0 + (k_water / e_pipe) * ratio)
    return round(float(c_k), 2)


def compute_gost_critical_thickness(
    pressure_mpa: float,
    diameter_mm: float,
    material: str = "steel",
    weld_strength_factor: float = 0.90,
    corrosion_allowance_mm: float = 1.5,
) -> float:
    """
    Расчёт минимальной отбраковочной толщины стенки трубы под внутренним давлением (ГОСТ 32388-2013):
        h_crit = (P * D) / (2 * [sigma] * phi + P) + c_корр
    """
    allow_sigma = MATERIAL_MECHANICS.get(material, MATERIAL_MECHANICS["steel"])["allowable_stress_mpa"]
    p = float(pressure_mpa)
    d = float(diameter_mm)
    h_crit = (p * d) / (2.0 * allow_sigma * weld_strength_factor + p) + corrosion_allowance_mm
    return round(float(h_crit), 3)


def compute_hoop_stress_mpa(pressure_mpa: float, diameter_mm: float, thickness_mm: float) -> float:
    """Вычисляет действующее кольцевое напряжение в стенке sigma = (P * D) / (2 * h)."""
    return round(float(pressure_mpa) * float(diameter_mm) / (2.0 * max(1.0, float(thickness_mm))), 2)


def compute_remaining_useful_life_months(
    min_thickness_mm: float,
    critical_thickness_mm: float,
    insulation_type: str = "mineral_wool",
    pipe_age_years: float = 20.0,
) -> float:
    """Оценка остаточного ресурса (RUL в месяцах) с учётом типа теплогидроизоляции (СП 124.13330)."""
    k_insul_map = {
        "ppu_foam": 0.75,
        "polymer_concrete": 1.05,
        "mineral_wool": 1.55,
        "unknown": 1.35,
    }
    v_base = 0.17
    k_ins = k_insul_map.get(insulation_type, 1.35)
    k_age = 1.25 if pipe_age_years > 18.0 else 1.0
    v_corr = v_base * k_ins * k_age
    margin_mm = max(0.0, float(min_thickness_mm) - float(critical_thickness_mm))
    return round(float((margin_mm / v_corr) * 12.0), 1)


def extract_flexural_band_features(audio: np.ndarray, sr: int) -> np.ndarray:
    """Извлекает 6 спектральных признаков полосы изгибных волн стенки (200–4 500 Гц)."""
    x = np.asarray(audio, dtype=np.float64)
    ch = x[:, 0] if x.ndim == 2 else x
    f_hi = min(4500.0, sr * 0.48)
    f_lo = 200.0

    nperseg = min(1024, max(128, len(ch) // 4))
    freqs, psd = signal.welch(ch, fs=sr, nperseg=nperseg)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    freqs_b = freqs[band]
    psd_b = np.maximum(psd[band], 1e-18)

    total = float(np.sum(psd_b))
    peak_freq = float(freqs_b[int(np.argmax(psd_b))])
    centroid = float(np.sum(freqs_b * psd_b) / total)
    low_e = float(np.sum(psd_b[freqs_b <= 1000.0]) / total)
    mid_e = float(np.sum(psd_b[(freqs_b > 1000.0) & (freqs_b <= 2200.0)]) / total)
    high_e = float(np.sum(psd_b[freqs_b > 2200.0]) / total)
    psd_std = float(np.std(np.log10(psd_b)))

    return np.array([peak_freq, centroid, low_e, mid_e, high_e, psd_std], dtype=np.float64)


def run_diagnose_assessment(
    pipe_diameter_mm: float,
    nominal_thickness_mm: float,
    pressure_mpa: float,
    material: str = "steel",
    insulation_type: str = "mineral_wool",
    pipe_age_years: float = 20.0,
    ut_a_mm: float | None = None,
    ut_b_mm: float | None = None,
    audio: np.ndarray | None = None,
    sr: int = 16000,
    reg_bundle: dict[str, Any] | None = None,
    coherence_mean: float = 0.0,
) -> dict[str, Any]:
    """
    Выполняет комплексную диагностику стенки участка:
    - режим STEREO_FULL / INTEGRAL_ONLY / ONLY_UT;
    - оценка остаточной толщины по акустическому спектру и калибровка по контактному УЗТ (2–5 МГц);
    - расчёт отбраковочной толщины ГОСТ 32388-2013 и RUL.
    """
    warnings: list[str] = []
    if audio is None:
        mode = "ONLY_UT"
    elif audio.ndim == 1 or audio.shape[1] == 1:
        mode = "INTEGRAL_ONLY"
        warnings.append(
            "Загружен одноканальный сигнал: локализация по длине отключена, выполнена интегральная оценка износа."
        )
    else:
        mode = "STEREO_FULL"

    anchors = [v for v in (ut_a_mm, ut_b_mm) if v is not None and v > 0]
    h_ref = float(np.mean(anchors)) if anchors else float(nominal_thickness_mm) * 0.85

    ai_est_mm: float | None = None
    if audio is not None and reg_bundle is not None:
        band_feats = extract_flexural_band_features(audio, sr)
        if anchors and "model_with_ut" in reg_bundle:
            x_in = np.concatenate([band_feats, [nominal_thickness_mm, h_ref]]).reshape(1, -1)
            pred_ratio = float(np.clip(reg_bundle["model_with_ut"].predict(x_in)[0], 0.30, 1.0))
        elif "model_acoustic_only" in reg_bundle:
            x_in = np.concatenate([band_feats, [nominal_thickness_mm]]).reshape(1, -1)
            pred_ratio = float(np.clip(reg_bundle["model_acoustic_only"].predict(x_in)[0], 0.30, 1.0))
        else:
            pred_ratio = 0.80
        ai_est_mm = round(nominal_thickness_mm * pred_ratio, 2)

    if anchors and ai_est_mm is not None:
        min_thickness_mm = round(min(min(anchors), ai_est_mm), 2)
    elif anchors:
        min_thickness_mm = round(min(anchors), 2)
    elif ai_est_mm is not None:
        min_thickness_mm = ai_est_mm
    else:
        min_thickness_mm = round(nominal_thickness_mm * 0.85, 2)

    h_crit = compute_gost_critical_thickness(pressure_mpa, pipe_diameter_mm, material=material)
    hoop_mpa = compute_hoop_stress_mpa(pressure_mpa, pipe_diameter_mm, min_thickness_mm)
    rul_months = compute_remaining_useful_life_months(
        min_thickness_mm, h_crit, insulation_type=insulation_type, pipe_age_years=pipe_age_years
    )

    conf_loc = round(float(np.clip(0.35 + 0.65 * coherence_mean, 0.0, 1.0)), 2) if mode == "STEREO_FULL" else 0.0
    conf_thk = round(0.88 if anchors else 0.62, 2)
    conf_prof = round(min(conf_loc if mode == "STEREO_FULL" else 0.45, conf_thk), 2)

    return {
        "mode": mode,
        "warnings": warnings,
        "ut_method": "Контактная ультразвуковая толщинометрия (2–5 МГц, опорные точки в шурфах/камерах)",
        "flexural_band": "Дисперсионные изгибные волны стенки (200–4 500 Гц)",
        "ut_anchors_mm": {"ut_a": ut_a_mm, "ut_b": ut_b_mm},
        "ai_estimated_thickness_mm": ai_est_mm,
        "min_thickness_mm": min_thickness_mm,
        "nominal_thickness_mm": round(float(nominal_thickness_mm), 2),
        "critical_thickness_gost_mm": h_crit,
        "hoop_stress_mpa": hoop_mpa,
        "estimated_rul_months": rul_months,
        "korteweg_speed_mps": compute_korteweg_speed(pipe_diameter_mm, h_ref, material=material),
        "confidence": {"location": conf_loc, "thickness": conf_thk, "profile": conf_prof},
    }
