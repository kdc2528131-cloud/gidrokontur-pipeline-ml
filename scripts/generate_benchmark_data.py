"""
Генератор учебного физико-инженерного бенчмарка «ГидроКонтур-МЛ» (2019–2025).
Формирует:
1. HTML-снэпшот регионального метеоархива по 6 гидрогеологическим зонам (для WebScraping);
2. Табличный корпус (6 000 уникальных участков + контролируемые пропуски, дубликаты и выбросы
   в сыром слое для демонстрации очистки данных Блока 2.1), историю отказов, ремонтов и
   планово-регламентных обследований УЗТ/акустики без целевой утечки;
3. Акустический корпус из 160 WAV-записей (16 кГц, 1.5 с, 40 независимых групп) на основе
   гидроупругой скорости Кортевега–Жуковского, дисперсионного затухания и моделей брака АЦП.
"""

from __future__ import annotations

import math
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import signal

from src.config import SAMPLES_DIR, WAV_SAMPLES_DIR
from src.data.weather_scraper import CLIMATE_ZONES, parse_meteo_html

DEMO_SYS_ID = "GK-SYS-001417"


def _korteweg_speed_ref(diameter_mm: float, thickness_mm: float, material: str, temp_c: float = 75.0) -> float:
    e_map = {"steel": 206e9, "galvanized_steel": 200e9, "cast_iron": 170e9, "hdpe": 1.25e9}
    e_pa = e_map.get(material, 206e9)
    t = float(np.clip(temp_c, 5.0, 115.0))
    c0 = 1403.0 + 4.9 * t - 0.048 * (t ** 2) + 0.00013 * (t ** 3)
    rho = 1000.0 - 0.004 * ((t - 4.0) ** 2)
    k_w = rho * (c0 ** 2)
    ratio = max(2.0, diameter_mm / max(0.8, thickness_mm))
    return float(c0 / math.sqrt(1.0 + (k_w / e_pa) * ratio))


def _gost_critical_thickness(pressure_mpa: float, diameter_mm: float, material: str) -> float:
    allow_stress = {"steel": 145.0, "galvanized_steel": 140.0, "cast_iron": 95.0, "hdpe": 22.0}.get(material, 145.0)
    phi = 0.90
    return float((pressure_mpa * diameter_mm) / (2.0 * allow_stress * phi + pressure_mpa) + 1.5)


def generate_meteo_html_and_csv(samples_dir: Path) -> pd.DataFrame:
    """Генерирует реалистичный HTML-документ метеоархива (2019-01 .. 2025-12) по 6 зонам."""
    rng = np.random.default_rng(202601)
    months = pd.date_range("2019-01-01", "2025-12-01", freq="MS")
    base_temp_by_m = {1: -11.5, 2: -9.8, 3: -3.2, 4: 5.6, 5: 13.8, 6: 18.2, 7: 20.4, 8: 18.5, 9: 12.1, 10: 4.8, 11: -2.6, 12: -8.9}
    base_cycles_by_m = {1: 2, 2: 3, 3: 7, 4: 4, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 3, 11: 7, 12: 3}
    base_frost_by_m = {1: 112.0, 2: 128.0, 3: 118.0, 4: 48.0, 5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0, 9: 0.0, 10: 12.0, 11: 42.0, 12: 84.0}

    tr_lines = []
    for dt_m in months:
        ym = dt_m.strftime("%Y-%m")
        m = int(dt_m.month)
        yr_shift = float(rng.normal(0.0, 1.1))
        for zone, zcfg in CLIMATE_ZONES.items():
            t_mean = round(base_temp_by_m[m] + zcfg["temp_offset"] + yr_shift + float(rng.normal(0.0, 0.45)), 2)
            cyc = int(max(0, round(base_cycles_by_m[m] * zcfg["freeze_mult"] + float(rng.normal(0.0, 0.8)))))
            frost = round(max(0.0, base_frost_by_m[m] * zcfg["frost_mult"] + (0.0 if base_frost_by_m[m] == 0 else float(rng.normal(0.0, 5.5)))), 1)
            tr_lines.append(
                f"      <tr><td>{ym}</td><td>{zone}</td><td>{t_mean}</td><td>{cyc}</td><td>{frost}</td></tr>"
            )

    html_doc = (
        "<!DOCTYPE html>\n<html lang=\"ru\">\n<head><meta charset=\"utf-8\">"
        "<title>Региональный метеоархив переходов через 0 °C и промерзания грунта (2019–2025)</title></head>\n"
        "<body>\n  <h1>Сводная ведомость гидрометеорологических наблюдений по зонам теплосети</h1>\n"
        "  <table id=\"meteo-archive-table\">\n"
        "    <thead><tr><th>Период</th><th>Гидрогеологическая зона</th><th>Т_ср, °C</th>"
        "<th>Переходы 0 °C</th><th>Промерзание грунта, см</th></tr></thead>\n"
        "    <tbody>\n" + "\n".join(tr_lines) + "\n    </tbody>\n  </table>\n</body>\n</html>\n"
    )
    html_path = samples_dir / "meteo_archive_snapshot.html"
    html_path.write_text(html_doc, encoding="utf-8")
    df_clim = parse_meteo_html(html_doc, source_tag="web_scraper_snapshot")
    df_clim.to_csv(samples_dir / "climate_scraped.csv", index=False)
    return df_clim


def generate_tabular_benchmark(samples_dir: Path, df_clim: pd.DataFrame) -> dict[str, int]:
    """Генерирует нелинейный физически согласованный табличный бенчмарк (6 000 труб, 2019–2025)."""
    rng = np.random.default_rng(202602)
    n_pipes = 6000
    n_segments = 300
    zone_names = list(CLIMATE_ZONES.keys())
    seg_zones = {f"SEG-{i:04d}": zone_names[i % len(zone_names)] for i in range(1, n_segments + 1)}

    diam_choices = np.array([80.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0, 500.0])
    diam_probs = np.array([0.14, 0.18, 0.20, 0.18, 0.13, 0.09, 0.05, 0.03])
    nom_thk_map = {80.0: 4.0, 100.0: 4.5, 150.0: 5.5, 200.0: 6.0, 250.0: 7.0, 300.0: 8.0, 400.0: 9.0, 500.0: 10.0}

    materials = np.array(["steel", "galvanized_steel", "cast_iron", "hdpe"])
    mat_probs = np.array([0.68, 0.12, 0.11, 0.09])

    pipe_rows = []
    true_corr_rate = np.zeros(n_pipes, dtype=np.float64)
    init_years = np.zeros(n_pipes, dtype=int)
    nom_thks = np.zeros(n_pipes, dtype=np.float64)
    crit_thks = np.zeros(n_pipes, dtype=np.float64)
    pressures = np.zeros(n_pipes, dtype=np.float64)
    diams = np.zeros(n_pipes, dtype=np.float64)
    is_wet_mw = np.zeros(n_pipes, dtype=int)
    is_chan = np.zeros(n_pipes, dtype=int)
    pipe_zones: list[str] = []
    sys_ids: list[str] = []
    seg_ids: list[str] = []

    for idx in range(n_pipes):
        sid = f"GK-SYS-{idx + 1:06d}"
        seg_id = f"SEG-{(idx % n_segments) + 1:04d}"
        czone = seg_zones[seg_id]
        mat = str(rng.choice(materials, p=mat_probs))
        diam = float(rng.choice(diam_choices, p=diam_probs))
        year = int(rng.integers(1968, 2023))
        length_m = round(float(rng.gamma(shape=3.2, scale=24.0) + 12.0), 2)
        if mat == "hdpe":
            laying = "trenchless"
            insul = "ppu_foam"
            press = round(float(rng.uniform(0.55, 0.95)), 2)
        else:
            laying = str(rng.choice(["channel", "channelless", "aboveground"], p=[0.58, 0.30, 0.12]))
            insul = str(rng.choice(["mineral_wool", "ppu_foam", "polymer_concrete"], p=[0.52, 0.36, 0.12]))
            press = round(float(rng.uniform(0.85, 1.55)), 2)
        nthk = nom_thk_map[diam]

        # Эталонный демонстрационный участок GK-SYS-001417
        if sid == DEMO_SYS_ID:
            czone = "ZONE_NORTH_LOWLAND"
            seg_zones[seg_id] = czone
            mat = "steel"
            diam = 250.0
            nthk = 7.0
            year = 1998
            length_m = 92.81
            laying = "channel"
            insul = "mineral_wool"
            press = 1.25

        sys_ids.append(sid)
        seg_ids.append(seg_id)
        pipe_zones.append(czone)
        init_years[idx] = year
        nom_thks[idx] = nthk
        diams[idx] = diam
        pressures[idx] = press
        crit_thks[idx] = _gost_critical_thickness(press, diam, mat)
        is_wet_mw[idx] = 1 if insul == "mineral_wool" else 0
        is_chan[idx] = 1 if laying == "channel" else 0

        # Базовая физическая скорость коррозии (мм/год) с нелинейным вкладом влажной минваты в канале
        zone_mult = CLIMATE_ZONES[czone]["freeze_mult"]
        base_v = 0.025 if mat == "hdpe" else (0.105 if mat == "galvanized_steel" else 0.135)
        if insul == "mineral_wool" and laying == "channel":
            base_v *= 1.48 * zone_mult
        elif insul == "ppu_foam":
            base_v *= 0.68
        true_corr_rate[idx] = base_v * float(rng.lognormal(mean=0.0, sigma=0.18))

        pipe_rows.append({
            "element_id": sid,
            "segment_id": seg_id,
            "climate_zone": czone,
            "route_length_m": length_m,
            "supply_diameter_mm": diam,
            "return_diameter_mm": diam,
            "construction_year": float(year),
            "pipe_count": 2.0,
            "material": mat,
            "laying_method": laying,
            "insulation_type": insul,
            "nominal_thickness_mm": nthk,
            "operating_pressure_mpa": press,
            "data_origin": "benchmark",
        })

    # Годовые циклы замерзания по зонам
    clim_tmp = df_clim.copy()
    clim_tmp["year"] = clim_tmp["year_month"].str.slice(0, 4).astype(int)
    zone_yr_cycles = clim_tmp.groupby(["year", "climate_zone"])["freeze_thaw_cycles"].sum().to_dict()

    # Пошаговая физическая симуляция деградации, плановых инспекций, отказов и ремонтов по годам 2019..2025
    cur_thk = np.zeros(n_pipes, dtype=np.float64)
    for i in range(n_pipes):
        age_2019 = max(0, 2019 - init_years[i])
        cur_thk[i] = max(crit_thks[i] * 0.92, nom_thks[i] - true_corr_rate[i] * age_2019 * float(rng.uniform(0.55, 0.85)))
    demo_idx = sys_ids.index(DEMO_SYS_ID)
    cur_thk[demo_idx] = 4.55

    events_rows = []
    repairs_rows = []
    insp_rows = []
    clamp_cnt = np.zeros(n_pipes, dtype=int)
    ev_cnt = np.zeros(n_pipes, dtype=int)

    ev_seq = 1
    rep_seq = 1
    insp_seq = 1

    for yr in range(2019, 2026):
        ages = np.maximum(0.0, yr - init_years)
        z_cyc = np.array([zone_yr_cycles.get((yr, z), 28) for z in pipe_zones], dtype=np.float64)

        # 1. Планово-регламентные обследования в начале года (СТРОГО по возрасту и диаметру, БЕЗ заглядывания в будущий отказ!)
        insp_prob = np.clip(0.015 + 0.025 * (ages > 28) + 0.020 * (diams >= 250.0) + 0.015 * (ev_cnt >= 2), 0.01, 0.09)
        insp_mask = rng.random(n_pipes) < insp_prob
        if yr in (2022,) and demo_idx is not None:
            insp_mask[demo_idx] = True
        if yr in (2024, 2025):
            insp_mask[demo_idx] = False  # На 2024-09-05 инспекция пройдёт вживую в Closed-Loop демо!

        for idx in np.where(insp_mask)[0]:
            m_month = int(rng.integers(2, 9))
            m_day = int(rng.integers(1, 27))
            m_dt = pd.Timestamp(year=yr, month=m_month, day=m_day, hour=int(rng.integers(8, 17)), minute=15)
            r_dt = m_dt + pd.Timedelta(hours=int(rng.integers(1, 18)))
            true_h = float(cur_thk[idx])
            ut_a = round(max(1.8, true_h + float(rng.uniform(0.15, 0.55))), 2)
            ut_b = round(max(1.8, true_h + float(rng.uniform(0.20, 0.65))), 2)
            meas_min = round(max(1.6, true_h + float(rng.normal(0.0, 0.14))), 2)
            margin_rel = (true_h - crit_thks[idx]) / nom_thks[idx]
            active_pinhole = 1 if (margin_rel < 0.03 and rng.random() < 0.38) else 0
            l_conf = round(float(rng.uniform(0.76, 0.98)) if active_pinhole else float(rng.uniform(0.01, 0.18)), 3)
            n_db = round(float(rng.uniform(4.8, 9.2)) if active_pinhole else float(rng.normal(0.8, 0.9)), 2)
            insp_rows.append({
                "inspection_id": f"INSP-{insp_seq:06d}",
                "element_id": sys_ids[idx],
                "measured_at": m_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "recorded_at": r_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "module": str(rng.choice(["Diagnose", "Locate", "Monitor"], p=[0.45, 0.35, 0.20])),
                "ut_a_mm": ut_a,
                "ut_b_mm": ut_b,
                "min_thickness_mm": meas_min,
                "leak_detected": active_pinhole,
                "leak_confidence": l_conf,
                "night_noise_delta_db": max(-1.5, n_db),
                "engineer_status": "leak_pinhole_detected" if active_pinhole else ("wall_thinning" if margin_rel < 0.12 else "normal_verified"),
                "data_origin": "benchmark",
            })
            insp_seq += 1

        # 2. Нелинейная физическая функция интенсивности отказов за год (ГОСТ 32388 + влажная минвата + циклы 0 °C)
        margin_ratio = (cur_thk - crit_thks) / np.maximum(1.0, nom_thks)
        hoop_stress = (pressures * diams) / (2.0 * np.maximum(1.2, cur_thk))

        # Нелинейный порог приближения к отбраковочной толщине + квадратичное взаимодействие минваты/возраста/мороза
        thin_hazard = 2.65 * np.exp(-9.5 * np.maximum(-0.08, margin_ratio))
        wet_channel_inter = 1.35 * is_wet_mw * is_chan * np.maximum(0.0, (ages - 20.0) / 18.0) * (z_cyc / 32.0)
        stress_clamp_inter = 0.55 * np.maximum(0.0, (hoop_stress - 22.0) / 15.0) * (1.0 + 0.65 * clamp_cnt)
        hist_fatigue = 0.38 * np.minimum(3, ev_cnt)
        len_exposure = 0.18 * np.log1p(np.array([r["route_length_m"] for r in pipe_rows]) / 60.0)

        logit = -4.55 + thin_hazard + wet_channel_inter + stress_clamp_inter + hist_fatigue + len_exposure
        prob_fail = 1.0 / (1.0 + np.exp(-np.clip(logit, -8.0, 3.0)))

        failed_mask = rng.random(n_pipes) < prob_fail
        # Зафиксируем понятную историю эталонного участка GK-SYS-001417 (2 прошлых повреждения до 2024 г.)
        if yr in (2021, 2023):
            failed_mask[demo_idx] = True
        elif yr == 2024:
            failed_mask[demo_idx] = False

        for idx in np.where(failed_mask)[0]:
            # Сезонность аварий теплосети (пик в отопительный сезон: январь–март и октябрь–декабрь)
            ev_month = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], p=[0.15, 0.14, 0.12, 0.06, 0.05, 0.03, 0.03, 0.04, 0.06, 0.10, 0.11, 0.11]))
            ev_day = int(rng.integers(1, 28))
            ev_dt = pd.Timestamp(year=yr, month=ev_month, day=ev_day, hour=int(rng.integers(0, 24)), minute=int(rng.integers(0, 60)))
            events_rows.append({
                "event_id": f"EVT-{ev_seq:06d}",
                "element_id": sys_ids[idx],
                "segment_id": seg_ids[idx],
                "event_detected_at": ev_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "event_class": str(rng.choice(["fistula_leak", "weld_rupture", "corrosion_break"], p=[0.58, 0.22, 0.20])),
                "confirmation_status": "confirmed",
                "data_origin": "benchmark",
            })
            ev_seq += 1
            ev_cnt[idx] += 1

            # После части аварий выполняется либо хомутовый ремонт (оставляет утонение), либо капитальная замена патрубка
            if idx != demo_idx and rng.random() < 0.42:
                rep_dt = (ev_dt + pd.Timedelta(days=int(rng.integers(1, 6)))).strftime("%Y-%m-%d")
                if rng.random() < 0.55:
                    rtype = "clamp_repair"
                    clamp_cnt[idx] += 1
                    post_h = round(max(crit_thks[idx] * 1.04, cur_thk[idx] + 0.25), 2)
                    cur_thk[idx] = post_h
                    rlen = round(float(rng.uniform(0.5, 2.5)), 1)
                else:
                    rtype = "segment_replacement"
                    clamp_cnt[idx] = 0
                    post_h = float(nom_thks[idx])
                    cur_thk[idx] = post_h
                    rlen = round(float(rng.uniform(8.0, 28.0)), 1)
                repairs_rows.append({
                    "repair_id": f"REP-{rep_seq:06d}",
                    "element_id": sys_ids[idx],
                    "repair_date": rep_dt,
                    "repair_type": rtype,
                    "replaced_length_m": rlen,
                    "post_repair_thickness_mm": post_h,
                    "data_origin": "benchmark",
                })
                rep_seq += 1

        # Годовой коррозионный износ к следующему году
        cur_thk = np.maximum(1.5, cur_thk - true_corr_rate * float(rng.uniform(0.85, 1.15)))
        if yr < 2024:
            cur_thk[demo_idx] = 3.85

    # 3. Вносим в raw_pipes реалистичные сырые дефекты записи (пропуски, выбросы, дубликаты) для проверки Блока 2.1!
    raw_pipes_df = pd.DataFrame(pipe_rows)
    non_demo_idx = [i for i in range(len(raw_pipes_df)) if raw_pipes_df.at[i, "element_id"] != DEMO_SYS_ID]
    nan_len_idx = rng.choice(non_demo_idx, size=65, replace=False)
    nan_ret_idx = rng.choice(non_demo_idx, size=70, replace=False)
    nan_yr_idx = rng.choice(non_demo_idx, size=45, replace=False)
    outlier_idx = rng.choice(non_demo_idx, size=18, replace=False)
    dup_idx = rng.choice(non_demo_idx, size=24, replace=False)

    raw_pipes_df.loc[nan_len_idx, "route_length_m"] = np.nan
    raw_pipes_df.loc[nan_ret_idx, "return_diameter_mm"] = np.nan
    raw_pipes_df.loc[nan_yr_idx, "construction_year"] = np.nan
    raw_pipes_df.loc[outlier_idx[:9], "route_length_m"] = 9850.0  # явный выброс (ошибка запятой)
    raw_pipes_df.loc[outlier_idx[9:], "construction_year"] = 1890.0  # нереалистичный год постройки
    raw_pipes_df = pd.concat([raw_pipes_df, raw_pipes_df.iloc[dup_idx]], ignore_index=True)

    events_df = pd.DataFrame(events_rows)
    repairs_df = pd.DataFrame(repairs_rows)
    insp_df = pd.DataFrame(insp_rows)

    raw_pipes_df.to_csv(samples_dir / "pipes_raw.csv", index=False)
    events_df.to_csv(samples_dir / "events_raw.csv", index=False)
    repairs_df.to_csv(samples_dir / "repairs_raw.csv", index=False)
    insp_df.to_csv(samples_dir / "field_inspections_raw.csv", index=False)

    return {
        "raw_pipes_rows": len(raw_pipes_df),
        "unique_pipes": n_pipes,
        "events_rows": len(events_df),
        "repairs_rows": len(repairs_df),
        "inspections_rows": len(insp_df),
    }


def _write_clean_pcm16_wav(filepath: Path, audio: np.ndarray, sr: int = 16000) -> None:
    """Сохраняет стандартный RIFF PCM16 WAV без каких-либо проприетарных текстовых маркеров."""
    clipped = np.clip(audio, -1.0, 32767.0 / 32768.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(filepath), "wb") as wf:
        wf.setnchannels(pcm16.shape[1] if pcm16.ndim == 2 else 1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _fractional_delay(sig: np.ndarray, delay_samples: float) -> np.ndarray:
    """Точный сдвиг сигнала на дробное число отсчётов в частотной области (БПФ)."""
    n = len(sig)
    freqs = np.fft.rfftfreq(n)
    phase = np.exp(-2j * np.pi * freqs * delay_samples)
    return np.fft.irfft(np.fft.rfft(sig) * phase, n=n)


def generate_acoustic_wav_corpus(samples_dir: Path, wav_dir: Path) -> int:
    """
    Генерирует сбалансированный корпус из 160 WAV-записей (1.5 с, 16 кГц, 40 независимых групп):
      - 45 normal (класс 0)
      - 45 corrosion_or_interference (класс 1)
      - 45 active_leak с физическим сдвигом ТДОА по скорости Кортевега (класс 2, включая GK-SYS-001417)
      - 25 негативных QA-тестов (клиппинг АЦП, некогерентный шум, тишина, импульсная речь/удар, гармонический спуфинг)
    """
    rng = np.random.default_rng(202603)
    wav_dir.mkdir(parents=True, exist_ok=True)
    for old_f in wav_dir.glob("*.wav"):
        old_f.unlink()

    sr = 16000
    n_samples = 24000  # 1.5 секунды
    t = np.arange(n_samples, dtype=np.float64) / sr
    manifest_rows = []
    mats = ["steel", "cast_iron", "hdpe"]

    def _make_flexural_colored_source(wear_ratio: float, leak_mode: bool, mat: str) -> np.ndarray:
        white = rng.normal(0.0, 1.0, n_samples)
        # Чем сильнее утонение стенки (ниже wear_ratio), тем ниже частота изгибного резонанса в полосе 250..3200 Гц
        f_center = float(np.clip(450.0 + 1950.0 * (wear_ratio ** 1.35) + rng.normal(0.0, 75.0), 320.0, 3100.0))
        if mat == "hdpe":
            f_center *= 0.55
        bw = 550.0 if leak_mode else 280.0
        lo = max(90.0, f_center - bw) / (0.5 * sr)
        hi = min(0.88, (f_center + bw) / (0.5 * sr))
        sos = signal.butter(4, [lo, hi], btype="band", output="sos")
        resonant = signal.sosfilt(sos, white)
        if leak_mode:
            sos_jet = signal.butter(3, [260.0 / (0.5 * sr), (1800.0 if mat == "hdpe" else 3800.0) / (0.5 * sr)], btype="band", output="sos")
            jet = signal.sosfilt(sos_jet, rng.normal(0.0, 1.0, n_samples))
            return 0.65 * jet + 0.45 * resonant
        return resonant

    wav_idx = 1

    # 1. Нормальный фон (45 записей)
    for i in range(45):
        grp = f"GRP_{(i % 32):02d}"
        mat = mats[i % 3]
        diam = float(rng.choice([100.0, 150.0, 200.0, 250.0, 300.0]))
        nthk = {100.0: 4.5, 150.0: 5.5, 200.0: 6.0, 250.0: 7.0, 300.0: 8.0}[diam]
        length_m = round(float(rng.uniform(48.0, 115.0)), 1)
        wear_r = float(rng.uniform(0.84, 0.98))
        true_min = round(nthk * wear_r, 2)
        ut_a = round(min(nthk, true_min + float(rng.uniform(0.05, 0.35))), 2)
        ut_b = round(min(nthk, true_min + float(rng.uniform(0.05, 0.40))), 2)

        pump_f = float(rng.uniform(48.0, 102.0))
        common_flow = 0.06 * np.sin(2 * np.pi * pump_f * t) + 0.04 * _make_flexural_colored_source(wear_r, False, mat)
        sos_lp = signal.butter(3, 900.0 / (0.5 * sr), btype="low", output="sos")
        amb_l = signal.sosfilt(sos_lp, rng.normal(0.0, 0.05, n_samples))
        amb_r = signal.sosfilt(sos_lp, rng.normal(0.0, 0.05, n_samples))
        ch_l = common_flow + amb_l + rng.normal(0.0, 0.015, n_samples)
        ch_r = _fractional_delay(common_flow, rng.uniform(-6.0, 6.0)) + amb_r + rng.normal(0.0, 0.015, n_samples)
        stereo = np.column_stack([ch_l, ch_r])

        fname = f"{wav_idx:03d}_normal_{mat}.wav"
        _write_clean_pcm16_wav(wav_dir / fname, stereo, sr)
        manifest_rows.append({
            "wav_id": f"WAV-{wav_idx:03d}", "file_name": fname, "element_id": f"GK-SYS-{1000 + wav_idx:06d}",
            "group_id": grp, "signal_origin": "physical_model", "acoustic_class": 0, "class_name": "normal",
            "has_leak": 0, "pipe_length_m": length_m, "material": mat, "diameter_mm": diam, "water_temp_c": 75.0,
            "nominal_thickness_mm": nthk, "ut_a_mm": ut_a, "ut_b_mm": ut_b, "true_min_thickness_mm": true_min,
            "true_leak_x_m": np.nan, "expected_qa_status": "PASS",
        })
        wav_idx += 1

    # 2. Коррозионное утонение / механическая помеха без течи (45 записей)
    for i in range(45):
        grp = f"GRP_{((i + 8) % 32):02d}"
        mat = mats[i % 2]  # сталь / чугун
        diam = float(rng.choice([100.0, 150.0, 200.0, 250.0, 300.0]))
        nthk = {100.0: 4.5, 150.0: 5.5, 200.0: 6.0, 250.0: 7.0, 300.0: 8.0}[diam]
        length_m = round(float(rng.uniform(52.0, 118.0)), 1)
        wear_r = float(rng.uniform(0.56, 0.80))
        true_min = round(nthk * wear_r, 2)
        # Стохастический разброс питтинга между опорами УЗТ и локальным минимумом (без линейного тождества!)
        ut_a = round(min(nthk, true_min + float(rng.gamma(2.0, 0.28))), 2)
        ut_b = round(min(nthk, true_min + float(rng.gamma(2.2, 0.30))), 2)

        flex_src = 0.16 * _make_flexural_colored_source(wear_r, False, mat)
        # Умеренные структурные вибрационные пакеты арматуры
        env = 1.0 + 0.45 * np.sin(2 * np.pi * float(rng.uniform(3.5, 8.5)) * t + float(rng.uniform(0, 3.14)))
        src_mod = flex_src * env
        lag_samp = float(rng.uniform(-18.0, 18.0))
        ch_l = src_mod + rng.normal(0.0, 0.025, n_samples)
        ch_r = 0.90 * _fractional_delay(src_mod, lag_samp) + rng.normal(0.0, 0.025, n_samples)
        stereo = np.column_stack([ch_l, ch_r])

        fname = f"{wav_idx:03d}_corrosion_{mat}.wav"
        _write_clean_pcm16_wav(wav_dir / fname, stereo, sr)
        manifest_rows.append({
            "wav_id": f"WAV-{wav_idx:03d}", "file_name": fname, "element_id": f"GK-SYS-{1000 + wav_idx:06d}",
            "group_id": grp, "signal_origin": "physical_model", "acoustic_class": 1, "class_name": "corrosion_or_interference",
            "has_leak": 0, "pipe_length_m": length_m, "material": mat, "diameter_mm": diam, "water_temp_c": 80.0,
            "nominal_thickness_mm": nthk, "ut_a_mm": ut_a, "ut_b_mm": ut_b, "true_min_thickness_mm": true_min,
            "true_leak_x_m": np.nan, "expected_qa_status": "PASS",
        })
        wav_idx += 1

    # 3. Активная утечка под давлением с ТДОА по скорости Кортевега–Жуковского (45 записей, включая GK-SYS-001417)
    for i in range(45):
        is_demo = (i == 0)
        grp = "GRP_DEMO_1417" if is_demo else f"GRP_{((i + 16) % 32):02d}"
        mat = "steel" if is_demo else mats[i % 3]
        diam = 250.0 if is_demo else float(rng.choice([100.0, 150.0, 200.0, 250.0]))
        nthk = 7.0 if is_demo else {100.0: 4.5, 150.0: 5.5, 200.0: 6.0, 250.0: 7.0}[diam]
        length_m = 92.81 if is_demo else round(float(rng.uniform(55.0, 115.0)), 2)
        water_t = 95.0 if is_demo else 85.0
        wear_r = (3.35 / 7.0) if is_demo else float(rng.uniform(0.44, 0.72))
        true_min = 3.35 if is_demo else round(nthk * wear_r, 2)
        ut_a = 4.20 if is_demo else round(min(nthk, true_min + float(rng.gamma(2.1, 0.34))), 2)
        ut_b = 4.50 if is_demo else round(min(nthk, true_min + float(rng.gamma(2.3, 0.36))), 2)
        leak_x = 34.50 if is_demo else round(float(rng.uniform(0.18 * length_m, 0.82 * length_m)), 2)

        # Истинная волна в трубе распространяется с учётом фактического утонения стенки и грунтовой дисперсии (±1.8%),
        # тогда как на выезде инженер подставляет паспортную номинальную толщину — это даёт реалистичную погрешность ТДОА ~0.5–1.2 м
        c_k_actual = _korteweg_speed_ref(diam, 0.5 * (true_min + nthk), mat, temp_c=water_t + (2.5 if is_demo else float(rng.normal(0.0, 4.0))))
        c_k_actual *= (0.986 if is_demo else float(rng.normal(1.0, 0.018)))
        tau_sec = (length_m - 2.0 * leak_x) / c_k_actual
        delay_samples = tau_sec * sr

        jet_src = 0.34 * _make_flexural_colored_source(wear_r, True, mat)
        att_l = math.exp(-0.0045 * leak_x * (2.2 if mat == "hdpe" else 1.0))
        att_r = math.exp(-0.0045 * (length_m - leak_x) * (2.2 if mat == "hdpe" else 1.0))
        ch_l = att_l * jet_src + rng.normal(0.0, 0.022, n_samples)
        ch_r = att_r * _fractional_delay(jet_src, delay_samples) + rng.normal(0.0, 0.022, n_samples)
        stereo = np.column_stack([ch_l, ch_r])

        fname = "demo_gk_001417_leak.wav" if is_demo else f"{wav_idx:03d}_active_leak_{mat}.wav"
        _write_clean_pcm16_wav(wav_dir / fname, stereo, sr)
        manifest_rows.append({
            "wav_id": f"WAV-{wav_idx:03d}",
            "file_name": fname,
            "element_id": DEMO_SYS_ID if is_demo else f"GK-SYS-{1000 + wav_idx:06d}",
            "group_id": grp,
            "signal_origin": "physical_model",
            "acoustic_class": 2,
            "class_name": "active_leak",
            "has_leak": 1,
            "pipe_length_m": length_m,
            "material": mat,
            "diameter_mm": diam,
            "water_temp_c": water_t,
            "nominal_thickness_mm": nthk,
            "ut_a_mm": ut_a,
            "ut_b_mm": ut_b,
            "true_min_thickness_mm": true_min,
            "true_leak_x_m": leak_x,
            "expected_qa_status": "PASS",
        })
        wav_idx += 1

    # 4. Негативные QA-примеры и спуфинг (25 записей в 8 отдельных группах GRP_QA_0..GRP_QA_7)
    # 4a. Перегрузка АЦП / клиппинг (6 файлов)
    for i in range(6):
        sig_clip = np.clip(2.8 * _make_flexural_colored_source(0.7, True, "steel"), -1.0, 1.0)
        stereo = np.column_stack([sig_clip, _fractional_delay(sig_clip, 8.0)])
        fname = f"{wav_idx:03d}_qa_clipped_overload.wav"
        _write_clean_pcm16_wav(wav_dir / fname, stereo, sr)
        manifest_rows.append({
            "wav_id": f"WAV-{wav_idx:03d}", "file_name": fname, "element_id": f"GK-QA-CLIP-{i+1:02d}",
            "group_id": f"GRP_QA_{i % 8}", "signal_origin": "clipped_overload", "acoustic_class": 1,
            "class_name": "corrosion_or_interference", "has_leak": 0, "pipe_length_m": 80.0, "material": "steel",
            "diameter_mm": 150.0, "water_temp_c": 75.0, "nominal_thickness_mm": 5.5, "ut_a_mm": 4.9, "ut_b_mm": 5.0,
            "true_min_thickness_mm": 4.6, "true_leak_x_m": np.nan, "expected_qa_status": "POSSIBLE_OVERLOAD",
        })
        wav_idx += 1

    # 4b. Некогерентный независимый шум двух оторванных датчиков (6 файлов)
    for i in range(6):
        ch_l = 0.14 * rng.normal(0.0, 1.0, n_samples)
        ch_r = 0.14 * rng.normal(0.0, 1.0, n_samples)
        fname = f"{wav_idx:03d}_qa_incoherent_noise.wav"
        _write_clean_pcm16_wav(wav_dir / fname, np.column_stack([ch_l, ch_r]), sr)
        manifest_rows.append({
            "wav_id": f"WAV-{wav_idx:03d}", "file_name": fname, "element_id": f"GK-QA-INC-{i+1:02d}",
            "group_id": f"GRP_QA_{(i + 2) % 8}", "signal_origin": "incoherent_noise", "acoustic_class": 0,
            "class_name": "normal", "has_leak": 0, "pipe_length_m": 70.0, "material": "steel",
            "diameter_mm": 150.0, "water_temp_c": 75.0, "nominal_thickness_mm": 5.5, "ut_a_mm": 5.2, "ut_b_mm": 5.1,
            "true_min_thickness_mm": 5.0, "true_leak_x_m": np.nan, "expected_qa_status": "INCOHERENT",
        })
        wav_idx += 1

    # 4c. Обрыв кабеля / тишина (4 файла)
    for i in range(4):
        silent = np.zeros((n_samples, 2), dtype=np.float64)
        fname = f"{wav_idx:03d}_qa_silence_fault.wav"
        _write_clean_pcm16_wav(wav_dir / fname, silent, sr)
        manifest_rows.append({
            "wav_id": f"WAV-{wav_idx:03d}", "file_name": fname, "element_id": f"GK-QA-SIL-{i+1:02d}",
            "group_id": f"GRP_QA_{(i + 4) % 8}", "signal_origin": "sensor_silence", "acoustic_class": 0,
            "class_name": "normal", "has_leak": 0, "pipe_length_m": 65.0, "material": "steel",
            "diameter_mm": 150.0, "water_temp_c": 75.0, "nominal_thickness_mm": 5.5, "ut_a_mm": 5.2, "ut_b_mm": 5.2,
            "true_min_thickness_mm": 5.1, "true_leak_x_m": np.nan, "expected_qa_status": "REJECTED_INVALID_SIGNAL",
        })
        wav_idx += 1

    # 4d. Нестационарная речевая/бытовая помеха с резкими скачками ZCR (4 файла)
    for i in range(4):
        # Чередование низкочастотных гласных (180 Гц) и высокочастотных шипящих (5500 Гц) по 0.15 с
        burst = np.zeros(n_samples, dtype=np.float64)
        seg_len = int(0.15 * sr)
        for b_idx in range(n_samples // seg_len):
            sl = slice(b_idx * seg_len, (b_idx + 1) * seg_len)
            if b_idx % 2 == 0:
                burst[sl] = 0.25 * np.sin(2 * np.pi * 170.0 * t[sl])
            else:
                sos_hp = signal.butter(4, 4800.0 / (0.5 * sr), btype="high", output="sos")
                burst[sl] = 0.25 * signal.sosfilt(sos_hp, rng.normal(0.0, 1.0, seg_len))
        fname = f"{wav_idx:03d}_qa_nonstationary_speech.wav"
        _write_clean_pcm16_wav(wav_dir / fname, np.column_stack([burst, burst * 0.95]), sr)
        manifest_rows.append({
            "wav_id": f"WAV-{wav_idx:03d}", "file_name": fname, "element_id": f"GK-QA-SPC-{i+1:02d}",
            "group_id": f"GRP_QA_{(i + 5) % 8}", "signal_origin": "nonstationary_speech", "acoustic_class": 1,
            "class_name": "corrosion_or_interference", "has_leak": 0, "pipe_length_m": 75.0, "material": "steel",
            "diameter_mm": 200.0, "water_temp_c": 75.0, "nominal_thickness_mm": 6.0, "ut_a_mm": 5.5, "ut_b_mm": 5.4,
            "true_min_thickness_mm": 5.2, "true_leak_x_m": np.nan, "expected_qa_status": "REJECTED_INVALID_SIGNAL",
        })
        wav_idx += 1

    # 4e. Примитивный программный спуфинг (чистые незатухающие синусоиды с неестественно низкой спектральной плоскостностью, 5 файлов)
    for i in range(5):
        f1 = 820.0 + 90.0 * i
        f2 = 1640.0 + 140.0 * i
        spoof = 0.32 * np.sin(2 * np.pi * f1 * t) + 0.18 * np.sin(2 * np.pi * f2 * t) + rng.normal(0.0, 0.0008, n_samples)
        stereo = np.column_stack([spoof, _fractional_delay(spoof, 11.0)])
        fname = f"{wav_idx:03d}_qa_harmonic_spoof.wav"
        _write_clean_pcm16_wav(wav_dir / fname, stereo, sr)
        manifest_rows.append({
            "wav_id": f"WAV-{wav_idx:03d}", "file_name": fname, "element_id": f"GK-QA-SPF-{i+1:02d}",
            "group_id": f"GRP_QA_{(i + 6) % 8}", "signal_origin": "harmonic_spoof", "acoustic_class": 2,
            "class_name": "active_leak", "has_leak": 1, "pipe_length_m": 90.0, "material": "steel",
            "diameter_mm": 200.0, "water_temp_c": 75.0, "nominal_thickness_mm": 6.0, "ut_a_mm": 5.0, "ut_b_mm": 5.1,
            "true_min_thickness_mm": 4.5, "true_leak_x_m": 38.0, "expected_qa_status": "REJECTED_SPOOF_SIGNAL",
        })
        wav_idx += 1

    pd.DataFrame(manifest_rows).to_csv(samples_dir / "wav_manifest.csv", index=False)
    return len(manifest_rows)


def generate_all() -> dict[str, int]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    WAV_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    df_clim = generate_meteo_html_and_csv(SAMPLES_DIR)
    tab_stats = generate_tabular_benchmark(SAMPLES_DIR, df_clim)
    n_wav = generate_acoustic_wav_corpus(SAMPLES_DIR, WAV_SAMPLES_DIR)
    return {"climate_rows": len(df_clim), **tab_stats, "wav_files": n_wav}


if __name__ == "__main__":
    summary = generate_all()
    print("Benchmark data generated:", summary)
