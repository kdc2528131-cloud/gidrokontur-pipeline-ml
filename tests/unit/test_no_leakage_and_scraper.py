"""Модульные тесты WebScraping метеоархива, отсутствия утечки будущего и последовательностей LSTM."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import text

from src.config import SAMPLES_DIR
from src.data.weather_scraper import load_real_open_meteo_reference, scrape_regional_weather
from src.etl_pipeline import compute_features_dataframe, ensure_schema, get_db_engine, run_full_etl
from src.models.predict_lstm import SEQ_FEATURE_COLS, build_historical_sequences


def test_weather_scraper_parses_html_zones_with_spatial_variance():
    df_clim = scrape_regional_weather(fallback_html_path=SAMPLES_DIR / "meteo_archive_snapshot.html")
    assert len(df_clim) >= 500
    assert df_clim["climate_zone"].nunique() == 6
    # Внутри одного месяца циклы замерзания и глубина промерзания различаются между гидрогеологическими зонами
    jan = df_clim[df_clim["year_month"] == "2024-01"]
    assert float(jan["soil_frost_depth_cm"].std()) > 5.0

    # Проверяем реальный верифицированный снимок открытого источника Open-Meteo ERA5 за 2024 г.
    real_html = load_real_open_meteo_reference(SAMPLES_DIR / "open_meteo_real_2024.html")
    real_json = load_real_open_meteo_reference(SAMPLES_DIR / "open_meteo_real_capture_2024.json")
    assert "archive-api.open-meteo.com" in real_html["source_url"]
    assert len(real_html["monthly_df"]) == 12 and len(real_json["monthly_df"]) == 12
    assert real_html["captured_at_utc"] == real_json["captured_at_utc"]


def test_point_in_time_no_future_leakage_and_lstm_sequences(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'pit_check.db').as_posix()}"
    summary = run_full_etl(db_url)
    assert summary["clean_pipes"] == 6000
    # В сыром CSV было 6024 строки (24 дубликата снято в Cleaned Layer!)
    assert summary["raw_pipes_csv_rows"] > summary["clean_pipes"]

    engine = get_db_engine(db_url)
    ensure_schema(engine)

    # Проверяем сквозной путь реального погодного признака Open-Meteo ERA5: open_meteo_real_2024.html -> raw_climate -> enriched -> feat
    with engine.connect() as conn:
        raw_era5 = conn.execute(
            text(
                "SELECT era5_temp_mean_c, era5_freeze_thaw_days, era5_source_url "
                "FROM raw_climate WHERE year_month = '2024-03' LIMIT 1"
            )
        ).fetchone()
        enr_era5 = conn.execute(
            text("SELECT era5_freeze_thaw_days_2024 FROM enriched_pipe_sections WHERE sys_id = 'GK-SYS-001417'")
        ).scalar()
        feat_era5_rows = conn.execute(
            text(
                "SELECT as_of_date, era5_freeze_thaw_days_12m FROM feat_predict_dataset "
                "WHERE sys_id = 'GK-SYS-001417' ORDER BY as_of_date"
            )
        ).fetchall()
    assert raw_era5 is not None
    assert float(raw_era5[0]) == pytest.approx(-3.64)
    assert float(raw_era5[1]) == pytest.approx(16.0)
    assert "archive-api.open-meteo.com" in str(raw_era5[2])
    assert float(enr_era5) == pytest.approx(64.0)
    feat_era5_map = {str(r[0])[:10]: float(r[1]) for r in feat_era5_rows}
    assert feat_era5_map["2023-01-01"] == pytest.approx(0.0)
    assert feat_era5_map["2024-09-01"] == pytest.approx(35.0)
    assert feat_era5_map["2024-12-31"] == pytest.approx(64.0)

    march_start = compute_features_dataframe(engine, "2024-03-01")
    assert march_start["era5_freeze_thaw_days_12m"].max() == 0  # мартовские 16 дней ещё неизвестны

    # Срез на 2024-09-01
    f_before = compute_features_dataframe(engine, "2024-09-01")
    row_before = f_before[f_before["sys_id"] == "GK-SYS-001417"].iloc[0]

    # Вставляем событие И инспекцию строго В БУДУЩЕМ относительно 2024-09-01 (например, 2024-11-15)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO clean_events (event_id, sys_id, event_date, event_class, data_origin) "
                "VALUES ('EVT-FUTURE-999', 'GK-SYS-001417', '2024-11-15 10:00:00', 'fistula_leak', 'test')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO clean_inspections (inspection_id, sys_id, measured_at, recorded_at, module, "
                "min_thickness_mm, leak_detected, leak_confidence, night_noise_delta_db, engineer_status, data_origin) "
                "VALUES ('INSP-FUTURE-999', 'GK-SYS-001417', '2024-11-16 12:00:00', '2024-11-16 13:00:00', "
                "'Locate', 2.1, 1, 0.99, 12.0, 'leak', 'test')"
            )
        )

    f_after = compute_features_dataframe(engine, "2024-09-01")
    row_after = f_after[f_after["sys_id"] == "GK-SYS-001417"].iloc[0]

    # Признаки X на 2024-09-01 обязаны остаться АБСОЛЮТНО ИДЕНТИЧНЫМИ (нулевая утечка будущего!)
    assert int(row_before["events_total_hist"]) == int(row_after["events_total_hist"])
    assert int(row_before["latest_leak_detected"]) == int(row_after["latest_leak_detected"])
    assert float(row_before["min_thickness_ratio"]) == float(row_after["min_thickness_ratio"])
    # При этом у зонального климата на срезе ненулевая дисперсия
    assert float(f_after["zone_freeze_cycles_12m"].std()) > 1.0

    # Проверка запоздалого акта: замер выполнен ДО среза (2024-08-28), но внесён в БД ПОСЛЕ (recorded_at = 2024-09-04)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO clean_inspections (inspection_id, sys_id, measured_at, recorded_at, module, "
                "min_thickness_mm, leak_detected, leak_confidence, night_noise_delta_db, engineer_status, data_origin) "
                "VALUES ('INSP-LATE-01', 'GK-SYS-001417', '2024-08-28 14:00:00', '2024-09-04 10:00:00', "
                "'Locate', 2.5, 1, 0.99, 11.5, 'confirmed_leak_late_entry', 'test')"
            )
        )

    f_before_entry = compute_features_dataframe(engine, "2024-09-01")
    row_before_entry = f_before_entry[f_before_entry["sys_id"] == "GK-SYS-001417"].iloc[0]
    assert int(row_before_entry["latest_leak_detected"]) == int(row_before["latest_leak_detected"])

    f_after_entry = compute_features_dataframe(engine, "2024-09-05")
    row_after_entry = f_after_entry[f_after_entry["sys_id"] == "GK-SYS-001417"].iloc[0]
    assert int(row_after_entry["latest_leak_detected"]) == 1

    # Проверка построения реальных 4-шаговых последовательностей LSTM по прошлым срезам
    hist_all = pd.read_sql_table("feat_predict_dataset", engine)
    sub_2024 = hist_all[(hist_all["as_of_date"] == "2024-01-01") & (hist_all["sys_id"] == "GK-SYS-001417")]
    seq = build_historical_sequences(sub_2024, hist_all, seq_len=4)
    assert seq.shape == (1, 4, len(SEQ_FEATURE_COLS))
    # Ранний шаг (2021) и поздний шаг (2024) отличаются за счёт реальной истории накопленных событий и износа
    assert not (seq[0, 0, :] == seq[0, 3, :]).all()
    engine.dispose()


def test_postgres_sql_parity_days_since_inspection():
    from src.config import SQL_DIR

    queries_sql = (SQL_DIR / "queries.sql").read_text(encoding="utf-8")
    assert "GREATEST(0.0, COALESCE(EXTRACT(EPOCH FROM (v_cutoff_ts - last_insp_dt)) / 86400.0, 9999.0))" in queries_sql
    assert "COALESCE(GREATEST(0.0," not in queries_sql
    assert "COALESCE(cz.freeze_cycles_12m, 28.0)" in queries_sql
