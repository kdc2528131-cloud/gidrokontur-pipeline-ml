"""
ETL-конвейер платформы «ГидроКонтур-МЛ» (PostgreSQL 16 + SQLAlchemy fallback на SQLite).
Выполняет:
  1. WebScraping регионального метеоархива (src/data/weather_scraper.py) -> raw_climate;
  2. Загрузку паспортов, истории отказов, ремонтов и обследований -> Raw Layer;
  3. Очистку пропусков, выбросов, дубликатов и аудит дат -> Cleaned Layer;
  4. Расчёт отбраковочной толщины ГОСТ 32388, кольцевых напряжений, c_K и RUL -> Enriched Layer;
  5. Материализацию хронологических срезов as_of_date без утечки будущего -> Features Layer.
При работе с СУБД PostgreSQL 16 напрямую задействует SQL-трансформации sql/layers.sql и sql/queries.sql.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import SAMPLES_DIR, SQL_DIR, get_settings
from src.data.weather_scraper import scrape_regional_weather
from src.models.diagnose_mechanics import (
    compute_gost_critical_thickness,
    compute_hoop_stress_mpa,
    compute_korteweg_speed,
    compute_remaining_useful_life_months,
)


def get_db_engine(database_url: str | None = None) -> Engine:
    """Создаёт SQLAlchemy Engine для PostgreSQL 16 или локальной SQLite."""
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, future=True, connect_args=connect_args)


def ensure_schema(engine: Engine) -> None:
    """Инициализирует все таблицы 4 слоёв данных и операционного контура."""
    if engine.dialect.name == "postgresql":
        schema_sql = (SQL_DIR / "schema.sql").read_text(encoding="utf-8")
        queries_sql = (SQL_DIR / "queries.sql").read_text(encoding="utf-8")
        raw_conn = engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                cur.execute(schema_sql)
                cur.execute(queries_sql)
            raw_conn.commit()
        finally:
            raw_conn.close()
        return

    ddl_sqlite = [
        """CREATE TABLE IF NOT EXISTS raw_pipes (
            element_id TEXT, segment_id TEXT NOT NULL, climate_zone TEXT NOT NULL,
            route_length_m REAL, supply_diameter_mm REAL, return_diameter_mm REAL,
            construction_year REAL, pipe_count REAL, material TEXT,
            laying_method TEXT, insulation_type TEXT, nominal_thickness_mm REAL,
            operating_pressure_mpa REAL, data_origin TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS raw_events (
            event_id TEXT PRIMARY KEY, element_id TEXT NOT NULL, segment_id TEXT,
            event_detected_at TEXT NOT NULL, event_class TEXT,
            confirmation_status TEXT, data_origin TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS raw_repairs (
            repair_id TEXT PRIMARY KEY, element_id TEXT NOT NULL, repair_date TEXT NOT NULL,
            repair_type TEXT NOT NULL, replaced_length_m REAL,
            post_repair_thickness_mm REAL, data_origin TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS raw_inspections (
            inspection_id TEXT PRIMARY KEY, element_id TEXT NOT NULL,
            measured_at TEXT NOT NULL, recorded_at TEXT NOT NULL, module TEXT NOT NULL,
            ut_a_mm REAL, ut_b_mm REAL, min_thickness_mm REAL,
            leak_detected INTEGER, leak_confidence REAL, night_noise_delta_db REAL,
            engineer_status TEXT, data_origin TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS raw_climate (
            year_month TEXT NOT NULL, climate_zone TEXT NOT NULL,
            ambient_temp_mean_c REAL NOT NULL, freeze_thaw_cycles INTEGER NOT NULL,
            soil_frost_depth_cm REAL NOT NULL, era5_temp_mean_c REAL,
            era5_freeze_thaw_days REAL, era5_source_url TEXT,
            data_origin TEXT NOT NULL,
            PRIMARY KEY (year_month, climate_zone)
        )""",
        """CREATE TABLE IF NOT EXISTS raw_wav_registry (
            wav_id TEXT PRIMARY KEY, file_name TEXT NOT NULL, element_id TEXT NOT NULL,
            file_sha256 TEXT NOT NULL, pcm_sha256 TEXT NOT NULL UNIQUE, qa_status TEXT NOT NULL,
            overload_fraction REAL, coherence_bw_hz REAL, spoof_prob REAL,
            wave_speed_mps REAL, recorded_at TEXT NOT NULL, data_origin TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS etl_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, finished_at TEXT,
            rows_pipes INTEGER, rows_events INTEGER, rows_inspections INTEGER, status TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS clean_pipes (
            sys_id TEXT PRIMARY KEY, segment_id TEXT NOT NULL, climate_zone TEXT NOT NULL,
            route_length_m REAL NOT NULL, supply_diameter_mm REAL NOT NULL,
            return_diameter_mm REAL NOT NULL, construction_year INTEGER NOT NULL,
            pipe_count INTEGER NOT NULL, material TEXT NOT NULL,
            laying_method TEXT NOT NULL, insulation_type TEXT NOT NULL,
            nominal_thickness_mm REAL NOT NULL, operating_pressure_mpa REAL NOT NULL,
            data_origin TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS clean_events (
            event_id TEXT PRIMARY KEY, sys_id TEXT NOT NULL,
            event_date TEXT NOT NULL, event_class TEXT NOT NULL, data_origin TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS clean_repairs (
            repair_id TEXT PRIMARY KEY, sys_id TEXT NOT NULL, repair_date TEXT NOT NULL,
            repair_type TEXT NOT NULL, replaced_length_m REAL NOT NULL,
            post_repair_thickness_mm REAL NOT NULL, data_origin TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS clean_inspections (
            inspection_id TEXT PRIMARY KEY, sys_id TEXT NOT NULL,
            measured_at TEXT NOT NULL, recorded_at TEXT NOT NULL, module TEXT NOT NULL,
            ut_a_mm REAL, ut_b_mm REAL, min_thickness_mm REAL,
            leak_detected INTEGER NOT NULL DEFAULT 0, leak_confidence REAL,
            night_noise_delta_db REAL, engineer_status TEXT NOT NULL, data_origin TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS enriched_pipe_sections (
            sys_id TEXT PRIMARY KEY, segment_id TEXT NOT NULL, climate_zone TEXT NOT NULL,
            material TEXT NOT NULL, laying_method TEXT NOT NULL, insulation_type TEXT NOT NULL,
            route_length_m REAL NOT NULL, diameter_mm REAL NOT NULL, operating_pressure_mpa REAL NOT NULL,
            pipe_age_years_2026 INTEGER NOT NULL, nominal_thickness_mm REAL NOT NULL,
            critical_thickness_mm REAL NOT NULL, hoop_stress_mpa REAL NOT NULL,
            korteweg_speed_mps REAL NOT NULL, latest_min_thickness_mm REAL,
            estimated_rul_months REAL, zone_freeze_index REAL NOT NULL,
            era5_freeze_thaw_days_2024 REAL NOT NULL DEFAULT 0.0, updated_at TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS feat_predict_dataset (
            sys_id TEXT NOT NULL, as_of_date TEXT NOT NULL,
            pipe_age_years REAL NOT NULL, route_length_m REAL NOT NULL, diameter_mm REAL NOT NULL,
            operating_pressure_mpa REAL NOT NULL, nominal_thickness_mm REAL NOT NULL,
            critical_thickness_mm REAL NOT NULL, hoop_stress_mpa REAL NOT NULL,
            is_wet_mineral_wool INTEGER NOT NULL, is_channel_laying INTEGER NOT NULL,
            events_prev_12m INTEGER NOT NULL, events_prev_36m INTEGER NOT NULL,
            events_total_hist INTEGER NOT NULL, days_since_last_event REAL NOT NULL,
            repairs_total_hist INTEGER NOT NULL, clamp_repairs_hist INTEGER NOT NULL,
            days_since_last_repair REAL NOT NULL, has_field_inspection INTEGER NOT NULL,
            days_since_inspection REAL NOT NULL, min_thickness_ratio REAL NOT NULL,
            residual_margin_ratio REAL NOT NULL, latest_leak_detected INTEGER NOT NULL,
            latest_leak_confidence REAL NOT NULL, night_noise_delta_db REAL NOT NULL,
            zone_freeze_cycles_12m REAL NOT NULL, zone_frost_depth_cm REAL NOT NULL,
            era5_freeze_thaw_days_12m REAL NOT NULL DEFAULT 0.0,
            target_3m INTEGER, target_12m INTEGER,
            PRIMARY KEY (sys_id, as_of_date)
        )""",
        "CREATE INDEX IF NOT EXISTS idx_feat_predict_as_of ON feat_predict_dataset(as_of_date)",
        """CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL, role TEXT NOT NULL, tenant_id TEXT NOT NULL, is_active BOOLEAN NOT NULL DEFAULT 1
        )""",
        """CREATE TABLE IF NOT EXISTS logger_telemetry (
            telemetry_id TEXT PRIMARY KEY, logger_id TEXT NOT NULL, sys_id TEXT NOT NULL,
            observed_at TEXT NOT NULL, night_min_noise_db REAL NOT NULL,
            noise_spread_db REAL NOT NULL, peak_freq_hz REAL NOT NULL,
            battery_pct REAL NOT NULL, alert_status TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS predict_snapshots (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sys_id TEXT NOT NULL, scored_at TEXT NOT NULL, as_of_date TEXT NOT NULL,
            scoring_mode TEXT NOT NULL, model_version TEXT NOT NULL, priority_tier INTEGER NOT NULL DEFAULT 2,
            risk_score_3m REAL NOT NULL, risk_score_12m REAL NOT NULL, rank_position INTEGER
        )""",
        """CREATE TABLE IF NOT EXISTS model_registry (
            model_version TEXT PRIMARY KEY, module TEXT NOT NULL, algorithm TEXT NOT NULL,
            trained_at TEXT NOT NULL, train_cutoff_date TEXT,
            metrics_json TEXT NOT NULL, artifact_path TEXT NOT NULL, is_active BOOLEAN NOT NULL DEFAULT 0
        )""",
    ]
    with engine.begin() as conn:
        for stmt in ddl_sqlite:
            conn.execute(text(stmt))
        sqlite_migrations = [
            ("logger_telemetry", "baseline_noise_db", "REAL NOT NULL DEFAULT 38.4"),
            ("raw_climate", "era5_temp_mean_c", "REAL"),
            ("raw_climate", "era5_freeze_thaw_days", "REAL"),
            ("raw_climate", "era5_source_url", "TEXT"),
            ("enriched_pipe_sections", "era5_freeze_thaw_days_2024", "REAL NOT NULL DEFAULT 0.0"),
            ("feat_predict_dataset", "era5_freeze_thaw_days_12m", "REAL NOT NULL DEFAULT 0.0"),
        ]
        for tbl_name, col_name, col_def in sqlite_migrations:
            cols_info = conn.execute(text(f"PRAGMA table_info({tbl_name})")).fetchall()
            existing_cols = {str(r[1]) for r in cols_info}
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE {tbl_name} ADD COLUMN {col_name} {col_def}"))


def load_raw_layer(engine: Engine, samples_dir: Path = SAMPLES_DIR) -> dict[str, int]:
    """Загружает сырые CSV-таблицы и результаты WebScraping метеоархива в Raw Layer."""
    is_pg = (engine.dialect.name == "postgresql")
    pipes_df = pd.read_csv(samples_dir / "pipes_raw.csv")
    if is_pg:
        # В PostgreSQL первичный ключ raw_pipes требует предварительного снятия полных дублей строк загрузки
        pipes_to_load = pipes_df.drop_duplicates(subset=["element_id"], keep="first").copy()
    else:
        pipes_to_load = pipes_df.copy()

    events_df = pd.read_csv(samples_dir / "events_raw.csv")
    repairs_df = pd.read_csv(samples_dir / "repairs_raw.csv")
    insp_df = pd.read_csv(samples_dir / "field_inspections_raw.csv")
    climate_df = scrape_regional_weather(fallback_html_path=samples_dir / "meteo_archive_snapshot.html")

    if is_pg:
        events_df["event_detected_at"] = pd.to_datetime(events_df["event_detected_at"])
        repairs_df["repair_date"] = pd.to_datetime(repairs_df["repair_date"]).dt.date
        insp_df["measured_at"] = pd.to_datetime(insp_df["measured_at"])
        insp_df["recorded_at"] = pd.to_datetime(insp_df["recorded_at"])

    # Очищаем в порядке зависимых таблиц
    with engine.begin() as conn:
        for child_tbl in [
            "predict_snapshots", "logger_telemetry", "feat_predict_dataset",
            "enriched_pipe_sections", "clean_inspections", "clean_repairs",
            "clean_events", "clean_pipes", "raw_pipes", "raw_events",
            "raw_repairs", "raw_inspections", "raw_climate",
        ]:
            conn.execute(text(f"DELETE FROM {child_tbl}"))

    pipes_to_load.to_sql("raw_pipes", engine, if_exists="append", index=False)
    events_df.to_sql("raw_events", engine, if_exists="append", index=False)
    repairs_df.to_sql("raw_repairs", engine, if_exists="append", index=False)
    insp_df.to_sql("raw_inspections", engine, if_exists="append", index=False)
    climate_df.to_sql("raw_climate", engine, if_exists="append", index=False)

    return {
        "raw_pipes_csv_rows": len(pipes_df),
        "raw_pipes": len(pipes_to_load),
        "raw_events": len(events_df),
        "raw_repairs": len(repairs_df),
        "raw_inspections": len(insp_df),
        "raw_climate": len(climate_df),
    }


def build_cleaned_and_enriched_layers(engine: Engine) -> dict[str, int]:
    """Формирует Cleaned Layer и Enriched Layer (через SQL в PostgreSQL или эквивалентную логику в SQLite)."""
    if engine.dialect.name == "postgresql":
        layers_sql = (SQL_DIR / "layers.sql").read_text(encoding="utf-8")
        raw_conn = engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                cur.execute(layers_sql)
            raw_conn.commit()
        finally:
            raw_conn.close()
        with engine.connect() as conn:
            return {
                t: int(conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar() or 0)
                for t in ["clean_pipes", "clean_events", "clean_repairs", "clean_inspections", "enriched_pipe_sections"]
            }

    pipes = pd.read_sql_table("raw_pipes", engine)
    events = pd.read_sql_table("raw_events", engine)
    repairs = pd.read_sql_table("raw_repairs", engine)
    inspections = pd.read_sql_table("raw_inspections", engine)
    climate = pd.read_sql_table("raw_climate", engine)

    valid_len = pipes.loc[(pipes["route_length_m"] > 0) & (pipes["route_length_m"] <= 1500), "route_length_m"]
    med_len = float(valid_len.median()) if len(valid_len) else 60.0
    med_diam = float(pipes["supply_diameter_mm"].median())
    valid_yr = pipes.loc[(pipes["construction_year"] >= 1955) & (pipes["construction_year"] <= 2025), "construction_year"]
    med_year = int(valid_yr.median()) if len(valid_yr) else 1998

    clean_pipes = pd.DataFrame({
        "sys_id": pipes["element_id"].astype(str),
        "segment_id": pipes["segment_id"].astype(str),
        "climate_zone": pipes["climate_zone"].fillna("ZONE_CENTRAL_PLATEAU").astype(str),
        "route_length_m": pipes["route_length_m"].fillna(med_len).clip(2.0, 1500.0),
        "supply_diameter_mm": pipes["supply_diameter_mm"].fillna(med_diam).clip(25.0, 1400.0),
        "return_diameter_mm": pipes["return_diameter_mm"].fillna(pipes["supply_diameter_mm"]).fillna(med_diam).clip(25.0, 1400.0),
        "construction_year": pipes["construction_year"].fillna(med_year).clip(1955, 2025).astype(int),
        "pipe_count": pipes["pipe_count"].fillna(2).astype(int),
        "material": pipes["material"].fillna("steel"),
        "laying_method": pipes["laying_method"].fillna("channel"),
        "insulation_type": pipes["insulation_type"].fillna("mineral_wool"),
        "nominal_thickness_mm": pipes["nominal_thickness_mm"].fillna(6.0).clip(2.0, 30.0),
        "operating_pressure_mpa": pipes["operating_pressure_mpa"].fillna(1.2).clip(0.2, 4.0),
        "data_origin": pipes["data_origin"].fillna("benchmark"),
    }).drop_duplicates(subset=["sys_id"], keep="first")

    valid_ids = set(clean_pipes["sys_id"])

    clean_events = pd.DataFrame({
        "event_id": events["event_id"].astype(str),
        "sys_id": events["element_id"].astype(str),
        "event_date": pd.to_datetime(events["event_detected_at"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
        "event_class": events["event_class"].fillna("damage"),
        "data_origin": events["data_origin"].fillna("benchmark"),
    })
    clean_events = clean_events[clean_events["sys_id"].isin(valid_ids)].drop_duplicates(subset=["event_id"])

    clean_repairs = pd.DataFrame({
        "repair_id": repairs["repair_id"].astype(str),
        "sys_id": repairs["element_id"].astype(str),
        "repair_date": pd.to_datetime(repairs["repair_date"]).dt.strftime("%Y-%m-%d %H:%M:%S"),
        "repair_type": repairs["repair_type"].fillna("clamp_repair"),
        "replaced_length_m": repairs["replaced_length_m"].fillna(12.0),
        "post_repair_thickness_mm": repairs["post_repair_thickness_mm"].fillna(6.0),
        "data_origin": repairs["data_origin"].fillna("benchmark"),
    })
    clean_repairs = clean_repairs[clean_repairs["sys_id"].isin(valid_ids)].drop_duplicates(subset=["repair_id"])

    m_ts = pd.to_datetime(inspections["measured_at"])
    r_ts = pd.to_datetime(inspections["recorded_at"])
    clean_insp = pd.DataFrame({
        "inspection_id": inspections["inspection_id"].astype(str),
        "sys_id": inspections["element_id"].astype(str),
        "measured_at": m_ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "recorded_at": r_ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "module": inspections["module"].astype(str),
        "ut_a_mm": inspections["ut_a_mm"],
        "ut_b_mm": inspections["ut_b_mm"],
        "min_thickness_mm": inspections["min_thickness_mm"],
        "leak_detected": inspections["leak_detected"].fillna(0).astype(int),
        "leak_confidence": inspections["leak_confidence"].fillna(0.0),
        "night_noise_delta_db": inspections["night_noise_delta_db"].fillna(0.0),
        "engineer_status": inspections["engineer_status"].fillna("normal_verified"),
        "data_origin": inspections["data_origin"].fillna("benchmark"),
    })
    clean_insp = clean_insp[(r_ts >= m_ts) & clean_insp["sys_id"].isin(valid_ids)].drop_duplicates(subset=["inspection_id"])

    latest_insp = (
        clean_insp.sort_values("measured_at")
        .dropna(subset=["min_thickness_mm"])
        .groupby("sys_id", as_index=False)
        .last()[["sys_id", "min_thickness_mm"]]
    )
    zone_freeze = climate.groupby("climate_zone")["freeze_thaw_cycles"].mean().to_dict()
    zone_era5 = (
        climate.groupby("climate_zone")["era5_freeze_thaw_days"].sum(min_count=1).fillna(0.0).to_dict()
        if "era5_freeze_thaw_days" in climate.columns
        else {}
    )
    enr = clean_pipes.merge(latest_insp, on="sys_id", how="left")
    now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    enr_rows = []
    for r in enr.itertuples():
        age_2026 = max(1, 2026 - int(r.construction_year))
        h_crit = compute_gost_critical_thickness(r.operating_pressure_mpa, r.supply_diameter_mm, r.material)
        lat_th = float(r.min_thickness_mm) if pd.notna(r.min_thickness_mm) else round(float(r.nominal_thickness_mm) * 0.88, 2)
        hoop_mpa = compute_hoop_stress_mpa(r.operating_pressure_mpa, r.supply_diameter_mm, lat_th)
        c_k = compute_korteweg_speed(r.supply_diameter_mm, lat_th, r.material, water_temp_c=75.0)
        rul = compute_remaining_useful_life_months(lat_th, h_crit, r.insulation_type, pipe_age_years=age_2026)
        enr_rows.append({
            "sys_id": r.sys_id,
            "segment_id": r.segment_id,
            "climate_zone": r.climate_zone,
            "material": r.material,
            "laying_method": r.laying_method,
            "insulation_type": r.insulation_type,
            "route_length_m": float(r.route_length_m),
            "diameter_mm": float(r.supply_diameter_mm),
            "operating_pressure_mpa": float(r.operating_pressure_mpa),
            "pipe_age_years_2026": age_2026,
            "nominal_thickness_mm": float(r.nominal_thickness_mm),
            "critical_thickness_mm": h_crit,
            "hoop_stress_mpa": hoop_mpa,
            "korteweg_speed_mps": c_k,
            "latest_min_thickness_mm": lat_th,
            "estimated_rul_months": rul,
            "zone_freeze_index": round(float(zone_freeze.get(r.climate_zone, 3.0)), 2),
            "era5_freeze_thaw_days_2024": round(float(zone_era5.get(r.climate_zone, 0.0)), 1),
            "updated_at": now_iso,
        })
    enriched_df = pd.DataFrame(enr_rows)

    for tbl, df_out in [
        ("clean_pipes", clean_pipes),
        ("clean_events", clean_events),
        ("clean_repairs", clean_repairs),
        ("clean_inspections", clean_insp),
        ("enriched_pipe_sections", enriched_df),
    ]:
        with engine.begin() as conn:
            conn.execute(text(f"DELETE FROM {tbl}"))
        df_out.to_sql(tbl, engine, if_exists="append", index=False)

    return {
        "clean_pipes": len(clean_pipes),
        "clean_events": len(clean_events),
        "clean_repairs": len(clean_repairs),
        "clean_inspections": len(clean_insp),
        "enriched_pipe_sections": len(enriched_df),
    }


def compute_features_dataframe(
    engine: Engine,
    as_of_date: str,
    dataset_end_date: str = "2025-12-31",
) -> pd.DataFrame:
    """Формирует витрину признаков строго на дату as_of_date (события > as_of_date исключены из X)."""
    cutoff = pd.Timestamp(as_of_date)
    end_ts = pd.Timestamp(dataset_end_date)
    cutoff_end = cutoff + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    pipes = pd.read_sql_table("clean_pipes", engine)
    enriched = pd.read_sql_table("enriched_pipe_sections", engine)[["sys_id", "critical_thickness_mm"]]
    events = pd.read_sql_table("clean_events", engine)
    repairs = pd.read_sql_table("clean_repairs", engine)
    inspections = pd.read_sql_table("clean_inspections", engine)
    climate = pd.read_sql_table("raw_climate", engine)

    events["dt"] = pd.to_datetime(events["event_date"], format="mixed")
    repairs["dt"] = pd.to_datetime(repairs["repair_date"], format="mixed")
    inspections["dt"] = pd.to_datetime(inspections["measured_at"], format="mixed")
    inspections["rec_dt"] = pd.to_datetime(inspections["recorded_at"], format="mixed")

    ev_past = events[events["dt"] <= cutoff_end]
    rep_past = repairs[repairs["dt"] <= cutoff_end]
    # Точечная временная целостность: акт обследования доступен модели только когда и замер выполнен, и акт внесён в БД
    insp_past = inspections[(inspections["dt"] <= cutoff_end) & (inspections["rec_dt"] <= cutoff_end)]

    # Зональный климат за последние 12 месяцев до cutoff (имеет пространственную дисперсию по зонам!)
    clim_dt = pd.to_datetime(climate["year_month"] + "-01") + pd.offsets.MonthEnd(0)
    clim_win = climate[(clim_dt > cutoff - pd.Timedelta(days=365)) & (clim_dt <= cutoff)]
    if len(clim_win):
        if "era5_freeze_thaw_days" not in clim_win.columns:
            clim_win = clim_win.copy()
            clim_win["era5_freeze_thaw_days"] = 0.0
        zone_agg = clim_win.groupby("climate_zone", as_index=False).agg(
            zone_freeze_cycles_12m=("freeze_thaw_cycles", "sum"),
            zone_frost_depth_cm=("soil_frost_depth_cm", "max"),
            era5_freeze_thaw_days_12m=("era5_freeze_thaw_days", lambda s: float(s.fillna(0.0).sum())),
        )
    else:
        zone_agg = pd.DataFrame(
            columns=["climate_zone", "zone_freeze_cycles_12m", "zone_frost_depth_cm", "era5_freeze_thaw_days_12m"]
        )

    ev_12m = ev_past[ev_past["dt"] > cutoff_end - pd.Timedelta(days=365)].groupby("sys_id").size().rename("events_prev_12m")
    ev_36m = ev_past[ev_past["dt"] > cutoff_end - pd.Timedelta(days=1095)].groupby("sys_id").size().rename("events_prev_36m")
    ev_tot = ev_past.groupby("sys_id").size().rename("events_total_hist")
    ev_last = ev_past.groupby("sys_id")["dt"].max().rename("last_ev_dt")

    rep_tot = rep_past.groupby("sys_id").size().rename("repairs_total_hist")
    clamp_tot = rep_past[rep_past["repair_type"] == "clamp_repair"].groupby("sys_id").size().rename("clamp_repairs_hist")
    rep_last = rep_past.sort_values("dt").groupby("sys_id").last()[["dt", "post_repair_thickness_mm"]].rename(
        columns={"dt": "last_rep_dt"}
    )

    insp_last = insp_past.sort_values("dt").groupby("sys_id").last()[
        ["dt", "min_thickness_mm", "leak_detected", "leak_confidence", "night_noise_delta_db"]
    ].rename(columns={"dt": "last_insp_dt"})

    df = pipes[[
        "sys_id", "climate_zone", "route_length_m", "supply_diameter_mm", "operating_pressure_mpa",
        "construction_year", "nominal_thickness_mm", "insulation_type", "laying_method",
    ]].merge(enriched, on="sys_id", how="left").merge(zone_agg, on="climate_zone", how="left")

    for s_m in [ev_12m, ev_36m, ev_tot, ev_last, rep_tot, clamp_tot, rep_last, insp_last]:
        df = df.merge(s_m, on="sys_id", how="left")

    df["as_of_date"] = cutoff.strftime("%Y-%m-%d")
    df["pipe_age_years"] = (cutoff.year - df["construction_year"]).clip(lower=0).astype(float)
    df["diameter_mm"] = df["supply_diameter_mm"].astype(float)
    df["is_wet_mineral_wool"] = df["insulation_type"].isin(["mineral_wool", "mineral_wool_100", "mineral_wool_125"]).astype(int)
    df["is_channel_laying"] = df["laying_method"].isin(["channel", "underground_channel"]).astype(int)

    df["events_prev_12m"] = df["events_prev_12m"].fillna(0).astype(int)
    df["events_prev_36m"] = df["events_prev_36m"].fillna(0).astype(int)
    df["events_total_hist"] = df["events_total_hist"].fillna(0).astype(int)
    df["days_since_last_event"] = ((cutoff_end - df["last_ev_dt"]).dt.total_seconds() / 86400.0).fillna(9999.0).clip(lower=0.0)

    df["repairs_total_hist"] = df["repairs_total_hist"].fillna(0).astype(int)
    df["clamp_repairs_hist"] = df["clamp_repairs_hist"].fillna(0).astype(int)
    df["days_since_last_repair"] = ((cutoff_end - df["last_rep_dt"]).dt.total_seconds() / 86400.0).fillna(9999.0).clip(lower=0.0)

    has_insp = df["last_insp_dt"].notna()
    df["has_field_inspection"] = has_insp.astype(int)
    df["days_since_inspection"] = ((cutoff_end - df["last_insp_dt"]).dt.total_seconds() / 86400.0).fillna(9999.0).clip(lower=0.0)

    repaired_after = df["last_rep_dt"].notna() & (df["last_insp_dt"].isna() | (df["last_rep_dt"] >= df["last_insp_dt"]))
    est_uninspected_thk = np.maximum(
        df["critical_thickness_mm"] * 1.05,
        df["nominal_thickness_mm"] * (1.0 - np.minimum(0.38, df["pipe_age_years"] * 0.0065)),
    )
    eff_th = np.where(
        repaired_after,
        df["post_repair_thickness_mm"].fillna(df["nominal_thickness_mm"]),
        df["min_thickness_mm"].fillna(est_uninspected_thk),
    )
    df["min_thickness_ratio"] = np.clip(eff_th / df["nominal_thickness_mm"], 0.25, 1.1).round(4)
    df["residual_margin_ratio"] = ((eff_th - df["critical_thickness_mm"]) / np.maximum(1.0, df["nominal_thickness_mm"])).round(4)
    df["hoop_stress_mpa"] = ((df["operating_pressure_mpa"] * df["diameter_mm"]) / (2.0 * np.maximum(1.2, eff_th))).round(3)

    df["latest_leak_detected"] = np.where(repaired_after, 0, df["leak_detected"].fillna(0)).astype(int)
    df["latest_leak_confidence"] = np.where(repaired_after, 0.0, df["leak_confidence"].fillna(0.0)).astype(float)
    df["night_noise_delta_db"] = np.where(repaired_after, 0.0, df["night_noise_delta_db"].fillna(0.0)).astype(float)
    df["zone_freeze_cycles_12m"] = df["zone_freeze_cycles_12m"].fillna(28.0).astype(float)
    df["zone_frost_depth_cm"] = df["zone_frost_depth_cm"].fillna(95.0).astype(float)
    df["era5_freeze_thaw_days_12m"] = df["era5_freeze_thaw_days_12m"].fillna(0.0).astype(float)

    ev_fut_3m = set(events[(events["dt"] > cutoff_end) & (events["dt"] <= cutoff_end + pd.Timedelta(days=90))]["sys_id"])
    ev_fut_12m = set(events[(events["dt"] > cutoff_end) & (events["dt"] <= cutoff_end + pd.Timedelta(days=365))]["sys_id"])

    df["target_3m"] = df["sys_id"].isin(ev_fut_3m).astype(int) if (cutoff + pd.Timedelta(days=90) <= end_ts) else None
    df["target_12m"] = df["sys_id"].isin(ev_fut_12m).astype(int) if (cutoff + pd.Timedelta(days=365) <= end_ts) else None

    cols = [
        "sys_id", "as_of_date", "pipe_age_years", "route_length_m", "diameter_mm",
        "operating_pressure_mpa", "nominal_thickness_mm", "critical_thickness_mm", "hoop_stress_mpa",
        "is_wet_mineral_wool", "is_channel_laying",
        "events_prev_12m", "events_prev_36m", "events_total_hist", "days_since_last_event",
        "repairs_total_hist", "clamp_repairs_hist", "days_since_last_repair",
        "has_field_inspection", "days_since_inspection", "min_thickness_ratio", "residual_margin_ratio",
        "latest_leak_detected", "latest_leak_confidence", "night_noise_delta_db",
        "zone_freeze_cycles_12m", "zone_frost_depth_cm", "era5_freeze_thaw_days_12m",
        "target_3m", "target_12m",
    ]
    out = df[cols].copy()
    out.columns = pd.Index([str(c) for c in out.columns], dtype="object")
    return out


def materialize_features_layer(
    engine: Engine,
    as_of_dates: Iterable[str] = ("2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2024-09-01", "2024-12-31"),
    dataset_end_date: str = "2025-12-31",
) -> int:
    """Материализует исторические срезы признаков в таблицу feat_predict_dataset."""
    total = 0
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            for d in as_of_dates:
                rows = conn.execute(
                    text("SELECT build_features_as_of(CAST(:d AS DATE), CAST(:end_d AS DATE))"),
                    {"d": d, "end_d": dataset_end_date},
                ).scalar() or 0
                total += int(rows)
        return total

    for d in as_of_dates:
        df_slice = compute_features_dataframe(engine, d, dataset_end_date=dataset_end_date)
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM feat_predict_dataset WHERE as_of_date = :d"), {"d": d})
        df_slice.to_sql("feat_predict_dataset", engine, if_exists="append", index=False)
        total += len(df_slice)
    return total


def seed_operational_tables(engine: Engine) -> None:
    """Создаёт учётные записи RBAC (совместимо с BOOLEAN в PostgreSQL 16 и SQLite) и стартовую серию логгера."""
    is_pg = (engine.dialect.name == "postgresql")
    users_df = pd.DataFrame([
        {"email": "engineer@gidrokontur.local", "role": "engineer", "tenant_id": "heat_water_net", "is_active": True},
        {"email": "manager@gidrokontur.local", "role": "manager", "tenant_id": "heat_water_net", "is_active": True},
        {"email": "1@8131.ru", "role": "admin", "tenant_id": "heat_water_net", "is_active": True},
        {"email": "8131@list.ru", "role": "admin", "tenant_id": "heat_water_net", "is_active": True},
    ])
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM users"))
    users_df.to_sql("users", engine, if_exists="append", index=False)

    base_dt = pd.Timestamp("2024-08-22 03:00:00")
    tel_rows = []
    noise_series = [38.1, 38.4, 38.0, 38.3, 38.7, 38.5, 39.0, 39.4, 40.1, 41.2, 42.6, 44.3, 45.9, 46.8]
    for i, db_val in enumerate(noise_series):
        obs_val = (base_dt + pd.Timedelta(days=i))
        tel_rows.append({
            "telemetry_id": f"TEL-GK1417-{i+1:02d}",
            "logger_id": "LOG-1417-NORTH",
            "sys_id": "GK-SYS-001417",
            "observed_at": obs_val if is_pg else obs_val.strftime("%Y-%m-%d %H:%M:%S"),
            "night_min_noise_db": db_val,
            "noise_spread_db": round(1.7 + 0.12 * i, 2),
            "peak_freq_hz": 720.0 if i < 10 else 1210.0,
            "battery_pct": round(95.0 - 0.3 * i, 1),
            "alert_status": "ALERT_LEAK_SUSPECTED" if db_val >= 43.0 else ("WARNING_NOISE_DRIFT" if db_val >= 40.8 else "NORMAL_BACKGROUND"),
        })
    tel_df = pd.DataFrame(tel_rows)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM logger_telemetry"))
    tel_df.to_sql("logger_telemetry", engine, if_exists="append", index=False)


def run_full_etl(database_url: str | None = None) -> dict[str, int]:
    """Полный сквозной запуск 4-слойного ETL и заполнение операционных таблиц."""
    engine = get_db_engine(database_url)
    started = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    ensure_schema(engine)
    raw_counts = load_raw_layer(engine)
    clean_counts = build_cleaned_and_enriched_layers(engine)
    feat_rows = materialize_features_layer(engine)
    seed_operational_tables(engine)
    finished = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)

    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO etl_runs (started_at, finished_at, rows_pipes, rows_events, rows_inspections, status) "
                "VALUES (:s, :f, :p, :e, :i, 'SUCCESS')"
            ),
            {
                "s": started if engine.dialect.name == "postgresql" else started.strftime("%Y-%m-%d %H:%M:%S"),
                "f": finished if engine.dialect.name == "postgresql" else finished.strftime("%Y-%m-%d %H:%M:%S"),
                "p": raw_counts["raw_pipes"],
                "e": raw_counts["raw_events"],
                "i": raw_counts["raw_inspections"],
            },
        )
    return {**raw_counts, **clean_counts, "feat_predict_dataset": feat_rows}


if __name__ == "__main__":
    summary = run_full_etl()
    print("ETL completed successfully:", summary)
