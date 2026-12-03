-- =============================================================================
-- ГидроКонтур-МЛ — Схема хранилища PostgreSQL 16 (4 логических слоя + MLOps)
-- Реализует: Raw Layer -> Cleaned Layer -> Enriched Layer -> Features Layer
-- Нормативы: СП 124.13330.2012, СП 31.13330.2021, ГОСТ 32388-2013
-- =============================================================================

-- 1. RAW LAYER (Неизменяемые сырые загрузки паспортов, дефектов, ремонтов и погоды)
CREATE TABLE IF NOT EXISTS raw_pipes (
    element_id              TEXT PRIMARY KEY,
    segment_id              TEXT NOT NULL,
    climate_zone            TEXT NOT NULL,
    route_length_m          DOUBLE PRECISION,
    supply_diameter_mm      DOUBLE PRECISION,
    return_diameter_mm      DOUBLE PRECISION,
    construction_year       DOUBLE PRECISION,
    pipe_count              DOUBLE PRECISION,
    material                TEXT,
    laying_method           TEXT,
    insulation_type         TEXT,
    nominal_thickness_mm    DOUBLE PRECISION,
    operating_pressure_mpa  DOUBLE PRECISION,
    data_origin             TEXT NOT NULL DEFAULT 'benchmark',
    ingested_at             TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw_events (
    event_id                TEXT PRIMARY KEY,
    element_id              TEXT NOT NULL,
    segment_id              TEXT,
    event_detected_at       TIMESTAMP NOT NULL,
    event_class             TEXT,
    confirmation_status     TEXT,
    data_origin             TEXT NOT NULL DEFAULT 'benchmark',
    ingested_at             TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw_repairs (
    repair_id                  TEXT PRIMARY KEY,
    element_id                 TEXT NOT NULL,
    repair_date                DATE NOT NULL,
    repair_type                TEXT NOT NULL,
    replaced_length_m          DOUBLE PRECISION,
    post_repair_thickness_mm   DOUBLE PRECISION,
    data_origin                TEXT NOT NULL DEFAULT 'benchmark',
    ingested_at                TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw_inspections (
    inspection_id           TEXT PRIMARY KEY,
    element_id              TEXT NOT NULL,
    measured_at             TIMESTAMP NOT NULL,
    recorded_at             TIMESTAMP NOT NULL,
    module                  TEXT NOT NULL CHECK (module IN ('Locate', 'Diagnose', 'Monitor')),
    ut_a_mm                 DOUBLE PRECISION,
    ut_b_mm                 DOUBLE PRECISION,
    min_thickness_mm        DOUBLE PRECISION,
    leak_detected           INTEGER,
    leak_confidence         DOUBLE PRECISION,
    night_noise_delta_db    DOUBLE PRECISION,
    engineer_status         TEXT,
    data_origin             TEXT NOT NULL DEFAULT 'benchmark',
    ingested_at             TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw_climate (
    year_month              TEXT NOT NULL,
    climate_zone            TEXT NOT NULL,
    ambient_temp_mean_c     DOUBLE PRECISION NOT NULL,
    freeze_thaw_cycles      INTEGER NOT NULL,
    soil_frost_depth_cm     DOUBLE PRECISION NOT NULL,
    era5_temp_mean_c        DOUBLE PRECISION,
    era5_freeze_thaw_days   DOUBLE PRECISION,
    era5_source_url         TEXT,
    data_origin             TEXT NOT NULL DEFAULT 'web_scraper',
    PRIMARY KEY (year_month, climate_zone)
);

CREATE TABLE IF NOT EXISTS raw_wav_registry (
    wav_id                  TEXT PRIMARY KEY,
    file_name               TEXT NOT NULL,
    element_id              TEXT NOT NULL,
    file_sha256             TEXT NOT NULL,
    pcm_sha256              TEXT NOT NULL UNIQUE,
    qa_status               TEXT NOT NULL,
    overload_fraction       DOUBLE PRECISION,
    coherence_bw_hz         DOUBLE PRECISION,
    spoof_prob              DOUBLE PRECISION,
    wave_speed_mps          DOUBLE PRECISION,
    recorded_at             TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    data_origin             TEXT NOT NULL DEFAULT 'benchmark'
);

CREATE TABLE IF NOT EXISTS etl_runs (
    run_id                  SERIAL PRIMARY KEY,
    started_at              TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at             TIMESTAMP,
    rows_pipes              INTEGER,
    rows_events             INTEGER,
    rows_inspections        INTEGER,
    status                  TEXT NOT NULL
);

-- 2. CLEANED LAYER (Очистка пропусков, выбросов, дедупликация и контроль recorded_at >= measured_at)
CREATE TABLE IF NOT EXISTS clean_pipes (
    sys_id                  TEXT PRIMARY KEY,
    segment_id              TEXT NOT NULL,
    climate_zone            TEXT NOT NULL,
    route_length_m          DOUBLE PRECISION NOT NULL,
    supply_diameter_mm      DOUBLE PRECISION NOT NULL,
    return_diameter_mm      DOUBLE PRECISION NOT NULL,
    construction_year       INTEGER NOT NULL,
    pipe_count              INTEGER NOT NULL,
    material                TEXT NOT NULL,
    laying_method           TEXT NOT NULL,
    insulation_type         TEXT NOT NULL,
    nominal_thickness_mm    DOUBLE PRECISION NOT NULL,
    operating_pressure_mpa  DOUBLE PRECISION NOT NULL,
    data_origin             TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clean_events (
    event_id                TEXT PRIMARY KEY,
    sys_id                  TEXT NOT NULL REFERENCES clean_pipes(sys_id),
    event_date              TIMESTAMP NOT NULL,
    event_class             TEXT NOT NULL,
    data_origin             TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clean_repairs (
    repair_id                  TEXT PRIMARY KEY,
    sys_id                     TEXT NOT NULL REFERENCES clean_pipes(sys_id),
    repair_date                TIMESTAMP NOT NULL,
    repair_type                TEXT NOT NULL,
    replaced_length_m          DOUBLE PRECISION NOT NULL,
    post_repair_thickness_mm   DOUBLE PRECISION NOT NULL,
    data_origin                TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS clean_inspections (
    inspection_id           TEXT PRIMARY KEY,
    sys_id                  TEXT NOT NULL REFERENCES clean_pipes(sys_id),
    measured_at             TIMESTAMP NOT NULL,
    recorded_at             TIMESTAMP NOT NULL,
    module                  TEXT NOT NULL,
    ut_a_mm                 DOUBLE PRECISION,
    ut_b_mm                 DOUBLE PRECISION,
    min_thickness_mm        DOUBLE PRECISION,
    leak_detected           INTEGER NOT NULL DEFAULT 0,
    leak_confidence         DOUBLE PRECISION,
    night_noise_delta_db    DOUBLE PRECISION,
    engineer_status         TEXT NOT NULL,
    data_origin             TEXT NOT NULL,
    CHECK (recorded_at >= measured_at)
);

-- 3. ENRICHED LAYER (Расчёт отбраковочной толщины ГОСТ 32388, кольцевых напряжений, c_K и RUL)
CREATE TABLE IF NOT EXISTS enriched_pipe_sections (
    sys_id                  TEXT PRIMARY KEY REFERENCES clean_pipes(sys_id),
    segment_id              TEXT NOT NULL,
    climate_zone            TEXT NOT NULL,
    material                TEXT NOT NULL,
    laying_method           TEXT NOT NULL,
    insulation_type         TEXT NOT NULL,
    route_length_m          DOUBLE PRECISION NOT NULL,
    diameter_mm             DOUBLE PRECISION NOT NULL,
    operating_pressure_mpa  DOUBLE PRECISION NOT NULL,
    pipe_age_years_2026     INTEGER NOT NULL,
    nominal_thickness_mm    DOUBLE PRECISION NOT NULL,
    critical_thickness_mm   DOUBLE PRECISION NOT NULL,
    hoop_stress_mpa         DOUBLE PRECISION NOT NULL,
    korteweg_speed_mps      DOUBLE PRECISION NOT NULL,
    latest_min_thickness_mm DOUBLE PRECISION,
    estimated_rul_months    DOUBLE PRECISION,
    zone_freeze_index       DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    era5_freeze_thaw_days_2024 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    updated_at              TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 4. FEATURES LAYER (Offline Feature Store на строгий хронологический срез as_of_date)
CREATE TABLE IF NOT EXISTS feat_predict_dataset (
    sys_id                  TEXT NOT NULL REFERENCES clean_pipes(sys_id),
    as_of_date              DATE NOT NULL,
    pipe_age_years          DOUBLE PRECISION NOT NULL,
    route_length_m          DOUBLE PRECISION NOT NULL,
    diameter_mm             DOUBLE PRECISION NOT NULL,
    operating_pressure_mpa  DOUBLE PRECISION NOT NULL,
    nominal_thickness_mm    DOUBLE PRECISION NOT NULL,
    critical_thickness_mm   DOUBLE PRECISION NOT NULL,
    hoop_stress_mpa         DOUBLE PRECISION NOT NULL,
    is_wet_mineral_wool     INTEGER NOT NULL DEFAULT 0,
    is_channel_laying       INTEGER NOT NULL DEFAULT 0,
    events_prev_12m         INTEGER NOT NULL,
    events_prev_36m         INTEGER NOT NULL,
    events_total_hist       INTEGER NOT NULL,
    days_since_last_event   DOUBLE PRECISION NOT NULL,
    repairs_total_hist      INTEGER NOT NULL,
    clamp_repairs_hist      INTEGER NOT NULL,
    days_since_last_repair  DOUBLE PRECISION NOT NULL,
    has_field_inspection    INTEGER NOT NULL DEFAULT 0,
    days_since_inspection   DOUBLE PRECISION NOT NULL,
    min_thickness_ratio     DOUBLE PRECISION NOT NULL,
    residual_margin_ratio   DOUBLE PRECISION NOT NULL,
    latest_leak_detected    INTEGER NOT NULL DEFAULT 0,
    latest_leak_confidence  DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    night_noise_delta_db    DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    zone_freeze_cycles_12m  DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    zone_frost_depth_cm     DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    era5_freeze_thaw_days_12m DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    target_3m               INTEGER,
    target_12m              INTEGER,
    PRIMARY KEY (sys_id, as_of_date)
);

CREATE INDEX IF NOT EXISTS idx_feat_predict_as_of ON feat_predict_dataset(as_of_date);

-- 5. ОПЕРАЦИОННЫЕ ТАБЛИЦЫ (RBAC, телеметрия логгеров Kafka, снэпшоты скоринга, реестр моделей)
CREATE TABLE IF NOT EXISTS users (
    user_id                 SERIAL PRIMARY KEY,
    email                   TEXT UNIQUE NOT NULL,
    role                    TEXT NOT NULL CHECK (role IN ('engineer', 'manager', 'admin')),
    tenant_id               TEXT NOT NULL DEFAULT 'heat_water_net',
    is_active               BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS logger_telemetry (
    telemetry_id            TEXT PRIMARY KEY,
    logger_id               TEXT NOT NULL,
    sys_id                  TEXT NOT NULL REFERENCES clean_pipes(sys_id),
    observed_at             TIMESTAMP NOT NULL,
    night_min_noise_db      DOUBLE PRECISION NOT NULL,
    noise_spread_db         DOUBLE PRECISION NOT NULL,
    peak_freq_hz            DOUBLE PRECISION NOT NULL,
    baseline_noise_db       DOUBLE PRECISION NOT NULL DEFAULT 38.4,
    battery_pct             DOUBLE PRECISION NOT NULL,
    alert_status            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predict_snapshots (
    snapshot_id             SERIAL PRIMARY KEY,
    sys_id                  TEXT NOT NULL REFERENCES clean_pipes(sys_id),
    scored_at               TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    as_of_date              DATE NOT NULL,
    scoring_mode            TEXT NOT NULL,
    model_version           TEXT NOT NULL,
    priority_tier           INTEGER NOT NULL DEFAULT 2,
    risk_score_3m           DOUBLE PRECISION NOT NULL,
    risk_score_12m           DOUBLE PRECISION NOT NULL,
    rank_position           INTEGER
);

CREATE TABLE IF NOT EXISTS model_registry (
    model_version           TEXT PRIMARY KEY,
    module                  TEXT NOT NULL,
    algorithm               TEXT NOT NULL,
    trained_at              TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    train_cutoff_date       DATE,
    metrics_json            TEXT NOT NULL,
    artifact_path           TEXT NOT NULL,
    is_active               BOOLEAN NOT NULL DEFAULT FALSE
);

-- Миграция существующих схем для сквозной трассировки Open-Meteo ERA5 (2024)
ALTER TABLE raw_climate ADD COLUMN IF NOT EXISTS era5_temp_mean_c DOUBLE PRECISION;
ALTER TABLE raw_climate ADD COLUMN IF NOT EXISTS era5_freeze_thaw_days DOUBLE PRECISION;
ALTER TABLE raw_climate ADD COLUMN IF NOT EXISTS era5_source_url TEXT;
ALTER TABLE enriched_pipe_sections ADD COLUMN IF NOT EXISTS era5_freeze_thaw_days_2024 DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE feat_predict_dataset ADD COLUMN IF NOT EXISTS era5_freeze_thaw_days_12m DOUBLE PRECISION NOT NULL DEFAULT 0.0;
ALTER TABLE logger_telemetry ADD COLUMN IF NOT EXISTS baseline_noise_db DOUBLE PRECISION NOT NULL DEFAULT 38.4;
