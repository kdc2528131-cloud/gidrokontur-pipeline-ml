-- =============================================================================
-- ГидроКонтур-МЛ — SQL-функция исторической материализации Offline Feature Store
-- Формирует срез признаков строго на дату p_as_of_date (0 утечек из будущего)
-- =============================================================================

CREATE OR REPLACE FUNCTION build_features_as_of(
    p_as_of_date DATE,
    p_dataset_end_date DATE DEFAULT DATE '2025-12-31'
)
RETURNS INTEGER AS $$
DECLARE
    inserted_rows INTEGER;
    v_cutoff_ts TIMESTAMP := (p_as_of_date + INTERVAL '1 day') - INTERVAL '1 second';
BEGIN
    DELETE FROM feat_predict_dataset WHERE as_of_date = p_as_of_date;

    INSERT INTO feat_predict_dataset (
        sys_id, as_of_date, pipe_age_years, route_length_m, diameter_mm,
        operating_pressure_mpa, nominal_thickness_mm, critical_thickness_mm, hoop_stress_mpa,
        is_wet_mineral_wool, is_channel_laying,
        events_prev_12m, events_prev_36m, events_total_hist, days_since_last_event,
        repairs_total_hist, clamp_repairs_hist, days_since_last_repair,
        has_field_inspection, days_since_inspection, min_thickness_ratio, residual_margin_ratio,
        latest_leak_detected, latest_leak_confidence, night_noise_delta_db,
        zone_freeze_cycles_12m, zone_frost_depth_cm, era5_freeze_thaw_days_12m, target_3m, target_12m
    )
    WITH clim_zone AS (
        SELECT
            climate_zone,
            COALESCE(SUM(freeze_thaw_cycles), 12) AS freeze_cycles_12m,
            COALESCE(MAX(soil_frost_depth_cm), 95.0) AS max_frost_cm,
            COALESCE(SUM(era5_freeze_thaw_days), 0.0) AS era5_days_12m
        FROM raw_climate
        WHERE (TO_DATE(year_month || '-01', 'YYYY-MM-DD') + INTERVAL '1 month - 1 day') > (p_as_of_date - INTERVAL '365 days')
          AND (TO_DATE(year_month || '-01', 'YYYY-MM-DD') + INTERVAL '1 month - 1 day') <= p_as_of_date
        GROUP BY climate_zone
    ),
    ev_hist AS (
        SELECT
            sys_id,
            COUNT(*) FILTER (WHERE event_date > (v_cutoff_ts - INTERVAL '365 days')) AS ev_12m,
            COUNT(*) FILTER (WHERE event_date > (v_cutoff_ts - INTERVAL '1095 days')) AS ev_36m,
            COUNT(*) AS ev_total,
            GREATEST(0.0, EXTRACT(EPOCH FROM (v_cutoff_ts - MAX(event_date))) / 86400.0) AS days_last_ev
        FROM clean_events
        WHERE event_date <= v_cutoff_ts
        GROUP BY sys_id
    ),
    rep_hist AS (
        SELECT
            sys_id,
            COUNT(*) AS rep_total,
            COUNT(*) FILTER (WHERE repair_type = 'clamp_repair') AS clamp_total,
            MAX(repair_date) AS last_rep_dt,
            GREATEST(0.0, EXTRACT(EPOCH FROM (v_cutoff_ts - MAX(repair_date))) / 86400.0) AS days_last_rep,
            (ARRAY_AGG(post_repair_thickness_mm ORDER BY repair_date DESC))[1] AS last_rep_thickness,
            (ARRAY_AGG(repair_type ORDER BY repair_date DESC))[1] AS last_rep_type
        FROM clean_repairs
        WHERE repair_date <= v_cutoff_ts
        GROUP BY sys_id
    ),
    insp_hist AS (
        SELECT DISTINCT ON (sys_id)
            sys_id,
            measured_at,
            min_thickness_mm,
            leak_detected,
            leak_confidence,
            night_noise_delta_db
        FROM clean_inspections
        WHERE measured_at <= v_cutoff_ts
          AND recorded_at <= v_cutoff_ts
        ORDER BY sys_id, measured_at DESC
    ),
    ev_future AS (
        SELECT
            sys_id,
            MAX(CASE WHEN event_date <= (v_cutoff_ts + INTERVAL '90 days') THEN 1 ELSE 0 END) AS fut_3m,
            1 AS fut_12m
        FROM clean_events
        WHERE event_date > v_cutoff_ts
          AND event_date <= (v_cutoff_ts + INTERVAL '365 days')
        GROUP BY sys_id
    ),
    calc AS (
        SELECT
            p.sys_id,
            p.route_length_m,
            p.supply_diameter_mm,
            p.operating_pressure_mpa,
            p.nominal_thickness_mm,
            p.insulation_type,
            p.laying_method,
            e.critical_thickness_mm,
            GREATEST(0.0, EXTRACT(YEAR FROM p_as_of_date) - p.construction_year) AS age_yrs,
            eh.ev_12m, eh.ev_36m, eh.ev_total, eh.days_last_ev,
            rh.rep_total, rh.clamp_total, rh.days_last_rep, rh.last_rep_dt, rh.last_rep_thickness, rh.last_rep_type,
            ih.measured_at AS last_insp_dt, ih.min_thickness_mm, ih.leak_detected, ih.leak_confidence, ih.night_noise_delta_db,
            COALESCE(cz.freeze_cycles_12m, 28.0) AS freeze_12m,
            COALESCE(cz.max_frost_cm, 95.0) AS frost_cm,
            COALESCE(cz.era5_days_12m, 0.0) AS era5_12m,
            ef.fut_3m, ef.fut_12m,
            (rh.last_rep_dt IS NOT NULL AND (ih.measured_at IS NULL OR rh.last_rep_dt >= ih.measured_at)) AS repaired_after
        FROM clean_pipes p
        JOIN enriched_pipe_sections e ON e.sys_id = p.sys_id
        LEFT JOIN clim_zone cz ON cz.climate_zone = p.climate_zone
        LEFT JOIN ev_hist eh ON eh.sys_id = p.sys_id
        LEFT JOIN rep_hist rh ON rh.sys_id = p.sys_id
        LEFT JOIN insp_hist ih ON ih.sys_id = p.sys_id
        LEFT JOIN ev_future ef ON ef.sys_id = p.sys_id
    ),
    eff AS (
        SELECT
            c.*,
            CASE
                WHEN c.repaired_after THEN COALESCE(c.last_rep_thickness, c.nominal_thickness_mm)
                WHEN c.min_thickness_mm IS NOT NULL THEN c.min_thickness_mm
                ELSE GREATEST(c.critical_thickness_mm * 1.05, c.nominal_thickness_mm * (1.0 - LEAST(0.38, c.age_yrs * 0.0065)))
            END AS eff_thk
        FROM calc c
    )
    SELECT
        sys_id,
        p_as_of_date,
        age_yrs,
        route_length_m,
        supply_diameter_mm,
        operating_pressure_mpa,
        nominal_thickness_mm,
        critical_thickness_mm,
        ROUND(((operating_pressure_mpa * supply_diameter_mm) / (2.0 * GREATEST(1.2, eff_thk)))::numeric, 3),
        CASE WHEN insulation_type IN ('mineral_wool', 'mineral_wool_100', 'mineral_wool_125') THEN 1 ELSE 0 END,
        CASE WHEN laying_method IN ('channel', 'underground_channel') THEN 1 ELSE 0 END,
        COALESCE(ev_12m, 0),
        COALESCE(ev_36m, 0),
        COALESCE(ev_total, 0),
        COALESCE(days_last_ev, 9999.0),
        COALESCE(rep_total, 0),
        COALESCE(clamp_total, 0),
        COALESCE(days_last_rep, 9999.0),
        CASE WHEN last_insp_dt IS NOT NULL THEN 1 ELSE 0 END,
        GREATEST(0.0, COALESCE(EXTRACT(EPOCH FROM (v_cutoff_ts - last_insp_dt)) / 86400.0, 9999.0)),
        ROUND(LEAST(1.1, GREATEST(0.25, eff_thk / nominal_thickness_mm))::numeric, 4),
        ROUND(((eff_thk - critical_thickness_mm) / GREATEST(1.0, nominal_thickness_mm))::numeric, 4),
        CASE WHEN repaired_after THEN 0 ELSE COALESCE(leak_detected, 0) END,
        CASE WHEN repaired_after THEN 0.0 ELSE COALESCE(leak_confidence, 0.0) END,
        CASE WHEN repaired_after THEN 0.0 ELSE COALESCE(night_noise_delta_db, 0.0) END,
        freeze_12m,
        frost_cm,
        era5_12m,
        CASE WHEN (p_as_of_date + INTERVAL '90 days') <= p_dataset_end_date THEN COALESCE(fut_3m, 0) ELSE NULL END,
        CASE WHEN (p_as_of_date + INTERVAL '365 days') <= p_dataset_end_date THEN COALESCE(fut_12m, 0) ELSE NULL END
    FROM eff;

    GET DIAGNOSTICS inserted_rows = ROW_COUNT;
    RETURN inserted_rows;
END;
$$ LANGUAGE plpgsql;
