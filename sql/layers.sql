-- =============================================================================
-- ГидроКонтур-МЛ — Построение логических слоёв данных в PostgreSQL 16
-- Преобразование: Raw Layer -> Cleaned Layer -> Enriched Layer
-- =============================================================================

-- 1. CLEANED LAYER: медианная импутация пропусков, фильтрация выбросов и дедупликация
INSERT INTO clean_pipes (
    sys_id, segment_id, climate_zone, route_length_m, supply_diameter_mm, return_diameter_mm,
    construction_year, pipe_count, material, laying_method, insulation_type,
    nominal_thickness_mm, operating_pressure_mpa, data_origin
)
WITH medians AS (
    SELECT
        COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY route_length_m), 60.0) AS med_len,
        COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY supply_diameter_mm), 200.0) AS med_diam,
        COALESCE(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY construction_year), 1998) AS med_year
    FROM raw_pipes
    WHERE route_length_m > 0 AND route_length_m <= 1500
)
SELECT DISTINCT ON (p.element_id)
    p.element_id,
    p.segment_id,
    COALESCE(NULLIF(p.climate_zone, ''), 'ZONE_CENTRAL_PLATEAU'),
    LEAST(1500.0, GREATEST(2.0, COALESCE(NULLIF(p.route_length_m, 0), m.med_len))),
    LEAST(1400.0, GREATEST(25.0, COALESCE(NULLIF(p.supply_diameter_mm, 0), m.med_diam))),
    LEAST(1400.0, GREATEST(25.0, COALESCE(NULLIF(p.return_diameter_mm, 0), COALESCE(NULLIF(p.supply_diameter_mm, 0), m.med_diam)))),
    CAST(LEAST(2025, GREATEST(1955, COALESCE(p.construction_year, m.med_year))) AS INTEGER),
    CAST(COALESCE(p.pipe_count, 2) AS INTEGER),
    COALESCE(NULLIF(p.material, ''), 'steel'),
    COALESCE(NULLIF(p.laying_method, ''), 'channel'),
    COALESCE(NULLIF(p.insulation_type, ''), 'mineral_wool'),
    LEAST(30.0, GREATEST(2.0, COALESCE(p.nominal_thickness_mm, 6.0))),
    LEAST(4.0, GREATEST(0.2, COALESCE(p.operating_pressure_mpa, 1.2))),
    p.data_origin
FROM raw_pipes p CROSS JOIN medians m
ORDER BY p.element_id
ON CONFLICT (sys_id) DO UPDATE SET
    material = EXCLUDED.material,
    supply_diameter_mm = EXCLUDED.supply_diameter_mm,
    insulation_type = EXCLUDED.insulation_type,
    route_length_m = EXCLUDED.route_length_m,
    construction_year = EXCLUDED.construction_year,
    nominal_thickness_mm = EXCLUDED.nominal_thickness_mm,
    operating_pressure_mpa = EXCLUDED.operating_pressure_mpa;

INSERT INTO clean_events (event_id, sys_id, event_date, event_class, data_origin)
SELECT DISTINCT ON (e.event_id)
    e.event_id, e.element_id, e.event_detected_at, COALESCE(e.event_class, 'damage'), e.data_origin
FROM raw_events e
INNER JOIN clean_pipes p ON p.sys_id = e.element_id
ORDER BY e.event_id
ON CONFLICT (event_id) DO NOTHING;

INSERT INTO clean_repairs (repair_id, sys_id, repair_date, repair_type, replaced_length_m, post_repair_thickness_mm, data_origin)
SELECT DISTINCT ON (r.repair_id)
    r.repair_id, r.element_id, CAST(r.repair_date AS TIMESTAMP), r.repair_type,
    COALESCE(r.replaced_length_m, 12.0), COALESCE(r.post_repair_thickness_mm, p.nominal_thickness_mm), r.data_origin
FROM raw_repairs r
INNER JOIN clean_pipes p ON p.sys_id = r.element_id
ORDER BY r.repair_id
ON CONFLICT (repair_id) DO NOTHING;

INSERT INTO clean_inspections (
    inspection_id, sys_id, measured_at, recorded_at, module,
    ut_a_mm, ut_b_mm, min_thickness_mm, leak_detected, leak_confidence,
    night_noise_delta_db, engineer_status, data_origin
)
SELECT DISTINCT ON (i.inspection_id)
    i.inspection_id, i.element_id, i.measured_at, GREATEST(i.measured_at, i.recorded_at), i.module,
    i.ut_a_mm, i.ut_b_mm, i.min_thickness_mm, COALESCE(i.leak_detected, 0),
    COALESCE(i.leak_confidence, 0.0), COALESCE(i.night_noise_delta_db, 0.0),
    COALESCE(i.engineer_status, 'normal_verified'), i.data_origin
FROM raw_inspections i
INNER JOIN clean_pipes p ON p.sys_id = i.element_id
WHERE i.recorded_at >= i.measured_at
ORDER BY i.inspection_id
ON CONFLICT (inspection_id) DO NOTHING;

-- 2. ENRICHED LAYER: расчёт отбраковочной толщины по ГОСТ 32388, скорости Кортевега c_K и RUL
INSERT INTO enriched_pipe_sections (
    sys_id, segment_id, climate_zone, material, laying_method, insulation_type,
    route_length_m, diameter_mm, operating_pressure_mpa,
    pipe_age_years_2026, nominal_thickness_mm, critical_thickness_mm, hoop_stress_mpa,
    korteweg_speed_mps, latest_min_thickness_mm, estimated_rul_months, zone_freeze_index,
    era5_freeze_thaw_days_2024
)
WITH latest_insp AS (
    SELECT DISTINCT ON (sys_id) sys_id, min_thickness_mm
    FROM clean_inspections
    WHERE min_thickness_mm IS NOT NULL
    ORDER BY sys_id, measured_at DESC
),
zone_clim AS (
    SELECT
        climate_zone,
        COALESCE(AVG(freeze_thaw_cycles), 3.0) AS avg_cycles,
        COALESCE(SUM(era5_freeze_thaw_days), 0.0) AS era5_days_2024
    FROM raw_climate
    GROUP BY climate_zone
)
SELECT
    p.sys_id,
    p.segment_id,
    p.climate_zone,
    p.material,
    p.laying_method,
    p.insulation_type,
    p.route_length_m,
    p.supply_diameter_mm,
    p.operating_pressure_mpa,
    GREATEST(1, 2026 - p.construction_year),
    p.nominal_thickness_mm,
    calc.critical_mm,
    ROUND(((p.operating_pressure_mpa * p.supply_diameter_mm) / (2.0 * GREATEST(1.0, COALESCE(li.min_thickness_mm, p.nominal_thickness_mm * 0.88))))::numeric, 2),
    CASE
        WHEN p.material = 'hdpe' THEN 420.0
        WHEN p.material = 'cast_iron' THEN 1130.0
        ELSE 1280.0
    END,
    COALESCE(li.min_thickness_mm, ROUND((p.nominal_thickness_mm * 0.88)::numeric, 2)),
    ROUND((GREATEST(0.0, calc.wall_mm - calc.critical_mm) * 12.0 / mat.loss_per_year)::numeric, 1),
    COALESCE(zc.avg_cycles, 3.0),
    COALESCE(zc.era5_days_2024, 0.0)
FROM clean_pipes p
LEFT JOIN latest_insp li ON li.sys_id = p.sys_id
CROSS JOIN LATERAL (
    SELECT CASE p.material WHEN 'hdpe' THEN 22.0 WHEN 'cast_iron' THEN 95.0
               WHEN 'galvanized_steel' THEN 140.0 ELSE 145.0 END AS allowable_mpa,
           0.17 * CASE p.insulation_type WHEN 'ppu_foam' THEN 0.75 WHEN 'polymer_concrete' THEN 1.05
                      WHEN 'mineral_wool' THEN 1.55 ELSE 1.35 END
                * CASE WHEN 2026 - p.construction_year > 18 THEN 1.25 ELSE 1.0 END AS loss_per_year
) mat
CROSS JOIN LATERAL (
    SELECT ROUND(((p.operating_pressure_mpa * p.supply_diameter_mm)
                / (2.0 * mat.allowable_mpa * 0.90 + p.operating_pressure_mpa) + 1.5)::numeric, 3) AS critical_mm,
           COALESCE(li.min_thickness_mm, ROUND((p.nominal_thickness_mm * 0.88)::numeric, 2)) AS wall_mm
) calc
LEFT JOIN zone_clim zc ON zc.climate_zone = p.climate_zone
ON CONFLICT (sys_id) DO UPDATE SET
    material = EXCLUDED.material,
    insulation_type = EXCLUDED.insulation_type,
    diameter_mm = EXCLUDED.diameter_mm,
    operating_pressure_mpa = EXCLUDED.operating_pressure_mpa,
    pipe_age_years_2026 = EXCLUDED.pipe_age_years_2026,
    nominal_thickness_mm = EXCLUDED.nominal_thickness_mm,
    critical_thickness_mm = EXCLUDED.critical_thickness_mm,
    latest_min_thickness_mm = EXCLUDED.latest_min_thickness_mm,
    hoop_stress_mpa = EXCLUDED.hoop_stress_mpa,
    estimated_rul_months = EXCLUDED.estimated_rul_months,
    era5_freeze_thaw_days_2024 = EXCLUDED.era5_freeze_thaw_days_2024,
    updated_at = CURRENT_TIMESTAMP;
