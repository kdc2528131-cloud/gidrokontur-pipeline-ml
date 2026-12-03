"""Pydantic v2 схемы запросов и ответов REST API ГидроКонтур-МЛ."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class TokenRequest(BaseModel):
    email: str = Field(..., examples=["manager@gidrokontur.local"])
    password: str = Field(..., examples=["gidrokontur-demo-2026"])


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    email: str
    tenant_id: str


class WavVerifyResponse(BaseModel):
    qa_status: str
    is_valid_for_classification: bool
    is_valid_for_localization: bool
    warnings: list[str]
    file_sha256: str | None = None
    pcm_sha256: str | None = None
    duration_s: float | None = None
    sample_rate_hz: int | None = None
    channels: int | None = None
    overload_fraction: float | None = None
    coherence_bandwidth_hz: float | None = None
    coherence_mean: float | None = None
    spoof_probability: float | None = None
    iso_forest_anomaly: bool = False
    already_registered_replay: bool = False


class LocateResponse(BaseModel):
    sys_id: str
    qa_status: str
    is_valid_for_localization: bool
    warnings: list[str]
    predicted_class: str
    class_probabilities: dict[str, float]
    prob_1d_cnn: dict[str, float]
    prob_2d_cnn: dict[str, float]
    pipe_length_m: float
    korteweg_speed_mps: float
    tdoa: dict[str, Any]
    ut_method_note: str


class DiagnoseResponse(BaseModel):
    sys_id: str
    qa_status: str | None = None
    mode: str
    warnings: list[str]
    ut_method: str
    flexural_band: str
    ut_anchors_mm: dict[str, float | None]
    ai_estimated_thickness_mm: float | None
    min_thickness_mm: float
    nominal_thickness_mm: float
    critical_thickness_gost_mm: float
    hoop_stress_mpa: float
    estimated_rul_months: float
    korteweg_speed_mps: float
    confidence: dict[str, float]


class MonitorLoggerRequest(BaseModel):
    telemetry_id: str = Field(..., min_length=3)
    logger_id: str = Field(default="LOG-1417-NORTH")
    sys_id: str = Field(..., examples=["GK-SYS-001417"])
    observed_at: str = Field(default="2024-09-05 03:00:00")
    night_min_noise_db: float = Field(..., ge=0.0, le=130.0)
    noise_spread_db: float = Field(default=2.2, ge=0.0, le=50.0)
    peak_freq_hz: float = Field(default=1180.0, ge=20.0, le=10000.0)
    battery_pct: float = Field(default=91.0, ge=0.0, le=100.0)
    baseline_noise_db: float = Field(default=38.4, ge=0.0, le=100.0)


class MonitorLoggerResponse(BaseModel):
    telemetry_id: str
    sys_id: str
    producer_backend: str
    kafka_consume_stats: dict[str, Any]
    trend_assessment: dict[str, Any]
    history_db_series: list[float]
    online_store_backend: str


class InspectionIngestRequest(BaseModel):
    inspection_id: str = Field(..., min_length=3)
    sys_id: str = Field(..., examples=["GK-SYS-001417"])
    measured_at: str = Field(..., examples=["2024-09-05 11:30:00"])
    recorded_at: str | None = None
    module: str = Field(default="Locate", pattern="^(Locate|Diagnose|Monitor)$")
    ut_a_mm: float | None = Field(default=None, gt=0.0, le=50.0)
    ut_b_mm: float | None = Field(default=None, gt=0.0, le=50.0)
    min_thickness_mm: float | None = Field(default=None, gt=0.0, le=50.0)
    leak_detected: int = Field(default=0, ge=0, le=1)
    leak_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    night_noise_delta_db: float = Field(default=0.0, ge=-20.0, le=60.0)
    engineer_status: str = Field(default="confirmed_leak_and_thinning")
    as_of_rescore_date: str = Field(default="2024-09-06")
    repair_performed: bool = False
    repair_id: str | None = None
    repair_date: str | None = None
    repair_type: str = Field(default="segment_replacement")
    replaced_length_m: float = Field(default=12.0, gt=0.0)
    post_repair_thickness_mm: float | None = Field(default=None, gt=0.0, le=50.0)


class InspectionIngestResponse(BaseModel):
    inspection_id: str
    repair_id: str | None = None
    sys_id: str
    as_of_rescore_date: str
    online_store_backend: str
    online_store_latency_ms: float
    updated_features: dict[str, Any]


class PredictRiskRequest(BaseModel):
    sys_id: str = Field(..., examples=["GK-SYS-001417"])
    as_of_date: str = Field(default="2024-09-01")
    scoring_mode: str = Field(default="online_rescore")
    use_online_store: bool = True


class PredictRiskResponse(BaseModel):
    sys_id: str
    as_of_date: str
    scoring_mode: str
    priority_tier: int
    urgent_dispatch: bool
    dispatch_decision: str
    priority_label: str
    feature_source: str
    feature_read_latency_ms: float
    model_version: str
    algorithm: str
    model_version_3m: str
    algorithm_3m: str
    model_version_12m: str
    algorithm_12m: str
    risk_score_3m: float
    risk_score_12m: float
    gost_heuristic_score_12m: float
    key_features: dict[str, Any]


class TopKItem(BaseModel):
    rank: int
    sys_id: str
    priority_tier: int
    urgent_dispatch: bool
    priority_label: str
    risk_score_12m: float
    risk_score_3m: float
    events_prev_12m: int
    min_thickness_ratio: float
    residual_margin_ratio: float
    latest_leak_detected: int
    night_noise_delta_db: float
    feature_source: str


class TopKResponse(BaseModel):
    as_of_date: str
    model_version: str
    algorithm: str
    model_version_3m: str
    algorithm_3m: str
    model_version_12m: str
    algorithm_12m: str
    total_sections_scored: int
    emergency_count: int
    top_k: list[TopKItem]
    highlighted_section: TopKItem | None = None


class ModelActivateRequest(BaseModel):
    model_version: str = Field(..., examples=["predict_v2_2024_closed_loop"])


class ModelActivateResponse(BaseModel):
    activated_version: str
    module: str
    algorithm: str
    train_cutoff_date: str | None
    metrics: dict[str, Any]
