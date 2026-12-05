"""Интеграционные тесты REST API, веб-панели, RBAC и сквозного замкнутого цикла (Ранг #1 при утечке)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.config import DEFAULT_DB_PATH, WAV_SAMPLES_DIR
from src.etl_pipeline import run_full_etl


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tmp_db = tmp_path / "api_test_catalog.db"
    if DEFAULT_DB_PATH.exists():
        shutil.copy2(DEFAULT_DB_PATH, tmp_db)
    else:
        run_full_etl(f"sqlite:///{tmp_db.as_posix()}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_db.as_posix()}")

    from api.main import app, reset_runtime_state
    from api.security import get_demo_password

    reset_runtime_state()
    with TestClient(app) as client:
        yield client, get_demo_password()
    reset_runtime_state()


def _login(client: TestClient, email: str, password: str) -> dict[str, str]:
    r = client.post("/api/v1/auth/token", json={"email": email, "password": password})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_dashboard_ui_health_and_rbac_enforcement(isolated_client):
    client, pwd = isolated_client
    ui = client.get("/")
    assert ui.status_code == 200 and "ГидроКонтур-МЛ" in ui.text
    assert client.get("/healthz").status_code == 200
    ready = client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["status"] == "ready"
    assert len(client.get("/api/v1/samples/wav").json()["samples"]) >= 5
    assert client.get("/api/v1/samples/wav-audio/demo_gk_001417_leak.wav").status_code == 200
    assert client.get("/static/astana_water_map.html").status_code == 200
    assert client.get("/static/heat_network_data.json").status_code == 200

    assert client.post("/api/v1/auth/token", json={"email": "manager@gidrokontur.local", "password": "bad"}).status_code == 401
    assert client.post("/api/v1/predict/risk", json={"sys_id": "GK-SYS-001417"}).status_code == 401

    eng_hdr = _login(client, "engineer@gidrokontur.local", pwd)
    mgr_hdr = _login(client, "manager@gidrokontur.local", pwd)
    adm_hdr = _login(client, "1@8131.ru", pwd)

    overview = client.get("/api/v1/demo/etl-overview", headers=eng_hdr)
    assert overview.status_code == 200
    funnel = overview.json()["funnel"]
    assert funnel["duplicates_removed"] == 24
    assert funnel["missing_values_total"] == 180
    assert funnel["outliers_corrected"] == 18

    assert client.post("/api/v1/predict/risk", headers=eng_hdr, json={"sys_id": "GK-SYS-001417"}).status_code == 403
    assert client.get("/api/v1/predict/top-k", headers=eng_hdr).status_code == 403
    assert client.post("/api/v1/models/activate", headers=mgr_hdr, json={"model_version": "predict_v2_2024_closed_loop"}).status_code == 403

    act_v2 = client.post("/api/v1/models/activate", headers=adm_hdr, json={"model_version": "predict_v2_2024_closed_loop"})
    assert act_v2.status_code == 200
    r_v2 = client.post("/api/v1/predict/risk", headers=mgr_hdr, json={"sys_id": "GK-SYS-001417"})
    assert r_v2.status_code == 200
    r_v2_j = r_v2.json()
    assert r_v2_j["model_version_3m"] == "predict_lstm_v2"
    assert r_v2_j["model_version_12m"] == "predict_v2_2024_closed_loop"
    assert r_v2_j["urgent_dispatch"] is False

    act_lstm = client.post("/api/v1/models/activate", headers=adm_hdr, json={"model_version": "predict_lstm_v2"})
    assert act_lstm.status_code == 200
    r_lstm = client.post("/api/v1/predict/risk", headers=mgr_hdr, json={"sys_id": "GK-SYS-001417"})
    assert r_lstm.status_code == 200 and 0.0 <= r_lstm.json()["risk_score_3m"] <= 1.0
    # Единый квартальный прогноз (3m) от DualBranchLSTM не зависит от переключения годовой модели 12m
    assert abs(float(r_v2_j["risk_score_3m"]) - float(r_lstm.json()["risk_score_3m"])) < 1e-6


def test_closed_loop_emergency_rank_one_and_post_repair_drop(isolated_client):
    client, pwd = isolated_client
    eng_hdr = _login(client, "engineer@gidrokontur.local", pwd)
    mgr_hdr = _login(client, "manager@gidrokontur.local", pwd)
    adm_hdr = _login(client, "8131@list.ru", pwd)
    sid = "GK-SYS-001417"

    client.post("/api/v1/models/activate", headers=adm_hdr, json={"model_version": "predict_v1_2023"})

    leak_bytes = (WAV_SAMPLES_DIR / "demo_gk_001417_leak.wav").read_bytes()
    clip_bytes = (WAV_SAMPLES_DIR / "136_qa_clipped_overload.wav").read_bytes()
    spoof_bytes = (WAV_SAMPLES_DIR / "156_qa_harmonic_spoof.wav").read_bytes()

    # Anti-Replay
    v1 = client.post("/api/v1/verify/wav", headers=eng_hdr, files={"file": ("leak.wav", leak_bytes, "audio/wav")}, data={"element_id": sid})
    assert v1.status_code == 200 and v1.json()["qa_status"] == "PASS"
    v2 = client.post("/api/v1/verify/wav", headers=eng_hdr, files={"file": ("leak.wav", leak_bytes, "audio/wav")}, data={"element_id": sid})
    assert v2.status_code == 200 and v2.json()["qa_status"] == "REPLAY_DETECTED"

    # Блокировка клиппинга и гармонического спуфинга кодом 422
    assert client.post("/api/v1/locate", headers=eng_hdr, files={"file": ("clip.wav", clip_bytes, "audio/wav")}, data={"sys_id": sid}).status_code == 422
    assert client.post("/api/v1/locate", headers=eng_hdr, files={"file": ("spoof.wav", spoof_bytes, "audio/wav")}, data={"sys_id": sid}).status_code == 422

    loc_ok = client.post("/api/v1/locate", headers=eng_hdr, files={"file": ("leak.wav", leak_bytes, "audio/wav")}, data={"sys_id": sid, "water_temp_c": "95.0"})
    assert loc_ok.status_code == 200
    assert loc_ok.json()["predicted_class"] == "active_leak"
    assert abs(float(loc_ok.json()["tdoa"]["leak_x_m"]) - 34.5) <= 1.5

    # Веб-демо эндпоинт эталонного WAV + ETL-витрина + Diagnose + Monitor Kafka
    etl_r = client.get("/api/v1/demo/etl-overview", headers=eng_hdr)
    assert etl_r.status_code == 200
    etl_d = etl_r.json()
    assert etl_d["funnel"]["raw_rows"] == 6024 and etl_d["funnel"]["clean_rows"] == 6000
    assert len(etl_d["defect_examples"]) >= 5 and len(etl_d["polygon_grid"]) == 36
    assert etl_d["open_meteo_era5_trace"]["raw_climate_2024_03_freeze_days"] == 16
    assert etl_d["open_meteo_era5_trace"]["feat_era5_freeze_thaw_days_12m"] in (35.0, 64.0)

    demo_w = client.post("/api/v1/demo/inspect-sample-wav", headers=eng_hdr, data={"file_name": "demo_gk_001417_leak.wav", "sys_id": sid})
    assert demo_w.status_code == 200 and demo_w.json()["blocked"] is False
    viz = demo_w.json()["signal_viz"]
    assert len(viz["waveform_ch0"]) >= 200 and len(viz["spectrum_db"]) >= 60 and len(viz["spectrogram_32x48"]) == 32
    demo_bad = client.post("/api/v1/demo/inspect-sample-wav", headers=eng_hdr, data={"file_name": "136_qa_clipped_overload.wav", "sys_id": sid})
    assert demo_bad.status_code == 200 and demo_bad.json()["blocked"] is True
    assert len(demo_bad.json()["signal_viz"]["waveform_ch0"]) >= 200
    diag_r = client.post("/api/v1/diagnose", headers=eng_hdr, files={"file": ("leak.wav", leak_bytes, "audio/wav")}, data={"sys_id": sid, "ut_a_mm": "4.2", "ut_b_mm": "4.5"})
    assert diag_r.status_code == 200 and diag_r.json()["mode"] == "STEREO_FULL"
    mon_r = client.post("/api/v1/monitor/loggers", headers=eng_hdr, json={"telemetry_id": "TEL-API-01", "sys_id": sid, "night_min_noise_db": 47.1})
    assert mon_r.status_code == 200 and mon_r.json()["trend_assessment"]["alert"] is True

    # Полевое подтверждение активной утечки -> Ранг обязан стать #1!
    client.post("/api/v1/inspections", headers=eng_hdr, json={
        "inspection_id": "INSP-E2E-1", "sys_id": sid, "measured_at": "2024-09-05 12:00:00",
        "min_thickness_mm": 3.35, "leak_detected": 1, "leak_confidence": 0.96,
        "night_noise_delta_db": 8.4, "as_of_rescore_date": "2024-09-06",
    }).raise_for_status()

    topk_leak = client.get(f"/api/v1/predict/top-k?as_of_date=2024-09-06&k=10&highlight_sys_id={sid}&use_online_overlay=true", headers=mgr_hdr).json()
    assert topk_leak["highlighted_section"]["rank"] == 1
    assert topk_leak["highlighted_section"]["priority_tier"] == 1
    assert topk_leak["highlighted_section"]["urgent_dispatch"] is True
    assert topk_leak["model_version_3m"] == "predict_lstm_v2"

    # После замены участка на 7.0 мм флаг срочного выезда сбрасывается и ранг опускается далеко из топа
    client.post("/api/v1/inspections", headers=eng_hdr, json={
        "inspection_id": "INSP-E2E-2", "sys_id": sid, "measured_at": "2024-09-10 17:00:00",
        "min_thickness_mm": 7.0, "leak_detected": 0, "leak_confidence": 0.0,
        "night_noise_delta_db": 0.1, "as_of_rescore_date": "2024-09-11",
        "repair_performed": True, "repair_type": "segment_replacement", "post_repair_thickness_mm": 7.0,
    }).raise_for_status()

    topk_rep = client.get(f"/api/v1/predict/top-k?as_of_date=2024-09-11&k=10&highlight_sys_id={sid}&use_online_overlay=true", headers=mgr_hdr).json()
    assert topk_rep["highlighted_section"]["priority_tier"] == 2
    assert topk_rep["highlighted_section"]["urgent_dispatch"] is False
    assert topk_rep["highlighted_section"]["rank"] > 200
