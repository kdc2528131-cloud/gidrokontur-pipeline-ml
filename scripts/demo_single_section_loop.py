"""
Сквозная верификация замкнутого цикла MLOps (Closed-Loop) на эталонном участке GK-SYS-001417.
Поддерживает два режима запуска:
  1. Автономный режим (FastAPI TestClient поверх изолированной копии БД);
  2. Живой контейнерный режим (--live-url http://localhost:8000 или LIVE_API_URL) поверх реальных
     контейнеров PostgreSQL 16 + Redis 7 + Apache Kafka 3.8 в Docker Compose / GitHub Actions CI.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
from fastapi.testclient import TestClient

from src.config import DEFAULT_DB_PATH, MODELS_DIR, PROCESSED_DIR, VAR_DIR, WAV_SAMPLES_DIR

DEMO_SYS_ID = "GK-SYS-001417"


def _auth_header(client: Any, email: str, password: str) -> dict[str, str]:
    resp = client.post("/api/v1/auth/token", json={"email": email, "password": password})
    resp.raise_for_status()
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _execute_5_stage_flow(client: Any, password: str) -> dict[str, Any]:
    eng_hdr = _auth_header(client, "engineer@gidrokontur.local", password)
    mgr_hdr = _auth_header(client, "manager@gidrokontur.local", password)
    adm_hdr = _auth_header(client, "1@8131.ru", password)

    # Убеждаемся, что стартуем с базовой модели v1
    client.post("/api/v1/models/activate", headers=adm_hdr, json={"model_version": "predict_v1_2023"}).raise_for_status()

    # ЭТАП 1 (2024-09-01): Базовый рейтинг v1 + проверка RBAC (403 для инженера)
    rbac_probe = client.post(
        "/api/v1/predict/risk",
        headers=eng_hdr,
        json={"sys_id": DEMO_SYS_ID, "as_of_date": "2024-09-01", "scoring_mode": "baseline"},
    )
    assert rbac_probe.status_code == 403, f"Expected 403 for engineer, got {rbac_probe.status_code}"

    base_risk = client.post(
        "/api/v1/predict/risk",
        headers=mgr_hdr,
        json={"sys_id": DEMO_SYS_ID, "as_of_date": "2024-09-01", "scoring_mode": "baseline", "use_online_store": False},
    )
    base_risk.raise_for_status()
    base_risk_j = base_risk.json()

    base_topk = client.get(
        f"/api/v1/predict/top-k?as_of_date=2024-09-01&k=15&highlight_sys_id={DEMO_SYS_ID}&use_online_overlay=false",
        headers=mgr_hdr,
    )
    base_topk.raise_for_status()
    base_topk_j = base_topk.json()

    # ЭТАП 2 (2024-09-05): Полевое обследование (QA Gatekeeper + Locate + Diagnose + Kafka Monitor)
    wav_path = WAV_SAMPLES_DIR / "demo_gk_001417_leak.wav"
    wav_bytes = wav_path.read_bytes()

    qa_r = client.post(
        "/api/v1/verify/wav",
        headers=eng_hdr,
        files={"file": (wav_path.name, wav_bytes, "audio/wav")},
        data={"element_id": DEMO_SYS_ID, "register_hash": "true"},
    )
    qa_r.raise_for_status()
    qa_res = qa_r.json()

    loc_r = client.post(
        "/api/v1/locate",
        headers=eng_hdr,
        files={"file": (wav_path.name, wav_bytes, "audio/wav")},
        data={"sys_id": DEMO_SYS_ID, "water_temp_c": "95.0"},
    )
    loc_r.raise_for_status()
    loc_res = loc_r.json()

    diag_r = client.post(
        "/api/v1/diagnose",
        headers=eng_hdr,
        files={"file": (wav_path.name, wav_bytes, "audio/wav")},
        data={"sys_id": DEMO_SYS_ID, "ut_a_mm": "4.2", "ut_b_mm": "4.5"},
    )
    diag_r.raise_for_status()
    diag_res = diag_r.json()

    mon_r = client.post(
        "/api/v1/monitor/loggers",
        headers=eng_hdr,
        json={
            "telemetry_id": "TEL-GK1417-LOOP-01",
            "logger_id": "LOG-1417-NORTH",
            "sys_id": DEMO_SYS_ID,
            "observed_at": "2024-09-05 03:00:00",
            "night_min_noise_db": 47.4,
            "noise_spread_db": 3.2,
            "peak_freq_hz": 1240.0,
            "battery_pct": 89.0,
            "baseline_noise_db": 38.4,
        },
    )
    mon_r.raise_for_status()
    mon_res = mon_r.json()

    insp_r = client.post(
        "/api/v1/inspections",
        headers=eng_hdr,
        json={
            "inspection_id": "INSP-LOOP-1417-01",
            "sys_id": DEMO_SYS_ID,
            "measured_at": "2024-09-05 11:30:00",
            "module": "Locate",
            "ut_a_mm": 4.2,
            "ut_b_mm": 4.5,
            "min_thickness_mm": diag_res["min_thickness_mm"],
            "leak_detected": 1,
            "leak_confidence": loc_res["class_probabilities"].get("active_leak", 0.96),
            "night_noise_delta_db": mon_res["trend_assessment"]["delta_db"],
            "engineer_status": "confirmed_leak_and_thinning",
            "as_of_rescore_date": "2024-09-06",
            "repair_performed": False,
        },
    )
    insp_r.raise_for_status()
    insp_res = insp_r.json()

    # ЭТАП 3 (2024-09-06): ДЕЙСТВИЕ A — Мгновенный пересчёт через Online Store -> Аварийный ранг #1!
    rescore_leak = client.post(
        "/api/v1/predict/risk",
        headers=mgr_hdr,
        json={"sys_id": DEMO_SYS_ID, "as_of_date": "2024-09-06", "scoring_mode": "online_rescore", "use_online_store": True},
    )
    rescore_leak.raise_for_status()
    rescore_leak_j = rescore_leak.json()

    rescore_topk = client.get(
        f"/api/v1/predict/top-k?as_of_date=2024-09-06&k=15&highlight_sys_id={DEMO_SYS_ID}&use_online_overlay=true",
        headers=mgr_hdr,
    )
    rescore_topk.raise_for_status()
    rescore_topk_j = rescore_topk.json()
    leak_rank = int(rescore_topk_j["highlighted_section"]["rank"])
    assert leak_rank == 1, f"Confirmed active leak must be #1 in emergency dispatch queue, got #{leak_rank}"
    assert rescore_leak_j["urgent_dispatch"] is True
    assert rescore_leak_j["model_version_3m"] == "predict_lstm_v2"

    # ЭТАП 4 (2024-09-10 -> 2024-09-11): Капитальная замена дефектного патрубка + пересчёт риска
    repair_insp = client.post(
        "/api/v1/inspections",
        headers=eng_hdr,
        json={
            "inspection_id": "INSP-LOOP-1417-02-POSTREPAIR",
            "sys_id": DEMO_SYS_ID,
            "measured_at": "2024-09-10 17:00:00",
            "module": "Diagnose",
            "ut_a_mm": 7.0,
            "ut_b_mm": 7.0,
            "min_thickness_mm": 7.0,
            "leak_detected": 0,
            "leak_confidence": 0.0,
            "night_noise_delta_db": 0.2,
            "engineer_status": "repaired_and_verified",
            "as_of_rescore_date": "2024-09-11",
            "repair_performed": True,
            "repair_id": "REP-LOOP-1417-01",
            "repair_date": "2024-09-10",
            "repair_type": "segment_replacement",
            "replaced_length_m": 12.0,
            "post_repair_thickness_mm": 7.0,
        },
    )
    repair_insp.raise_for_status()
    repair_insp_j = repair_insp.json()

    post_repair = client.post(
        "/api/v1/predict/risk",
        headers=mgr_hdr,
        json={"sys_id": DEMO_SYS_ID, "as_of_date": "2024-09-11", "scoring_mode": "online_rescore", "use_online_store": True},
    )
    post_repair.raise_for_status()
    post_repair_j = post_repair.json()

    post_repair_topk = client.get(
        f"/api/v1/predict/top-k?as_of_date=2024-09-11&k=15&highlight_sys_id={DEMO_SYS_ID}&use_online_overlay=true",
        headers=mgr_hdr,
    )
    post_repair_topk.raise_for_status()
    post_repair_topk_j = post_repair_topk.json()

    # ЭТАП 5 (2025-01-01): ДЕЙСТВИЕ B — Отложенное пакетное переобучение и активация v2
    mgr_act_probe = client.post(
        "/api/v1/models/activate",
        headers=mgr_hdr,
        json={"model_version": "predict_v2_2024_closed_loop"},
    )
    assert mgr_act_probe.status_code == 403, f"Expected 403 for manager on /models/activate, got {mgr_act_probe.status_code}"

    v1_2025 = client.post(
        "/api/v1/predict/risk",
        headers=mgr_hdr,
        json={"sys_id": DEMO_SYS_ID, "as_of_date": "2025-01-01", "scoring_mode": "baseline_v1", "use_online_store": False},
    ).json()

    act_r = client.post(
        "/api/v1/models/activate",
        headers=adm_hdr,
        json={"model_version": "predict_v2_2024_closed_loop"},
    )
    act_r.raise_for_status()
    act_res = act_r.json()

    v2_2025 = client.post(
        "/api/v1/predict/risk",
        headers=mgr_hdr,
        json={"sys_id": DEMO_SYS_ID, "as_of_date": "2025-01-01", "scoring_mode": "batch_retrained_v2", "use_online_store": False},
    ).json()

    ready_info = client.get("/readyz").json()

    return {
        "sys_id": DEMO_SYS_ID,
        "infrastructure": {
            "db_dialect": ready_info.get("db_dialect"),
            "online_store_backend": ready_info.get("online_store_backend"),
            "kafka_backend": ready_info.get("kafka_backend"),
        },
        "rbac_checks": {
            "engineer_predict_risk_status": rbac_probe.status_code,
            "manager_activate_model_status": mgr_act_probe.status_code,
        },
        "stage_1_baseline_2024_09_01": {
            "model_version_12m": base_risk_j["model_version_12m"],
            "model_version_3m": base_risk_j["model_version_3m"],
            "priority_tier": base_risk_j["priority_tier"],
            "urgent_dispatch": base_risk_j["urgent_dispatch"],
            "risk_score_3m": base_risk_j["risk_score_3m"],
            "risk_score_12m": base_risk_j["risk_score_12m"],
            "rank_of_section": base_topk_j["highlighted_section"]["rank"],
            "total_sections": base_topk_j["total_sections_scored"],
        },
        "stage_2_field_inspection_2024_09_05": {
            "qa_gatekeeper": {
                "qa_status": qa_res["qa_status"],
                "coherence_bandwidth_hz": qa_res["coherence_bandwidth_hz"],
                "pcm_sha256_prefix": (qa_res["pcm_sha256"] or "")[:16],
            },
            "locate": {
                "predicted_class": loc_res["predicted_class"],
                "class_probabilities": loc_res["class_probabilities"],
                "korteweg_speed_mps": loc_res["korteweg_speed_mps"],
                "estimated_leak_x_m": loc_res["tdoa"]["leak_x_m"],
                "ground_truth_leak_x_m": 34.5,
                "tdoa_z_score": loc_res["tdoa"]["z_score"],
            },
            "diagnose": {
                "mode": diag_res["mode"],
                "min_thickness_mm": diag_res["min_thickness_mm"],
                "critical_thickness_gost_mm": diag_res["critical_thickness_gost_mm"],
                "hoop_stress_mpa": diag_res["hoop_stress_mpa"],
                "estimated_rul_months": diag_res["estimated_rul_months"],
            },
            "monitor": {
                "producer_backend": mon_res["producer_backend"],
                "delta_db": mon_res["trend_assessment"]["delta_db"],
                "alert_status": mon_res["trend_assessment"]["status"],
                "kafka_stats": mon_res["kafka_consume_stats"],
            },
            "online_store_backend": insp_res["online_store_backend"],
            "feature_store_write_latency_ms": insp_res["online_store_latency_ms"],
        },
        "stage_3_online_rescore_after_leak_2024_09_06": {
            "action_type": "Action A: Online Re-Scoring (v1 12m + LSTM 3m without retraining)",
            "model_version_12m": rescore_leak_j["model_version_12m"],
            "model_version_3m": rescore_leak_j["model_version_3m"],
            "priority_tier": rescore_leak_j["priority_tier"],
            "urgent_dispatch": rescore_leak_j["urgent_dispatch"],
            "priority_label": rescore_leak_j["priority_label"],
            "feature_source": rescore_leak_j["feature_source"],
            "feature_read_latency_ms": rescore_leak_j["feature_read_latency_ms"],
            "risk_score_3m": rescore_leak_j["risk_score_3m"],
            "risk_score_12m": rescore_leak_j["risk_score_12m"],
            "rank_of_section": leak_rank,
        },
        "stage_4_online_rescore_after_repair_2024_09_11": {
            "repair_id": repair_insp_j["repair_id"],
            "model_version_12m": post_repair_j["model_version_12m"],
            "model_version_3m": post_repair_j["model_version_3m"],
            "priority_tier": post_repair_j["priority_tier"],
            "urgent_dispatch": post_repair_j["urgent_dispatch"],
            "risk_score_3m": post_repair_j["risk_score_3m"],
            "risk_score_12m": post_repair_j["risk_score_12m"],
            "rank_of_section": post_repair_topk_j["highlighted_section"]["rank"],
        },
        "stage_5_deferred_batch_retraining_2025_01_01": {
            "action_type": "Action B: Deferred Batch Retraining & Model Registry Switch",
            "v1_2025_risk_12m": v1_2025["risk_score_12m"],
            "activated_v2_version": act_res["activated_version"],
            "activated_v2_algorithm": act_res["algorithm"],
            "v2_2025_risk_3m": v2_2025["risk_score_3m"],
            "v2_2025_risk_12m": v2_2025["risk_score_12m"],
        },
    }


def run_closed_loop_demo(live_url: str | None = None) -> dict[str, Any]:
    """Запускает 5-этапную проверку замкнутого цикла и сохраняет отчёт в data/processed/."""
    from api.security import get_demo_password

    password = get_demo_password()
    target_url = live_url or os.getenv("LIVE_API_URL", "").strip()

    if target_url:
        with httpx.Client(base_url=target_url, timeout=30.0) as http_client:
            report = _execute_5_stage_flow(http_client, password)
    else:
        VAR_DIR.mkdir(parents=True, exist_ok=True)
        demo_db = VAR_DIR / "demo_loop_isolated.db"
        if DEFAULT_DB_PATH.exists():
            shutil.copy2(DEFAULT_DB_PATH, demo_db)
        else:
            from src.etl_pipeline import run_full_etl
            run_full_etl(f"sqlite:///{demo_db.as_posix()}")

        os.environ["DATABASE_URL"] = f"sqlite:///{demo_db.as_posix()}"
        from api.main import app, reset_runtime_state

        reset_runtime_state()
        try:
            with TestClient(app) as tc:
                report = _execute_5_stage_flow(tc, password)
        finally:
            reset_runtime_state()
            os.environ.pop("DATABASE_URL", None)
            demo_db.unlink(missing_ok=True)

    out_path = PROCESSED_DIR / "closed_loop_demo_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-url", type=str, default=None, help="Базовый URL живого контейнера API (например http://localhost:8000)")
    args = parser.parse_args()
    rep = run_closed_loop_demo(live_url=args.live_url)
    print("=== CLOSED-LOOP 5-STAGE DEMO COMPLETED ===")
    print(json.dumps(rep, ensure_ascii=False, indent=2))
