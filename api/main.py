"""
FastAPI сервис и интерактивный веб-стенд платформы «ГидроКонтур-МЛ».
Объединяет контуры:
  - QA Gatekeeper (входная проверка WAV, Anti-Replay SHA-256, защита от клиппинга и спуфинга);
  - Locate (мягкий ансамбль 1D-CNN+BiLSTM + 2D-CNN + субдискретная ТДОА по скорости Кортевега–Жуковского);
  - Diagnose (ГОСТ 32388-2013 отбраковочная толщина, кольцевые напряжения, RUL, опоры УЗТ 2–5 МГц);
  - Monitor (потоковый приём через Apache Kafka с ручной фиксацией offset + Redis Online Store);
  - Predict (двухуровневое оперативное ранжирование: экстренный приоритет активных утечек #1 + калиброванный прогноз).
"""

from __future__ import annotations

import datetime as dt
import json
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from scipy import signal
from sqlalchemy import text
from sqlalchemy.engine import Engine

from api.schemas import (
    DiagnoseResponse,
    InspectionIngestRequest,
    InspectionIngestResponse,
    LocateResponse,
    ModelActivateRequest,
    ModelActivateResponse,
    MonitorLoggerRequest,
    MonitorLoggerResponse,
    PredictRiskRequest,
    PredictRiskResponse,
    TokenRequest,
    TokenResponse,
    TopKItem,
    TopKResponse,
    WavVerifyResponse,
)
from api.security import create_access_token, get_demo_password, require_roles
from src.config import MODELS_DIR, SAMPLES_DIR, WAV_SAMPLES_DIR, get_settings
from src.etl_pipeline import ensure_schema, get_db_engine, run_full_etl
from src.feature_store.offline_store import OfflineFeatureStore
from src.feature_store.online_store import OnlineFeatureStore
from src.models.acoustic_1d_cnn import (
    CLASS_LABELS,
    Acoustic1DNetRef,
    evaluate_monitor_night_trend,
    prepare_stereo_tensor,
)
from src.models.acoustic_2d_cnn import (
    Acoustic2DNetRef,
    compute_log_spectrogram_patch,
    run_cross_correlation_tdoa,
)
from src.models.diagnose_mechanics import compute_korteweg_speed, run_diagnose_assessment
from src.models.predict_lstm import DualBranchLSTM, build_historical_sequences
from src.models.predict_tabular import FIELD_ENRICHED_FEATURES, compute_physics_heuristic_prob
from src.qa_gatekeeper.waveform_qa import evaluate_wav_gatekeeper, read_wav_pcm
from streaming.consumer import TelemetryConsumerWorker
from streaming.producer import TOPIC_MONITOR, InMemoryTopicBus, TelemetryProducer

STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class RuntimeState:
    database_url: str
    engine: Engine
    offline_store: OfflineFeatureStore
    online_store: OnlineFeatureStore
    fallback_bus: InMemoryTopicBus
    producer: TelemetryProducer
    consumer: TelemetryConsumerWorker
    model_1d: Acoustic1DNetRef | None = None
    model_2d: Acoustic2DNetRef | None = None
    diagnose_reg: dict[str, Any] | None = None
    lstm_ckpt: dict[str, Any] | None = None
    lstm_net: DualBranchLSTM | None = None
    active_model_version: str = "predict_v1_2023"
    active_algorithm: str = "logreg_calibrated"
    active_predict_bundle: dict[str, Any] | None = None
    updated_online_sys_ids: set[str] = field(default_factory=set)


_runtime: RuntimeState | None = None


def reset_runtime_state() -> None:
    """Сбрасывает глобальное состояние при переключении БД в тестах и демо."""
    global _runtime
    if _runtime is not None:
        try:
            _runtime.producer.close()
            _runtime.consumer.close()
            _runtime.engine.dispose()
        except Exception:
            pass
    _runtime = None


def _seed_model_registry_if_empty(engine: Engine) -> None:
    with engine.begin() as conn:
        cnt = conn.execute(text("SELECT COUNT(*) FROM model_registry")).scalar() or 0
    if cnt > 0:
        return

    is_pg = (engine.dialect.name == "postgresql")
    now_dt = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    reg_json_path = MODELS_DIR / "model_registry.json"
    meta = json.loads(reg_json_path.read_text(encoding="utf-8")) if reg_json_path.exists() else {}
    pred_meta = meta.get("models", {}).get("predict", {})
    best_v2_alg = pred_meta.get("predict_v2_best", {}).get("algorithm", "catboost")
    holdout_meta = pred_meta.get("final_holdout_2024_12_31_outcomes_2025", {})
    v1_metrics = pred_meta.get("predict_v1_2023", {}).get("holdout_2025_metrics", {})
    v2_metrics = holdout_meta.get("predict_v2_2024_closed_loop", {})
    lstm_meta = holdout_meta.get("predict_lstm_v2", {})

    reg_df = pd.DataFrame([
        {
            "model_version": "predict_v1_2023",
            "module": "Predict",
            "algorithm": "logreg_calibrated",
            "trained_at": now_dt if is_pg else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "train_cutoff_date": dt.date(2023, 1, 1) if is_pg else "2023-01-01",
            "metrics_json": json.dumps(v1_metrics),
            "artifact_path": str(MODELS_DIR / "predict_v1_2023.joblib"),
            "is_active": True,
        },
        {
            "model_version": "predict_v2_2024_closed_loop",
            "module": "Predict",
            "algorithm": f"{best_v2_alg}_optuna_calibrated",
            "trained_at": now_dt if is_pg else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "train_cutoff_date": dt.date(2024, 1, 1) if is_pg else "2024-01-01",
            "metrics_json": json.dumps(v2_metrics),
            "artifact_path": str(MODELS_DIR / "predict_v2_2024_closed_loop.joblib"),
            "is_active": False,
        },
        {
            "model_version": "predict_lstm_v2",
            "module": "Predict",
            "algorithm": "DualBranchLSTM_calibrated",
            "trained_at": now_dt if is_pg else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "train_cutoff_date": dt.date(2024, 1, 1) if is_pg else "2024-01-01",
            "metrics_json": json.dumps({"3m": lstm_meta.get("3m", {}), "12m": lstm_meta.get("12m", {})}),
            "artifact_path": str(MODELS_DIR / "predict_lstm_v2.pt"),
            "is_active": False,
        },
    ])
    reg_df.to_sql("model_registry", engine, if_exists="append", index=False)


def _load_active_predict_model(rt: RuntimeState) -> None:
    with rt.engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT model_version, algorithm, artifact_path FROM model_registry "
                "WHERE module = 'Predict' AND is_active = TRUE LIMIT 1"
            )
        ).fetchone()
    if row is not None:
        mv, alg, ap = str(row[0]), str(row[1]), Path(str(row[2]))
    else:
        mv, alg, ap = "predict_v1_2023", "logreg_calibrated", MODELS_DIR / "predict_v1_2023.joblib"

    rt.active_model_version = mv
    rt.active_algorithm = alg
    if not ap.exists():
        cand = MODELS_DIR / f"{mv}.joblib"
        if cand.exists():
            ap = cand

    if ap.suffix == ".pt" and ap.exists():
        rt.active_predict_bundle = None
    elif ap.exists():
        rt.active_predict_bundle = joblib.load(ap)
    else:
        rt.active_predict_bundle = None


def get_runtime() -> RuntimeState:
    """Лениво инициализирует подключения к БД, Redis, Kafka и обученным весам моделей."""
    global _runtime
    settings = get_settings()
    if _runtime is not None and _runtime.database_url == settings.database_url:
        return _runtime

    engine = get_db_engine(settings.database_url)
    ensure_schema(engine)
    with engine.connect() as conn:
        pipes_cnt = conn.execute(text("SELECT COUNT(*) FROM clean_pipes")).scalar() or 0
        era5_cnt = conn.execute(
            text("SELECT COUNT(*) FROM raw_climate WHERE era5_temp_mean_c IS NOT NULL")
        ).scalar() or 0
    if pipes_cnt == 0 or era5_cnt == 0:
        run_full_etl(settings.database_url)
    _seed_model_registry_if_empty(engine)

    online_store = OnlineFeatureStore(settings.redis_url)
    offline_store = OfflineFeatureStore(engine)
    fallback_bus = InMemoryTopicBus()
    # Подключаемся к реальному брокеру Apache Kafka, если он доступен (fallback_bus только для оффлайн-тестов!)
    producer = TelemetryProducer(settings.kafka_bootstrap_servers, fallback_bus=fallback_bus, force_memory_bus=False)
    consumer = TelemetryConsumerWorker(
        engine=engine,
        online_store=online_store,
        bootstrap_servers=settings.kafka_bootstrap_servers,
        fallback_bus=fallback_bus,
        force_memory_bus=(producer.backend != "kafka"),
    )

    m1d: Acoustic1DNetRef | None = None
    p1d = MODELS_DIR / "acoustic_1d.pt"
    if p1d.exists():
        m1d = Acoustic1DNetRef()
        m1d.load_state_dict(torch.load(p1d, map_location="cpu", weights_only=True))
        m1d.eval()

    m2d: Acoustic2DNetRef | None = None
    p2d = MODELS_DIR / "acoustic_2d.pt"
    if p2d.exists():
        m2d = Acoustic2DNetRef()
        m2d.load_state_dict(torch.load(p2d, map_location="cpu", weights_only=True))
        m2d.eval()

    diag_p = MODELS_DIR / "diagnose_reg.joblib"
    diag_reg = joblib.load(diag_p) if diag_p.exists() else None

    lstm_p = MODELS_DIR / "predict_lstm_v2.pt"
    lstm_ckpt = None
    lstm_net = None
    if lstm_p.exists():
        lstm_ckpt = torch.load(lstm_p, map_location="cpu", weights_only=False)
        feats = lstm_ckpt.get("features", FIELD_ENRICHED_FEATURES)
        lstm_net = DualBranchLSTM(static_feat_dim=len(feats), hidden_dim=32)
        lstm_net.load_state_dict(lstm_ckpt["state_dict"])
        lstm_net.eval()

    rt = RuntimeState(
        database_url=settings.database_url,
        engine=engine,
        offline_store=offline_store,
        online_store=online_store,
        fallback_bus=fallback_bus,
        producer=producer,
        consumer=consumer,
        model_1d=m1d,
        model_2d=m2d,
        diagnose_reg=diag_reg,
        lstm_ckpt=lstm_ckpt,
        lstm_net=lstm_net,
    )
    _load_active_predict_model(rt)
    _runtime = rt
    return rt


async def _save_upload_temp_wav(upload: UploadFile) -> Path:
    data = await upload.read()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tf.write(data)
        return Path(tf.name)


def _lookup_section_passport(engine: Engine, sys_id: str) -> dict[str, Any]:
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT p.route_length_m, p.supply_diameter_mm, p.nominal_thickness_mm, "
                "p.operating_pressure_mpa, p.material, p.insulation_type, p.construction_year, "
                "e.latest_min_thickness_mm "
                "FROM clean_pipes p LEFT JOIN enriched_pipe_sections e ON p.sys_id = e.sys_id "
                "WHERE p.sys_id = :sid"
            ),
            {"sid": sys_id},
        ).fetchone()
    if row is None:
        return {
            "route_length_m": 80.0,
            "diameter_mm": 200.0,
            "nominal_thickness_mm": 6.0,
            "pressure_mpa": 1.2,
            "material": "steel",
            "insulation_type": "mineral_wool",
            "pipe_age_years": 22.0,
            "latest_min_thickness_mm": None,
        }
    return {
        "route_length_m": float(row[0]),
        "diameter_mm": float(row[1]),
        "nominal_thickness_mm": float(row[2]),
        "pressure_mpa": float(row[3]),
        "material": str(row[4]),
        "insulation_type": str(row[5]),
        "pipe_age_years": max(1.0, 2025.0 - float(row[6])),
        "latest_min_thickness_mm": float(row[7]) if row[7] is not None else None,
    }


def _compute_priority_tier(leak_flag: np.ndarray, leak_conf: np.ndarray, noise_db: np.ndarray) -> np.ndarray:
    """
    Оперативный контур диспетчеризации:
    - Tier 1 (АВАРИЙНЫЙ ВЫЕЗД): подтверждённая активная утечка на напорном трубопроводе
      (обязана стоять в самом верху очереди выезда до любых плановых участков!).
    - Tier 2 (ПЛАНОВЫЙ РЕЙТИНГ): превентивная очерёдность капремонта и диагностики по риску отказа.
    """
    confirmed_active_leak = (leak_flag >= 1) & ((leak_conf >= 0.65) | (noise_db >= 4.5))
    return np.where(confirmed_active_leak, 1, 2).astype(int)


def _score_predict_dataframe(
    rt: RuntimeState, df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, str, str, str]:
    """
    Векторизованный расчёт калиброванных вероятностей отказа на 3 и 12 мес.
    - Квартальный прогноз (3м) всегда отдаётся от откалиброванной 3-месячной головы DualBranchLSTM (без умножения бустинга).
    - Годовой прогноз (12м) отдаётся от выбранной активной модели (v1 LogReg / v2 CatBoost / LSTM-12m).
    - Правило «срочный выезд» выделено отдельно в priority_tier (urgent_dispatch) без искажения вероятностей.
    Возвращает (p3, p12, tiers, mv_12m, algo_12m, mv_3m, algo_3m).
    """
    df = df.copy()
    df.columns = pd.Index([str(c) for c in df.columns], dtype="object")

    leak_flag = df["latest_leak_detected"].fillna(0).to_numpy(dtype=np.float64)
    leak_conf = df["latest_leak_confidence"].fillna(0.0).to_numpy(dtype=np.float64)
    noise_db = df["night_noise_delta_db"].fillna(0.0).to_numpy(dtype=np.float64)
    tiers = _compute_priority_tier(leak_flag, leak_conf, noise_db)

    # 1. Квартальный горизонт (3 мес.): строго от обученной и откалиброванной 3-месячной головы DualBranchLSTM
    lstm_logits: np.ndarray | None = None
    if rt.lstm_net is not None and rt.lstm_ckpt is not None:
        lstm_feats = [str(c) for c in rt.lstm_ckpt.get("features", FIELD_ENRICHED_FEATURES)]
        max_date = str(df["as_of_date"].max())[:10] if "as_of_date" in df.columns else "2024-09-01"
        single_sid = str(df["sys_id"].iloc[0]) if (len(df) == 1 and "sys_id" in df.columns) else None
        hist_df = rt.offline_store.get_past_history_up_to(max_date, sys_id=single_sid)
        seq = build_historical_sequences(df, hist_df)
        stat = rt.lstm_ckpt["scaler"].transform(df[lstm_feats].fillna(0.0).to_numpy(dtype=np.float32))
        with torch.no_grad():
            lstm_logits = rt.lstm_net(torch.from_numpy(seq), torch.from_numpy(stat.astype(np.float32))).numpy()
        p3 = np.clip(rt.lstm_ckpt["cal_3m"].predict_proba(lstm_logits[:, [0]])[:, 1].astype(np.float64), 0.0001, 0.9999)
        mv_3m = "predict_lstm_v2"
        algo_3m = "DualBranchLSTM_calibrated_3m"
    else:
        scores_fb = [compute_physics_heuristic_prob(row) for _, row in df.iterrows()]
        p3 = np.array([s[0] for s in scores_fb], dtype=np.float64)
        mv_3m = "gost_physics_3m"
        algo_3m = "gost_physics_heuristic"

    # 2. Годовой горизонт (12 мес.): от выбранной активной модели из реестра
    if rt.active_model_version == "predict_lstm_v2" and lstm_logits is not None and rt.lstm_ckpt is not None:
        p12 = np.clip(rt.lstm_ckpt["cal_12m"].predict_proba(lstm_logits[:, [1]])[:, 1].astype(np.float64), 0.0001, 0.9999)
        mv_12m = "predict_lstm_v2"
        algo_12m = "DualBranchLSTM_calibrated_12m"
    elif rt.active_predict_bundle is not None:
        feats = [str(c) for c in rt.active_predict_bundle["features"]]
        model = rt.active_predict_bundle["model"]
        x_in = df[feats].fillna(0.0).to_numpy(dtype=np.float64)
        p12 = np.clip(model.predict_proba(x_in)[:, 1].astype(np.float64), 0.0001, 0.9999)
        mv_12m = rt.active_model_version
        algo_12m = str(rt.active_predict_bundle.get("algorithm", rt.active_algorithm))
    else:
        scores = [compute_physics_heuristic_prob(row) for _, row in df.iterrows()]
        p12 = np.array([s[1] for s in scores], dtype=np.float64)
        mv_12m = "gost_physics_heuristic"
        algo_12m = "gost_physics_heuristic"

    return p3, p12, tiers, mv_12m, algo_12m, mv_3m, algo_3m


def _tier_label(tier: int) -> str:
    return "АВАРИЙНЫЙ ВЫЕЗД (активная утечка)" if tier == 1 else "Планово-предупредительный рейтинг"


app = FastAPI(
    title="ГидроКонтур-МЛ — API предиктивной диагностики трубопроводов",
    version="2.0.0",
    description=(
        "Интеллектуальная система прогнозирования отказов и акустической диагностики "
        "трубопроводов тепло- и водоснабжения с замкнутым контуром MLOps (СП 124.13330, ГОСТ 32388)."
    ),
)

@app.middleware("http")
async def exclude_demo_from_search(request, call_next):
    response = await call_next(request)
    response.headers["X-Robots-Tag"] = "noindex"
    return response


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _build_signal_viz(
    audio: np.ndarray, sr: int, pipe_length_m: float = 120.0, wave_speed_mps: float = 1300.0
) -> dict[str, Any]:
    """Формирует компактные массивы осциллограммы, спектра БПФ, когерентности Уэлча, 2D-карты и ТДОА для графиков в браузере."""
    x = np.asarray(audio, dtype=np.float64)
    ch0 = x[:, 0] if x.ndim == 2 else x
    ch1 = x[:, 1] if (x.ndim == 2 and x.shape[1] >= 2) else ch0

    # Осциллограмма с сохранением пиков перегрузки АЦП (240 бинов)
    n_bins = 240
    step = max(1, len(ch0) // n_bins)
    t_ms: list[float] = []
    w0: list[float] = []
    w1: list[float] = []
    for i in range(n_bins):
        s_idx = i * step
        e_idx = min(len(ch0), s_idx + step)
        if s_idx >= len(ch0):
            break
        seg0 = ch0[s_idx:e_idx]
        seg1 = ch1[s_idx:e_idx]
        idx0 = int(np.argmax(np.abs(seg0)))
        idx1 = int(np.argmax(np.abs(seg1)))
        t_ms.append(round(((s_idx + e_idx) * 0.5 / max(1, sr)) * 1000.0, 1))
        w0.append(round(float(seg0[idx0]), 4))
        w1.append(round(float(seg1[idx1]), 4))

    # Спектр БПФ (дБ) и межканальная когерентность Уэлча
    nperseg = min(512, len(ch0))
    freqs, psd0 = signal.welch(ch0, fs=sr, nperseg=nperseg)
    _, coh = signal.coherence(ch0, ch1, fs=sr, nperseg=nperseg)
    psd_db = 10.0 * np.log10(np.maximum(psd0, 1e-14))
    stride = 2 if len(freqs) > 160 else 1
    freq_list = [round(float(f), 1) for f in freqs[::stride]]
    psd_list = [round(float(p), 2) for p in psd_db[::stride]]
    coh_list = [round(float(np.clip(c, 0.0, 1.0)), 3) for c in coh[::stride]]

    # 2D-спектрограмма [32 x 48] для визуализации входа 2D-CNN
    spec = compute_log_spectrogram_patch(x, sr, target_size=(32, 48))[0]
    s_min, s_max = float(np.min(spec)), float(np.max(spec))
    spec_norm = (spec - s_min) / max(1e-6, s_max - s_min)
    spec_grid = [[round(float(v), 3) for v in row] for row in spec_norm]

    # Отдельное представление записи для инженера: треугольные мел-фильтры.
    fft_size = min(1024, len(ch0))
    hop = max(1, fft_size // 4)
    starts = np.linspace(0, len(ch0) - fft_size, min(256, 1 + (len(ch0) - fft_size) // hop)).astype(int)
    frames = ch0[starts[:, None] + np.arange(fft_size)] * np.hanning(fft_size)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    hz = np.fft.rfftfreq(fft_size, 1 / sr)
    edges = 700 * np.expm1(np.linspace(0, np.log1p(sr / 1400), 130))
    weights = np.maximum(0, np.minimum(
        (hz - edges[:-2, None]) / np.diff(edges)[:-1, None],
        (edges[2:, None] - hz) / np.diff(edges)[1:, None],
    ))
    energy = weights @ power.T
    mel_db = 10 * np.log10(np.maximum(energy / max(float(energy.max()), 1e-12), 1e-8))

    # Взаимно-корреляционная кривая ТДОА в физическом окне задержек
    nyq = 0.5 * sr
    sos = signal.butter(4, [200.0 / nyq, min(0.92, 4000.0 / nyq)], btype="band", output="sos")
    l_flt = signal.sosfiltfilt(sos, ch0)
    r_flt = signal.sosfiltfilt(sos, ch1)
    corr = signal.correlate(l_flt, r_flt, mode="full", method="fft")
    lags = signal.correlation_lags(len(l_flt), len(r_flt), mode="full")
    max_tau = float(pipe_length_m / max(150.0, wave_speed_mps)) * 1.15
    max_lag_s = max(8, int(np.ceil(max_tau * sr)))
    mask = np.abs(lags) <= max_lag_s
    c_win = corr[mask]
    l_win_ms = (lags[mask] / max(1, sr)) * 1000.0
    c_norm = c_win / max(1e-12, float(np.max(np.abs(c_win))))
    idx_sub = np.linspace(0, len(c_norm) - 1, min(140, len(c_norm))).astype(int)
    tdoa_lags = [round(float(l_win_ms[j]), 2) for j in idx_sub]
    tdoa_corr = [round(float(c_norm[j]), 3) for j in idx_sub]

    return {
        "t_ms": t_ms,
        "waveform_ch0": w0,
        "waveform_ch1": w1,
        "freq_hz": freq_list,
        "spectrum_db": psd_list,
        "coherence": coh_list,
        "spectrogram_32x48": spec_grid,
        "mel_db": mel_db.round(1).tolist(),
        "duration_s": len(ch0) / sr,
        "tdoa_lags_ms": tdoa_lags,
        "tdoa_corr": tdoa_corr,
    }


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_web_dashboard() -> HTMLResponse:
    """Отдаёт русскоязычную интерактивную панель управления и демонстрации (для иванайский.рф)."""
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>ГидроКонтур-МЛ API работает. Откройте /docs</h1>")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "gidrokontur-pipeline-ml"}


@app.get("/readyz")
def readyz() -> dict[str, Any]:
    rt = get_runtime()
    with rt.engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    reg_json_path = MODELS_DIR / "model_registry.json"
    summary_metrics = {}
    if reg_json_path.exists():
        meta = json.loads(reg_json_path.read_text(encoding="utf-8"))
        summary_metrics = meta.get("models", {})
    return {
        "status": "ready",
        "db_dialect": rt.engine.dialect.name,
        "online_store_backend": rt.online_store.backend,
        "kafka_backend": rt.producer.backend,
        "active_predict_model": rt.active_model_version,
        "active_algorithm": rt.active_algorithm,
        "models_loaded": {
            "acoustic_1d": rt.model_1d is not None,
            "acoustic_2d": rt.model_2d is not None,
            "diagnose_reg": rt.diagnose_reg is not None,
            "predict_bundle": rt.active_predict_bundle is not None,
            "predict_lstm": rt.lstm_net is not None,
        },
        "benchmark_metrics": summary_metrics,
    }


@app.get("/api/v1/samples/wav")
def list_sample_wavs() -> dict[str, Any]:
    """Возвращает список эталонных WAV-файлов на сервере для интерактивной демонстрации в браузере."""
    presets = [
        {"file_name": "demo_gk_001417_leak.wav", "label": "GK-SYS-001417 — Активная утечка (истина 34.5 м, сталь D=250)"},
        {"file_name": "001_normal_steel.wav", "label": "WAV-001 — Штатный гидравлический фон (норма, сталь)"},
        {"file_name": "046_corrosion_steel.wav", "label": "WAV-046 — Коррозионный износ / помеха без утечки"},
        {"file_name": "136_qa_clipped_overload.wav", "label": "WAV-136 — [QA БРАК] Перегрузка АЦП (клиппинг >= 1%)"},
        {"file_name": "142_qa_incoherent_noise.wav", "label": "WAV-142 — [QA] Некогерентный шум датчиков (ТДОА откл.)"},
        {"file_name": "156_qa_harmonic_spoof.wav", "label": "WAV-156 — [QA БРАК] Гармонический синтетический спуфинг"},
    ]
    available = [p for p in presets if (WAV_SAMPLES_DIR / p["file_name"]).exists()]
    return {"samples": available}


@app.get("/api/v1/samples/wav-audio/{file_name}", include_in_schema=False)
def stream_sample_wav_audio(file_name: str) -> FileResponse:
    """Отдаёт эталонный WAV-файл для воспроизведения в HTML5-аудиоплеере веб-стенда."""
    safe_name = Path(file_name).name
    wav_path = WAV_SAMPLES_DIR / safe_name
    if not safe_name.endswith(".wav") or not wav_path.exists():
        raise HTTPException(status_code=404, detail=f"Audio sample {safe_name} not found")
    return FileResponse(path=str(wav_path), media_type="audio/wav", filename=safe_name)


@app.post("/api/v1/demo/inspect-sample-wav")
def inspect_builtin_sample_wav(
    file_name: str = Form("demo_gk_001417_leak.wav"),
    sys_id: str = Form("GK-SYS-001417"),
    ut_a_mm: float = Form(4.2),
    ut_b_mm: float = Form(4.5),
    water_temp_c: float = Form(95.0),
    _user: dict[str, Any] = Depends(require_roles("engineer", "manager", "admin")),
) -> dict[str, Any]:
    """Проводит полный цикл QA + Locate + Diagnose на выбранном серверном эталоне WAV и отдаёт данные графиков."""
    rt = get_runtime()
    wav_path = WAV_SAMPLES_DIR / Path(file_name).name
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample WAV {file_name} not found")

    passport = _lookup_section_passport(rt.engine, sys_id)
    c_k = compute_korteweg_speed(passport["diameter_mm"], passport["nominal_thickness_mm"], passport["material"], water_temp_c)

    qa = evaluate_wav_gatekeeper(wav_path, known_pcm_hashes=None, gatekeeper_model_path=MODELS_DIR / "qa_gatekeeper.joblib")
    viz: dict[str, Any] | None = None
    audio: np.ndarray | None = None
    sr = 16000
    try:
        audio, sr, _, _, _ = read_wav_pcm(wav_path)
        viz = _build_signal_viz(audio, sr, passport["route_length_m"], c_k)
    except Exception:
        viz = None

    if qa["qa_status"] in ("INVALID_CONTAINER", "REJECTED_INVALID_SIGNAL", "POSSIBLE_OVERLOAD", "REJECTED_SPOOF_SIGNAL"):
        return {"qa": qa, "blocked": True, "locate": None, "diagnose": None, "signal_viz": viz}

    assert audio is not None
    with torch.no_grad():
        p1 = torch.softmax(rt.model_1d(torch.from_numpy(prepare_stereo_tensor(audio))[None, :, :]), dim=1).squeeze(0).numpy() if rt.model_1d else np.array([0.34, 0.33, 0.33])
        p2 = torch.softmax(rt.model_2d(torch.from_numpy(compute_log_spectrogram_patch(audio, sr))[None, :, :, :]), dim=1).squeeze(0).numpy() if rt.model_2d else p1.copy()
    p_ens = 0.5 * p1 + 0.5 * p2
    pred_cls = CLASS_LABELS[int(np.argmax(p_ens))]
    tdoa = run_cross_correlation_tdoa(audio, sr, passport["route_length_m"], c_k) if qa["is_valid_for_localization"] else {"leak_x_m": None, "tau_ms": None, "z_score": 0.0, "verdict": "NO_TDOA_INCOHERENT"}

    diag = run_diagnose_assessment(
        pipe_diameter_mm=passport["diameter_mm"],
        nominal_thickness_mm=passport["nominal_thickness_mm"],
        pressure_mpa=passport["pressure_mpa"],
        material=passport["material"],
        insulation_type=passport["insulation_type"],
        pipe_age_years=passport["pipe_age_years"],
        ut_a_mm=ut_a_mm,
        ut_b_mm=ut_b_mm,
        audio=audio,
        sr=sr,
        reg_bundle=rt.diagnose_reg,
        coherence_mean=float(qa.get("coherence_mean", 0.0)),
    )
    return {
        "qa": qa,
        "blocked": False,
        "locate": {
            "sys_id": sys_id,
            "pipe_length_m": passport["route_length_m"],
            "predicted_class": pred_cls,
            "class_probabilities": {c: round(float(v), 4) for c, v in zip(CLASS_LABELS, p_ens)},
            "prob_1d_cnn": {c: round(float(v), 4) for c, v in zip(CLASS_LABELS, p1)},
            "prob_2d_cnn": {c: round(float(v), 4) for c, v in zip(CLASS_LABELS, p2)},
            "korteweg_speed_mps": c_k,
            "tdoa": tdoa,
        },
        "diagnose": diag,
        "signal_viz": viz,
    }


@app.get("/api/v1/demo/etl-overview")
def demo_etl_overview(
    as_of_date: str = Query("2024-09-01"),
    _user: dict[str, Any] = Depends(require_roles("engineer", "manager", "admin")),
) -> dict[str, Any]:
    """Возвращает реальную воронку очистки данных (До/После), примеры пойманных дефектов, сводку WebScraping и сетку 36 квадратов полигона."""
    rt = get_runtime()
    raw_df = pd.read_csv(SAMPLES_DIR / "pipes_raw.csv")
    clean_df = pd.read_sql(
        text(
            "SELECT sys_id, climate_zone, route_length_m, supply_diameter_mm, return_diameter_mm, material, "
            "insulation_type, nominal_thickness_mm, operating_pressure_mpa, construction_year "
            "FROM clean_pipes"
        ),
        rt.engine,
    )
    clean_map = clean_df.set_index("sys_id").to_dict(orient="index")

    dup_mask = raw_df.duplicated(subset=["element_id"], keep="first")
    col_ru = {
        "return_diameter_mm": "Обратный диаметр (мм)",
        "route_length_m": "Протяжённость (м)",
        "construction_year": "Год прокладки",
        "nominal_thickness_mm": "Толщина стенки (мм)",
        "operating_pressure_mpa": "Давление (МПа)",
        "insulation_type": "Тип изоляции",
        "supply_diameter_mm": "Диаметр подачи (мм)",
        "pipe_count": "Число труб",
        "material": "Материал",
        "laying_method": "Способ прокладки",
    }
    miss_by_col = {
        ru_name: int(raw_df[col].isna().sum())
        for col, ru_name in col_ru.items()
        if col in raw_df.columns and int(raw_df[col].isna().sum()) > 0
    }
    if not miss_by_col:
        miss_by_col = {"Пропуски не найдены": 0}

    outlier_mask = (
        (raw_df["route_length_m"] <= 0)
        | (raw_df["route_length_m"] > 1200)
        | (raw_df["nominal_thickness_mm"] <= 0)
        | (raw_df["operating_pressure_mpa"] <= 0)
        | (raw_df["operating_pressure_mpa"] > 4.0)
    ).fillna(False)

    examples: list[dict[str, Any]] = []
    for _, r in raw_df[dup_mask].head(2).iterrows():
        examples.append({
            "sys_id": str(r["element_id"]),
            "defect_type": "Дубликат паспорта ГИС",
            "field": "element_id",
            "raw_value": f"Повторная строка {r['element_id']}",
            "clean_value": "Дедупликация (оставлена 1 каноническая запись)",
        })
    for _, r in raw_df[outlier_mask].head(3).iterrows():
        sid = str(r["element_id"])
        c = clean_map.get(sid, {})
        if pd.notna(r["route_length_m"]) and (r["route_length_m"] <= 0 or r["route_length_m"] > 1200):
            examples.append({
                "sys_id": sid,
                "defect_type": "Физический выброс",
                "field": "route_length_m",
                "raw_value": f"{r['route_length_m']} м",
                "clean_value": f"{c.get('route_length_m', '—')} м (восстановлено по сегменту)",
            })
        elif pd.notna(r["nominal_thickness_mm"]) and r["nominal_thickness_mm"] <= 0:
            examples.append({
                "sys_id": sid,
                "defect_type": "Отрицательная стенка",
                "field": "nominal_thickness_mm",
                "raw_value": f"{r['nominal_thickness_mm']} мм",
                "clean_value": f"{c.get('nominal_thickness_mm', '—')} мм (ГОСТ-сортамент)",
            })
        else:
            examples.append({
                "sys_id": sid,
                "defect_type": "Аномальное давление",
                "field": "operating_pressure_mpa",
                "raw_value": f"{r['operating_pressure_mpa']} МПа",
                "clean_value": f"{c.get('operating_pressure_mpa', '—')} МПа (регламент сети)",
            })
    check_na_cols = [c for c in col_ru if c in raw_df.columns]
    na_any = raw_df[raw_df[check_na_cols].isna().any(axis=1)]
    seen_na_cols: set[str] = set()
    for _, r in na_any.iterrows():
        if len([e for e in examples if e["defect_type"] == "Пропуск в паспорте"]) >= 4:
            break
        sid = str(r["element_id"])
        c = clean_map.get(sid, {})
        na_cols_row = [col for col in check_na_cols if pd.isna(r[col])]
        col = next((x for x in na_cols_row if x not in seen_na_cols), na_cols_row[0])
        seen_na_cols.add(col)
        examples.append({
            "sys_id": sid,
            "defect_type": "Пропуск в паспорте",
            "field": col_ru.get(col, col),
            "raw_value": "NULL / пусто",
            "clean_value": f"{c.get(col, '—')} (восстановлено ETL)",
        })

    with rt.engine.connect() as conn:
        ev_cnt = int(conn.execute(text("SELECT COUNT(*) FROM clean_events")).scalar() or 0)
        rep_cnt = int(conn.execute(text("SELECT COUNT(*) FROM clean_repairs")).scalar() or 0)
        insp_cnt = int(conn.execute(text("SELECT COUNT(*) FROM clean_inspections")).scalar() or 0)
        clim_rows = conn.execute(
            text(
                "SELECT climate_zone, AVG(ambient_temp_mean_c), "
                "SUM(freeze_thaw_cycles), MAX(soil_frost_depth_cm) "
                "FROM raw_climate GROUP BY climate_zone ORDER BY climate_zone"
            )
        ).fetchall()
        era5_row = conn.execute(
            text(
                "SELECT era5_temp_mean_c, era5_freeze_thaw_days, era5_source_url "
                "FROM raw_climate WHERE year_month = '2024-03' AND era5_temp_mean_c IS NOT NULL LIMIT 1"
            )
        ).fetchone()

    climate_zones = [
        {
            "climate_zone": str(r[0]),
            "avg_temp_c": round(float(r[1]), 1),
            "freeze_thaw_total": int(r[2]),
            "max_frost_depth_cm": round(float(r[3]), 1),
        }
        for r in clim_rows
    ]

    # Живая агрегация полигона (36 диспетчерских квадратов 6x6) поверх активной модели и Redis
    base_slice = "2024-09-01" if as_of_date.startswith("2024-09-") else as_of_date
    feat_df = rt.offline_store.get_historical_features(base_slice).copy()
    feat_df["as_of_date"] = as_of_date
    for sid in set(rt.updated_online_sys_ids) | {"GK-SYS-001417"}:
        cached, _ = rt.online_store.get_section_features(sid)
        if cached and str(cached.get("as_of_date", ""))[:10] == as_of_date[:10]:
            mask = feat_df["sys_id"] == sid
            if mask.any():
                idx = feat_df.index[mask][0]
                for col in feat_df.columns:
                    if col in cached and cached[col] is not None:
                        feat_df.at[idx, col] = cached[col]

    p3_arr, p12_arr, tiers_arr, _, _, _, _ = _score_predict_dataframe(rt, feat_df)
    feat_df["p3"] = p3_arr
    feat_df["p12"] = p12_arr
    feat_df["tier"] = tiers_arr
    feat_df = feat_df.merge(clean_df[["sys_id", "climate_zone", "material"]], on="sys_id", how="left")
    zones_sorted = sorted(clean_df["climate_zone"].unique().tolist())
    zone_to_row = {z: i for i, z in enumerate(zones_sorted)}

    # Стабильное раскладывание участков по 6 квадратам в каждом районе
    num_part = feat_df["sys_id"].str.extract(r"(\d+)$")[0].fillna("0").astype(int)
    feat_df["grid_row"] = feat_df["climate_zone"].map(zone_to_row).fillna(0).astype(int)
    feat_df["grid_col"] = num_part % 6
    feat_df["square_idx"] = feat_df["grid_row"] * 6 + feat_df["grid_col"]

    grid_cells: list[dict[str, Any]] = []
    for sq_idx in range(36):
        sub = feat_df[feat_df["square_idx"] == sq_idx].sort_values(by=["tier", "p12"], ascending=[True, False])
        gr, gc = divmod(sq_idx, 6)
        z_name = zones_sorted[gr] if gr < len(zones_sorted) else f"Район-{gr+1}"
        has_demo = bool((sub["sys_id"] == "GK-SYS-001417").any())
        grid_cells.append({
            "square_id": f"КВ-{gr+1}.{gc+1}",
            "row": gr,
            "col": gc,
            "zone": z_name,
            "pipes_count": int(len(sub)),
            "avg_risk_12m": round(float(sub["p12"].mean()) if len(sub) else 0.0, 4),
            "max_risk_3m": round(float(sub["p3"].max()) if len(sub) else 0.0, 4),
            "emergency_count": int((sub["tier"] == 1).sum()),
            "contains_demo_pipe": has_demo,
            "top_pipes": [
                {
                    "sys_id": str(pr["sys_id"]),
                    "risk_3m": round(float(pr["p3"]), 4),
                    "risk_12m": round(float(pr["p12"]), 4),
                    "tier": int(pr["tier"]),
                    "material": str(pr.get("material", "—")),
                }
                for _, pr in sub.head(5).iterrows()
            ],
        })

    era5_feat_val = float(feat_df["era5_freeze_thaw_days_12m"].iloc[0]) if "era5_freeze_thaw_days_12m" in feat_df.columns and len(feat_df) else 0.0
    return {
        "funnel": {
            "raw_rows": int(len(raw_df)),
            "duplicates_removed": int(dup_mask.sum()),
            "missing_values_total": int(sum(miss_by_col.values())),
            "missing_by_column": miss_by_col,
            "outliers_corrected": int(outlier_mask.sum()),
            "clean_rows": int(len(clean_df)),
            "events_count": ev_cnt,
            "repairs_count": rep_cnt,
            "inspections_count": insp_cnt,
        },
        "defect_examples": examples[:8],
        "climate_zones": climate_zones,
        "open_meteo_era5_trace": {
            "raw_climate_2024_03_temp_c": round(float(era5_row[0]), 2) if era5_row else None,
            "raw_climate_2024_03_freeze_days": int(float(era5_row[1])) if era5_row else None,
            "feat_era5_freeze_thaw_days_12m": round(era5_feat_val, 1),
            "source_url": str(era5_row[2]) if era5_row and era5_row[2] else "",
        },
        "polygon_grid": grid_cells,
    }


@app.post("/api/v1/auth/token", response_model=TokenResponse)
def login_for_token(req: TokenRequest) -> TokenResponse:
    rt = get_runtime()
    if req.password != get_demo_password():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")

    with rt.engine.connect() as conn:
        user = conn.execute(
            text("SELECT email, role, tenant_id, is_active FROM users WHERE email = :em"),
            {"em": req.email},
        ).fetchone()
    if user is None or not bool(user[3]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unknown or inactive user")

    token = create_access_token(email=str(user[0]), role=str(user[1]), tenant_id=str(user[2]))
    return TokenResponse(
        access_token=token,
        role=str(user[1]),
        email=str(user[0]),
        tenant_id=str(user[2]),
    )


@app.post("/api/v1/verify/wav", response_model=WavVerifyResponse)
async def verify_wav_endpoint(
    file: UploadFile = File(...),
    element_id: str = Form("UNKNOWN-SECTION"),
    register_hash: bool = Form(True),
    _user: dict[str, Any] = Depends(require_roles("engineer", "manager", "admin")),
) -> WavVerifyResponse:
    rt = get_runtime()
    tmp_path = await _save_upload_temp_wav(file)
    try:
        with rt.engine.connect() as conn:
            known = {r[0] for r in conn.execute(text("SELECT pcm_sha256 FROM raw_wav_registry")).fetchall()}
        qa = evaluate_wav_gatekeeper(
            tmp_path,
            known_pcm_hashes=known,
            gatekeeper_model_path=MODELS_DIR / "qa_gatekeeper.joblib",
        )
        pcm_hash = qa.get("pcm_sha256")
        replay = bool(
            qa["qa_status"] == "REPLAY_DETECTED"
            or (pcm_hash and rt.online_store.is_pcm_hash_known(pcm_hash))
        )
        if replay and qa["qa_status"] != "REPLAY_DETECTED":
            qa["qa_status"] = "REPLAY_DETECTED"
            if "DUPLICATE_PCM_REPLAY" not in qa.get("warnings", []):
                qa.setdefault("warnings", []).append("DUPLICATE_PCM_REPLAY")

        if register_hash and pcm_hash and not replay and qa["qa_status"] in ("PASS", "INCOHERENT"):
            rt.online_store.register_pcm_hash(pcm_hash)
            is_pg = (rt.engine.dialect.name == "postgresql")
            now_dt = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
            with rt.engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO raw_wav_registry (wav_id, file_name, element_id, file_sha256, pcm_sha256, "
                        "qa_status, overload_fraction, coherence_bw_hz, spoof_prob, wave_speed_mps, recorded_at, data_origin) "
                        "VALUES (:wid, :fn, :eid, :fsha, :psha, :st, :ov, :bw, :sp, :ws, :rec, 'api_upload')"
                    ),
                    {
                        "wid": f"WAV-{uuid.uuid4().hex[:10].upper()}",
                        "fn": file.filename or "upload.wav",
                        "eid": element_id,
                        "fsha": qa.get("file_sha256", ""),
                        "psha": pcm_hash,
                        "st": qa["qa_status"],
                        "ov": qa.get("overload_fraction", 0.0),
                        "bw": qa.get("coherence_bandwidth_hz", 0.0),
                        "sp": qa.get("spoof_probability", 0.0),
                        "ws": None,
                        "rec": now_dt if is_pg else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                )

        return WavVerifyResponse(
            **{k: v for k, v in qa.items() if k in WavVerifyResponse.model_fields},
            already_registered_replay=replay,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/v1/locate", response_model=LocateResponse)
async def locate_leak_endpoint(
    file: UploadFile = File(...),
    sys_id: str = Form("GK-SYS-001417"),
    pipe_length_m: float | None = Form(None),
    diameter_mm: float | None = Form(None),
    thickness_mm: float | None = Form(None),
    material: str | None = Form(None),
    water_temp_c: float = Form(85.0),
    _user: dict[str, Any] = Depends(require_roles("engineer", "manager", "admin")),
) -> LocateResponse:
    rt = get_runtime()
    tmp_path = await _save_upload_temp_wav(file)
    try:
        qa = evaluate_wav_gatekeeper(
            tmp_path,
            known_pcm_hashes=None,
            gatekeeper_model_path=MODELS_DIR / "qa_gatekeeper.joblib",
        )
        if qa["qa_status"] in ("INVALID_CONTAINER", "REJECTED_INVALID_SIGNAL", "POSSIBLE_OVERLOAD", "REJECTED_SPOOF_SIGNAL"):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"qa_status": qa["qa_status"], "warnings": qa.get("warnings", [])},
            )

        audio, sr, _, _, _ = read_wav_pcm(tmp_path)
        passport = _lookup_section_passport(rt.engine, sys_id)
        length_m = float(pipe_length_m or passport["route_length_m"])
        diam_mm = float(diameter_mm or passport["diameter_mm"])
        thick_mm = float(thickness_mm or passport["nominal_thickness_mm"])
        mat = material or passport["material"]

        if rt.model_1d is not None:
            with torch.no_grad():
                x1 = torch.from_numpy(prepare_stereo_tensor(audio))[None, :, :]
                p1 = torch.softmax(rt.model_1d(x1), dim=1).squeeze(0).numpy()
        else:
            p1 = np.array([0.34, 0.33, 0.33], dtype=np.float32)

        if rt.model_2d is not None:
            with torch.no_grad():
                x2 = torch.from_numpy(compute_log_spectrogram_patch(audio, sr))[None, :, :, :]
                p2 = torch.softmax(rt.model_2d(x2), dim=1).squeeze(0).numpy()
        else:
            p2 = p1.copy()

        p_ens = 0.5 * p1 + 0.5 * p2
        pred_cls = CLASS_LABELS[int(np.argmax(p_ens))]
        c_k = compute_korteweg_speed(diam_mm, thick_mm, material=mat, water_temp_c=water_temp_c)

        if qa["is_valid_for_localization"]:
            tdoa = run_cross_correlation_tdoa(audio, sr, pipe_length_m=length_m, wave_speed_mps=c_k)
        else:
            tdoa = {"leak_x_m": None, "tau_ms": None, "z_score": 0.0, "verdict": f"{qa['qa_status']}_NO_TDOA"}

        return LocateResponse(
            sys_id=sys_id,
            qa_status=qa["qa_status"],
            is_valid_for_localization=bool(qa["is_valid_for_localization"]),
            warnings=list(qa.get("warnings", [])),
            predicted_class=pred_cls,
            class_probabilities={c: round(float(v), 4) for c, v in zip(CLASS_LABELS, p_ens)},
            prob_1d_cnn={c: round(float(v), 4) for c, v in zip(CLASS_LABELS, p1)},
            prob_2d_cnn={c: round(float(v), 4) for c, v in zip(CLASS_LABELS, p2)},
            pipe_length_m=length_m,
            korteweg_speed_mps=c_k,
            tdoa=tdoa,
            ut_method_note="Гидроакустическая локация работает в диапазоне 50 Гц – 10 кГц; контактный УЗТ (2–5 МГц) применяется локально в камерах/шурфах.",
        )
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/v1/diagnose", response_model=DiagnoseResponse)
async def diagnose_wall_endpoint(
    file: UploadFile | None = File(None),
    sys_id: str = Form("GK-SYS-001417"),
    ut_a_mm: float | None = Form(None),
    ut_b_mm: float | None = Form(None),
    pressure_mpa: float | None = Form(None),
    diameter_mm: float | None = Form(None),
    nominal_thickness_mm: float | None = Form(None),
    material: str | None = Form(None),
    insulation_type: str | None = Form(None),
    pipe_age_years: float | None = Form(None),
    _user: dict[str, Any] = Depends(require_roles("engineer", "manager", "admin")),
) -> DiagnoseResponse:
    rt = get_runtime()
    passport = _lookup_section_passport(rt.engine, sys_id)
    audio: np.ndarray | None = None
    sr = 16000
    coherence_mean = 0.0
    qa_status: str | None = None

    tmp_path: Path | None = None
    try:
        if file is not None:
            tmp_path = await _save_upload_temp_wav(file)
            qa = evaluate_wav_gatekeeper(
                tmp_path,
                known_pcm_hashes=None,
                gatekeeper_model_path=MODELS_DIR / "qa_gatekeeper.joblib",
            )
            if qa["qa_status"] in ("INVALID_CONTAINER", "REJECTED_INVALID_SIGNAL", "POSSIBLE_OVERLOAD", "REJECTED_SPOOF_SIGNAL"):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail={"qa_status": qa["qa_status"], "warnings": qa.get("warnings", [])},
                )
            audio, sr, _, _, _ = read_wav_pcm(tmp_path)
            coherence_mean = float(qa.get("coherence_mean", 0.0))
            qa_status = qa["qa_status"]

        res = run_diagnose_assessment(
            pipe_diameter_mm=float(diameter_mm or passport["diameter_mm"]),
            nominal_thickness_mm=float(nominal_thickness_mm or passport["nominal_thickness_mm"]),
            pressure_mpa=float(pressure_mpa or passport["pressure_mpa"]),
            material=material or passport["material"],
            insulation_type=insulation_type or passport["insulation_type"],
            pipe_age_years=float(pipe_age_years or passport["pipe_age_years"]),
            ut_a_mm=ut_a_mm,
            ut_b_mm=ut_b_mm,
            audio=audio,
            sr=sr,
            reg_bundle=rt.diagnose_reg,
            coherence_mean=coherence_mean,
        )
        return DiagnoseResponse(sys_id=sys_id, qa_status=qa_status, **res)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.post("/api/v1/monitor/loggers", response_model=MonitorLoggerResponse)
def ingest_logger_telemetry(
    req: MonitorLoggerRequest,
    _user: dict[str, Any] = Depends(require_roles("engineer", "manager", "admin")),
) -> MonitorLoggerResponse:
    rt = get_runtime()
    pub_backend = rt.producer.send_event(TOPIC_MONITOR, req.sys_id, req.model_dump())
    stats = rt.consumer.process_pending(max_records=50)
    # Если событие обработано внешним фоновым контейнером streaming-consumer в Docker Compose, дожидаемся его записи в БД
    if pub_backend == "kafka" and stats["processed"] == 0 and stats["duplicates_skipped"] == 0:
        for _ in range(12):
            with rt.engine.connect() as conn:
                found = conn.execute(
                    text("SELECT 1 FROM logger_telemetry WHERE telemetry_id = :tid"),
                    {"tid": req.telemetry_id},
                ).fetchone()
            if found is not None:
                stats = {"backend": "kafka_external_worker", "processed": 1, "duplicates_skipped": 0, "committed_offsets": 1}
                break
            time.sleep(0.25)
        else:
            # Если фоновый воркер не запущен отдельно, вычитываем/сохраняем синхронно
            if rt.consumer._persist_telemetry_record(req.model_dump()):
                stats = {"backend": "kafka_direct_persist", "processed": 1, "duplicates_skipped": 0, "committed_offsets": 1}

    rt.updated_online_sys_ids.add(req.sys_id)

    with rt.engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT night_min_noise_db FROM logger_telemetry "
                "WHERE sys_id = :sid ORDER BY observed_at ASC"
            ),
            {"sid": req.sys_id},
        ).fetchall()
    series = [float(r[0]) for r in rows]
    trend = evaluate_monitor_night_trend(series, baseline_threshold_db=4.5)
    return MonitorLoggerResponse(
        telemetry_id=req.telemetry_id,
        sys_id=req.sys_id,
        producer_backend=pub_backend,
        kafka_consume_stats=stats,
        trend_assessment=trend,
        history_db_series=series[-16:],
        online_store_backend=rt.online_store.backend,
    )


@app.post("/api/v1/inspections", response_model=InspectionIngestResponse)
def ingest_field_inspection(
    req: InspectionIngestRequest,
    _user: dict[str, Any] = Depends(require_roles("engineer", "manager", "admin")),
) -> InspectionIngestResponse:
    rt = get_runtime()
    is_pg = (rt.engine.dialect.name == "postgresql")
    recorded_str = req.recorded_at or req.measured_at
    m_val: Any = dt.datetime.fromisoformat(req.measured_at.replace(" ", "T")) if is_pg else req.measured_at
    r_val: Any = dt.datetime.fromisoformat(recorded_str.replace(" ", "T")) if is_pg else recorded_str

    anchors = [v for v in (req.ut_a_mm, req.ut_b_mm) if v is not None]
    min_thk = req.min_thickness_mm if req.min_thickness_mm is not None else (min(anchors) if anchors else None)

    repair_id: str | None = None
    with rt.engine.begin() as conn:
        conn.execute(text("DELETE FROM raw_inspections WHERE inspection_id = :iid"), {"iid": req.inspection_id})
        conn.execute(text("DELETE FROM clean_inspections WHERE inspection_id = :iid"), {"iid": req.inspection_id})
        insp_params = {
            "iid": req.inspection_id,
            "sid": req.sys_id,
            "m_at": m_val,
            "r_at": r_val,
            "mod": req.module,
            "ua": req.ut_a_mm,
            "ub": req.ut_b_mm,
            "mth": min_thk,
            "ld": req.leak_detected,
            "lc": req.leak_confidence,
            "ndb": req.night_noise_delta_db,
            "est": req.engineer_status,
            "orig": "field_closed_loop",
        }
        conn.execute(
            text(
                "INSERT INTO raw_inspections (inspection_id, element_id, measured_at, recorded_at, module, "
                "ut_a_mm, ut_b_mm, min_thickness_mm, leak_detected, leak_confidence, night_noise_delta_db, "
                "engineer_status, data_origin) "
                "VALUES (:iid, :sid, :m_at, :r_at, :mod, :ua, :ub, :mth, :ld, :lc, :ndb, :est, :orig)"
            ),
            insp_params,
        )
        conn.execute(
            text(
                "INSERT INTO clean_inspections (inspection_id, sys_id, measured_at, recorded_at, module, "
                "ut_a_mm, ut_b_mm, min_thickness_mm, leak_detected, leak_confidence, night_noise_delta_db, "
                "engineer_status, data_origin) "
                "VALUES (:iid, :sid, :m_at, :r_at, :mod, :ua, :ub, :mth, :ld, :lc, :ndb, :est, :orig)"
            ),
            insp_params,
        )

        if req.repair_performed:
            repair_id = req.repair_id or f"REP-LOOP-{uuid.uuid4().hex[:8].upper()}"
            r_date_str = req.repair_date or req.measured_at[:10]
            passport = _lookup_section_passport(rt.engine, req.sys_id)
            post_thk = float(req.post_repair_thickness_mm or passport["nominal_thickness_mm"])
            conn.execute(text("DELETE FROM raw_repairs WHERE repair_id = :rid"), {"rid": repair_id})
            conn.execute(text("DELETE FROM clean_repairs WHERE repair_id = :rid"), {"rid": repair_id})
            conn.execute(
                text(
                    "INSERT INTO raw_repairs (repair_id, element_id, repair_date, repair_type, "
                    "replaced_length_m, post_repair_thickness_mm, data_origin) "
                    "VALUES (:rid, :sid, :rdate, :rtype, :rlen, :pthk, 'field_closed_loop')"
                ),
                {
                    "rid": repair_id,
                    "sid": req.sys_id,
                    "rdate": dt.date.fromisoformat(r_date_str[:10]) if is_pg else r_date_str[:10],
                    "rtype": req.repair_type,
                    "rlen": req.replaced_length_m,
                    "pthk": post_thk,
                },
            )
            conn.execute(
                text(
                    "INSERT INTO clean_repairs (repair_id, sys_id, repair_date, repair_type, "
                    "replaced_length_m, post_repair_thickness_mm, data_origin) "
                    "VALUES (:rid, :sid, :rdate_ts, :rtype, :rlen, :pthk, 'field_closed_loop')"
                ),
                {
                    "rid": repair_id,
                    "sid": req.sys_id,
                    "rdate_ts": dt.datetime.fromisoformat(f"{r_date_str[:10]}T18:00:00") if is_pg else f"{r_date_str[:10]} 18:00:00",
                    "rtype": req.repair_type,
                    "rlen": req.replaced_length_m,
                    "pthk": post_thk,
                },
            )
            min_thk = post_thk

        if min_thk is not None:
            conn.execute(
                text(
                    "UPDATE enriched_pipe_sections SET latest_min_thickness_mm = :mth, "
                    "updated_at = :upd WHERE sys_id = :sid"
                ),
                {"mth": min_thk, "upd": r_val, "sid": req.sys_id},
            )

    sec_series = rt.offline_store.get_section_features_at_date(req.sys_id, req.as_of_rescore_date)
    if sec_series is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Section {req.sys_id} not found")

    feat_dict = {
        str(k): (
            None
            if pd.isna(v)
            else (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer, int)) else str(v)))
        )
        for k, v in sec_series.to_dict().items()
    }
    lat_ms = rt.online_store.set_section_features(req.sys_id, feat_dict)
    rt.updated_online_sys_ids.add(req.sys_id)

    return InspectionIngestResponse(
        inspection_id=req.inspection_id,
        repair_id=repair_id,
        sys_id=req.sys_id,
        as_of_rescore_date=req.as_of_rescore_date,
        online_store_backend=rt.online_store.backend,
        online_store_latency_ms=lat_ms,
        updated_features=feat_dict,
    )


@app.post("/api/v1/predict/risk", response_model=PredictRiskResponse)
def predict_section_risk(
    req: PredictRiskRequest,
    _user: dict[str, Any] = Depends(require_roles("manager", "admin")),
) -> PredictRiskResponse:
    rt = get_runtime()
    feat_dict: dict[str, Any] | None = None
    feat_source = "offline_store:sql"
    read_ms = 0.0

    if req.use_online_store:
        cached, read_ms = rt.online_store.get_section_features(req.sys_id)
        if cached and str(cached.get("as_of_date", ""))[:10] == req.as_of_date[:10]:
            feat_dict = cached
            feat_source = f"online_store:{rt.online_store.backend}"

    if feat_dict is None:
        t0 = time.perf_counter()
        sec_series = rt.offline_store.get_section_features_at_date(req.sys_id, req.as_of_date)
        read_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if sec_series is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Section {req.sys_id} not found")
        feat_dict = sec_series.to_dict()
        feat_source = "offline_store:sql"
        rt.online_store.set_section_features(req.sys_id, {k: (None if pd.isna(v) else v) for k, v in feat_dict.items()})

    df_one = pd.DataFrame([feat_dict])
    p3_arr, p12_arr, tiers_arr, mv_12m, algo_12m, mv_3m, algo_3m = _score_predict_dataframe(rt, df_one)
    _, heur_12m = compute_physics_heuristic_prob(df_one.iloc[0])
    tier = int(tiers_arr[0])
    is_urgent = (tier == 1)
    dispatch_dec = "URGENT_LEAK_DISPATCH" if is_urgent else "PLANNED_MAINTENANCE_QUEUE"

    is_pg = (rt.engine.dialect.name == "postgresql")
    now_dt = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    with rt.engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO predict_snapshots (sys_id, scored_at, as_of_date, scoring_mode, "
                "model_version, priority_tier, risk_score_3m, risk_score_12m, rank_position) "
                "VALUES (:sid, :sat, :asof, :mode, :mv, :pt, :r3, :r12, NULL)"
            ),
            {
                "sid": req.sys_id,
                "sat": now_dt if is_pg else now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "asof": dt.date.fromisoformat(req.as_of_date[:10]) if is_pg else req.as_of_date[:10],
                "mode": req.scoring_mode,
                "mv": mv_12m,
                "pt": tier,
                "r3": round(float(p3_arr[0]), 4),
                "r12": round(float(p12_arr[0]), 4),
            },
        )

    return PredictRiskResponse(
        sys_id=req.sys_id,
        as_of_date=req.as_of_date,
        scoring_mode=req.scoring_mode,
        priority_tier=tier,
        urgent_dispatch=is_urgent,
        dispatch_decision=dispatch_dec,
        priority_label=_tier_label(tier),
        feature_source=feat_source,
        feature_read_latency_ms=read_ms,
        model_version=mv_12m,
        algorithm=algo_12m,
        model_version_3m=mv_3m,
        algorithm_3m=algo_3m,
        model_version_12m=mv_12m,
        algorithm_12m=algo_12m,
        risk_score_3m=round(float(p3_arr[0]), 4),
        risk_score_12m=round(float(p12_arr[0]), 4),
        gost_heuristic_score_12m=round(heur_12m, 4),
        key_features={
            k: feat_dict.get(k)
            for k in (
                "pipe_age_years",
                "events_prev_12m",
                "events_prev_36m",
                "repairs_total_hist",
                "clamp_repairs_hist",
                "has_field_inspection",
                "min_thickness_ratio",
                "residual_margin_ratio",
                "latest_leak_detected",
                "latest_leak_confidence",
                "night_noise_delta_db",
                "zone_freeze_cycles_12m",
            )
        },
    )


@app.get("/api/v1/predict/top-k", response_model=TopKResponse)
def predict_top_k(
    as_of_date: str = Query("2024-09-01"),
    k: int = Query(15, ge=1, le=250),
    use_online_overlay: bool = Query(True),
    highlight_sys_id: str | None = Query(None),
    _user: dict[str, Any] = Depends(require_roles("manager", "admin")),
) -> TopKResponse:
    rt = get_runtime()
    # Используем базовый материализованный срез (или ближайший <= as_of_date, чтобы не пересчитывать 6000 строк в SQL при онлайн-оверлее)
    base_slice_date = "2024-09-01" if as_of_date.startswith("2024-09-") else as_of_date
    df = rt.offline_store.get_historical_features(base_slice_date).copy()
    df["as_of_date"] = as_of_date
    sources = pd.Series("offline_store:sql", index=df.index, dtype=object)

    if use_online_overlay:
        overlay_ids = set(rt.updated_online_sys_ids)
        if highlight_sys_id:
            overlay_ids.add(highlight_sys_id)
        for sid in overlay_ids:
            cached, _ = rt.online_store.get_section_features(sid)
            if cached and str(cached.get("as_of_date", ""))[:10] == as_of_date[:10]:
                mask = df["sys_id"] == sid
                if mask.any():
                    idx = df.index[mask][0]
                    for col in df.columns:
                        if col in cached and cached[col] is not None:
                            df.at[idx, col] = cached[col]
                    sources.at[idx] = f"online_store:{rt.online_store.backend}"

    p3_raw, p12_raw, tiers_arr, mv_12m, algo_12m, mv_3m, algo_3m = _score_predict_dataframe(rt, df)
    df["_raw_p3"] = p3_raw
    df["_raw_p12"] = p12_raw
    df["priority_tier"] = tiers_arr
    df["risk_score_3m"] = np.round(p3_raw, 4)
    df["risk_score_12m"] = np.round(p12_raw, 4)
    df["feature_source"] = sources

    # Сортировка: правило urgent_dispatch (tier=1) всегда поднимает свежие подтверждённые утечки на #1, не искажая вероятности p3/p12
    days_insp_all = df["days_since_inspection"].fillna(9999.0).to_numpy(dtype=np.float64)
    leak_conf_all = df["latest_leak_confidence"].fillna(0.0).to_numpy(dtype=np.float64)
    df["_sort_primary"] = np.where(
        df["priority_tier"] == 1,
        10.0 + 0.5 * np.exp(-days_insp_all / 4.0) + 0.3 * leak_conf_all + df["_raw_p3"],
        df["_raw_p12"],
    )
    df_sorted = df.sort_values(
        by=["priority_tier", "_sort_primary", "_raw_p3", "sys_id"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)
    df_sorted["rank"] = np.arange(1, len(df_sorted) + 1)
    emerg_cnt = int((df_sorted["priority_tier"] == 1).sum())

    def _to_item(row: pd.Series) -> TopKItem:
        t_val = int(row["priority_tier"])
        return TopKItem(
            rank=int(row["rank"]),
            sys_id=str(row["sys_id"]),
            priority_tier=t_val,
            urgent_dispatch=(t_val == 1),
            priority_label=_tier_label(t_val),
            risk_score_12m=float(row["risk_score_12m"]),
            risk_score_3m=float(row["risk_score_3m"]),
            events_prev_12m=int(row["events_prev_12m"]),
            min_thickness_ratio=round(float(row["min_thickness_ratio"]), 4),
            residual_margin_ratio=round(float(row["residual_margin_ratio"]), 4),
            latest_leak_detected=int(row["latest_leak_detected"]),
            night_noise_delta_db=round(float(row["night_noise_delta_db"]), 2),
            feature_source=str(row["feature_source"]),
        )

    top_items = [_to_item(r) for _, r in df_sorted.head(k).iterrows()]
    hi_item: TopKItem | None = None
    if highlight_sys_id:
        hi_df = df_sorted[df_sorted["sys_id"] == highlight_sys_id]
        if len(hi_df) > 0:
            hi_item = _to_item(hi_df.iloc[0])

    return TopKResponse(
        as_of_date=as_of_date,
        model_version=mv_12m,
        algorithm=algo_12m,
        model_version_3m=mv_3m,
        algorithm_3m=algo_3m,
        model_version_12m=mv_12m,
        algorithm_12m=algo_12m,
        total_sections_scored=len(df_sorted),
        emergency_count=emerg_cnt,
        top_k=top_items,
        highlighted_section=hi_item,
    )


@app.post("/api/v1/models/activate", response_model=ModelActivateResponse)
def activate_model_version(
    req: ModelActivateRequest,
    _user: dict[str, Any] = Depends(require_roles("admin")),
) -> ModelActivateResponse:
    rt = get_runtime()
    with rt.engine.begin() as conn:
        row = conn.execute(
            text(
                "SELECT model_version, module, algorithm, train_cutoff_date, metrics_json "
                "FROM model_registry WHERE model_version = :mv"
            ),
            {"mv": req.model_version},
        ).fetchone()
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model version '{req.model_version}' not found in registry",
            )
        conn.execute(text("UPDATE model_registry SET is_active = FALSE WHERE module = :mod"), {"mod": row[1]})
        conn.execute(text("UPDATE model_registry SET is_active = TRUE WHERE model_version = :mv"), {"mv": req.model_version})

    _load_active_predict_model(rt)
    return ModelActivateResponse(
        activated_version=str(row[0]),
        module=str(row[1]),
        algorithm=str(row[2]),
        train_cutoff_date=str(row[3]) if row[3] else None,
        metrics=json.loads(str(row[4])) if row[4] else {},
    )
