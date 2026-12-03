"""
Входной шлюз контроля качества и физической достоверности WAV-сигналов (QA Gatekeeper).
Выполняет проверку контейнера RIFF/WAVE, дедупликацию по SHA-256 PCM-данных (Anti-Replay),
выявление перегрузки АЦП, обрыва датчика, нестационарных помех, межканальной декогерентности
и ансамблевую ML-проверку (IsolationForest + RandomForest) чисто по физическим DSP-признакам.
"""

from __future__ import annotations

import hashlib
import wave
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from scipy.io import wavfile

from src.config import get_settings
from src.qa_gatekeeper.feature_extractor import (
    FEATURE_NAMES,
    compute_delay_compensated_coherence,
    extract_dsp_features,
)


def inspect_riff_container(filepath: str | Path) -> dict[str, Any]:
    """Проверяет целостность бинарного заголовка RIFF/WAVE."""
    with open(filepath, "rb") as f:
        header = f.read(44)
    valid = len(header) >= 44 and header[0:4] == b"RIFF" and header[8:12] == b"WAVE"
    return {"valid_riff": bool(valid)}


def read_wav_pcm(filepath: str | Path) -> tuple[np.ndarray, int, int, str, str]:
    """Читает PCM WAV в массив float32 [N, C] и вычисляет file_sha256 и pcm_sha256."""
    fp = Path(filepath)
    file_bytes = fp.read_bytes()
    file_sha256 = hashlib.sha256(file_bytes).hexdigest()

    try:
        with wave.open(str(fp), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            pcm_bytes = wf.readframes(wf.getnframes())
        pcm_sha256 = hashlib.sha256(pcm_bytes).hexdigest()
        if sampwidth == 2:
            arr = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(pcm_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            arr = (np.frombuffer(pcm_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError("Unsupported sample width")
        arr = arr.reshape(-1, channels) if channels > 1 else arr.reshape(-1, 1)
        return arr, sr, channels, file_sha256, pcm_sha256
    except Exception:
        sr, data = wavfile.read(str(fp))
        pcm_sha256 = hashlib.sha256(data.tobytes()).hexdigest()
        if data.dtype == np.int16:
            arr = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            arr = data.astype(np.float32) / 2147483648.0
        elif data.dtype == np.uint8:
            arr = (data.astype(np.float32) - 128.0) / 128.0
        else:
            arr = data.astype(np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr, int(sr), arr.shape[1], file_sha256, pcm_sha256


def evaluate_wav_gatekeeper(
    filepath: str | Path,
    known_pcm_hashes: Iterable[str] | None = None,
    gatekeeper_model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Проводит полный входной контроль WAV-сигнала перед подачей в модели Locate / Diagnose."""
    settings = get_settings()
    riff = inspect_riff_container(filepath)
    if not riff["valid_riff"]:
        return {
            "qa_status": "INVALID_CONTAINER",
            "is_valid_for_localization": False,
            "is_valid_for_classification": False,
            "warnings": ["INVALID_RIFF_HEADER"],
        }

    audio, sr, channels, file_sha256, pcm_sha256 = read_wav_pcm(filepath)
    duration_s = float(len(audio) / max(1, sr))
    rail_threshold = 32766.0 / 32768.0
    overload_fraction = float(np.mean(np.abs(audio) >= rail_threshold))
    rms_val = float(np.sqrt(np.mean(audio ** 2)))

    feats = extract_dsp_features(audio, sr)
    zcr_cv = float(feats[3])
    flatness = float(feats[5])
    bw_hz, coh_mean = compute_delay_compensated_coherence(audio, sr)

    warnings: list[str] = []
    if known_pcm_hashes and pcm_sha256 in set(known_pcm_hashes):
        warnings.append("DUPLICATE_PCM_REPLAY")
    if duration_s > settings.max_wav_duration_sec:
        warnings.append("DURATION_EXCEEDED")
    if rms_val < 1e-4:
        warnings.append("SILENCE_SIGNAL")
    if zcr_cv > 0.55:
        warnings.append("NON_STATIONARY_SPEECH_OR_BURST")
    if overload_fraction >= settings.overload_rail_fraction:
        warnings.append("POSSIBLE_OVERLOAD")
    if channels == 2 and bw_hz < settings.coherence_min_bandwidth_hz:
        warnings.append("INCOHERENT_CHANNELS")
    if channels == 1:
        warnings.append("MONO_CHANNEL_ONLY")

    spoof_prob = 0.0
    iso_anomaly = False
    if gatekeeper_model_path and Path(gatekeeper_model_path).exists():
        bundle = joblib.load(gatekeeper_model_path)
        x_vec = feats.reshape(1, -1)
        if "iso_forest" in bundle:
            iso_pred = int(bundle["iso_forest"].predict(x_vec)[0])
            iso_anomaly = (iso_pred == -1)
        if "classifier" in bundle:
            spoof_prob = float(bundle["classifier"].predict_proba(x_vec)[0, 1])

    # Детектирование примитивного гармонического спуфинга (ансамбль ML + вырожденная спектральная энтропия)
    is_spoof = bool(
        rms_val >= 1e-4
        and "POSSIBLE_OVERLOAD" not in warnings
        and "NON_STATIONARY_SPEECH_OR_BURST" not in warnings
        and "INCOHERENT_CHANNELS" not in warnings
        and (spoof_prob >= settings.spoof_prob_threshold or (iso_anomaly and flatness < 0.008))
    )
    if is_spoof:
        warnings.append("HARMONIC_SPOOF_ANOMALY")

    if "POSSIBLE_OVERLOAD" in warnings:
        qa_status = "POSSIBLE_OVERLOAD"
        allow_cls = False
        allow_loc = False
    elif {"DURATION_EXCEEDED", "SILENCE_SIGNAL", "NON_STATIONARY_SPEECH_OR_BURST"} & set(warnings):
        qa_status = "REJECTED_INVALID_SIGNAL"
        allow_cls = False
        allow_loc = False
    elif is_spoof:
        qa_status = "REJECTED_SPOOF_SIGNAL"
        allow_cls = False
        allow_loc = False
    elif "DUPLICATE_PCM_REPLAY" in warnings:
        qa_status = "REPLAY_DETECTED"
        allow_cls = True
        allow_loc = bw_hz >= settings.coherence_min_bandwidth_hz and channels == 2
    elif channels == 2 and bw_hz < settings.coherence_min_bandwidth_hz:
        qa_status = "INCOHERENT"
        allow_cls = True
        allow_loc = False
    else:
        qa_status = "PASS"
        allow_cls = True
        allow_loc = channels == 2

    return {
        "qa_status": qa_status,
        "is_valid_for_classification": allow_cls,
        "is_valid_for_localization": allow_loc,
        "warnings": warnings,
        "file_sha256": file_sha256,
        "pcm_sha256": pcm_sha256,
        "duration_s": round(duration_s, 3),
        "sample_rate_hz": int(sr),
        "channels": int(channels),
        "overload_fraction": round(overload_fraction, 6),
        "coherence_bandwidth_hz": round(bw_hz, 2),
        "coherence_mean": round(coh_mean, 4),
        "spoof_probability": round(spoof_prob, 4),
        "iso_forest_anomaly": iso_anomaly,
        "dsp_features": {name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, feats)},
    }
