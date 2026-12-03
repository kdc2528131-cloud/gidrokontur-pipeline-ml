"""Модульные тесты входного контроля QA Gatekeeper и Online Feature Store."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, WAV_SAMPLES_DIR
from src.feature_store.online_store import OnlineFeatureStore
from src.qa_gatekeeper.waveform_qa import evaluate_wav_gatekeeper, inspect_riff_container


def _write_temp_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1] if pcm.ndim == 2 else 1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def test_qa_passes_physical_leak_without_header_watermarks():
    wav = WAV_SAMPLES_DIR / "demo_gk_001417_leak.wav"
    qa = evaluate_wav_gatekeeper(wav, gatekeeper_model_path=MODELS_DIR / "qa_gatekeeper.joblib")
    assert qa["qa_status"] == "PASS"
    assert qa["is_valid_for_classification"] is True
    assert qa["is_valid_for_localization"] is True
    assert qa["coherence_bandwidth_hz"] >= 40.0


def test_qa_blocks_clipping_spoof_and_incoherent_channels():
    mdl_p = MODELS_DIR / "qa_gatekeeper.joblib"

    clipped = evaluate_wav_gatekeeper(WAV_SAMPLES_DIR / "136_qa_clipped_overload.wav", gatekeeper_model_path=mdl_p)
    assert clipped["qa_status"] == "POSSIBLE_OVERLOAD"
    assert clipped["is_valid_for_classification"] is False

    incoh = evaluate_wav_gatekeeper(WAV_SAMPLES_DIR / "142_qa_incoherent_noise.wav", gatekeeper_model_path=mdl_p)
    assert incoh["qa_status"] == "INCOHERENT"
    assert incoh["is_valid_for_classification"] is True
    assert incoh["is_valid_for_localization"] is False

    spoof = evaluate_wav_gatekeeper(WAV_SAMPLES_DIR / "156_qa_harmonic_spoof.wav", gatekeeper_model_path=mdl_p)
    assert spoof["qa_status"] == "REJECTED_SPOOF_SIGNAL"
    assert spoof["is_valid_for_classification"] is False
    assert spoof["is_valid_for_localization"] is False


def test_qa_replay_silence_and_invalid_riff(tmp_path: Path):
    leak_wav = WAV_SAMPLES_DIR / "demo_gk_001417_leak.wav"
    first = evaluate_wav_gatekeeper(leak_wav)
    replay = evaluate_wav_gatekeeper(leak_wav, known_pcm_hashes={first["pcm_sha256"]})
    assert replay["qa_status"] == "REPLAY_DETECTED"
    assert "DUPLICATE_PCM_REPLAY" in replay["warnings"]

    bad_file = tmp_path / "broken.wav"
    bad_file.write_bytes(b"NOT_A_RIFF_FILE_0000")
    assert evaluate_wav_gatekeeper(bad_file)["qa_status"] == "INVALID_CONTAINER"
    assert inspect_riff_container(bad_file)["valid_riff"] is False

    silence_wav = tmp_path / "silence.wav"
    _write_temp_wav(silence_wav, np.zeros((16000, 2), dtype=np.float32))
    sil_res = evaluate_wav_gatekeeper(silence_wav)
    assert sil_res["qa_status"] == "REJECTED_INVALID_SIGNAL"
    assert "SILENCE_SIGNAL" in sil_res["warnings"]


def test_online_feature_store_fallback_crud():
    store = OnlineFeatureStore(redis_url="redis://127.0.0.1:1/0")
    assert store.backend == "in_memory_fallback"
    lat_w = store.set_section_features("GK-TEST-1", {"events_prev_12m": 3, "min_thickness_ratio": 0.68})
    got, lat_r = store.get_section_features("GK-TEST-1")
    assert lat_w >= 0.0 and lat_r >= 0.0
    assert got is not None and got["events_prev_12m"] == 3

    df_bulk = pd.DataFrame([{"sys_id": "GK-BULK-1", "events_prev_12m": 1}])
    assert store.materialize_dataframe(df_bulk) == 1
    store.clear_section_features("GK-TEST-1")
    assert store.get_section_features("GK-TEST-1")[0] is None
    assert store.register_pcm_hash("hash_001") is True
    assert store.register_pcm_hash("hash_001") is False
