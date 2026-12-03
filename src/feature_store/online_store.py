"""
Online Feature Store на базе Redis 7 (< 50 мс) для оперативного инференса REST API.
При запуске в Docker Compose / серверном окружении работает с реальным сервером Redis;
при автономном запуске unit-тестов без демона Redis прозрачно переключается в локальный кэш.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pandas as pd

try:
    import redis
except ImportError:
    redis = None  # type: ignore[assignment]

from src.config import get_settings


class OnlineFeatureStore:
    """Низколатентное хранилище актуальных признаков участков и реестра SHA-256 PCM."""

    def __init__(self, redis_url: str | None = None):
        self.redis_url = redis_url or get_settings().redis_url
        self._lock = threading.Lock()
        self._mem_kv: dict[str, str] = {}
        self._mem_sets: dict[str, set[str]] = {}
        self._client: Any = None
        self.backend = "in_memory_fallback"
        if redis is not None:
            try:
                client = redis.Redis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=0.5)
                client.ping()
                self._client = client
                self.backend = "redis"
            except Exception:
                self._client = None

    def set_section_features(self, sys_id: str, features: dict[str, Any]) -> float:
        """Сохраняет вектор признаков участка в Online Store; возвращает задержку записи (мс)."""
        t0 = time.perf_counter()
        key = f"gk:section:{sys_id}"
        payload = json.dumps(features, ensure_ascii=False, default=float)
        if self._client is not None:
            self._client.set(key, payload)
        else:
            with self._lock:
                self._mem_kv[key] = payload
        return round((time.perf_counter() - t0) * 1000.0, 3)

    def get_section_features(self, sys_id: str) -> tuple[dict[str, Any] | None, float]:
        """Считывает признаки участка из Online Store; возвращает (словарь, latency_ms)."""
        t0 = time.perf_counter()
        key = f"gk:section:{sys_id}"
        if self._client is not None:
            raw = self._client.get(key)
        else:
            with self._lock:
                raw = self._mem_kv.get(key)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return (json.loads(raw) if raw else None), lat_ms

    def clear_section_features(self, sys_id: str) -> None:
        key = f"gk:section:{sys_id}"
        if self._client is not None:
            self._client.delete(key)
        else:
            with self._lock:
                self._mem_kv.pop(key, None)

    def materialize_dataframe(self, df: pd.DataFrame) -> int:
        """Массово материализует витрину признаков из Offline Store в Online Store."""
        count = 0
        if self._client is not None:
            pipe = self._client.pipeline(transaction=False)
            for row in df.to_dict(orient="records"):
                sid = str(row["sys_id"])
                clean_row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
                pipe.set(f"gk:section:{sid}", json.dumps(clean_row, ensure_ascii=False, default=float))
                count += 1
            pipe.execute()
            return count

        for row in df.to_dict(orient="records"):
            sid = str(row["sys_id"])
            clean_row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
            self.set_section_features(sid, clean_row)
            count += 1
        return count

    def register_pcm_hash(self, pcm_sha256: str) -> bool:
        """Регистрирует криптохэш аудиосигнала (True — новый сигнал, False — дубликат Anti-Replay)."""
        if self._client is not None:
            return bool(self._client.sadd("gk:pcm_registry", pcm_sha256))
        with self._lock:
            s = self._mem_sets.setdefault("gk:pcm_registry", set())
            if pcm_sha256 in s:
                return False
            s.add(pcm_sha256)
            return True

    def is_pcm_hash_known(self, pcm_sha256: str) -> bool:
        if self._client is not None:
            return bool(self._client.sismember("gk:pcm_registry", pcm_sha256))
        with self._lock:
            return pcm_sha256 in self._mem_sets.get("gk:pcm_registry", set())
