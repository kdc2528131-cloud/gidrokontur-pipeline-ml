"""Конфигурация сервисов и путей проекта ГидроКонтур-МЛ."""

from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SAMPLES_DIR = DATA_DIR / "samples"
WAV_SAMPLES_DIR = SAMPLES_DIR / "wav"
PROCESSED_DIR = DATA_DIR / "processed"
VAR_DIR = BASE_DIR / "var"
MODELS_DIR = BASE_DIR / "models" / "artifacts"
DOCS_DIR = BASE_DIR / "docs"
SQL_DIR = BASE_DIR / "sql"

DEFAULT_DB_PATH = VAR_DIR / "gidrokontur_catalog.db"


class Settings(BaseModel):
    """Параметры подключения к хранилищам, шине событий и безопасности API."""

    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"
        )
    )
    redis_url: str = Field(
        default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0")
    )
    kafka_bootstrap_servers: str = Field(
        default_factory=lambda: os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    )
    jwt_secret: str = Field(
        default_factory=lambda: os.getenv(
            "JWT_SECRET", "dev-only-secret-key-gidrokontur-mlops-2026-secure-32b"
        )
    )
    jwt_algorithm: str = "HS256"
    weather_scrape_url: str = Field(
        default_factory=lambda: os.getenv("WEATHER_SCRAPE_URL", "")
    )
    as_of_default: str = "2024-09-01"
    overload_rail_fraction: float = 0.01
    coherence_min_bandwidth_hz: float = 40.0
    spoof_prob_threshold: float = 0.70
    max_wav_duration_sec: int = 600


def get_settings() -> Settings:
    """Возвращает актуальный экземпляр настроек с подготовкой рабочих папок."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    VAR_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return Settings()
