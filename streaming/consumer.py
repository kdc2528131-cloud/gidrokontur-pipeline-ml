"""
Распределённый Kafka Consumer (group_id='gidrokontur-integrity-consumers').
Реализует строгую атомарность обработки (Блок 4.2):
  - enable_auto_commit=False;
  - фиксация смещения (commit) выполняется СТРОГО ПОСЛЕ успешной транзакции в PostgreSQL 16
    и обновления признака night_noise_delta_db в Online Feature Store (Redis 7);
  - идемпотентная дедупликация повторных сообщений по ключу telemetry_id.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from typing import Any

try:
    from kafka import KafkaConsumer
except ImportError:
    KafkaConsumer = None  # type: ignore[assignment,misc]

from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import get_settings
from src.etl_pipeline import ensure_schema, get_db_engine
from src.feature_store.online_store import OnlineFeatureStore
from streaming.producer import TOPIC_MONITOR, InMemoryTopicBus


class TelemetryConsumerWorker:
    """Обработчик потока телеметрии логгеров с ручной фиксацией смещения Kafka."""

    def __init__(
        self,
        engine: Engine | None = None,
        online_store: OnlineFeatureStore | None = None,
        bootstrap_servers: str | None = None,
        group_id: str = "gidrokontur-integrity-consumers",
        fallback_bus: InMemoryTopicBus | None = None,
        force_memory_bus: bool = False,
    ):
        self.engine = engine or get_db_engine()
        self.online_store = online_store or OnlineFeatureStore()
        self.group_id = group_id
        self.fallback_bus = fallback_bus
        self._consumer: Any = None
        self.backend = "in_memory_bus"

        if not force_memory_bus and KafkaConsumer is not None:
            try:
                self._consumer = KafkaConsumer(
                    TOPIC_MONITOR,
                    bootstrap_servers=bootstrap_servers or get_settings().kafka_bootstrap_servers,
                    group_id=group_id,
                    enable_auto_commit=False,
                    auto_offset_reset="earliest",
                    consumer_timeout_ms=800,
                    request_timeout_ms=2000,
                    api_version_auto_timeout_ms=1200,
                    value_deserializer=lambda b: json.loads(b.decode("utf-8")),
                )
                self.backend = "kafka"
            except Exception:
                self._consumer = None
                self.backend = "in_memory_bus"

    def _persist_telemetry_record(self, rec: dict[str, Any]) -> bool:
        """Транзакционно записывает замер логгера в БД и гарантирует синхронизацию Redis даже при повторной доставке."""
        is_pg = (self.engine.dialect.name == "postgresql")
        noise_db = float(rec["night_min_noise_db"])
        baseline_db = float(rec.get("baseline_noise_db", 38.4))
        delta_db = round(noise_db - baseline_db, 2)
        alert_status = rec.get(
            "alert_status",
            "ALERT_LEAK_SUSPECTED" if delta_db >= 4.5 else ("WARNING_NOISE_DRIFT" if delta_db >= 2.7 else "NORMAL_BACKGROUND"),
        )
        inserted_new = True

        with self.engine.begin() as conn:
            existing = conn.execute(
                text("SELECT 1 FROM logger_telemetry WHERE telemetry_id = :tid"),
                {"tid": rec["telemetry_id"]},
            ).fetchone()
            if existing is not None:
                inserted_new = False
            else:
                obs_raw = str(rec.get("observed_at", "2024-09-05 03:00:00"))
                obs_val: Any = dt.datetime.fromisoformat(obs_raw.replace(" ", "T")) if is_pg else obs_raw
                conn.execute(
                    text(
                        "INSERT INTO logger_telemetry (telemetry_id, logger_id, sys_id, observed_at, "
                        "night_min_noise_db, noise_spread_db, peak_freq_hz, battery_pct, alert_status) "
                        "VALUES (:tid, :lid, :sid, :obs, :ndb, :spr, :freq, :bat, :st)"
                    ),
                    {
                        "tid": rec["telemetry_id"],
                        "lid": rec.get("logger_id", "LOG-AUTO"),
                        "sid": rec["sys_id"],
                        "obs": obs_val,
                        "ndb": noise_db,
                        "spr": float(rec.get("noise_spread_db", 2.1)),
                        "freq": float(rec.get("peak_freq_hz", 1050.0)),
                        "bat": float(rec.get("battery_pct", 91.0)),
                        "st": alert_status,
                    },
                )

        # Идемпотентное восстановление Redis: выполняется и при первичной записи, и при redelivery после сбоя между БД и Redis
        feats, _ = self.online_store.get_section_features(rec["sys_id"])
        updated = feats or {"sys_id": rec["sys_id"]}
        updated["night_noise_delta_db"] = delta_db
        updated["latest_logger_alert"] = alert_status
        self.online_store.set_section_features(rec["sys_id"], updated)
        return inserted_new

    def process_pending(self, max_records: int = 50) -> dict[str, Any]:
        """Вычитывает пачку сообщений и коммитит offset строго после коммита в БД и Redis."""
        processed = 0
        duplicates = 0
        committed = 0

        if self._consumer is not None:
            polled = self._consumer.poll(timeout_ms=600, max_records=max_records)
            total_msgs = 0
            for _tp, msgs in polled.items():
                for msg in msgs:
                    total_msgs += 1
                    if self._persist_telemetry_record(msg.value):
                        processed += 1
                    else:
                        duplicates += 1
            if total_msgs > 0:
                self._consumer.commit()
                committed = total_msgs
            # Если одновременно есть события в локальной шине fallback — дренируем их тоже
            if self.fallback_bus is not None:
                fb_batch = self.fallback_bus.consume_batch(TOPIC_MONITOR, max_records=max_records)
                for item in fb_batch:
                    if self._persist_telemetry_record(item["value"]):
                        processed += 1
                    else:
                        duplicates += 1
                if fb_batch:
                    self.fallback_bus.commit(TOPIC_MONITOR, len(fb_batch))
                    committed += len(fb_batch)
        elif self.fallback_bus is not None:
            batch = self.fallback_bus.consume_batch(TOPIC_MONITOR, max_records=max_records)
            for item in batch:
                if self._persist_telemetry_record(item["value"]):
                    processed += 1
                else:
                    duplicates += 1
            if batch:
                self.fallback_bus.commit(TOPIC_MONITOR, len(batch))
                committed = len(batch)

        return {
            "backend": self.backend,
            "processed": processed,
            "duplicates_skipped": duplicates,
            "committed_offsets": committed,
        }

    def close(self) -> None:
        if self._consumer is not None:
            self._consumer.close()


def run_worker_loop(poll_interval_sec: float = 1.5) -> None:
    """Фоновый демон-обработчик очереди Kafka для запуска отдельным сервисом в Docker Compose."""
    engine = get_db_engine()
    ensure_schema(engine)
    worker = TelemetryConsumerWorker(engine=engine)
    try:
        while True:
            stats = worker.process_pending(max_records=100)
            if stats["processed"] > 0 or stats["duplicates_skipped"] > 0:
                print(f"[gidrokontur-consumer] committed batch: {stats}", flush=True)
            time.sleep(poll_interval_sec)
    except KeyboardInterrupt:
        worker.close()


if __name__ == "__main__":
    run_worker_loop()
