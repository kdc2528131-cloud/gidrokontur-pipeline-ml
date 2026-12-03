"""Интеграционный тест потокового контура Kafka Producer -> Consumer с ручным commit и идемпотентностью."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import text

from src.etl_pipeline import ensure_schema, get_db_engine, seed_operational_tables
from src.feature_store.online_store import OnlineFeatureStore
from streaming.consumer import TelemetryConsumerWorker
from streaming.producer import TOPIC_MONITOR, InMemoryTopicBus, TelemetryProducer


def test_kafka_streaming_manual_commit_and_idempotency(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'stream_test.db').as_posix()}"
    engine = get_db_engine(db_url)
    ensure_schema(engine)
    seed_operational_tables(engine)

    bus = InMemoryTopicBus()
    online_store = OnlineFeatureStore(redis_url="redis://127.0.0.1:1/0")
    producer = TelemetryProducer(fallback_bus=bus, force_memory_bus=True)
    consumer = TelemetryConsumerWorker(engine=engine, online_store=online_store, fallback_bus=bus, force_memory_bus=True)

    payload = {
        "telemetry_id": "TEL-IDEMP-001",
        "logger_id": "LOG-1417-NORTH",
        "sys_id": "GK-SYS-001417",
        "observed_at": "2024-09-05 03:15:00",
        "night_min_noise_db": 46.5,
        "baseline_noise_db": 38.4,
    }
    # Отправляем одно и то же событие дважды (имитация at-least-once доставки в Kafka)
    producer.send_event(TOPIC_MONITOR, "GK-SYS-001417", payload)
    producer.send_event(TOPIC_MONITOR, "GK-SYS-001417", payload)

    stats = consumer.process_pending(max_records=10)
    assert stats["processed"] == 1
    assert stats["duplicates_skipped"] == 1
    assert stats["committed_offsets"] == 2

    with engine.connect() as conn:
        cnt = conn.execute(
            text("SELECT COUNT(*) FROM logger_telemetry WHERE telemetry_id = 'TEL-IDEMP-001'")
        ).scalar()
    assert cnt == 1

    cached, _ = online_store.get_section_features("GK-SYS-001417")
    assert cached is not None
    assert cached["night_noise_delta_db"] == 8.1
    assert cached["latest_logger_alert"] == "ALERT_LEAK_SUSPECTED"
    engine.dispose()


def test_kafka_redelivery_recovers_redis_after_mid_flight_crash(tmp_path: Path):
    """Если сбой произошёл после коммита в БД, но до записи в Redis, повторная доставка восстанавливает Redis без дубля в БД."""
    db_url = f"sqlite:///{(tmp_path / 'stream_crash.db').as_posix()}"
    engine = get_db_engine(db_url)
    ensure_schema(engine)
    seed_operational_tables(engine)

    bus = InMemoryTopicBus()
    online_store = OnlineFeatureStore(redis_url="redis://127.0.0.1:1/0")
    producer = TelemetryProducer(fallback_bus=bus, force_memory_bus=True)
    consumer = TelemetryConsumerWorker(engine=engine, online_store=online_store, fallback_bus=bus, force_memory_bus=True)

    payload = {
        "telemetry_id": "TEL-CRASH-001",
        "logger_id": "LOG-1417-CRASH",
        "sys_id": "GK-SYS-001417",
        "observed_at": "2024-09-05 03:30:00",
        "night_min_noise_db": 48.9,
        "baseline_noise_db": 38.4,
    }
    orig_set = online_store.set_section_features

    def fail_on_redis(*_args, **_kwargs):
        raise RuntimeError("Simulated crash between DB commit and Redis write")

    online_store.set_section_features = fail_on_redis  # type: ignore[method-assign]
    producer.send_event(TOPIC_MONITOR, "GK-SYS-001417", payload)
    with pytest.raises(RuntimeError, match="Simulated crash"):
        consumer.process_pending(max_records=10)

    with engine.connect() as conn:
        cnt_after_crash = conn.execute(
            text("SELECT COUNT(*) FROM logger_telemetry WHERE telemetry_id = 'TEL-CRASH-001'")
        ).scalar()
    assert cnt_after_crash == 1
    assert online_store.get_section_features("GK-SYS-001417")[0] is None

    # Восстанавливаем Redis и имитируем повторную доставку сообщения после рестарта консьюмера
    online_store.set_section_features = orig_set  # type: ignore[method-assign]
    producer.send_event(TOPIC_MONITOR, "GK-SYS-001417", payload)
    stats = consumer.process_pending(max_records=10)
    assert stats["processed"] == 0
    assert stats["duplicates_skipped"] == 1
    assert stats["committed_offsets"] == 1

    with engine.connect() as conn:
        cnt_after_retry = conn.execute(
            text("SELECT COUNT(*) FROM logger_telemetry WHERE telemetry_id = 'TEL-CRASH-001'")
        ).scalar()
    assert cnt_after_retry == 1

    recovered, _ = online_store.get_section_features("GK-SYS-001417")
    assert recovered is not None
    assert recovered["night_noise_delta_db"] == 10.5
    assert recovered["latest_logger_alert"] == "ALERT_LEAK_SUSPECTED"
    engine.dispose()


def test_kafka_out_of_order_stale_redelivery_does_not_overwrite_newer_redis(tmp_path: Path):
    """Более старое или повторно доставленное сообщение не перезаписывает более свежий замер в Redis."""
    db_url = f"sqlite:///{(tmp_path / 'stream_ooo.db').as_posix()}"
    engine = get_db_engine(db_url)
    ensure_schema(engine)
    seed_operational_tables(engine)

    bus = InMemoryTopicBus()
    online_store = OnlineFeatureStore(redis_url="redis://127.0.0.1:1/0")
    producer = TelemetryProducer(fallback_bus=bus, force_memory_bus=True)
    consumer = TelemetryConsumerWorker(engine=engine, online_store=online_store, fallback_bus=bus, force_memory_bus=True)

    newer = {
        "telemetry_id": "TEL-NEW-02",
        "logger_id": "LOG-1417-NORTH",
        "sys_id": "GK-SYS-001417",
        "observed_at": "2024-09-05 04:00:00",
        "night_min_noise_db": 47.4,
        "baseline_noise_db": 38.4,
    }
    producer.send_event(TOPIC_MONITOR, "GK-SYS-001417", newer)
    stats_new = consumer.process_pending(max_records=10)
    assert stats_new["processed"] == 1

    cached_new, _ = online_store.get_section_features("GK-SYS-001417")
    assert cached_new is not None
    assert cached_new["night_noise_delta_db"] == 9.0
    assert cached_new["latest_logger_alert"] == "ALERT_LEAK_SUSPECTED"

    # Запоздалое и повторно доставленное более раннее сообщение (02:00 < 04:00)
    older = {
        "telemetry_id": "TEL-OLD-01",
        "logger_id": "LOG-1417-NORTH",
        "sys_id": "GK-SYS-001417",
        "observed_at": "2024-09-05 02:00:00",
        "night_min_noise_db": 38.9,
        "baseline_noise_db": 32.0,
    }
    online_store.clear_section_features("GK-SYS-001417")
    producer.send_event(TOPIC_MONITOR, "GK-SYS-001417", older)
    producer.send_event(TOPIC_MONITOR, "GK-SYS-001417", older)
    stats_old = consumer.process_pending(max_records=10)
    assert stats_old["processed"] == 1
    assert stats_old["duplicates_skipped"] == 1

    with engine.connect() as conn:
        old_cnt = conn.execute(
            text("SELECT COUNT(*) FROM logger_telemetry WHERE telemetry_id = 'TEL-OLD-01'")
        ).scalar()
    assert old_cnt == 1

    cached_after, _ = online_store.get_section_features("GK-SYS-001417")
    assert cached_after is not None
    assert cached_after["night_noise_delta_db"] == 9.0
    assert cached_after["latest_logger_alert"] == "ALERT_LEAK_SUSPECTED"
    assert cached_after["latest_logger_observed_at"] == "2024-09-05 04:00:00"
    engine.dispose()
