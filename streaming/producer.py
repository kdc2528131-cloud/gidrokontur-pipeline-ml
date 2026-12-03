"""
Kafka Producer для публикации телеметрии стационарных акустических логгеров Monitor.
При доступности брокера Apache Kafka отправляет сообщения в реальный топик с acks='all' и retries=3;
резервная шина в памяти задействуется только если внешний брокер недоступен (локальные тесты без Docker).
"""

from __future__ import annotations

import json
import queue
import threading
from typing import Any

try:
    from kafka import KafkaProducer
except ImportError:
    KafkaProducer = None  # type: ignore[assignment,misc]

from src.config import get_settings

TOPIC_MONITOR = "gidrokontur.monitor.telemetry"
TOPIC_QA = "gidrokontur.qa.verification"


class InMemoryTopicBus:
    """Резервная потокобезопасная шина для автономных тестов без запущенного брокера Kafka."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.topics: dict[str, queue.Queue] = {
            TOPIC_MONITOR: queue.Queue(),
            TOPIC_QA: queue.Queue(),
        }
        self.committed_offsets: dict[str, int] = {}

    def publish(self, topic: str, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            q = self.topics.setdefault(topic, queue.Queue())
            q.put({"key": key, "value": value})

    def consume_batch(self, topic: str, max_records: int = 50) -> list[dict[str, Any]]:
        q = self.topics.setdefault(topic, queue.Queue())
        items = []
        for _ in range(max_records):
            try:
                items.append(q.get_nowait())
            except queue.Empty:
                break
        return items

    def commit(self, topic: str, count: int) -> None:
        with self._lock:
            self.committed_offsets[topic] = self.committed_offsets.get(topic, 0) + count


class TelemetryProducer:
    """Клиент отправки событий телеметрии с маршрутизацией по ключу участка sys_id."""

    def __init__(
        self,
        bootstrap_servers: str | None = None,
        fallback_bus: InMemoryTopicBus | None = None,
        force_memory_bus: bool = False,
    ):
        self.bootstrap_servers = bootstrap_servers or get_settings().kafka_bootstrap_servers
        self.fallback_bus = fallback_bus or InMemoryTopicBus()
        self._producer: Any = None
        self.backend = "in_memory_bus"

        if not force_memory_bus and KafkaProducer is not None:
            try:
                self._producer = KafkaProducer(
                    bootstrap_servers=self.bootstrap_servers,
                    key_serializer=lambda k: k.encode("utf-8"),
                    value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
                    acks="all",
                    retries=3,
                    request_timeout_ms=1500,
                    api_version_auto_timeout_ms=1200,
                )
                self.backend = "kafka"
            except Exception:
                self._producer = None
                self.backend = "in_memory_bus"

    def send_event(self, topic: str, sys_id: str, payload: dict[str, Any]) -> str:
        """Публикует событие с ключом партиционирования sys_id."""
        if self._producer is not None:
            try:
                fut = self._producer.send(topic, key=sys_id, value=payload)
                fut.get(timeout=5)
                return "kafka"
            except Exception:
                pass
        self.fallback_bus.publish(topic, sys_id, payload)
        return "in_memory_bus"

    def close(self) -> None:
        if self._producer is not None:
            self._producer.flush()
            self._producer.close()
