import asyncio
from typing import Any

import orjson
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer
from aiokafka.errors import KafkaConnectionError

from services.common.config import get_settings


class KafkaClient:
    def __init__(self, service_name: str):
        self.settings = get_settings(service_name)
        self.producer = AIOKafkaProducer(
            bootstrap_servers=self.settings.kafka_bootstrap_servers,
            value_serializer=lambda value: orjson.dumps(value),
        )
        self._consumers: list[AIOKafkaConsumer] = []

    async def start(self) -> None:
        await self._start_with_retry(self.producer.start)

    async def stop(self) -> None:
        for consumer in self._consumers:
            await consumer.stop()
        await self.producer.stop()

    async def send(self, topic: str, payload: dict[str, Any]) -> None:
        await self.producer.send_and_wait(topic, payload)

    async def consumer(self, *topics: str, group_id: str) -> AIOKafkaConsumer:
        consumer = AIOKafkaConsumer(
            *topics,
            bootstrap_servers=self.settings.kafka_bootstrap_servers,
            group_id=group_id,
            enable_auto_commit=True,
            auto_offset_reset="latest",
            value_deserializer=lambda value: orjson.loads(value),
        )
        await self._start_with_retry(consumer.start)
        self._consumers.append(consumer)
        return consumer

    async def _start_with_retry(self, starter, attempts: int = 30, delay_seconds: float = 2.0) -> None:
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                await starter()
                return
            except KafkaConnectionError as exc:
                last_error = exc
                print(f"[kafka] startup retry {attempt}/{attempts}: {exc}")
                await asyncio.sleep(delay_seconds)
            except Exception as exc:
                # Topics may not exist yet during container boot; keep retrying instead of
                # letting background workers die silently before producers create them.
                last_error = exc
                print(f"[kafka] startup retry {attempt}/{attempts}: {exc}")
                await asyncio.sleep(delay_seconds)
        if last_error:
            raise last_error
