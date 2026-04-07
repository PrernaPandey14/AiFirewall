import orjson
from aiokafka import AIOKafkaProducer
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from services.common.config import get_settings


class AppState:
    def __init__(self) -> None:
        self.settings = get_settings("gateway")
        self.engine: AsyncEngine = create_async_engine(self.settings.database_url, pool_pre_ping=True)
        self.sessionmaker = async_sessionmaker(self.engine, expire_on_commit=False)
        self.redis: Redis = Redis.from_url(self.settings.redis_url, decode_responses=False)
        self.kafka = AIOKafkaProducer(
            bootstrap_servers=self.settings.kafka_bootstrap_servers,
            value_serializer=lambda value: orjson.dumps(value),
        )

    async def start(self) -> None:
        await self.kafka.start()

    async def stop(self) -> None:
        await self.kafka.stop()
        await self.redis.aclose()
        await self.engine.dispose()


app_state = AppState()
