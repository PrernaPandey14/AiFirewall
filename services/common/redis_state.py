from typing import Any

import orjson
from redis.asyncio import Redis

from services.common.config import get_settings


def get_redis(service_name: str) -> Redis:
    settings = get_settings(service_name)
    return Redis.from_url(settings.redis_url, decode_responses=False)


async def set_json(redis: Redis, key: str, value: Any, ttl: int | None = None) -> None:
    await redis.set(key, orjson.dumps(value), ex=ttl)


async def get_json(redis: Redis, key: str) -> Any | None:
    value = await redis.get(key)
    return orjson.loads(value) if value else None
