import asyncio
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI

from services.common.config import get_settings
from services.common.kafka import KafkaClient
from services.common.media import decode_image, encode_image
from services.common.metrics import PIPELINE_FRAMES, PIPELINE_LATENCY, metrics_response
from services.common.redis_state import get_redis, set_json
from services.common.schemas import DisarmedFrameEnvelope

SERVICE_NAME = "reconstruction"
settings = get_settings(SERVICE_NAME)
kafka = KafkaClient(SERVICE_NAME)
redis = get_redis(SERVICE_NAME)
previous_frames: dict[str, np.ndarray] = {}


def reconstruct(frame: np.ndarray, mask_frame: np.ndarray, stream_id: str) -> np.ndarray:
    mask = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
    inpainted = cv2.inpaint(frame, mask, 5, cv2.INPAINT_TELEA)
    previous = previous_frames.get(stream_id)
    if previous is not None:
        inpainted = cv2.addWeighted(inpainted, 0.75, previous, 0.25, 0)
    previous_frames[stream_id] = inpainted
    return inpainted


async def process_loop() -> None:
    consumer = await kafka.consumer(settings.kafka_topic_disarmed, group_id="reconstruction-workers")
    async for message in consumer:
        started = asyncio.get_running_loop().time()
        event = DisarmedFrameEnvelope.model_validate(message.value)
        mask = decode_image(event.mask_b64) if event.mask_b64 else np.zeros((event.height, event.width, 3), dtype=np.uint8)
        reconstructed = reconstruct(decode_image(event.image_b64), mask, event.stream_id)
        payload = {
            "stream_id": event.stream_id,
            "frame_id": event.frame_id,
            "timestamp": event.timestamp.isoformat(),
            "image_b64": encode_image(reconstructed),
            "detections": [item.model_dump(mode="json") for item in event.detections],
            "metadata": {"inpainting": "lama-lite", "temporal_consistency": "ema"},
        }
        await kafka.send(settings.kafka_topic_sanitized, payload)
        await redis.set(f"frame:{event.stream_id}:sanitized:latest", payload["image_b64"])
        await set_json(
            redis,
            f"telemetry:{event.stream_id}",
            {
                "latency_ms": round((asyncio.get_running_loop().time() - started) * 1000, 2),
                "detections_count": len(event.detections),
                "muted_audio": event.muted_audio,
            },
            ttl=60,
        )
        await set_json(redis, "metrics:latency", {"reconstruction": round((asyncio.get_running_loop().time() - started) * 1000, 2)}, ttl=60)
        PIPELINE_FRAMES.labels(service=SERVICE_NAME, stage="reconstructed").inc()
        PIPELINE_LATENCY.labels(service=SERVICE_NAME, stage="reconstructed").observe((asyncio.get_running_loop().time() - started) * 1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await kafka.start()
    worker = asyncio.create_task(process_loop())
    yield
    worker.cancel()
    await kafka.stop()
    await redis.aclose()


app = FastAPI(title="Reconstruction Service", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": SERVICE_NAME}


@app.get("/metrics")
async def metrics():
    return metrics_response()
