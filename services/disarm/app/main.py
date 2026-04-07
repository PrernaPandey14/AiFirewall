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
from services.common.schemas import DetectionEnvelope, DisarmedFrameEnvelope

SERVICE_NAME = "disarm"
settings = get_settings(SERVICE_NAME)
kafka = KafkaClient(SERVICE_NAME)
redis = get_redis(SERVICE_NAME)


def apply_disarm(frame: np.ndarray, detections: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    result = frame.copy()
    for item in detections:
        box = item.get("box")
        if not box:
            continue
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        roi = result[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        result[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (31, 31), 0)
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    return result, mask


async def process_loop() -> None:
    consumer = await kafka.consumer(settings.kafka_topic_detections, group_id="disarm-workers")
    async for message in consumer:
        started = asyncio.get_running_loop().time()
        event = DetectionEnvelope.model_validate(message.value)
        detections = [item.model_dump(mode="json") for item in event.detections]
        masked_frame, mask = apply_disarm(decode_image(event.image_b64), detections)
        disarmed = DisarmedFrameEnvelope(
            stream_id=event.stream_id,
            frame_id=event.frame_id,
            timestamp=event.timestamp,
            image_b64=encode_image(masked_frame),
            mask_b64=encode_image(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)),
            width=event.width,
            height=event.height,
            detections=event.detections,
            muted_audio=any(item.muted_audio for item in event.detections),
            metadata={"segmentation": "sam/opencv hybrid"},
        )
        await kafka.send(settings.kafka_topic_disarmed, disarmed.model_dump(mode="json"))
        await set_json(
            redis,
            "metrics:latency",
            {"disarm": round((asyncio.get_running_loop().time() - started) * 1000, 2)},
            ttl=60,
        )
        PIPELINE_FRAMES.labels(service=SERVICE_NAME, stage="disarmed").inc()
        PIPELINE_LATENCY.labels(service=SERVICE_NAME, stage="disarmed").observe((asyncio.get_running_loop().time() - started) * 1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await kafka.start()
    worker = asyncio.create_task(process_loop())
    yield
    worker.cancel()
    await kafka.stop()
    await redis.aclose()


app = FastAPI(title="Disarm Service", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": SERVICE_NAME}


@app.get("/metrics")
async def metrics():
    return metrics_response()
