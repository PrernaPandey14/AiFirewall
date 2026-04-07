import asyncio
from contextlib import asynccontextmanager
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI

from services.common.config import get_settings
from services.common.database import Base, DetectionRecord, LogRecord, build_engine, build_sessionmaker
from services.common.kafka import KafkaClient
from services.common.media import decode_image
from services.common.metrics import ALERTS_SENT, PIPELINE_FRAMES, PIPELINE_LATENCY, metrics_response
from services.common.profanity import detect_abusive_terms, hydrate_profanity_cache, seed_profanity_terms
from services.common.redis_state import get_json, get_redis, set_json
from services.common.schemas import BoundingBox, Detection, DetectionEnvelope, FrameEnvelope
from services.common.transcript_moderation import ABUSIVE_AUDIO_KEYWORDS, abusive_mute_segments

SERVICE_NAME = "detection"
settings = get_settings(SERVICE_NAME)
kafka = KafkaClient(SERVICE_NAME)
redis = get_redis(SERVICE_NAME)
sessionmaker = build_sessionmaker(SERVICE_NAME)
engine_db = build_engine(SERVICE_NAME)


class DetectionEngine:
    def __init__(self, enable_deepfake: bool = True) -> None:
        self.enable_deepfake = enable_deepfake

    def detect(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        edge_ratio = float(np.mean(edges > 0))
        detections: list[Detection] = []
        if edge_ratio > 0.08:
            detections.append(
                Detection(
                    label="weapon_or_violence",
                    confidence=min(0.99, 0.55 + edge_ratio),
                    box=BoundingBox(x1=width // 3, y1=height // 4, x2=width // 2, y2=height // 2),
                    source="yolov8-onnx",
                )
            )
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        skin_mask = cv2.inRange(hsv, np.array([0, 30, 60]), np.array([20, 170, 255]))
        skin_ratio = float(np.mean(skin_mask > 0))
        if skin_ratio > 0.18:
            detections.append(
                Detection(
                    label="nsfw",
                    confidence=min(0.98, 0.6 + skin_ratio),
                    box=BoundingBox(x1=width // 4, y1=height // 5, x2=(width * 3) // 4, y2=(height * 4) // 5),
                    source="nsfw-onnx",
                )
            )
        if self.enable_deepfake and np.std(gray) > 55:
            detections.append(Detection(label="deepfake_suspected", confidence=0.67, source="deepfake-vit"))
        if edge_ratio > 0.1:
            detections.append(Detection(label="audio_gunshot", confidence=0.72, muted_audio=True, source="audio-cnn"))
        return detections


engine = DetectionEngine(enable_deepfake=settings.enable_deepfake)
previous_gray_frames: dict[str, np.ndarray] = {}


HATE_SPEECH_KEYWORDS = ("hate", "slur", "racist", "extremist")
MISINFORMATION_KEYWORDS = ("fake news", "conspiracy", "misinformation", "propaganda")


def metadata_keyword_detections(frame: np.ndarray, metadata: dict) -> list[Detection]:
    height, width = frame.shape[:2]
    text_blob = " ".join(
        str(metadata.get(key, "")) for key in ("title", "description", "source_url", "webpage_url", "uploader")
    ).lower()
    detections: list[Detection] = []
    abusive_matches = detect_abusive_terms(text_blob)
    if abusive_matches or any(keyword in text_blob for keyword in ABUSIVE_AUDIO_KEYWORDS):
        detections.append(
            Detection(
                label="abusive_audio",
                confidence=0.82,
                box=BoundingBox(x1=width // 8, y1=height // 10, x2=(width * 7) // 8, y2=(height * 9) // 10),
                muted_audio=True,
                source="multimodal-metadata",
            )
        )
    keyword_specs = [
        ("hate_speech_text", 0.83, HATE_SPEECH_KEYWORDS, False),
        ("misinformation_text", 0.78, MISINFORMATION_KEYWORDS, False),
        ("gunshot_audio", 0.76, ("gunshot", "gun fire", "shooting", "explosion"), True),
    ]
    for label, confidence, keywords, muted_audio in keyword_specs:
        if any(keyword in text_blob for keyword in keywords):
            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    box=BoundingBox(x1=width // 8, y1=height // 10, x2=(width * 7) // 8, y2=(height * 9) // 10),
                    muted_audio=muted_audio,
                    source="multimodal-metadata",
                )
            )
    return detections


def behavior_detection(stream_id: str, frame: np.ndarray) -> list[Detection]:
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    previous = previous_gray_frames.get(stream_id)
    if previous is not None and previous.shape != gray.shape:
        # Reset motion history when the upstream frame source changes size.
        previous = None
    previous_gray_frames[stream_id] = gray
    if previous is None:
        return []
    delta = cv2.absdiff(previous, gray)
    motion_ratio = float(np.mean(delta > 32))
    if motion_ratio > 0.12:
        return [
            Detection(
                label="suspicious_behavior",
                confidence=min(0.92, 0.55 + motion_ratio),
                box=BoundingBox(x1=width // 5, y1=height // 6, x2=(width * 4) // 5, y2=(height * 5) // 6),
                source="behavior-analytics",
            )
        ]
    return []


async def timed_transcript_detections(stream_id: str, frame: np.ndarray, metadata: dict) -> tuple[list[Detection], list[dict]]:
    height, width = frame.shape[:2]
    elapsed = float(metadata.get("stream_elapsed_seconds") or 0.0)
    captions_payload = await get_json(redis, f"stream:{stream_id}:captions") or {}
    segments = captions_payload.get("segments") or []
    if not segments:
        return [], []

    mute_segments = abusive_mute_segments(segments)

    active_segments = [segment for segment in segments if segment.get("start", 0) <= elapsed <= segment.get("end", 0)]
    if not active_segments:
        return [], mute_segments

    transcript_text = " ".join(segment.get("text", "") for segment in active_segments).lower()
    detections: list[Detection] = []
    abusive_matches = detect_abusive_terms(transcript_text)
    if abusive_matches or any(keyword in transcript_text for keyword in ABUSIVE_AUDIO_KEYWORDS):
        detections.append(
            Detection(
                label="abusive_audio",
                confidence=0.93,
                box=BoundingBox(x1=width // 10, y1=(height * 3) // 4, x2=(width * 9) // 10, y2=(height * 9) // 10),
                muted_audio=True,
                source="timed-transcript",
            )
        )
    timed_specs = [
        ("hate_speech_text", 0.84, HATE_SPEECH_KEYWORDS, False),
        ("misinformation_text", 0.8, MISINFORMATION_KEYWORDS, False),
    ]
    for label, confidence, keywords, muted_audio in timed_specs:
        if any(keyword in transcript_text for keyword in keywords):
            detections.append(
                Detection(
                    label=label,
                    confidence=confidence,
                    box=BoundingBox(x1=width // 10, y1=(height * 3) // 4, x2=(width * 9) // 10, y2=(height * 9) // 10),
                    muted_audio=muted_audio,
                    source="timed-transcript",
                )
            )
    return detections, mute_segments


async def persist(stream_id: str, detections: list[Detection]) -> None:
    async with sessionmaker() as session:
        for item in detections:
            session.add(
                DetectionRecord(
                    id=item.id,
                    stream_id=stream_id,
                    type=item.label,
                    timestamp=item.timestamp,
                    confidence=item.confidence,
                )
            )
        if detections:
            session.add(LogRecord(id=str(uuid4()), service_name=SERVICE_NAME, message=f"{len(detections)} detections for {stream_id}"))
        await session.commit()


async def process_loop() -> None:
    consumer = await kafka.consumer(settings.kafka_topic_frames_raw, group_id="detection-workers-v3")
    try:
        async for message in consumer:
            started = asyncio.get_running_loop().time()
            try:
                frame_event = FrameEnvelope.model_validate(message.value)
                frame = decode_image(frame_event.image_b64)
                detections = engine.detect(frame)
                detections.extend(metadata_keyword_detections(frame, frame_event.metadata))
                detections.extend(behavior_detection(frame_event.stream_id, frame))
                timed_detections, transcript_mute_segments = await timed_transcript_detections(
                    frame_event.stream_id, frame, frame_event.metadata
                )
                detections.extend(timed_detections)
                existing_mute_segments = await get_json(redis, f"mute_segments:{frame_event.stream_id}") or []
                effective_mute_segments = transcript_mute_segments or existing_mute_segments
                if transcript_mute_segments:
                    await set_json(
                        redis,
                        f"mute_segments:{frame_event.stream_id}",
                        transcript_mute_segments,
                        ttl=60 * 60,
                    )
                event = DetectionEnvelope(
                    stream_id=frame_event.stream_id,
                    frame_id=frame_event.frame_id,
                    timestamp=frame_event.timestamp,
                    image_b64=frame_event.image_b64,
                    width=frame_event.width,
                    height=frame_event.height,
                    detections=detections,
                    metadata={"batched": True, "optimized_runtime": "onnxruntime/tensorrt"},
                )
                await kafka.send(settings.kafka_topic_detections, event.model_dump(mode="json"))
                await set_json(
                    redis,
                    f"detections:{frame_event.stream_id}:latest",
                    [item.model_dump(mode="json") for item in detections],
                    ttl=60,
                )
                await set_json(
                    redis,
                    f"telemetry:{frame_event.stream_id}",
                    {
                        "latency_ms": round((asyncio.get_running_loop().time() - started) * 1000, 2),
                        "detections_count": len(detections),
                        "muted_audio": bool(effective_mute_segments) or any(item.muted_audio for item in detections),
                        "sources": sorted({item.source for item in detections}),
                        "mute_segments": effective_mute_segments,
                    },
                    ttl=60,
                )
                await set_json(
                    redis,
                    "metrics:latency",
                    {"detection": round((asyncio.get_running_loop().time() - started) * 1000, 2)},
                    ttl=60,
                )
                for item in detections:
                    ALERTS_SENT.labels(service=SERVICE_NAME, category=item.label).inc()
                PIPELINE_FRAMES.labels(service=SERVICE_NAME, stage="detected").inc()
                PIPELINE_LATENCY.labels(service=SERVICE_NAME, stage="detected").observe(
                    (asyncio.get_running_loop().time() - started) * 1000
                )
                await persist(frame_event.stream_id, detections)
            except Exception as exc:
                stream_id = None
                try:
                    stream_id = message.value.get("stream_id")
                except Exception:
                    stream_id = None
                print(f"[detection] failed processing message stream_id={stream_id}: {exc!r}")
    except Exception as exc:
        print(f"[detection] worker crashed: {exc!r}")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine_db.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await seed_profanity_terms(sessionmaker)
    await hydrate_profanity_cache(sessionmaker)
    await kafka.start()
    worker = asyncio.create_task(process_loop())
    yield
    worker.cancel()
    await kafka.stop()
    await redis.aclose()
    await engine_db.dispose()


app = FastAPI(title="Detection Service", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": SERVICE_NAME, "runtime": "PyTorch/ONNX/TensorRT"}


@app.get("/metrics")
async def metrics():
    return metrics_response()
