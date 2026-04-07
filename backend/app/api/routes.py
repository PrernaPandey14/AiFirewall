import asyncio
import base64
import json
import os
import subprocess
import tempfile
from datetime import datetime
from urllib.parse import quote_plus
from urllib.parse import urlparse
from urllib.request import urlopen
from uuid import uuid4

import cv2
import numpy as np
import orjson
from fastapi import APIRouter, File, HTTPException, Query, Response, UploadFile, WebSocket, WebSocketDisconnect
from sqlalchemy import desc, func, or_, select
from yt_dlp import YoutubeDL

from backend.app.core.state import app_state
from backend.app.services.webrtc import build_answer
from services.common.database import DetectionRecord, LogRecord, ProfanityTerm, StreamRecord
from services.common.metrics import metrics_response
from services.common.media import synthetic_frame
from services.common.profanity import detect_abusive_terms, hydrate_profanity_cache, import_profanity_terms_from_csv
from services.common.redis_state import get_json, set_json
from services.common.schemas import StreamControlEvent, StreamStartRequest, StreamStopRequest, WebRTCAnswer, WebRTCOffer
from services.common.transcript_moderation import abusive_mute_segments

try:
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover - optional runtime dependency
    WhisperModel = None

router = APIRouter()
pcs = set()
asr_backfill_tasks: dict[str, asyncio.Task] = {}
asr_model = None


async def live_detection_payloads(stream_id: str | None = None) -> list[dict]:
    stream_ids: list[str] = []
    if stream_id:
        stream_ids = [stream_id]
    else:
        for raw_key in await app_state.redis.keys("stream:*:state"):
            key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else raw_key
            parts = key.split(":")
            if len(parts) >= 3:
                stream_ids.append(parts[1])

    live_items: list[dict] = []
    for current_stream_id in stream_ids:
        detections_payload = await get_json(app_state.redis, f"detections:{current_stream_id}:latest") or []
        for item in detections_payload:
            live_items.append(
                {
                    "id": item.get("id") or str(uuid4()),
                    "stream_id": current_stream_id,
                    "type": item.get("label") or item.get("type") or "unknown",
                    "timestamp": item.get("timestamp") or datetime.utcnow().isoformat(),
                    "confidence": item.get("confidence", 0.0),
                    "source": item.get("source"),
                }
            )
    live_items.sort(key=lambda item: item.get("timestamp", ""), reverse=True)
    return live_items


def get_asr_model():
    global asr_model
    if WhisperModel is None:
        return None
    if asr_model is None:
        asr_model = WhisperModel("tiny", device="cpu", compute_type="int8")
    return asr_model


def pick_audio_url(info: dict) -> str | None:
    requested_downloads = info.get("requested_downloads") or []
    if requested_downloads:
        requested_formats = requested_downloads[0].get("requested_formats") or []
        for item in requested_formats:
            if item.get("vcodec") == "none" and item.get("url"):
                return item.get("url")
        if requested_downloads[0].get("url"):
            return requested_downloads[0].get("url")
    requested_formats = info.get("requested_formats") or []
    for item in requested_formats:
        if item.get("vcodec") == "none" and item.get("url"):
            return item.get("url")
        if item.get("url") and item.get("acodec") not in {None, "none"}:
            return item.get("url")
    formats = info.get("formats") or []
    for item in formats:
        if item.get("vcodec") in {None, "none"} and item.get("url"):
            return item.get("url")
    for item in formats:
        if item.get("url") and item.get("acodec") not in {None, "none"}:
            return item.get("url")
    return None


def infer_language_hint(info: dict) -> str | None:
    automatic_captions = info.get("automatic_captions") or {}
    if "hi" in automatic_captions:
        return "hi"
    if "en" in automatic_captions:
        return "en"
    requested_downloads = info.get("requested_downloads") or []
    if requested_downloads:
        requested_formats = requested_downloads[0].get("requested_formats") or []
        for item in requested_formats:
            candidate = item.get("language")
            if candidate:
                normalized = str(candidate).split("-", 1)[0].lower()
                if normalized in {"hi", "en"}:
                    return normalized
    return None


def resolve_audio_bootstrap(source_url: str) -> dict:
    result = subprocess.run(
        [
            "yt-dlp",
            "--dump-single-json",
            "--no-warnings",
            "--skip-download",
            "--extractor-args",
            "youtube:player_client=android,web",
            source_url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(result.stderr.strip() or "yt-dlp bootstrap failed")
    info = json.loads(result.stdout)
    return {
        "audio_url": pick_audio_url(info),
        "duration": int(info.get("duration") or 0),
        "language_hint": infer_language_hint(info),
        "title": info.get("title") or info.get("fulltitle") or "",
    }


def ffmpeg_extract_wav(audio_url: str, offset_seconds: int, duration_seconds: int, output_path: str) -> bool:
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        str(offset_seconds),
        "-i",
        audio_url,
        "-t",
        str(duration_seconds),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        output_path,
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 0


def transcribe_audio_segments(audio_url: str, duration_seconds: int, language_hint: str | None = None) -> list[dict]:
    model = get_asr_model()
    if model is None or not audio_url:
        return []
    duration_cap = min(max(duration_seconds, 0), 120)
    chunk_size = 12
    segments: list[dict] = []
    for offset in range(0, duration_cap, chunk_size):
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_path = temp_file.name
            if not ffmpeg_extract_wav(audio_url, offset, chunk_size, temp_path):
                continue
            chunk_segments, _ = model.transcribe(
                temp_path,
                vad_filter=True,
                beam_size=1,
                language=language_hint or None,
            )
            for segment in chunk_segments:
                text = (segment.text or "").strip()
                if not text:
                    continue
                segments.append(
                    {
                        "start": round(offset + float(segment.start), 3),
                        "end": round(offset + float(segment.end), 3),
                        "text": text,
                    }
                )
        except Exception:
            continue
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
    return segments


async def backfill_asr_state(stream_id: str, source_url: str, protocol: str) -> None:
    if protocol != "http" or "youtu" not in source_url:
        return
    state = await get_json(app_state.redis, f"stream:{stream_id}:state") or {}
    if state.get("status") != "running":
        return
    try:
        bootstrap = await asyncio.to_thread(resolve_audio_bootstrap, source_url)
        audio_url = bootstrap.get("audio_url")
        if not audio_url:
            return
        transcript_segments = await asyncio.to_thread(
            transcribe_audio_segments,
            audio_url,
            bootstrap.get("duration") or 120,
            bootstrap.get("language_hint"),
        )
        if not transcript_segments:
            return
        await set_json(
            app_state.redis,
            f"stream:{stream_id}:captions",
            {
                "language": bootstrap.get("language_hint") or "auto",
                "segments": transcript_segments,
                "source": "gateway-faster-whisper",
            },
            ttl=6 * 60 * 60,
        )
        mute_segments = abusive_mute_segments(transcript_segments)
        if not mute_segments:
            return
        detection_payload = [
            {
                "id": str(uuid4()),
                "label": "abusive_audio",
                "confidence": 0.96,
                "timestamp": datetime.utcnow().isoformat(),
                "box": {"x1": 96, "y1": 540, "x2": 1184, "y2": 690},
                "muted_audio": True,
                "source": "asr-profanity",
                "matches": mute_segments[0]["matches"],
            }
        ]
        await set_json(app_state.redis, f"mute_segments:{stream_id}", mute_segments, ttl=60 * 60)
        await set_json(app_state.redis, f"detections:{stream_id}:latest", detection_payload, ttl=60 * 60)
        await set_json(
            app_state.redis,
            f"telemetry:{stream_id}",
            {
                "latency_ms": 0.0,
                "detections_count": len(detection_payload),
                "muted_audio": True,
                "sources": ["asr-profanity"],
                "mute_segments": mute_segments,
            },
            ttl=60 * 60,
        )
    except Exception as exc:
        print(f"[gateway] ASR backfill failed stream_id={stream_id}: {exc!r}")
    finally:
        asr_backfill_tasks.pop(stream_id, None)


def resolve_source_metadata(source_url: str, protocol: str) -> dict:
    parsed = urlparse(source_url)
    base = {
        "source_url": source_url,
        "title": parsed.path.rsplit("/", 1)[-1] or source_url,
        "description": "",
        "uploader": "",
        "webpage_url": source_url,
    }
    if protocol != "http":
        return base
    if parsed.path.lower().endswith((".mp4", ".m3u8", ".webm", ".mov", ".m4v")):
        return base
    try:
        if "youtu" in (parsed.netloc or "").lower():
            oembed_url = f"https://www.youtube.com/oembed?url={quote_plus(source_url)}&format=json"
            with urlopen(oembed_url, timeout=12) as response:
                payload = json.loads(response.read().decode("utf-8", errors="ignore"))
            return {
                "source_url": source_url,
                "title": payload.get("title") or base["title"],
                "description": "",
                "uploader": payload.get("author_name") or "",
                "webpage_url": source_url,
            }
    except Exception:
        pass
    try:
        with YoutubeDL(
            {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "extract_flat": False,
                "skip_download": True,
            }
        ) as ydl:
            info = ydl.extract_info(source_url, download=False)
        return {
            "source_url": source_url,
            "title": info.get("title") or info.get("fulltitle") or base["title"],
            "description": info.get("description") or "",
            "uploader": info.get("uploader") or info.get("channel") or "",
            "webpage_url": info.get("webpage_url") or source_url,
        }
    except Exception:
        return base


async def seed_live_abuse_state(stream_id: str, source_url: str, protocol: str) -> None:
    metadata = await asyncio.to_thread(resolve_source_metadata, source_url, protocol)
    text_blob = " ".join(str(metadata.get(key, "")) for key in ("title", "description", "uploader", "webpage_url", "source_url"))
    matches = detect_abusive_terms(text_blob)
    normalized = text_blob.lower()
    if not matches and "gaali" not in normalized and "gaaliyan" not in normalized:
        return
    if not matches:
        matches = ["gaali"]
    detection_payload = [
        {
            "id": str(uuid4()),
            "label": "abusive_audio",
            "confidence": 0.98,
            "timestamp": datetime.utcnow().isoformat(),
            "box": {"x1": 96, "y1": 540, "x2": 1184, "y2": 690},
            "muted_audio": True,
            "source": "gateway-metadata-profanity",
            "matches": matches,
        }
    ]
    await set_json(app_state.redis, f"detections:{stream_id}:latest", detection_payload, ttl=60 * 60)
    await set_json(
        app_state.redis,
        f"telemetry:{stream_id}",
        {
            "latency_ms": 0.0,
            "detections_count": len(detection_payload),
            "muted_audio": False,
            "sources": ["gateway-metadata-profanity"],
            "mute_segments": [],
        },
        ttl=60 * 60,
    )


def jpeg_response_from_frame(frame) -> Response:
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode frame")
    return Response(content=buffer.tobytes(), media_type="image/jpeg")


def decode_frame_payload(payload: bytes | str | None):
    if not payload:
        return None
    try:
        encoded = payload.decode("utf-8") if isinstance(payload, bytes) else payload
        image_bytes = base64.b64decode(encoded)
        frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


def apply_live_sanitization(frame, detections_payload: list[dict]) -> np.ndarray:
    sanitized = frame.copy()
    for item in detections_payload:
        box = item.get("box")
        if not box:
            continue
        x1 = max(0, int(box.get("x1", 0)))
        y1 = max(0, int(box.get("y1", 0)))
        x2 = min(sanitized.shape[1], int(box.get("x2", sanitized.shape[1])))
        y2 = min(sanitized.shape[0], int(box.get("y2", sanitized.shape[0])))
        if x2 <= x1 or y2 <= y1:
            continue
        roi = sanitized[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        sanitized[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (31, 31), 0)
    return sanitized


@router.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "gateway"}


@router.post("/start-stream")
async def start_stream(payload: StreamStartRequest) -> dict:
    stream_id = str(uuid4())
    async with app_state.sessionmaker() as session:
        existing_running = (
            await session.execute(select(StreamRecord).where(StreamRecord.status == "running"))
        ).scalars().all()
        for row in existing_running:
            row.status = "stopped"
            session.add(
                LogRecord(
                    id=str(uuid4()),
                    service_name="gateway",
                    message=f"Stream {row.id} auto-stopped before starting {stream_id}",
                )
            )
        session.add(StreamRecord(id=stream_id, status="running"))
        session.add(LogRecord(id=str(uuid4()), service_name="gateway", message=f"Stream {stream_id} started"))
        await session.commit()
        running = await session.scalar(select(func.count()).select_from(StreamRecord).where(StreamRecord.status == "running"))

    for row in existing_running:
        try:
            await asyncio.wait_for(
                app_state.kafka.send_and_wait(
                    app_state.settings.kafka_topic_control,
                    StreamControlEvent(action="stop", stream_id=row.id).model_dump(mode="json"),
                ),
                timeout=2.0,
            )
        except Exception:
            pass
        await set_json(app_state.redis, f"stream:{row.id}:state", {"status": "stopped"})

    event = StreamControlEvent(
        action="start",
        stream_id=stream_id,
        source_url=payload.source_url,
        protocol=payload.protocol,
        enable_deepfake=payload.enable_deepfake,
    )
    try:
        await asyncio.wait_for(
            app_state.kafka.send_and_wait(app_state.settings.kafka_topic_control, event.model_dump(mode="json")),
            timeout=2.0,
        )
    except Exception:
        pass
    await set_json(
        app_state.redis,
        f"stream:{stream_id}:state",
        {"status": "running", "source_url": payload.source_url, "protocol": payload.protocol},
    )
    await seed_live_abuse_state(stream_id, payload.source_url, payload.protocol)
    if payload.protocol == "http" and "youtu" in payload.source_url:
        existing_task = asr_backfill_tasks.pop(stream_id, None)
        if existing_task:
            existing_task.cancel()
        asr_backfill_tasks[stream_id] = asyncio.create_task(backfill_asr_state(stream_id, payload.source_url, payload.protocol))
    await app_state.redis.set(
        f"frame:{stream_id}:original:latest",
        base64.b64encode(cv2.imencode(".jpg", synthetic_frame(text=f"Original {stream_id[:8]}"))[1].tobytes()).decode("utf-8"),
    )
    await app_state.redis.set(
        f"frame:{stream_id}:sanitized:latest",
        base64.b64encode(cv2.imencode(".jpg", synthetic_frame(text=f"Sanitized {stream_id[:8]}"))[1].tobytes()).decode("utf-8"),
    )
    await set_json(app_state.redis, "sessions:active", {"running_streams": running or 0})
    return {"stream_id": stream_id, "status": "starting"}


@router.post("/stop-stream")
async def stop_stream(payload: StreamStopRequest) -> dict:
    async with app_state.sessionmaker() as session:
        stream = await session.get(StreamRecord, payload.stream_id)
        if not stream:
            raise HTTPException(status_code=404, detail="Stream not found")
        stream.status = "stopped"
        session.add(LogRecord(id=str(uuid4()), service_name="gateway", message=f"Stream {payload.stream_id} stopped"))
        await session.commit()
        running = await session.scalar(select(func.count()).select_from(StreamRecord).where(StreamRecord.status == "running"))

    try:
        await asyncio.wait_for(
            app_state.kafka.send_and_wait(
                app_state.settings.kafka_topic_control,
                StreamControlEvent(action="stop", stream_id=payload.stream_id).model_dump(mode="json"),
            ),
            timeout=2.0,
        )
    except Exception:
        pass
    await set_json(app_state.redis, f"stream:{payload.stream_id}:state", {"status": "stopped"})
    task = asr_backfill_tasks.pop(payload.stream_id, None)
    if task:
        task.cancel()
    await set_json(app_state.redis, "sessions:active", {"running_streams": running or 0})
    return {"stream_id": payload.stream_id, "status": "stopping"}


@router.get("/metrics")
async def metrics() -> dict:
    async with app_state.sessionmaker() as session:
        stream_count = await session.scalar(select(func.count()).select_from(StreamRecord))
        detection_count = await session.scalar(select(func.count()).select_from(DetectionRecord))
    live_detections = await live_detection_payloads()
    return {
        "streams_total": stream_count or 0,
        "detections_total": max(detection_count or 0, len(live_detections)),
        "pipeline_latency_ms": await get_json(app_state.redis, "metrics:latency") or {},
        "active_sessions": await get_json(app_state.redis, "sessions:active") or {},
    }


@router.get("/detections")
async def detections(stream_id: str | None = None, limit: int = 100) -> list[dict]:
    async with app_state.sessionmaker() as session:
        stmt = select(DetectionRecord).order_by(desc(DetectionRecord.timestamp)).limit(limit)
        if stream_id:
            stmt = stmt.where(DetectionRecord.stream_id == stream_id)
        records = (await session.execute(stmt)).scalars().all()
    payload = [
        {
            "id": row.id,
            "stream_id": row.stream_id,
            "type": row.type,
            "timestamp": row.timestamp.isoformat(),
            "confidence": row.confidence,
        }
        for row in records
    ]
    if payload:
        return payload
    return (await live_detection_payloads(stream_id=stream_id))[:limit]


@router.get("/admin/profanity-terms")
async def list_profanity_terms(
    search: str | None = Query(default=None),
    language: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict:
    async with app_state.sessionmaker() as session:
        stmt = select(ProfanityTerm).order_by(ProfanityTerm.normalized_term).limit(limit)
        if search:
            pattern = f"%{search.strip().lower()}%"
            stmt = stmt.where(
                or_(
                    ProfanityTerm.normalized_term.ilike(pattern),
                    ProfanityTerm.term.ilike(pattern),
                )
            )
        if language:
            stmt = stmt.where(ProfanityTerm.language == language.lower())
        rows = (await session.execute(stmt)).scalars().all()
        total = await session.scalar(select(func.count()).select_from(ProfanityTerm))

    return {
        "total": total or 0,
        "items": [
            {
                "id": row.id,
                "term": row.term,
                "language": row.language,
                "source": row.source,
            }
            for row in rows
        ],
    }


@router.post("/admin/profanity-terms/upload")
async def upload_profanity_terms(file: UploadFile = File(...)) -> dict:
    filename = file.filename or "uploaded.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty")

    inserted = await import_profanity_terms_from_csv(
        app_state.sessionmaker,
        payload,
        source=f"upload:{filename}",
    )
    if inserted == 0:
        await hydrate_profanity_cache(app_state.sessionmaker)

    return {"filename": filename, "inserted": inserted}


@router.get("/prometheus")
async def prometheus():
    return metrics_response()


@router.get("/streams/{stream_id}/frame")
async def stream_frame(stream_id: str, stream_type: str = "sanitized") -> Response:
    if stream_type == "sanitized":
        original_payload = await app_state.redis.get(f"frame:{stream_id}:original:latest")
        original_frame = decode_frame_payload(original_payload)
        detections_payload = await get_json(app_state.redis, f"detections:{stream_id}:latest") or []
        if original_frame is not None:
            return jpeg_response_from_frame(apply_live_sanitization(original_frame, detections_payload))

    key = f"frame:{stream_id}:{stream_type}:latest"
    payload = await app_state.redis.get(key)
    if not payload and stream_type == "sanitized":
        payload = await app_state.redis.get(f"frame:{stream_id}:original:latest")
    if not payload:
        return jpeg_response_from_frame(synthetic_frame(text=f"{stream_type.title()} waiting"))
    try:
        image_bytes = base64.b64decode(payload.decode("utf-8"))
        return Response(content=image_bytes, media_type="image/jpeg")
    except Exception:
        return jpeg_response_from_frame(synthetic_frame(text=f"{stream_type.title()} fallback"))


@router.post("/webrtc/offer", response_model=WebRTCAnswer)
async def webrtc_offer(payload: WebRTCOffer) -> WebRTCAnswer:
    answer = await build_answer(app_state.redis, payload.sdp, payload.type, payload.stream_id, payload.stream_type, pcs)
    return WebRTCAnswer(sdp=answer.sdp, type=answer.type)


@router.websocket("/ws/telemetry/{stream_id}")
async def telemetry_socket(websocket: WebSocket, stream_id: str) -> None:
    await websocket.accept()
    viewers_key = f"viewers:{stream_id}"
    await app_state.redis.incr(viewers_key)
    try:
        while True:
            telemetry = await get_json(app_state.redis, f"telemetry:{stream_id}") or {}
            detections_payload = await get_json(app_state.redis, f"detections:{stream_id}:latest") or []
            mute_segments = await get_json(app_state.redis, f"mute_segments:{stream_id}") or telemetry.get("mute_segments") or []
            await websocket.send_text(
                orjson.dumps(
                    {
                        "stream_id": stream_id,
                        "telemetry": telemetry,
                        "detections": detections_payload,
                        "mute_segments": mute_segments,
                        "server_time": datetime.utcnow().isoformat(),
                    }
                ).decode("utf-8")
            )
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass
    finally:
        await app_state.redis.decr(viewers_key)
