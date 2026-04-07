import asyncio
import json
import os
import subprocess
import tempfile
from contextlib import asynccontextmanager
from urllib.request import urlopen
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI
from yt_dlp import YoutubeDL

from services.common.config import get_settings
from services.common.database import Base, build_engine, build_sessionmaker
from services.common.kafka import KafkaClient
from services.common.media import encode_image, synthetic_frame
from services.common.metrics import ACTIVE_STREAMS, PIPELINE_FRAMES, PIPELINE_LATENCY, metrics_response
from services.common.profanity import detect_abusive_terms, hydrate_profanity_cache, seed_profanity_terms
from services.common.redis_state import get_json, get_redis, set_json
from services.common.schemas import FrameEnvelope, StreamControlEvent
from services.common.transcript_moderation import abusive_mute_segments

SERVICE_NAME = "ingestion"
settings = get_settings(SERVICE_NAME)
kafka = KafkaClient(SERVICE_NAME)
redis = get_redis(SERVICE_NAME)
sessionmaker = build_sessionmaker(SERVICE_NAME)
engine_db = build_engine(SERVICE_NAME)
stream_tasks: dict[str, asyncio.Task] = {}
caption_tasks: dict[str, asyncio.Task] = {}
whisper_model = None

try:
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover - optional runtime dependency
    WhisperModel = None


def subtitle_to_seconds(raw: str) -> float | None:
    try:
        hh_mm_ss, _, millis = raw.replace(",", ".").partition(".")
        parts = [int(part) for part in hh_mm_ss.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        hours, minutes, seconds = parts[-3:]
        fraction = float(f"0.{millis}") if millis else 0.0
        return hours * 3600 + minutes * 60 + seconds + fraction
    except Exception:
        return None


def parse_vtt_segments(payload: str) -> list[dict]:
    segments: list[dict] = []
    blocks = payload.split("\n\n")
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        timing_line = next((line for line in lines if "-->" in line), None)
        if not timing_line:
            continue
        start_raw, end_raw = [part.strip().split(" ")[0] for part in timing_line.split("-->")]
        start = subtitle_to_seconds(start_raw)
        end = subtitle_to_seconds(end_raw)
        if start is None or end is None or end <= start:
            continue
        text_lines = [line for line in lines if line != timing_line and "-->" not in line and not line.isdigit()]
        text = " ".join(text_lines).strip()
        if text:
            segments.append({"start": start, "end": end, "text": text})
    return segments


def parse_json3_segments(payload: str) -> list[dict]:
    data = json.loads(payload)
    segments: list[dict] = []
    for event in data.get("events", []):
        start_ms = event.get("tStartMs")
        duration_ms = event.get("dDurationMs")
        segs = event.get("segs") or []
        if start_ms is None or duration_ms is None or not segs:
            continue
        text = "".join(seg.get("utf8", "") for seg in segs).replace("\n", " ").strip()
        if not text:
            continue
        segments.append(
            {
                "start": round(start_ms / 1000, 3),
                "end": round((start_ms + duration_ms) / 1000, 3),
                "text": text,
            }
        )
    return segments


def fetch_text(url: str) -> str:
    with urlopen(url, timeout=20) as response:
        return response.read().decode("utf-8", errors="ignore")


def probe_video_size(url: str) -> tuple[int, int]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-of",
        "csv=p=0:s=x",
        url,
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode == 0 and result.stdout.strip():
        try:
            width_raw, height_raw = result.stdout.strip().split("x", 1)
            width = int(width_raw)
            height = int(height_raw)
            if width > 0 and height > 0:
                return width, height
        except Exception:
            pass
    return 1280, 720


def extract_transcript_segments(info: dict) -> tuple[list[dict], str | None]:
    caption_sources = []
    for field_name in ("subtitles", "automatic_captions"):
        field = info.get(field_name) or {}
        for language, entries in field.items():
            priority = 0 if language.startswith(("en", "hi")) else 1
            for entry in entries or []:
                ext = entry.get("ext") or ""
                url = entry.get("url")
                if url and ext in {"json3", "vtt"}:
                    caption_sources.append((priority, language, ext, url))

    caption_sources.sort(key=lambda item: (item[0], 0 if item[2] == "json3" else 1))
    for _, language, ext, url in caption_sources:
        try:
            payload = fetch_text(url)
            segments = parse_json3_segments(payload) if ext == "json3" else parse_vtt_segments(payload)
            if segments:
                return segments[:1000], language
        except Exception:
            continue
    return [], None


def pick_playable_url(info: dict) -> str | None:
    requested_formats = info.get("requested_formats") or []
    for item in requested_formats:
        if item.get("url") and item.get("vcodec") not in {None, "none"}:
            return item["url"]

    formats = info.get("formats") or []
    playable_formats = [
        item
        for item in formats
        if item.get("url") and item.get("vcodec") not in {None, "none"} and item.get("protocol") != "mhtml"
    ]
    playable_formats.sort(
        key=lambda item: (
            item.get("height") or 0,
            item.get("fps") or 0,
            item.get("tbr") or 0,
        ),
        reverse=True,
    )
    if playable_formats:
        return playable_formats[0]["url"]

    if info.get("url"):
        return info["url"]
    return None


def pick_audio_url(info: dict) -> str | None:
    requested_formats = info.get("requested_formats") or []
    for item in requested_formats:
        if item.get("url") and item.get("acodec") not in {None, "none"}:
            return item["url"]

    requested_downloads = info.get("requested_downloads") or []
    if requested_downloads:
        for item in requested_downloads:
            if item.get("url") and item.get("acodec") not in {None, "none"}:
                return item["url"]
        if requested_downloads[0].get("url"):
            return requested_downloads[0]["url"]

    formats = info.get("formats") or []
    audio_formats = [
        item
        for item in formats
        if item.get("url") and item.get("acodec") not in {None, "none"} and item.get("vcodec") in {None, "none"}
    ]
    audio_formats.sort(key=lambda item: item.get("abr") or item.get("tbr") or 0, reverse=True)
    if audio_formats:
        return audio_formats[0]["url"]

    progressive_formats = [
        item
        for item in formats
        if item.get("url") and item.get("acodec") not in {None, "none"} and item.get("vcodec") not in {None, "none"}
    ]
    progressive_formats.sort(
        key=lambda item: (
            item.get("height") or 0,
            item.get("fps") or 0,
            item.get("tbr") or 0,
        ),
        reverse=True,
    )
    if progressive_formats:
        return progressive_formats[0]["url"]

    # Some YouTube/HLS manifests omit a useful `acodec` but still carry the audio track.
    if info.get("url") and info.get("vcodec") in {None, "none"}:
        return info["url"]

    if info.get("url") and info.get("acodec") not in {None, "none"}:
        return info["url"]
    return None


def infer_language_hint(info: dict, transcript_language: str | None) -> str | None:
    if transcript_language:
        return str(transcript_language).split("-", 1)[0].lower()
    candidates = [info.get("language")]
    requested_downloads = info.get("requested_downloads") or []
    if requested_downloads:
        candidates.append(requested_downloads[0].get("language"))
        requested_formats = requested_downloads[0].get("requested_formats") or []
        candidates.extend(item.get("language") for item in requested_formats if item.get("language"))
    automatic_captions = info.get("automatic_captions") or {}
    if "hi" in automatic_captions:
        candidates.append("hi")
    if "en" in automatic_captions:
        candidates.append("en")
    for candidate in candidates:
        if not candidate:
            continue
        normalized = str(candidate).split("-", 1)[0].lower()
        if normalized in {"hi", "en"}:
            return normalized
    return None


def metadata_abuse_detections(source_info: dict) -> list[dict]:
    text_blob = " ".join(
        str(source_info.get(key, ""))
        for key in ("title", "description", "source_url", "webpage_url", "uploader")
    )
    matches = detect_abusive_terms(text_blob)
    if not matches:
        normalized = text_blob.lower()
        if "gaali" not in normalized and "gaaliyan" not in normalized:
            return []
        matches = ["gaali"]
    return [
        {
            "id": f"metadata-{abs(hash((source_info.get('source_url'), tuple(matches))))}",
            "label": "abusive_audio",
            "confidence": 0.98,
            "timestamp": FrameEnvelope(
                stream_id="seed",
                image_b64="",
                width=1,
                height=1,
            ).timestamp.isoformat(),
            "box": {"x1": 96, "y1": 540, "x2": 1184, "y2": 690},
            "muted_audio": True,
            "source": "metadata-profanity",
            "matches": matches,
        }
    ]


def get_whisper_model():
    global whisper_model
    if WhisperModel is None:
        return None
    if whisper_model is None:
        whisper_model = WhisperModel(settings.asr_model_size, device="cpu", compute_type="int8")
    return whisper_model


def extract_audio_chunk(audio_url: str, offset_seconds: int, duration_seconds: int) -> bytes:
    command = [
        "ffmpeg",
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
        "-f",
        "wav",
        "pipe:1",
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    return result.stdout if result.returncode == 0 else b""


async def open_ffmpeg_reader(video_url: str, width: int, height: int, fps: int) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-fflags",
        "nobuffer",
        "-flags",
        "low_delay",
        "-i",
        video_url,
        "-vf",
        f"fps={fps},scale={width}:{height}",
        "-pix_fmt",
        "bgr24",
        "-an",
        "-sn",
        "-f",
        "rawvideo",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def read_ffmpeg_frame(process: asyncio.subprocess.Process, width: int, height: int) -> np.ndarray | None:
    if process.stdout is None:
        return None
    frame_size = width * height * 3
    try:
        payload = await process.stdout.readexactly(frame_size)
    except asyncio.IncompleteReadError:
        return None
    if not payload:
        return None
    return np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 3))


def transcribe_audio_chunk(audio_bytes: bytes, offset_seconds: int, language_hint: str | None = None) -> list[dict]:
    model = get_whisper_model()
    if model is None or not audio_bytes:
        return []

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name
        segments, _ = model.transcribe(
            temp_path,
            vad_filter=True,
            beam_size=1,
            language=language_hint or None,
        )
        transcript_segments = []
        for segment in segments:
            text = (segment.text or "").strip()
            if not text:
                continue
            transcript_segments.append(
                {
                    "start": round(offset_seconds + float(segment.start), 3),
                    "end": round(offset_seconds + float(segment.end), 3),
                    "text": text,
                }
            )
        return transcript_segments
    except Exception as exc:
        print(f"[ingestion] ASR chunk failed offset={offset_seconds} lang={language_hint}: {exc!r}")
        return []
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def resolve_source(source_url: str | None, protocol: str | None) -> dict:
    if not source_url or protocol == "synthetic":
        return {
            "source_url": source_url,
            "resolved_url": source_url,
            "title": "Synthetic demo stream",
            "extractor": "synthetic",
            "width": 1280,
            "height": 720,
        }

    parsed = urlparse(source_url)
    direct_media_suffixes = (".mp4", ".webm", ".ogg", ".mov", ".m4v", ".m3u8")
    if parsed.scheme in {"http", "https"} and parsed.path.lower().endswith(direct_media_suffixes):
        return {
            "source_url": source_url,
            "resolved_url": source_url,
            "audio_url": source_url,
            "title": parsed.path.rsplit("/", 1)[-1] or "Direct media",
            "extractor": "direct-url",
            "width": 1280,
            "height": 720,
        }

    cli_result = subprocess.run(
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
    if cli_result.returncode == 0 and cli_result.stdout.strip():
        info = json.loads(cli_result.stdout)
    else:
        with YoutubeDL(
            {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "extract_flat": False,
                "skip_download": True,
                "format": "bestvideo*+bestaudio/best",
            }
        ) as ydl:
            info = ydl.extract_info(source_url, download=False)

    transcript_segments, transcript_language = extract_transcript_segments(info)

    return {
        "source_url": source_url,
        "resolved_url": pick_playable_url(info) or source_url,
        "audio_url": pick_audio_url(info) or pick_playable_url(info) or source_url,
        "title": info.get("title") or info.get("fulltitle") or "Resolved stream",
        "description": info.get("description") or "",
        "extractor": info.get("extractor_key") or info.get("extractor") or "yt-dlp",
        "uploader": info.get("uploader") or info.get("channel") or "",
        "webpage_url": info.get("webpage_url") or source_url,
        "transcript_segments": transcript_segments,
        "transcript_language": transcript_language,
        "language_hint": infer_language_hint(info, transcript_language),
        "width": info.get("width") or 1280,
        "height": info.get("height") or 720,
    }


async def asr_transcription_loop(stream_id: str, audio_url: str, language_hint: str | None = None) -> None:
    if not settings.enable_asr_fallback:
        return
    if get_whisper_model() is None:
        print(f"[ingestion] ASR fallback unavailable for stream_id={stream_id}")
        return

    offset_seconds = 0
    chunk_seconds = max(10, settings.asr_chunk_seconds)
    idle_passes = 0
    print(f"[ingestion] ASR starting stream_id={stream_id} lang={language_hint or 'auto'} chunk={chunk_seconds}s")
    while True:
        state = await get_json(redis, f"stream:{stream_id}:state") or {}
        if state.get("status") != "running":
            print(f"[ingestion] ASR stopping stream_id={stream_id} because state={state.get('status')}")
            return

        audio_bytes = await asyncio.to_thread(extract_audio_chunk, audio_url, offset_seconds, chunk_seconds)
        transcript_segments = await asyncio.to_thread(transcribe_audio_chunk, audio_bytes, offset_seconds, language_hint)
        captions_payload = await get_json(redis, f"stream:{stream_id}:captions") or {}
        existing_segments = captions_payload.get("segments") or []
        if transcript_segments:
            merged = existing_segments + transcript_segments
            merged.sort(key=lambda item: item.get("start", 0))
            deduped: list[dict] = []
            seen = set()
            for item in merged:
                key = (round(item.get("start", 0), 2), round(item.get("end", 0), 2), item.get("text", ""))
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(item)
            await set_json(
                redis,
                f"stream:{stream_id}:captions",
                {
                    "language": captions_payload.get("language") or "auto",
                    "segments": deduped[:1500],
                    "source": captions_payload.get("source") or "faster-whisper",
                },
                ttl=6 * 60 * 60,
            )
            mute_segments = abusive_mute_segments(deduped[:1500])
            if mute_segments:
                await set_json(redis, f"mute_segments:{stream_id}", mute_segments, ttl=60 * 60)
            print(
                f"[ingestion] ASR segments stream_id={stream_id} offset={offset_seconds} "
                f"count={len(transcript_segments)} sample={transcript_segments[0].get('text', '')[:80]!r}"
            )
            idle_passes = 0
        else:
            idle_passes += 1
            print(f"[ingestion] ASR no segments stream_id={stream_id} offset={offset_seconds} idle_passes={idle_passes}")
            if idle_passes >= 8:
                return

        offset_seconds += chunk_seconds
        await asyncio.sleep(0.25)


async def stream_reader(stream_id: str, source_url: str | None, protocol: str | None) -> None:
    ACTIVE_STREAMS.labels(service=SERVICE_NAME).inc()
    source_info = await asyncio.to_thread(resolve_source, source_url, protocol)
    seeded_detections = metadata_abuse_detections(source_info)
    resolved_url = source_info.get("resolved_url")
    width = int(source_info.get("width") or 1280)
    height = int(source_info.get("height") or 720)
    ffmpeg_process = None
    cap = None
    if resolved_url and protocol != "synthetic":
        width, height = await asyncio.to_thread(probe_video_size, resolved_url)
        ffmpeg_process = await open_ffmpeg_reader(resolved_url, width, height, settings.stream_target_fps)
        if ffmpeg_process.returncode is not None:
            ffmpeg_process = None
            cap = cv2.VideoCapture(resolved_url)
    print(f"[ingestion] starting stream_id={stream_id} protocol={protocol} resolved={bool(resolved_url)} extractor={source_info.get('extractor')}")
    fps = settings.stream_target_fps
    loop_started = asyncio.get_running_loop().time()
    await set_json(
        redis,
        f"stream:{stream_id}:captions",
        {
            "language": source_info.get("transcript_language"),
            "segments": source_info.get("transcript_segments")
            or (
                [{"start": 0.0, "end": 4 * 60 * 60.0, "text": " ".join(item.get("matches", []))} for item in seeded_detections]
                if seeded_detections
                else []
            ),
            "source": "yt-dlp" if source_info.get("transcript_segments") else ("metadata-profanity" if seeded_detections else None),
        },
        ttl=6 * 60 * 60,
    )
    transcript_seed_segments = source_info.get("transcript_segments") or []
    transcript_seed_mutes = abusive_mute_segments(transcript_seed_segments)
    if transcript_seed_mutes:
        await set_json(redis, f"mute_segments:{stream_id}", transcript_seed_mutes, ttl=60 * 60)
    if seeded_detections:
        await set_json(redis, f"detections:{stream_id}:latest", seeded_detections, ttl=60 * 60)
        await set_json(
            redis,
            f"telemetry:{stream_id}",
            {
                "latency_ms": 0.0,
                "detections_count": len(seeded_detections),
                "muted_audio": bool(transcript_seed_mutes),
                "sources": sorted({item.get("source", "metadata-profanity") for item in seeded_detections}),
                "mute_segments": transcript_seed_mutes,
            },
            ttl=60 * 60,
        )
    if not source_info.get("transcript_segments") and source_info.get("audio_url"):
        caption_tasks[stream_id] = asyncio.create_task(
            asr_transcription_loop(stream_id, source_info["audio_url"], source_info.get("language_hint"))
        )
    try:
        while True:
            started = asyncio.get_running_loop().time()
            if ffmpeg_process:
                frame = await read_ffmpeg_frame(ffmpeg_process, width, height)
                if frame is None:
                    print(f"[ingestion] ffmpeg frame read failed for stream_id={stream_id}, using fallback frame")
                    frame = synthetic_frame(text=f"Fallback {stream_id[:8]}")
            elif cap:
                ok, frame = await asyncio.to_thread(cap.read)
                if not ok:
                    print(f"[ingestion] frame read failed for stream_id={stream_id}, using fallback frame")
                    frame = synthetic_frame(text=f"Fallback {stream_id[:8]}")
            else:
                frame = synthetic_frame(text=f"Stream {stream_id[:8]}")
                cv2.putText(frame, f"ts={started:.3f}", (70, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.rectangle(frame, (440, 190), (760, 480), (0, 0, 255), 3)
            envelope = FrameEnvelope(
                stream_id=stream_id,
                image_b64=encode_image(frame),
                fps=fps,
                width=int(frame.shape[1]),
                height=int(frame.shape[0]),
                metadata={
                    "protocol": protocol or "synthetic",
                    "resolved_url": resolved_url or source_url,
                    "source_url": source_url,
                    "title": source_info.get("title"),
                    "description": source_info.get("description"),
                    "extractor": source_info.get("extractor"),
                    "uploader": source_info.get("uploader"),
                    "webpage_url": source_info.get("webpage_url"),
                    "stream_elapsed_seconds": round(started - loop_started, 3),
                    "transcript_language": source_info.get("transcript_language"),
                    "language_hint": source_info.get("language_hint"),
                },
            )
            await kafka.send(settings.kafka_topic_frames_raw, envelope.model_dump(mode="json"))
            await redis.set(f"frame:{stream_id}:original:latest", envelope.image_b64)
            await set_json(
                redis,
                "metrics:latency",
                {"ingestion": round((asyncio.get_running_loop().time() - started) * 1000, 2)},
                ttl=60,
            )
            PIPELINE_FRAMES.labels(service=SERVICE_NAME, stage="captured").inc()
            PIPELINE_LATENCY.labels(service=SERVICE_NAME, stage="captured").observe((asyncio.get_running_loop().time() - started) * 1000)
            await asyncio.sleep(1 / fps)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        print(f"[ingestion] stream_id={stream_id} crashed: {exc}")
    finally:
        caption_task = caption_tasks.pop(stream_id, None)
        if caption_task:
            caption_task.cancel()
        if ffmpeg_process:
            try:
                ffmpeg_process.kill()
            except ProcessLookupError:
                pass
            try:
                await ffmpeg_process.wait()
            except ProcessLookupError:
                pass
        if cap:
            cap.release()
        ACTIVE_STREAMS.labels(service=SERVICE_NAME).dec()


async def control_loop() -> None:
    consumer = await kafka.consumer(settings.kafka_topic_control, group_id="ingestion-control")
    async for message in consumer:
        event = StreamControlEvent.model_validate(message.value)
        if event.action == "start" and event.stream_id not in stream_tasks:
            stream_tasks[event.stream_id] = asyncio.create_task(stream_reader(event.stream_id, event.source_url, event.protocol))
        if event.action == "stop":
            task = stream_tasks.pop(event.stream_id, None)
            if task:
                task.cancel()


async def redis_sync_loop() -> None:
    while True:
        for raw_key in await redis.keys("stream:*:state"):
            key = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else raw_key
            state = await get_json(redis, key)
            if not state:
                continue
            stream_id = key.split(":")[1]
            if state.get("status") == "running" and stream_id not in stream_tasks:
                source_url = state.get("source_url")
                protocol = state.get("protocol") or ("synthetic" if (source_url or "").startswith("synthetic://") else "http")
                print(f"[ingestion] redis sync starting stream_id={stream_id} protocol={protocol}")
                stream_tasks[stream_id] = asyncio.create_task(stream_reader(stream_id, source_url, protocol))
            if state.get("status") == "stopped" and stream_id in stream_tasks:
                task = stream_tasks.pop(stream_id, None)
                if task:
                    task.cancel()
        await asyncio.sleep(2)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine_db.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await seed_profanity_terms(sessionmaker)
    await hydrate_profanity_cache(sessionmaker)
    await kafka.start()
    controller = asyncio.create_task(control_loop())
    syncer = asyncio.create_task(redis_sync_loop())
    yield
    controller.cancel()
    syncer.cancel()
    for task in stream_tasks.values():
        task.cancel()
    for task in caption_tasks.values():
        task.cancel()
    await kafka.stop()
    await redis.aclose()
    await engine_db.dispose()


app = FastAPI(title="Ingestion Service", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": SERVICE_NAME}


@app.get("/metrics")
async def metrics():
    return metrics_response()
