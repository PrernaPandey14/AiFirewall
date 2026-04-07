from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from project.audio_processing import extract_audio, ffmpeg_exists, merge_video_and_audio, mute_audio_segments
from project.disarm import disarm_frame
from project.text import TextDetector
from project.vision import VisionDetector
from services.common.profanity import detect_abusive_terms
from services.common.transcript_moderation import abusive_mute_segments


@dataclass
class PipelineConfig:
    input_video: Path
    transcript_path: Path
    labels_path: Path
    output_dir: Path
    mode: str = "blur"
    enable_yolo: bool = False
    enable_ocr: bool = False


def load_transcript_segments(transcript_path: Path) -> list[dict]:
    segments: list[dict] = []
    for raw_line in transcript_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        timerange, text = line.split("]", 1)
        start_token, end_token = timerange.strip("[").split("-")
        segments.append(
            {
                "start": _parse_timecode(start_token),
                "end": _parse_timecode(end_token),
                "text": text.strip(),
            }
        )
    return segments


def _parse_timecode(token: str) -> float:
    parts = [int(part) for part in token.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Unsupported timecode: {token}")


def load_labels(labels_path: Path) -> dict:
    return json.loads(labels_path.read_text(encoding="utf-8"))


class CDRPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.vision = VisionDetector(enable_yolo=config.enable_yolo)
        self.text = TextDetector(enable_ocr=config.enable_ocr)

    def run(self) -> dict:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        transcript_segments = load_transcript_segments(self.config.transcript_path)
        labels = load_labels(self.config.labels_path)
        mute_segments = abusive_mute_segments(transcript_segments)

        detections_log: dict[str, dict] = {"audio": {"mute_segments": mute_segments, "labels": labels}}

        capture = cv2.VideoCapture(str(self.config.input_video))
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video: {self.config.input_video}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        raw_video_path = self.config.output_dir / "sanitized_video_raw.mp4"
        writer = cv2.VideoWriter(str(raw_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        frame_index = 0
        timings: list[float] = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            started = time.perf_counter()
            timestamp = frame_index / fps
            vision_detections = self.vision.detect(frame)
            text_detections = self.text.detect(frame, timestamp, transcript_segments)
            harmful_detections = [
                detection
                for detection in [*vision_detections, *text_detections]
                if detection.get("label") in {"unsafe_object", "abusive_text", "abusive_transcript"}
            ]
            sanitized_frame = disarm_frame(frame, harmful_detections, mode=self.config.mode)
            writer.write(sanitized_frame)

            if harmful_detections:
                detections_log[f"frame_{frame_index}"] = {
                    "timestamp": round(timestamp, 3),
                    "detections": harmful_detections,
                }

            elapsed = (time.perf_counter() - started) * 1000
            timings.append(elapsed)
            if frame_index % max(int(fps), 1) == 0:
                print(
                    f"[pipeline] frame={frame_index}/{total_frames or '?'} "
                    f"timestamp={timestamp:.2f}s fps={fps:.2f} "
                    f"latency_ms={elapsed:.2f}"
                )
            frame_index += 1

        capture.release()
        writer.release()

        sanitized_audio_path = self.config.output_dir / "sanitized_audio.wav"
        extracted_audio_path = self.config.output_dir / "input_audio.wav"
        extract_audio(self.config.input_video, extracted_audio_path)
        mute_audio_segments(extracted_audio_path, mute_segments, sanitized_audio_path)

        final_video_path = self.config.output_dir / "sanitized_video.mp4"
        merge_video_and_audio(raw_video_path, sanitized_audio_path, final_video_path)

        detections_path = self.config.output_dir / "detections.json"
        detections_path.write_text(json.dumps(detections_log, indent=2), encoding="utf-8")

        avg_latency = sum(timings) / max(len(timings), 1)
        fps_estimate = 1000.0 / avg_latency if avg_latency else 0.0
        summary = {
            "input_video": str(self.config.input_video),
            "output_video": str(final_video_path),
            "detections_log": str(detections_path),
            "mute_segments": mute_segments,
            "average_frame_latency_ms": round(avg_latency, 2),
            "effective_processing_fps": round(fps_estimate, 2),
        }
        (self.config.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
