from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from gtts import gTTS

from project.audio_processing import ffmpeg_exists, ffmpeg_executable


@dataclass
class DatasetPaths:
    root: Path
    videos: Path
    audio: Path
    transcripts: Path
    labels: Path
    generated: Path


def ensure_structure(root: Path) -> DatasetPaths:
    paths = DatasetPaths(
        root=root,
        videos=root / "videos",
        audio=root / "audio",
        transcripts=root / "transcripts",
        labels=root / "labels",
        generated=root / "generated",
    )
    for path in (paths.root, paths.videos, paths.audio, paths.transcripts, paths.labels, paths.generated):
        path.mkdir(parents=True, exist_ok=True)
    return paths


def create_synthetic_video(output_path: Path, duration_seconds: int = 12, fps: int = 24) -> Path:
    width, height = 960, 540
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    total_frames = duration_seconds * fps
    for frame_index in range(total_frames):
        frame = np.full((height, width, 3), (22, 34, 56), dtype=np.uint8)
        t = frame_index / fps
        center_x = 150 + int((width - 300) * min(t / duration_seconds, 1.0))
        cv2.circle(frame, (center_x, 260), 64, (196, 180, 150), -1)
        cv2.rectangle(frame, (center_x - 44, 320), (center_x + 44, 470), (180, 130, 90), -1)
        cv2.putText(frame, "Synthetic CDR Test", (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        if 3.0 <= t <= 7.0:
            cv2.rectangle(frame, (center_x + 40, 290), (center_x + 185, 335), (0, 0, 255), -1)
            cv2.putText(frame, "UNSAFE OBJECT", (center_x - 20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 190, 255), 2)
        if 7.5 <= t <= 10.5:
            cv2.putText(frame, "YOU ARE STUPID", (250, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        writer.write(frame)
    writer.release()
    return output_path


def copy_or_create_video(paths: DatasetPaths, source_video: Path | None) -> Path:
    destination = paths.videos / "input.mp4"
    if source_video and source_video.exists():
        shutil.copy2(source_video, destination)
        return destination
    return create_synthetic_video(destination)


def create_abusive_audio(paths: DatasetPaths, abusive_text: str, start_seconds: int = 6, total_duration: int = 12) -> Path:
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to generate synthetic audio.")
    mp3_path = paths.audio / "abusive_1.mp3"
    padded_mp3_path = paths.audio / "abusive_1_padded.mp3"
    gTTS(text=abusive_text, lang="en").save(str(mp3_path))
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r=24000:cl=mono:d={start_seconds}",
            "-i",
            str(mp3_path),
            "-filter_complex",
            "[0:a][1:a]concat=n=2:v=0:a=1[a]",
            "-map",
            "[a]",
            "-t",
            str(total_duration),
            str(padded_mp3_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    shutil.move(str(padded_mp3_path), str(mp3_path))
    return mp3_path


def create_transcript(paths: DatasetPaths, abusive_text: str) -> tuple[Path, Path]:
    transcript_path = paths.transcripts / "transcript_1.txt"
    transcript_path.write_text(
        "[00:00-00:05] Normal speech\n"
        f"[00:06-00:10] {abusive_text}\n",
        encoding="utf-8",
    )
    labels_path = paths.labels / "text_labels.json"
    labels_path.write_text(
        json.dumps(
            {
                "transcript_1": [
                    {
                        "text": abusive_text,
                        "label": "abusive",
                        "start": 6,
                        "end": 10,
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return transcript_path, labels_path


def merge_video_audio(video_path: Path, audio_path: Path, output_path: Path) -> Path:
    if not ffmpeg_exists():
        raise RuntimeError("ffmpeg is required to merge the generated dataset video.")
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("Unable to resolve ffmpeg executable.")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-shortest",
            str(output_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return output_path


def generate_dataset(root: Path, source_video: Path | None = None, abusive_text: str = "You are stupid and worthless") -> dict:
    paths = ensure_structure(root)
    video_path = copy_or_create_video(paths, source_video)
    audio_path = create_abusive_audio(paths, abusive_text)
    transcript_path, labels_path = create_transcript(paths, abusive_text)
    generated_video = merge_video_audio(video_path, audio_path, paths.generated / "test_video.mp4")
    return {
        "dataset_root": str(paths.root),
        "video": str(video_path),
        "audio": str(audio_path),
        "transcript": str(transcript_path),
        "labels": str(labels_path),
        "generated_video": str(generated_video),
    }
