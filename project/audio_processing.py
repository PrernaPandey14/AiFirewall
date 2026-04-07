from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np


def ffmpeg_executable() -> str | None:
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def ffmpeg_exists() -> bool:
    return ffmpeg_executable() is not None


def extract_audio(video_path: Path, audio_path: Path) -> Path:
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for audio extraction.")
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(audio_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return audio_path


def mute_audio_segments(audio_path: Path, mute_segments: list[dict], output_path: Path) -> Path:
    with wave.open(str(audio_path), "rb") as source:
        params = source.getparams()
        frame_rate = source.getframerate()
        sample_width = source.getsampwidth()
        channels = source.getnchannels()
        frames = source.readframes(source.getnframes())

    dtype_map = {1: np.int8, 2: np.int16, 4: np.int32}
    dtype = dtype_map.get(sample_width)
    if dtype is None:
        raise RuntimeError(f"Unsupported sample width: {sample_width}")

    audio = np.frombuffer(frames, dtype=dtype).copy()
    if channels > 1:
        audio = audio.reshape(-1, channels)

    for segment in mute_segments:
        start_index = int(max(0.0, float(segment["start"])) * frame_rate)
        end_index = int(max(float(segment["end"]), float(segment["start"])) * frame_rate)
        end_index = min(end_index, len(audio))
        if start_index >= end_index:
            continue
        audio[start_index:end_index] = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_path), "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(sample_width)
        target.setframerate(frame_rate)
        target.writeframes(audio.tobytes())
    return output_path


def merge_video_and_audio(video_path: Path, audio_path: Path, output_path: Path) -> Path:
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for video/audio merge.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-shortest",
            str(output_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return output_path
