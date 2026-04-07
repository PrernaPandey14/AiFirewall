# Synthetic CDR Test Module

This module creates a local synthetic dataset, runs a transcript-first content disarm pipeline, and outputs a sanitized video plus detection logs.

## Structure

`project/`
- `dataset_generator.py`
- `pipeline.py`
- `disarm.py`
- `audio_processing.py`
- `vision.py`
- `text.py`
- `main.py`

Generated dataset:

`cdr_test_dataset/`
- `videos/`
- `audio/`
- `transcripts/`
- `labels/`
- `generated/`

## Requirements

- Python 3.11+
- `ffmpeg` and `ffprobe` on PATH
- Install module deps:

```powershell
pip install -r project/requirements.txt
```

## Generate Dataset

Use a local MP4:

```powershell
python -m project.main generate --dataset-root cdr_test_dataset --video C:\path\to\input.mp4
```

Or generate a fully synthetic sample video:

```powershell
python -m project.main generate --dataset-root cdr_test_dataset
```

## Run Pipeline

```powershell
python -m project.main run --input-video cdr_test_dataset/generated/test_video.mp4 --transcript cdr_test_dataset/transcripts/transcript_1.txt --labels cdr_test_dataset/labels/text_labels.json --output-dir output --mode blur
```

Fast local validation uses deterministic fallback detectors by default. To enable heavier pre-trained models:

```powershell
python -m project.main run --input-video cdr_test_dataset/generated/test_video.mp4 --transcript cdr_test_dataset/transcripts/transcript_1.txt --labels cdr_test_dataset/labels/text_labels.json --output-dir output --mode blur --enable-yolo --enable-ocr
```

Outputs:
- `output/sanitized_video.mp4`
- `output/detections.json`
- `output/summary.json`

## API

```powershell
python -m project.main serve --host 127.0.0.1 --port 8800
```

Endpoints:
- `POST /run-test`
- `GET /results`

## Notes

- Vision uses YOLOv8 when available and falls back to deterministic synthetic red-object detection.
- OCR uses EasyOCR when explicitly enabled and falls back to transcript-first text moderation by default.
- Audio muting is transcript-first and mutes only the flagged abusive-word windows derived from transcript timing.
- `--mode` supports `blur`, `mask`, and `pixelate`.
