from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from services.common.profanity import detect_abusive_terms


class TextDetector:
    def __init__(self, enable_ocr: bool = False) -> None:
        self._reader = None
        if not enable_ocr:
            return
        try:
            import easyocr  # type: ignore

            self._reader = easyocr.Reader(["en"], gpu=False)
        except Exception:
            self._reader = None

    def detect(self, frame: np.ndarray, timestamp: float, transcript_segments: list[dict]) -> list[dict]:
        detections = self._ocr_detections(frame)
        detections.extend(self._transcript_detections(timestamp, transcript_segments))
        return detections

    def _ocr_detections(self, frame: np.ndarray) -> list[dict]:
        if self._reader is None:
            return []
        results = self._reader.readtext(frame)
        detections: list[dict] = []
        for bbox, text, confidence in results:
            matches = detect_abusive_terms(text)
            if not matches:
                continue
            x1 = int(min(point[0] for point in bbox))
            y1 = int(min(point[1] for point in bbox))
            x2 = int(max(point[0] for point in bbox))
            y2 = int(max(point[1] for point in bbox))
            detections.append(
                {
                    "type": "text",
                    "label": "abusive_text",
                    "confidence": round(float(confidence), 3),
                    "text": text,
                    "matches": matches,
                    "bbox": [x1, y1, x2, y2],
                }
            )
        return detections

    def _transcript_detections(self, timestamp: float, transcript_segments: list[dict]) -> list[dict]:
        detections: list[dict] = []
        for segment in transcript_segments:
            if not (segment["start"] <= timestamp <= segment["end"]):
                continue
            matches = detect_abusive_terms(segment["text"])
            if not matches:
                continue
            detections.append(
                {
                    "type": "text",
                    "label": "abusive_transcript",
                    "confidence": 0.99,
                    "text": segment["text"],
                    "matches": matches,
                }
            )
        return detections
