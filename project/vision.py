from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VisionDetection:
    label: str
    confidence: float
    bbox: list[int]


class VisionDetector:
    """YOLO-backed detector with a deterministic color fallback for synthetic data."""

    def __init__(self, model_name: str = "yolov8n.pt", enable_yolo: bool = False) -> None:
        self.model_name = model_name
        self._model = None
        if not enable_yolo:
            return
        try:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(model_name)
        except Exception:
            self._model = None

    def detect(self, frame: np.ndarray) -> list[dict]:
        detections = self._detect_with_yolo(frame)
        if detections:
            return detections
        return self._synthetic_red_object_detection(frame)

    def _detect_with_yolo(self, frame: np.ndarray) -> list[dict]:
        if self._model is None:
            return []
        try:
            results = self._model.predict(frame, verbose=False, conf=0.25)
        except Exception:
            return []

        detections: list[dict] = []
        for result in results:
            names = getattr(result, "names", {})
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                cls_idx = int(box.cls[0].item())
                label = str(names.get(cls_idx, cls_idx)).lower()
                if label not in {"knife", "scissors", "baseball bat", "gun", "person"}:
                    continue
                xyxy = box.xyxy[0].tolist()
                detections.append(
                    {
                        "type": "vision",
                        "label": "unsafe_object" if label != "person" else "person",
                        "confidence": round(float(box.conf[0].item()), 3),
                        "bbox": [int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])],
                    }
                )
        return detections

    def _synthetic_red_object_detection(self, frame: np.ndarray) -> list[dict]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_red1 = np.array([0, 90, 80])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 90, 80])
        upper_red2 = np.array([180, 255, 255])
        mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[dict] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            if area < 600:
                continue
            detections.append(
                {
                    "type": "vision",
                    "label": "unsafe_object",
                    "confidence": 0.94,
                    "bbox": [x, y, x + w, y + h],
                }
            )
        return detections
