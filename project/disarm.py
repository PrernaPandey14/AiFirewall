from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def blur_region(frame: np.ndarray, bbox: Iterable[int], kernel_size: int = 31) -> np.ndarray:
    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return frame
    region = frame[y1:y2, x1:x2]
    kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(region, (kernel_size, kernel_size), 0)
    return frame


def pixelate_region(frame: np.ndarray, bbox: Iterable[int], pixel_size: int = 12) -> np.ndarray:
    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return frame
    region = frame[y1:y2, x1:x2]
    small = cv2.resize(region, (max(1, (x2 - x1) // pixel_size), max(1, (y2 - y1) // pixel_size)), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    return frame


def mask_region(frame: np.ndarray, bbox: Iterable[int], color: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return frame
    frame[y1:y2, x1:x2] = color
    return frame


def disarm_frame(frame: np.ndarray, detections: list[dict], mode: str = "blur") -> np.ndarray:
    output = frame.copy()
    for detection in detections:
        bbox = detection.get("bbox")
        if not bbox:
            continue
        if mode == "mask":
            output = mask_region(output, bbox)
        elif mode == "pixelate":
            output = pixelate_region(output, bbox)
        else:
            output = blur_region(output, bbox)
    return output

