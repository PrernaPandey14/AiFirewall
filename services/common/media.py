import base64

import cv2
import numpy as np


def encode_image(image: np.ndarray, quality: int = 80) -> str:
    success, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        raise RuntimeError("Failed to encode frame")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def decode_image(image_b64: str) -> np.ndarray:
    raw = base64.b64decode(image_b64)
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Failed to decode frame")
    return image


def synthetic_frame(width: int = 1280, height: int = 720, text: str = "AI Firewall") -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :, 0] = 30
    frame[:, :, 1] = 45
    frame[:, :, 2] = 70
    cv2.rectangle(frame, (40, 40), (width - 40, height - 40), (0, 180, 255), 4)
    cv2.putText(frame, text, (70, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    return frame
