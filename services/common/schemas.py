from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class StreamStartRequest(BaseModel):
    source_url: str
    protocol: Literal["rtmp", "webrtc", "synthetic", "http"] = "synthetic"
    enable_deepfake: bool = True


class StreamStopRequest(BaseModel):
    stream_id: str


class StreamControlEvent(BaseModel):
    action: Literal["start", "stop"]
    stream_id: str
    source_url: str | None = None
    protocol: Literal["rtmp", "webrtc", "synthetic", "http"] | None = None
    enable_deepfake: bool = True
    issued_at: datetime = Field(default_factory=utc_now)


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class Detection(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    label: str
    confidence: float
    timestamp: datetime = Field(default_factory=utc_now)
    box: BoundingBox | None = None
    muted_audio: bool = False
    source: str = "ensemble"


class FrameEnvelope(BaseModel):
    stream_id: str
    frame_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=utc_now)
    image_b64: str
    fps: int = 15
    width: int
    height: int
    audio_b64: str | None = None
    metadata: dict = Field(default_factory=dict)


class DetectionEnvelope(BaseModel):
    stream_id: str
    frame_id: str
    timestamp: datetime
    image_b64: str
    width: int
    height: int
    detections: list[Detection] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)


class DisarmedFrameEnvelope(BaseModel):
    stream_id: str
    frame_id: str
    timestamp: datetime
    image_b64: str
    mask_b64: str | None = None
    width: int
    height: int
    detections: list[Detection] = Field(default_factory=list)
    muted_audio: bool = False
    metadata: dict = Field(default_factory=dict)


class WebRTCOffer(BaseModel):
    sdp: str
    type: str
    stream_id: str
    stream_type: Literal["original", "sanitized"] = "sanitized"


class WebRTCAnswer(BaseModel):
    sdp: str
    type: str
