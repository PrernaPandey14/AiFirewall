import asyncio
from fractions import Fraction
from typing import Literal

import av
import cv2
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from redis.asyncio import Redis

from services.common.media import decode_image, synthetic_frame


class RedisVideoTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, redis: Redis, stream_id: str, stream_type: Literal["original", "sanitized"]) -> None:
        super().__init__()
        self.redis = redis
        self.stream_id = stream_id
        self.stream_type = stream_type
        self.counter = 0

    async def recv(self) -> av.VideoFrame:
        await asyncio.sleep(1 / 15)
        key = f"frame:{self.stream_id}:{self.stream_type}:latest"
        payload = await self.redis.get(key)
        image = decode_image(payload.decode("utf-8")) if payload else synthetic_frame(text=f"{self.stream_type.upper()} pending")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts = self.counter
        frame.time_base = Fraction(1, 15)
        self.counter += 1
        return frame


async def build_answer(
    redis: Redis,
    offer_sdp: str,
    offer_type: str,
    stream_id: str,
    stream_type: Literal["original", "sanitized"],
    pcs: set[RTCPeerConnection],
) -> RTCSessionDescription:
    pc = RTCPeerConnection()
    pcs.add(pc)
    pc.addTrack(RedisVideoTrack(redis, stream_id, stream_type))

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        if pc.connectionState in {"failed", "closed", "disconnected"}:
            await pc.close()
            pcs.discard(pc)

    await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type=offer_type))
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return pc.localDescription
