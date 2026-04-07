import { useEffect, useState } from "react";
import { telemetrySocket } from "../api";

export function useTelemetry(streamId) {
  const [telemetry, setTelemetry] = useState(null);
  const [detections, setDetections] = useState([]);
  const [muteSegments, setMuteSegments] = useState([]);

  useEffect(() => {
    if (!streamId) {
      setTelemetry(null);
      setDetections([]);
      setMuteSegments([]);
      return undefined;
    }
    const socket = telemetrySocket(streamId);
    socket.onmessage = (event) => {
      const payload = JSON.parse(event.data);
      setTelemetry(payload.telemetry || {});
      setDetections(payload.detections || []);
      setMuteSegments(payload.mute_segments || payload.telemetry?.mute_segments || []);
    };
    return () => socket.close();
  }, [streamId]);

  return { telemetry, detections, muteSegments };
}
