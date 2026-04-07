const browserApiBase =
  typeof window !== "undefined"
    ? `${window.location.protocol}//${window.location.hostname}:8000`
    : "http://localhost:8000";

const API_BASE = import.meta.env.VITE_API_BASE || browserApiBase;

export async function startStream(payload) {
  const response = await fetch(`${API_BASE}/start-stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  if (!response.ok) {
    throw new Error("Failed to start stream");
  }
  return response.json();
}

export async function stopStream(streamId) {
  const response = await fetch(`${API_BASE}/stop-stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ stream_id: streamId })
  });
  if (!response.ok) {
    throw new Error("Failed to stop stream");
  }
  return response.json();
}

export async function getMetrics() {
  const response = await fetch(`${API_BASE}/metrics`);
  return response.json();
}

export async function getProfanityTerms({ search = "", language = "", limit = 100 } = {}) {
  const params = new URLSearchParams();
  if (search) {
    params.set("search", search);
  }
  if (language) {
    params.set("language", language);
  }
  params.set("limit", String(limit));

  const response = await fetch(`${API_BASE}/admin/profanity-terms?${params.toString()}`);
  if (!response.ok) {
    throw new Error("Failed to load profanity terms");
  }
  return response.json();
}

export async function uploadProfanityCsv(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE}/admin/profanity-terms/upload`, {
    method: "POST",
    body: formData
  });
  if (!response.ok) {
    throw new Error("Failed to upload profanity CSV");
  }
  return response.json();
}

export function frameUrl(streamId, streamType) {
  return `${API_BASE}/streams/${streamId}/frame?stream_type=${streamType}`;
}

export async function createPeerConnection(streamId, streamType, videoElement) {
  const pc = new RTCPeerConnection();
  pc.addTransceiver("video", { direction: "recvonly" });
  pc.ontrack = (event) => {
    const [stream] = event.streams;
    videoElement.srcObject = stream;
  };

  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);

  const response = await fetch(`${API_BASE}/webrtc/offer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      sdp: offer.sdp,
      type: offer.type,
      stream_id: streamId,
      stream_type: streamType
    })
  });
  if (!response.ok) {
    throw new Error("Failed to negotiate WebRTC");
  }
  const answer = await response.json();
  await pc.setRemoteDescription(answer);
  return pc;
}

export function telemetrySocket(streamId) {
  const url = new URL(API_BASE);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  url.pathname = `/ws/telemetry/${streamId}`;
  return new WebSocket(url.toString());
}
