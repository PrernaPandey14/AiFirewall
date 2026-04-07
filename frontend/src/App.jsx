import { useEffect, useState } from "react";
import { getMetrics, getProfanityTerms, startStream, stopStream, uploadProfanityCsv } from "./api";
import VideoPanel from "./components/VideoPanel";
import StatsPanel from "./components/StatsPanel";
import { useTelemetry } from "./hooks/useTelemetry";

const QUICK_SOURCES = [
  { label: "Synthetic Demo", value: "synthetic://demo" },
  { label: "YouTube Test", value: "https://www.youtube.com/watch?v=jfKfPfyJRdk" },
  { label: "Direct MP4", value: "http://commondatastorage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4" }
];

export default function App() {
  const [sourceUrl, setSourceUrl] = useState("synthetic://demo");
  const [activeSourceUrl, setActiveSourceUrl] = useState("synthetic://demo");
  const [streamId, setStreamId] = useState("");
  const [streamType, setStreamType] = useState("sanitized");
  const [metrics, setMetrics] = useState({});
  const [error, setError] = useState("");
  const [streamStartedAt, setStreamStartedAt] = useState(null);
  const [profanityTerms, setProfanityTerms] = useState([]);
  const [profanitySearch, setProfanitySearch] = useState("");
  const [profanityLanguage, setProfanityLanguage] = useState("");
  const [profanityTotal, setProfanityTotal] = useState(0);
  const [adminMessage, setAdminMessage] = useState("");
  const [adminLoading, setAdminLoading] = useState(false);
  const { telemetry, detections, muteSegments } = useTelemetry(streamId);

  async function refreshProfanityTerms(search = profanitySearch, language = profanityLanguage) {
    const payload = await getProfanityTerms({ search, language, limit: 60 });
    setProfanityTerms(payload.items || []);
    setProfanityTotal(payload.total || 0);
  }

  useEffect(() => {
    let isMounted = true;

    async function refreshMetrics() {
      try {
        const nextMetrics = await getMetrics();
        if (isMounted) {
          setMetrics(nextMetrics);
        }
      } catch (err) {
        if (isMounted) {
          setError((current) => current || err.message || "Failed to load metrics");
        }
      }
    }

    refreshMetrics();
    const timer = setInterval(refreshMetrics, 3000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    let cancelled = false;

    async function loadTerms() {
      try {
        const payload = await getProfanityTerms({ search: profanitySearch, language: profanityLanguage, limit: 60 });
        if (cancelled) {
          return;
        }
        setProfanityTerms(payload.items || []);
        setProfanityTotal(payload.total || 0);
      } catch (err) {
        if (!cancelled) {
          setError((current) => current || err.message || "Failed to load profanity terms");
        }
      }
    }

    loadTerms();
    return () => {
      cancelled = true;
    };
  }, [profanityLanguage, profanitySearch]);

  const runningStreams = metrics?.active_sessions?.running_streams ?? 0;
  const pipelineStages = Object.keys(metrics?.pipeline_latency_ms || {});
  const gatewayHealthy = metrics && Object.keys(metrics).length > 0;
  const sourceProtocol = sourceUrl.startsWith("synthetic://")
    ? "synthetic"
    : sourceUrl.startsWith("rtmp://")
      ? "rtmp"
      : sourceUrl.startsWith("http://") || sourceUrl.startsWith("https://")
        ? "http"
        : "webrtc";

  async function handleStart() {
    setError("");
    try {
      const data = await startStream({
        source_url: sourceUrl,
        protocol: sourceProtocol,
        enable_deepfake: true
      });
      setActiveSourceUrl(sourceUrl);
      setStreamId(data.stream_id);
      setStreamStartedAt(Date.now());
    } catch (err) {
      setError(err.message || "Failed to start stream");
    }
  }

  async function handleStop() {
    if (!streamId) {
      return;
    }
    const currentStreamId = streamId;
    setError("");
    setStreamId("");
    setActiveSourceUrl("");
    setStreamStartedAt(null);
    try {
      await stopStream(currentStreamId);
    } catch (err) {
      setError(err.message || "Failed to stop stream");
    }
  }

  async function handleProfanityUpload(event) {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    setAdminLoading(true);
    setAdminMessage("");
    setError("");
    try {
      const result = await uploadProfanityCsv(file);
      setAdminMessage(`Uploaded ${result.filename} and inserted ${result.inserted} new terms.`);
      await refreshProfanityTerms();
    } catch (err) {
      setError(err.message || "Failed to upload profanity CSV");
    } finally {
      event.target.value = "";
      setAdminLoading(false);
    }
  }

  return (
    <div className="page">
      <div className="hero">
        <div>
          <p className="eyebrow">Real-Time Content Disarm and Reconstruction</p>
          <h1>AI Firewall for live video moderation at streaming speed.</h1>
          <p className="lede">
            Microservices pipeline with Kafka, FastAPI, Redis, PostgreSQL, WebRTC playback, and real-time detection overlays.
          </p>
          <div className="hero-status">
            <div className={`status-pill ${gatewayHealthy ? "online" : "offline"}`}>
              Gateway {gatewayHealthy ? "online" : "offline"}
            </div>
            <div className="status-pill">Protocol: {sourceProtocol}</div>
            <div className="status-pill">Running streams: {runningStreams}</div>
            <div className="status-pill">Pipeline stages: {pipelineStages.length || 0}</div>
          </div>
          <div className="quick-links">
            <a href="http://localhost:8000/docs" target="_blank" rel="noreferrer">API Docs</a>
            <a href="http://localhost:3001" target="_blank" rel="noreferrer">Grafana</a>
            <a href="http://localhost:9090" target="_blank" rel="noreferrer">Prometheus</a>
          </div>
        </div>
        <div className="control-card">
          <label>
            Stream Source
            <input value={sourceUrl} onChange={(event) => setSourceUrl(event.target.value)} placeholder="rtmp://... or synthetic://demo" />
          </label>
          <div className="source-pills">
            {QUICK_SOURCES.map((option) => (
              <button
                key={option.value}
                type="button"
                className={`chip-button ${sourceUrl === option.value ? "active" : ""}`}
                onClick={() => setSourceUrl(option.value)}
              >
                {option.label}
              </button>
            ))}
          </div>
          <div className="button-row">
            <button onClick={handleStart}>Start Stream</button>
            <button className="secondary" onClick={handleStop}>Stop Stream</button>
          </div>
          <div className="toggle-row">
            <button className={streamType === "original" ? "active" : ""} onClick={() => setStreamType("original")}>Original</button>
            <button className={streamType === "sanitized" ? "active" : ""} onClick={() => setStreamType("sanitized")}>Sanitized</button>
          </div>
          <div className="control-meta">
            <span>Grafana login: `pandeyprerna1407@gmail.com`</span>
            <span>Dashboard port: `3001`</span>
          </div>
          <code>{streamId || "No stream active"}</code>
          {error ? <p className="error-text">{error}</p> : null}
        </div>
      </div>

      <VideoPanel
        streamId={streamId}
        streamType={streamType}
        sourceUrl={activeSourceUrl}
        detections={detections}
        telemetry={telemetry}
        muteSegments={muteSegments}
        streamStartedAt={streamStartedAt}
      />
      <StatsPanel telemetry={telemetry} detections={detections} metrics={metrics} />

      <section className="detections-panel">
        <h2>Latest Detections</h2>
        <div className="detection-list">
          {detections.length === 0 ? <p>No detections yet.</p> : null}
          {detections.map((item) => (
            <article key={item.id} className="detection-item">
              <strong>{item.label}</strong>
              <span>{(item.confidence * 100).toFixed(1)}%</span>
              <span>{item.source}</span>
            </article>
          ))}
        </div>
      </section>

      <section className="detections-panel admin-panel">
        <div className="admin-header">
          <div>
            <h2>Profanity Admin</h2>
            <p className="admin-subtext">Loaded terms in database: {profanityTotal}</p>
          </div>
          <label className="upload-button">
            {adminLoading ? "Uploading..." : "Upload CSV"}
            <input type="file" accept=".csv" onChange={handleProfanityUpload} disabled={adminLoading} />
          </label>
        </div>
        <div className="admin-controls">
          <input
            value={profanitySearch}
            onChange={(event) => setProfanitySearch(event.target.value)}
            placeholder="Search abusive word or phrase"
          />
          <select value={profanityLanguage} onChange={(event) => setProfanityLanguage(event.target.value)}>
            <option value="">All languages</option>
            <option value="en">English / Romanized</option>
            <option value="hi">Hindi / Devanagari</option>
          </select>
        </div>
        {adminMessage ? <p className="admin-message">{adminMessage}</p> : null}
        <div className="term-grid">
          {profanityTerms.map((item) => (
            <article key={item.id} className="term-item">
              <strong>{item.term}</strong>
              <span>{item.language}</span>
              <span>{item.source}</span>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
