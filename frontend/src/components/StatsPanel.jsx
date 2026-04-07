export default function StatsPanel({ telemetry, detections, metrics }) {
  return (
    <div className="stats-grid">
      <div className="stat-card">
        <span>Pipeline Latency</span>
        <strong>{telemetry?.latency_ms ?? metrics?.pipeline_latency_ms?.reconstruction ?? "--"} ms</strong>
      </div>
      <div className="stat-card">
        <span>Detections</span>
        <strong>{telemetry?.detections_count ?? detections.length}</strong>
      </div>
      <div className="stat-card">
        <span>Total Streams</span>
        <strong>{metrics?.streams_total ?? 0}</strong>
      </div>
      <div className="stat-card">
        <span>Audio Guard</span>
        <strong>{telemetry?.muted_audio ? "Muted" : "Active"}</strong>
      </div>
    </div>
  );
}
