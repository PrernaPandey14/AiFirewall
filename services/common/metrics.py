from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response


PIPELINE_FRAMES = Counter("pipeline_frames_total", "Frames handled", ["service", "stage"])
PIPELINE_LATENCY = Histogram("pipeline_latency_ms", "Stage latency in ms", ["service", "stage"])
ACTIVE_STREAMS = Gauge("active_streams", "Number of active streams", ["service"])
ALERTS_SENT = Counter("alerts_sent_total", "Number of alerts raised", ["service", "category"])


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
