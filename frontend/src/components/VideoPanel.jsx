import { useEffect, useMemo, useRef, useState } from "react";
import { frameUrl } from "../api";

function extractYoutubeId(url) {
  try {
    const parsed = new URL(url);
    if (parsed.hostname === "youtu.be") {
      return parsed.pathname.slice(1) || null;
    }
    if (parsed.hostname.includes("youtube.com")) {
      if (parsed.pathname === "/watch") {
        return parsed.searchParams.get("v");
      }
      const parts = parsed.pathname.split("/").filter(Boolean);
      const markerIndex = parts.findIndex((part) => ["embed", "shorts", "live", "v"].includes(part));
      if (markerIndex >= 0 && parts[markerIndex + 1]) {
        return parts[markerIndex + 1];
      }
    }
  } catch {
    return null;
  }
  return null;
}

function getPreviewSpec(sourceUrl) {
  if (!sourceUrl || sourceUrl.startsWith("synthetic://")) {
    return { kind: "processed" };
  }

  const youtubeId = extractYoutubeId(sourceUrl);
  if (youtubeId) {
    return {
      kind: "youtube",
      src: `https://www.youtube.com/embed/${youtubeId}?autoplay=1&mute=0&controls=1&playsinline=1&rel=0`
    };
  }

  const lower = sourceUrl.toLowerCase();
  const directVideoPattern = /\.(mp4|webm|ogg|mov|m4v)(\?|#|$)/;
  const directStreamPattern = /\.(m3u8)(\?|#|$)/;

  if (directVideoPattern.test(lower) || directStreamPattern.test(lower)) {
    return { kind: "video", src: sourceUrl };
  }

  if (lower.startsWith("http://") || lower.startsWith("https://")) {
    return { kind: "iframe", src: sourceUrl };
  }

  return { kind: "processed" };
}

function normalizeMuteSegments(muteSegments) {
  const normalized = (muteSegments || [])
    .map((segment) => ({
      start: Number(segment.start ?? 0),
      end: Number(segment.end ?? 0),
      reason: segment.reason || "flagged-audio",
      matches: Array.isArray(segment.matches) ? segment.matches : [],
      text: segment.text || ""
    }))
    .filter((segment) => Number.isFinite(segment.start) && Number.isFinite(segment.end) && segment.end >= segment.start);

  const wordLevelSegments = normalized.filter((segment) => segment.reason === "timed-transcript-word");
  if (wordLevelSegments.length > 0) {
    return wordLevelSegments;
  }

  const transcriptSegments = normalized.filter((segment) => segment.reason === "timed-transcript");
  if (transcriptSegments.length > 0) {
    return transcriptSegments;
  }

  return normalized;
}

function currentMuteSegment(muteSegments, playbackSeconds) {
  if (!Number.isFinite(playbackSeconds)) {
    return null;
  }
  return muteSegments.find((segment) => playbackSeconds >= segment.start && playbackSeconds <= segment.end) || null;
}

function shouldMuteAudio(telemetry, detections, muteSegment, hasTimedMuteSegments) {
  if (muteSegment) {
    return true;
  }
  if (hasTimedMuteSegments) {
    return false;
  }
  if (telemetry?.muted_audio && !hasTimedMuteSegments) {
    return true;
  }
  return detections.some((item) => item.muted_audio && !hasTimedMuteSegments);
}

function buildYoutubeEmbedUrl(videoId, muted) {
  const muteParam = muted ? 1 : 0;
  return `https://www.youtube.com/embed/${videoId}?autoplay=1&mute=${muteParam}&controls=1&playsinline=1&rel=0&enablejsapi=1`;
}

export default function VideoPanel({ streamId, streamType, sourceUrl, detections, telemetry, muteSegments, streamStartedAt }) {
  const shellRef = useRef(null);
  const overlayRef = useRef(null);
  const mediaRef = useRef(null);
  const [imageSrc, setImageSrc] = useState("");
  const [playbackSeconds, setPlaybackSeconds] = useState(0);
  const preview = useMemo(() => getPreviewSpec(sourceUrl), [sourceUrl]);
  const normalizedMuteSegments = useMemo(() => normalizeMuteSegments(muteSegments), [muteSegments]);
  const hasTimedMuteSegments = normalizedMuteSegments.length > 0;
  const activeMuteSegment = useMemo(
    () => currentMuteSegment(normalizedMuteSegments, playbackSeconds),
    [normalizedMuteSegments, playbackSeconds]
  );
  const audioMuted = useMemo(
    () => shouldMuteAudio(telemetry, detections, activeMuteSegment, hasTimedMuteSegments),
    [activeMuteSegment, detections, hasTimedMuteSegments, telemetry]
  );
  const youtubeId = useMemo(() => extractYoutubeId(sourceUrl), [sourceUrl]);
  const useLiveSourcePlayer = Boolean(streamId && preview.kind !== "processed");
  const showAudioNotice = Boolean(streamId && streamType === "sanitized" && useLiveSourcePlayer);
  const flaggedLabels = useMemo(
    () =>
      detections
        .map((item) => item.label)
        .filter((label, index, array) => array.indexOf(label) === index)
        .slice(0, 3),
    [detections]
  );

  useEffect(() => {
    if (!streamId) {
      setPlaybackSeconds(0);
      return undefined;
    }
    const timer = window.setInterval(() => {
      if (preview.kind === "video" && mediaRef.current?.tagName === "VIDEO") {
        setPlaybackSeconds(mediaRef.current.currentTime || 0);
        return;
      }
      if (streamStartedAt) {
        setPlaybackSeconds((Date.now() - streamStartedAt) / 1000);
      }
    }, 250);
    return () => window.clearInterval(timer);
  }, [preview.kind, streamId, streamStartedAt, streamType]);

  useEffect(() => {
    if (!streamId || (preview.kind !== "processed" && streamType !== "sanitized")) {
      setImageSrc("");
      return undefined;
    }
    if (!streamId || preview.kind !== "processed") {
      setImageSrc("");
      return undefined;
    }
    const timer = window.setInterval(() => {
      setImageSrc(`${frameUrl(streamId, streamType)}&t=${Date.now()}`);
    }, 66);
    setImageSrc(`${frameUrl(streamId, streamType)}&t=${Date.now()}`);
    return () => window.clearInterval(timer);
  }, [preview.kind, streamId, streamType]);

  useEffect(() => {
    const canvas = overlayRef.current;
    const shell = shellRef.current;
    if (!canvas || !shell) {
      return;
    }
    const ctx = canvas.getContext("2d");
    const width = shell.clientWidth || 640;
    const height = shell.clientHeight || 360;
    canvas.width = width;
    canvas.height = height;
    ctx.clearRect(0, 0, width, height);
    detections.forEach((item, index) => {
      if (!item.box) {
        return;
      }
      const scaleX = width / 1280;
      const scaleY = height / 720;
      ctx.strokeStyle = index % 2 === 0 ? "#ffd166" : "#ff6b6b";
      ctx.lineWidth = 3;
      ctx.strokeRect(item.box.x1 * scaleX, item.box.y1 * scaleY, (item.box.x2 - item.box.x1) * scaleX, (item.box.y2 - item.box.y1) * scaleY);
      ctx.fillStyle = "rgba(11, 16, 32, 0.82)";
      ctx.fillRect(item.box.x1 * scaleX, item.box.y1 * scaleY - 26, 170, 24);
      ctx.fillStyle = "#f5f7ff";
      ctx.font = "12px IBM Plex Mono";
      ctx.fillText(`${item.label} ${(item.confidence * 100).toFixed(1)}%`, item.box.x1 * scaleX + 8, item.box.y1 * scaleY - 10);
    });
  }, [detections, imageSrc, preview.kind]);

  useEffect(() => {
    const media = mediaRef.current;
    if (!media || media.tagName !== "VIDEO") {
      return;
    }
    media.muted = streamType === "sanitized" ? audioMuted : false;
    if (!media.muted && media.paused) {
      media.play().catch(() => {});
    }
  }, [audioMuted, streamType]);

  useEffect(() => {
    if (!mediaRef.current || mediaRef.current.tagName !== "IFRAME" || !youtubeId) {
      return;
    }
    const command = streamType === "sanitized" && audioMuted ? "mute" : "unMute";
    mediaRef.current.contentWindow?.postMessage(
      JSON.stringify({
        event: "command",
        func: command,
        args: []
      }),
      "*"
    );
  }, [audioMuted, streamType, youtubeId]);

  return (
    <div ref={shellRef} className="video-shell">
      {useLiveSourcePlayer && preview.kind === "youtube" ? (
        <iframe
          ref={mediaRef}
          src={buildYoutubeEmbedUrl(youtubeId, false)}
          title={streamType === "sanitized" ? "Sanitized YouTube stream" : "Original YouTube stream"}
          className="video-element"
          allow="autoplay; encrypted-media; picture-in-picture"
          allowFullScreen
        />
      ) : null}

      {useLiveSourcePlayer && preview.kind === "video" ? (
        <video
          ref={mediaRef}
          key={`${preview.src}-${streamType}`}
          src={preview.src}
          className="video-element"
          controls
          autoPlay
          muted={streamType === "sanitized" ? audioMuted : false}
          playsInline
        />
      ) : null}

      {useLiveSourcePlayer && preview.kind === "iframe" ? (
        <iframe
          ref={mediaRef}
          src={preview.src}
          title={streamType === "sanitized" ? "Sanitized source page" : "Original source page"}
          className="video-element"
          allow="autoplay; encrypted-media; picture-in-picture"
          referrerPolicy="strict-origin-when-cross-origin"
        />
      ) : null}

      {streamId && preview.kind === "processed" && imageSrc ? (
        <img src={imageSrc} alt={`${streamType} stream`} className="video-element" />
      ) : null}

      {!streamId ? <div className="video-message">Start a stream to begin playback.</div> : null}
      {streamId && preview.kind === "iframe" ? <div className="video-note">If this site blocks embedding, switch to a direct video URL or YouTube link.</div> : null}
      {showAudioNotice ? (
        <div className="video-note video-note-audio">
          {audioMuted
            ? `Audio muted for flagged segment${activeMuteSegment?.matches?.length ? `: ${activeMuteSegment.matches.join(", ")}` : "."}`
            : "Audio restored for current segment."}
        </div>
      ) : null}
      {streamId && flaggedLabels.length > 0 ? (
        <div className="video-alert">
          Active flags: {flaggedLabels.join(", ")}
        </div>
      ) : null}
      <canvas ref={overlayRef} className="video-overlay" />
      <div className="video-badge">{streamType === "sanitized" ? "Sanitized stream" : "Original stream"}</div>
    </div>
  );
}
