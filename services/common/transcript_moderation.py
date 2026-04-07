from services.common.profanity import detect_abusive_terms, normalize_text


ABUSIVE_AUDIO_KEYWORDS = ("abuse", "abusive", "harass", "threat", "curse")


def merge_mute_windows(windows: list[dict]) -> list[dict]:
    if not windows:
        return []
    ordered = sorted(windows, key=lambda item: (item["start"], item["end"]))
    merged = [ordered[0]]
    for item in ordered[1:]:
        current = merged[-1]
        if item["start"] <= current["end"] + 0.05:
            current["end"] = max(current["end"], item["end"])
            current["matches"] = sorted(set(current.get("matches", [])) | set(item.get("matches", [])))
            if not current.get("text"):
                current["text"] = item.get("text", "")
            current["reason"] = item.get("reason", current.get("reason", "timed-transcript-word"))
        else:
            merged.append(item)
    return merged


def token_level_mute_windows(text: str, start: float, end: float, matches: list[str]) -> list[dict]:
    normalized_text = normalize_text(text)
    tokens = normalized_text.split()
    duration = max(0.0, end - start)
    if not tokens or duration <= 0:
        return []

    per_token = duration / max(len(tokens), 1)
    windows: list[dict] = []
    for match in matches:
        match_tokens = normalize_text(match).split()
        if not match_tokens:
            continue
        found = False
        for index in range(0, len(tokens) - len(match_tokens) + 1):
            if tokens[index : index + len(match_tokens)] == match_tokens:
                word_start = max(start, start + index * per_token - 0.04)
                word_end = min(end, start + (index + len(match_tokens)) * per_token + 0.04)
                windows.append(
                    {
                        "start": round(word_start, 3),
                        "end": round(word_end, 3),
                        "reason": "timed-transcript-word",
                        "matches": [match],
                        "text": normalized_text[:160],
                    }
                )
                found = True
        if not found:
            compact_text = normalized_text.replace(" ", "")
            compact_match = normalize_text(match).replace(" ", "")
            if compact_match and compact_match in compact_text:
                approx_index = compact_text.index(compact_match)
                ratio_start = approx_index / max(len(compact_text), 1)
                ratio_end = (approx_index + len(compact_match)) / max(len(compact_text), 1)
                word_start = max(start, start + duration * ratio_start - 0.04)
                word_end = min(end, start + duration * ratio_end + 0.04)
                windows.append(
                    {
                        "start": round(word_start, 3),
                        "end": round(word_end, 3),
                        "reason": "timed-transcript-word",
                        "matches": [match],
                        "text": normalized_text[:160],
                    }
                )
    return windows


def abusive_mute_segments(segments: list[dict]) -> list[dict]:
    mute_segments: list[dict] = []
    for segment in segments:
        raw_text = str(segment.get("text", ""))
        text = raw_text.lower()
        start = float(segment.get("start", 0.0) or 0.0)
        end = float(segment.get("end", 0.0) or 0.0)
        matches = detect_abusive_terms(text)
        if matches:
            precise_windows = token_level_mute_windows(raw_text, start, end, matches)
            if precise_windows:
                mute_segments.extend(precise_windows)
                continue
        if not matches and not any(keyword in text for keyword in ABUSIVE_AUDIO_KEYWORDS):
            continue
        mute_segments.append(
            {
                "start": start,
                "end": end,
                "reason": "timed-transcript",
                "matches": matches or ["abusive_audio"],
                "text": text[:160],
            }
        )
    return merge_mute_windows(mute_segments)
