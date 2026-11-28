"""Text-only structured summarization via Google Gemini 3.8 Flash."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from backend.models import VideoSummary

load_dotenv(override=True)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = ("gemini-3.6-flash", "gemini-3.1-flash-lite")

_SYSTEM_INSTRUCTION = (
    "You are an expert technical video analyst. You will receive a timestamped "
    "transcript that may include inline `[Screen OCR at MM:SS: ...]` visual notes "
    "extracted from key video frames. Synthesize both spoken context and screen OCR "
    "into a crisp, accurate, structured JSON summary. "
    "For `chapters`, use accurate `timestamp_seconds` (integer) and matching "
    "`formatted_time` (`MM:SS` or `HH:MM:SS`) derived directly from the transcript timestamps. "
    "For `extracted_code_or_commands`, extract clean, usable code snippets or CLI commands "
    "if present in speech or `[Screen OCR ...]` lines; otherwise return an empty list or null."
)

_TIMESTAMP_LINE_RE = re.compile(
    r"^\s*(?:\[(\d{1,2}:)?(\d{1,2}):(\d{2})\]|(\d{1,2}:)?(\d{1,2}):(\d{2}))\s*(.+)$"
)


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS."""
    total_secs = max(0, int(round(seconds)))
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_transcript_for_llm(segments: list[dict[str, float | str]]) -> str:
    """Format normalized + OCR-enriched transcript segments with [MM:SS] timestamps."""
    lines: list[str] = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        if text.startswith("[Screen OCR at "):
            lines.append(text)
        else:
            ts = format_timestamp(float(seg.get("start", 0.0)))
            lines.append(f"[{ts}] {text}")
    return "\n".join(lines)


def parse_raw_transcript(raw_text: str) -> list[dict[str, float | str]]:
    """Parse a pasted raw transcript (with or without timestamps) into standard segments."""
    segments: list[dict[str, float | str]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _TIMESTAMP_LINE_RE.match(line)
        if match:
            h1, m1, s1, h2, m2, s2, body = match.groups()
            hours = int((h1 or h2 or "0").rstrip(":"))
            minutes = int(m1 or m2 or "0")
            secs = int(s1 or s2 or "0")
            start_sec = float(hours * 3600 + minutes * 60 + secs)
            segments.append({"start": start_sec, "duration": 0.0, "text": body.strip()})
        else:
            last_start = float(segments[-1]["start"]) + 5.0 if segments else 0.0
            segments.append({"start": last_start, "duration": 5.0, "text": line})
    return segments


def _coerce_video_summary(response: Any) -> VideoSummary:
    """Extract and validate VideoSummary from google-genai GenerateContentResponse."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, VideoSummary):
        summary = parsed
    elif isinstance(parsed, dict):
        summary = VideoSummary.model_validate(parsed)
    else:
        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise RuntimeError("Gemini returned an empty response payload.")
        summary = VideoSummary.model_validate_json(raw_text)

    # Ensure formatted_time stays aligned with timestamp_seconds
    for chapter in summary.chapters:
        if not chapter.formatted_time:
            chapter.formatted_time = format_timestamp(chapter.timestamp_seconds)
    return summary


def summarize_transcript(
    segments: list[dict[str, float | str]],
    genai_client: genai.Client | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> VideoSummary:
    """Summarize a timestamped (+ OCR-enriched) transcript using Gemini 3.8 Flash."""
    if not segments:
        raise ValueError("Cannot summarize an empty transcript.")

    formatted_transcript = format_transcript_for_llm(segments)
    if not formatted_transcript:
        raise ValueError("Transcript contains no non-empty text to summarize.")

    if genai_client is None:
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is required for summarization.")
        genai_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=25000,
                retry_options=types.HttpRetryOptions(attempts=2),
            ),
        )

    prompt = (
        "Analyze the following timestamped video transcript (including any inline "
        "`[Screen OCR at MM:SS: ...]` annotations) and produce the structured summary.\n\n"
        f"{formatted_transcript}"
    )
    config = types.GenerateContentConfig(
        system_instruction=_SYSTEM_INSTRUCTION,
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=VideoSummary,
    )

    candidate_models = [model]
    if model == DEFAULT_GEMINI_MODEL:
        candidate_models.extend(m for m in FALLBACK_GEMINI_MODELS if m != model)

    last_exc: Exception | None = None
    for idx, candidate_model in enumerate(candidate_models):
        try:
            response = genai_client.models.generate_content(
                model=candidate_model,
                contents=prompt,
                config=config,
            )
            return _coerce_video_summary(response)
        except errors.ServerError as exc:
            last_exc = exc
            if idx + 1 < len(candidate_models):
                logger.warning(
                    "Gemini model %s returned ServerError (%s); falling back to %s.",
                    candidate_model,
                    exc,
                    candidate_models[idx + 1],
                )
                continue
            logger.exception("Gemini API generate_content failed for all candidate models.")
            raise
        except Exception:
            logger.exception("Gemini API generate_content failed for model=%s.", candidate_model)
            raise

    assert last_exc is not None
    raise last_exc
