"""3-Gate minimal visual trigger, in-memory frame grab, and RapidOCR pipeline.

Strict Architectural Rules:
- Transcript-First, Vision-Last: Only trigger frames on explicit deictic cues
  or >= 6.0s mid-video silence gaps with a 15-second cooldown.
- Zero Disk Bloat: Resolve direct stream URL via yt-dlp, pipe single JPEG
  frames into RAM via `ffmpeg ... pipe:1`, run RapidOCR directly on bytes,
  and discard image bytes immediately.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from rapidocr_onnxruntime import RapidOCR

from backend.services.transcript import resolve_ffmpeg_path

logger = logging.getLogger(__name__)

DEICTIC_CUES: tuple[str, ...] = (
    "look at",
    "on the screen",
    "as you can see",
    "this chart",
    "this graph",
    "this diagram",
    "this code",
    "this command",
    "right here",
    "notice how",
    "let me show",
    "on this slide",
)

SILENCE_GAP_SECONDS = 6.0
TRIGGER_COOLDOWN_SECONDS = 15.0
FRAME_OFFSET_SECONDS = 1.5
MIN_OCR_CHARS = 6  # Strictly > 5 characters

_ocr_lock = threading.Lock()
_ocr_engine: RapidOCR | None = None

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Gate 2 patterns indicating concrete information is already spoken aloud.
_METRIC_WITH_UNIT_RE = re.compile(
    r"(?:\$|€|£)\s*\d+(?:[.,]\d+)?|"
    r"\b\d+(?:[.,]\d+)?\s*(?:%|percent|percentage|ms|sec|secs|seconds|minutes|"
    r"hours|mb|gb|tb|kb|hz|khz|mhz|ghz|fps|px|em|rem|x|times|billion|million|thousand)\b",
    re.IGNORECASE,
)
_QUANTITATIVE_VALUE_RE = re.compile(
    r"\b(?:is|was|are|were|equals?|from|to|at|around|about|over|under|by)\s+\d+(?:[.,]\d+)?\b",
    re.IGNORECASE,
)
_DISTINCT_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_CLI_COMMAND_RE = re.compile(
    r"\b(?:"
    r"(?:pip|pip3)\s+(?:install|uninstall|freeze|list|show)\b|"
    r"(?:npm|yarn|pnpm)\s+(?:install|i|add|run|exec|build|test|start|dev|create)\b|"
    r"npx\s+[a-z0-9_@./-]+|"
    r"uv\s+(?:pip|run|add|sync|venv|init)\b|"
    r"docker(?:\s+compose)?\s+(?:run|build|up|down|exec|pull|push|ps|logs)\b|"
    r"kubectl\s+(?:get|apply|delete|describe|logs|exec)\b|"
    r"git\s+(?:clone|init|add|commit|push|pull|checkout|switch|merge|rebase|status|diff)\b|"
    r"(?:curl|wget|uvicorn|pytest)\s+[^\s]+|"
    r"python3?\s+(?:-m\s+[a-z0-9_.]+|\S+\.py\b)"
    r")",
    re.IGNORECASE,
)
_CODE_SYNTAX_RE = re.compile(
    r"`[^`]+`|"
    r"(?:\s|^)--[a-z0-9-]+|"
    r"https?://\S+|"
    r"\b[a-zA-Z0-9_-]+\.(?:py|ts|tsx|js|jsx|json|yml|yaml|toml|sh|env|txt|csv)\b|"
    r"\b[a-z_][a-z0-9_]*\([^)]*\)",
    re.IGNORECASE,
)


def get_ocr_engine() -> RapidOCR:
    """Return a lazily initialized, thread-safe RapidOCR singleton."""
    global _ocr_engine
    if _ocr_engine is None:
        with _ocr_lock:
            if _ocr_engine is None:
                _ocr_engine = RapidOCR()
    return _ocr_engine


def format_timestamp_mm_ss(seconds: float) -> str:
    """Format seconds as MM:SS (zero-padded minutes and seconds)."""
    total_secs = max(0, int(round(seconds)))
    minutes, secs = divmod(total_secs, 60)
    return f"{minutes:02d}:{secs:02d}"


def has_deictic_cue(text: str) -> str | None:
    """Gate 1a: Return the matched deictic cue if present (case-insensitive)."""
    lowered = text.lower()
    for cue in DEICTIC_CUES:
        if cue in lowered:
            return cue
    return None


def _get_surrounding_window_text(segments: list[dict[str, Any]], index: int) -> str:
    """Extract a 3-sentence/3-segment surrounding window centered on segment `index`."""
    start_idx = max(0, index - 1)
    end_idx = min(len(segments), index + 2)
    window_texts = [str(seg.get("text", "")).strip() for seg in segments[start_idx:end_idx]]
    joined = " ".join(t for t in window_texts if t)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(joined) if s.strip()]
    if len(sentences) <= 3:
        return joined

    target_text = str(segments[index].get("text", "")).strip()
    center = len(sentences) // 2
    for idx, sentence in enumerate(sentences):
        if target_text and (target_text in sentence or sentence in target_text):
            center = idx
            break
    win_start = max(0, center - 1)
    win_end = min(len(sentences), win_start + 3)
    win_start = max(0, win_end - 3)
    return " ".join(sentences[win_start:win_end])


def is_context_self_contained(segments: list[dict[str, Any]], index: int) -> bool:
    """Gate 2: Return True if the surrounding 3-sentence window already states metrics/numbers/commands."""
    window_text = _get_surrounding_window_text(segments, index)
    if not window_text:
        return False

    if _METRIC_WITH_UNIT_RE.search(window_text):
        return True
    if _CLI_COMMAND_RE.search(window_text):
        return True
    if _CODE_SYNTAX_RE.search(window_text):
        return True
    if _QUANTITATIVE_VALUE_RE.search(window_text) and len(_DISTINCT_NUMBER_RE.findall(window_text)) >= 2:
        return True
    return False


def resolve_video_stream_url(youtube_url: str) -> str:
    """Resolve a direct <=720p video stream URL via yt-dlp without downloading the video."""
    node_bin = shutil.which("node")
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-g",
        "-f",
        "best[height<=720]/bestvideo[height<=720]/best",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        *(["--js-runtimes", f"node:{node_bin}"] if node_bin else []),
        youtube_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            f"yt-dlp failed to resolve video stream URL: {(proc.stderr or proc.stdout).strip()[-400:]}"
        )
    return proc.stdout.strip().splitlines()[0]


def grab_frame_in_memory(
    media_source: str,
    timestamp_seconds: float,
    ffmpeg_bin: str | None = None,
    timeout: int = 20,
) -> bytes:
    """Gate 3a: Extract a single JPEG frame directly into RAM via ffmpeg pipe:1."""
    ffmpeg_exec = ffmpeg_bin or resolve_ffmpeg_path()
    seek_time = max(0.0, float(timestamp_seconds))
    cmd = [
        ffmpeg_exec,
        "-loglevel",
        "error",
        "-ss",
        f"{seek_time:.3f}",
        "-i",
        media_source,
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
    if proc.returncode != 0 or not proc.stdout:
        stderr_text = proc.stderr.decode(errors="replace")[-300:] if proc.stderr else ""
        raise RuntimeError(f"ffmpeg failed to grab frame at {seek_time:.2f}s: {stderr_text}")
    return proc.stdout


def run_ocr_on_bytes(
    image_bytes: bytes,
    ocr_engine: Any | None = None,
    min_confidence: float = 0.45,
) -> str:
    """Gate 3b: Run RapidOCR directly on raw JPEG bytes in memory and discard bytes."""
    if not image_bytes:
        return ""
    engine = ocr_engine or get_ocr_engine()
    try:
        result, _ = engine(image_bytes)
    finally:
        del image_bytes

    if not result:
        return ""

    lines: list[str] = []
    for entry in result:
        if len(entry) < 2:
            continue
        text = " ".join(str(entry[1]).split()).strip()
        confidence = float(entry[2]) if len(entry) >= 3 else 1.0
        if text and confidence >= min_confidence and (not lines or lines[-1] != text):
            lines.append(text)

    return " | ".join(lines).strip()


def enrich_transcript_with_vision(
    segments: list[dict[str, float | str]],
    youtube_url: str | None = None,
    local_file_path: str | Path | None = None,
    ocr_engine: Any | None = None,
    ffmpeg_bin: str | None = None,
    cooldown_seconds: float = TRIGGER_COOLDOWN_SECONDS,
    silence_gap_seconds: float = SILENCE_GAP_SECONDS,
) -> list[dict[str, float | str]]:
    """Run the 3-Gate visual OCR filter over transcript segments and inject OCR annotations.

    Returns a new transcript list in the standard [{start, duration, text}] schema,
    with `[Screen OCR at MM:SS: <extracted_text>]` entries inserted immediately
    after segments that pass all 3 gates.
    """
    if not segments:
        return []

    if local_file_path is None and not youtube_url:
        raise ValueError("Either youtube_url or local_file_path must be provided for vision extraction.")

    cached_media_source: str | None = str(local_file_path) if local_file_path is not None else None
    resolved_ffmpeg: str | None = ffmpeg_bin
    last_trigger_time: float | None = None
    enriched: list[dict[str, float | str]] = []

    for idx, seg in enumerate(segments):
        enriched.append(dict(seg))

        seg_start = float(seg["start"])
        seg_duration = float(seg.get("duration", 0.0))
        seg_end = seg_start + seg_duration
        seg_text = str(seg.get("text", ""))

        # Gate 1: Trigger detection (deictic cue OR >= 6.0s mid-video silence gap)
        cue = has_deictic_cue(seg_text)
        has_silence_gap = (
            idx + 1 < len(segments)
            and (float(segments[idx + 1]["start"]) - seg_end) >= silence_gap_seconds
        )

        if cue is None and not has_silence_gap:
            continue

        trigger_base_time = seg_start if cue is not None else seg_end
        if last_trigger_time is not None and (trigger_base_time - last_trigger_time) < cooldown_seconds:
            continue

        # Gate 2: Context incompleteness check (skip if self-contained)
        if is_context_self_contained(segments, idx):
            logger.debug("Gate 2 skipped self-contained segment at %.2fs", trigger_base_time)
            continue

        # Passed Gate 1 + Gate 2 -> enforce cooldown and execute Gate 3
        last_trigger_time = trigger_base_time
        capture_timestamp = trigger_base_time + FRAME_OFFSET_SECONDS

        try:
            if cached_media_source is None and youtube_url is not None:
                cached_media_source = resolve_video_stream_url(youtube_url)
            if resolved_ffmpeg is None:
                resolved_ffmpeg = resolve_ffmpeg_path()

            frame_bytes = grab_frame_in_memory(
                cached_media_source,  # type: ignore[arg-type]
                capture_timestamp,
                ffmpeg_bin=resolved_ffmpeg,
            )
            extracted_text = run_ocr_on_bytes(frame_bytes, ocr_engine=ocr_engine)
            del frame_bytes
        except Exception as exc:
            logger.warning("Gate 3 frame/OCR failed at %.2fs: %s", capture_timestamp, exc, exc_info=True)
            continue

        if len(extracted_text) >= MIN_OCR_CHARS:
            mm_ss = format_timestamp_mm_ss(capture_timestamp)
            enriched.append(
                {
                    "start": round(capture_timestamp, 3),
                    "duration": 0.0,
                    "text": f"[Screen OCR at {mm_ss}: {extracted_text}]",
                }
            )

    return enriched
