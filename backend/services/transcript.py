"""Two-tier transcript engine for YouTube URLs and local audio/video files.

Tier 1 (Fast Path): Fetch existing manual or auto-generated YouTube captions
via `youtube-transcript-api`.
Tier 2 (Fallback Path): Extract low-bitrate mono MP3 audio (16kHz, 1ch, 32kbps)
via `yt-dlp` + `ffmpeg` into a temporary file, transcribe with Groq
`whisper-large-v3` (`verbose_json`), split into 20-minute chunks if > 24 MB,
and always delete temporary audio files in a `finally:` block.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from groq import Groq
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)

load_dotenv()

logger = logging.getLogger(__name__)

MAX_GROQ_BYTES = 24 * 1024 * 1024  # 24 MB safety threshold under Groq's 25 MB limit
CHUNK_DURATION_SECONDS = 20 * 60  # 20 minutes per chunk
DEFAULT_LANGUAGES = ("en", "en-US", "en-GB", "en-CA", "en-AU")

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_FFMPEG_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def resolve_ffmpeg_path() -> str:
    """Locate the `ffmpeg` binary from FFMPEG_PATH, PATH, or common Windows paths."""
    env_path = os.getenv("FFMPEG_PATH")
    if env_path:
        resolved = shutil.which(env_path) or (env_path if Path(env_path).is_file() else None)
        if resolved:
            return resolved

    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path

    if os.name == "nt":
        common_windows_paths = [
            Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
            Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
            Path(r"C:\Program Files\CST Studio Suite 2026\Library\Misc\FFmpeg\ffmpeg.exe"),
        ]
        for candidate in common_windows_paths:
            if candidate.is_file():
                return str(candidate)

    raise RuntimeError(
        "ffmpeg binary not found. Install ffmpeg on PATH or set FFMPEG_PATH."
    )


def _resolve_ffprobe_path(ffmpeg_bin: str) -> str | None:
    """Locate `ffprobe` near `ffmpeg_bin` or on PATH."""
    ffmpeg_path = Path(ffmpeg_bin)
    sibling_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    sibling = ffmpeg_path.with_name(sibling_name)
    if sibling.is_file():
        return str(sibling)
    return shutil.which("ffprobe")


def extract_video_id(youtube_url: str) -> str:
    """Extract and validate an 11-character YouTube video ID from a URL or ID."""
    candidate = youtube_url.strip()
    if not candidate:
        raise ValueError("YouTube URL cannot be empty.")

    if _VIDEO_ID_RE.match(candidate):
        return candidate

    parsed = urlparse(candidate)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    video_id: str | None = None
    if host == "youtu.be":
        parts = [p for p in parsed.path.split("/") if p]
        if parts:
            video_id = parts[0]
    elif host in {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in {"embed", "shorts", "live", "v"}:
                video_id = parts[1]

    if video_id and _VIDEO_ID_RE.match(video_id):
        return video_id

    raise ValueError(f"Could not extract a valid 11-character YouTube video ID from: {youtube_url}")


def _clean_text(text: str) -> str:
    """Normalize caption or transcript whitespace."""
    return " ".join(text.replace("\n", " ").split()).strip()


def normalize_segments(raw_segments: list[Any]) -> list[dict[str, float | str]]:
    """Normalize caption snippets or Groq segments into [{start, duration, text}]."""
    normalized: list[dict[str, float | str]] = []
    for item in raw_segments:
        if isinstance(item, dict):
            start = float(item.get("start", 0.0))
            if "duration" in item and item["duration"] is not None:
                duration = max(0.0, float(item["duration"]))
            elif "end" in item and item["end"] is not None:
                duration = max(0.0, float(item["end"]) - start)
            else:
                duration = 0.0
            text = _clean_text(str(item.get("text", "")))
        else:
            start = float(getattr(item, "start", 0.0))
            raw_duration = getattr(item, "duration", None)
            raw_end = getattr(item, "end", None)
            if raw_duration is not None:
                duration = max(0.0, float(raw_duration))
            elif raw_end is not None:
                duration = max(0.0, float(raw_end) - start)
            else:
                duration = 0.0
            text = _clean_text(str(getattr(item, "text", "")))

        if text:
            normalized.append(
                {
                    "start": round(start, 3),
                    "duration": round(duration, 3),
                    "text": text,
                }
            )
    return normalized


def fetch_youtube_captions(
    video_id: str,
    languages: tuple[str, ...] = DEFAULT_LANGUAGES,
) -> list[dict[str, float | str]]:
    """Tier 1: Fetch existing manual or auto-generated YouTube captions."""
    ytt_api = YouTubeTranscriptApi()
    try:
        fetched = ytt_api.fetch(video_id, languages=languages)
        return normalize_segments(list(fetched))
    except NoTranscriptFound:
        # Try any available caption language if preferred languages were absent.
        transcript_list = ytt_api.list(video_id)
        available = list(transcript_list)
        if not available:
            raise
        fetched = available[0].fetch()
        return normalize_segments(list(fetched))


def _get_temp_dir() -> Path:
    """Return /tmp on POSIX or the system temp directory on Windows."""
    if os.name != "nt":
        tmp_dir = Path("/tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir
    return Path(tempfile.gettempdir())


def _extract_audio_from_local_file(
    source_path: Path,
    output_mp3_path: Path,
    ffmpeg_bin: str,
) -> None:
    """Convert a local video or audio file into 16kHz mono 32kbps MP3."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Local media file not found: {source_path}")

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(source_path),
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        "32k",
        "-f",
        "mp3",
        str(output_mp3_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_mp3_path.is_file():
        raise RuntimeError(f"ffmpeg failed to extract audio from local file: {proc.stderr[-500:]}")


def _extract_audio_from_youtube(
    youtube_url: str,
    output_mp3_path: Path,
    ffmpeg_bin: str,
) -> None:
    """Stream bestaudio via yt-dlp directly into ffmpeg (never downloading .mp4)."""
    node_bin = shutil.which("node")
    ytdlp_cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-f",
        "bestaudio/best",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        *(["--js-runtimes", f"node:{node_bin}"] if node_bin else []),
        "-o",
        "-",
        youtube_url,
    ]
    ffmpeg_cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        "pipe:0",
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        "32k",
        "-f",
        "mp3",
        str(output_mp3_path),
    ]

    ytdlp_proc = subprocess.Popen(
        ytdlp_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        ffmpeg_proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=ytdlp_proc.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        # Allow ytdlp_proc to receive SIGPIPE if ffmpeg exits early.
        if ytdlp_proc.stdout is not None:
            ytdlp_proc.stdout.close()

        _, ffmpeg_err = ffmpeg_proc.communicate()
        ytdlp_err = ytdlp_proc.stderr.read() if ytdlp_proc.stderr is not None else b""
        ytdlp_code = ytdlp_proc.wait()
    finally:
        if ytdlp_proc.poll() is None:
            ytdlp_proc.kill()
            ytdlp_proc.wait()

    if ffmpeg_proc.returncode != 0 or ytdlp_code != 0 or not output_mp3_path.is_file():
        err_msg = (
            f"yt-dlp exit={ytdlp_code} ({ytdlp_err.decode(errors='replace')[-300:]}); "
            f"ffmpeg exit={ffmpeg_proc.returncode} ({ffmpeg_err.decode(errors='replace')[-300:]})"
        )
        raise RuntimeError(f"Failed to extract YouTube audio stream: {err_msg}")


def _probe_audio_duration(audio_path: Path, ffmpeg_bin: str) -> float | None:
    """Return duration in seconds using ffprobe or ffmpeg stderr fallback."""
    ffprobe_bin = _resolve_ffprobe_path(ffmpeg_bin)
    if ffprobe_bin:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            try:
                return float(proc.stdout.strip())
            except ValueError:
                pass

    proc = subprocess.run(
        [ffmpeg_bin, "-i", str(audio_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    match = _FFMPEG_DURATION_RE.search(proc.stderr or "")
    if match:
        hours, mins, secs = match.groups()
        return int(hours) * 3600 + int(mins) * 60 + float(secs)
    return None


def _split_audio_chunks(
    mp3_path: Path,
    ffmpeg_bin: str,
    chunk_seconds: int = CHUNK_DURATION_SECONDS,
) -> list[tuple[Path, float]]:
    """Split an oversized MP3 into 20-minute chunks and return (chunk_path, offset_sec)."""
    chunk_pattern = mp3_path.with_name(f"{mp3_path.stem}_chunk_%03d.mp3")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(mp3_path),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-c",
        "copy",
        str(chunk_pattern),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to split audio into chunks: {proc.stderr[-500:]}")

    chunk_files = sorted(mp3_path.parent.glob(f"{mp3_path.stem}_chunk_*.mp3"))
    if not chunk_files:
        raise RuntimeError("ffmpeg chunking produced no output chunk files.")

    chunks_with_offsets: list[tuple[Path, float]] = []
    running_offset = 0.0
    for idx, chunk_file in enumerate(chunk_files):
        chunks_with_offsets.append((chunk_file, running_offset))
        probed_duration = _probe_audio_duration(chunk_file, ffmpeg_bin)
        running_offset += probed_duration if probed_duration is not None else float(chunk_seconds)
        if probed_duration is None and idx == 0:
            logger.warning("Could not probe exact chunk duration; using nominal %ss offset.", chunk_seconds)

    return chunks_with_offsets


def _transcribe_single_file_groq(
    client: Groq,
    audio_path: Path,
    time_offset: float = 0.0,
) -> list[dict[str, float | str]]:
    """Send one MP3 file to Groq whisper-large-v3 and normalize returned segments."""
    with audio_path.open("rb") as audio_file:
        response = client.audio.transcriptions.create(
            file=(audio_path.name, audio_file.read()),
            model="whisper-large-v3",
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )

    raw_segments = getattr(response, "segments", None)
    if raw_segments is None and isinstance(response, dict):
        raw_segments = response.get("segments", [])

    if not raw_segments:
        fallback_text = getattr(response, "text", "") if not isinstance(response, dict) else response.get("text", "")
        cleaned = _clean_text(str(fallback_text or ""))
        if not cleaned:
            return []
        return [{"start": round(time_offset, 3), "duration": 0.0, "text": cleaned}]

    normalized = normalize_segments(list(raw_segments))
    if time_offset:
        for seg in normalized:
            seg["start"] = round(float(seg["start"]) + time_offset, 3)
    return normalized


def transcribe_audio_with_groq(
    audio_path: Path,
    ffmpeg_bin: str,
    max_bytes: int = MAX_GROQ_BYTES,
    chunk_seconds: int = CHUNK_DURATION_SECONDS,
    groq_client: Groq | None = None,
) -> tuple[list[dict[str, float | str]], list[Path]]:
    """Transcribe an MP3 via Groq Whisper, chunking if > max_bytes.

    Returns (segments, created_chunk_paths) so callers can clean up chunks in `finally:`.
    """
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if groq_client is None:
        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable is required for Whisper fallback.")
        groq_client = Groq(api_key=api_key)

    created_chunks: list[Path] = []
    if audio_path.stat().st_size > max_bytes:
        chunks = _split_audio_chunks(audio_path, ffmpeg_bin=ffmpeg_bin, chunk_seconds=chunk_seconds)
        created_chunks = [chunk_path for chunk_path, _ in chunks]
        all_segments: list[dict[str, float | str]] = []
        for chunk_path, offset in chunks:
            all_segments.extend(_transcribe_single_file_groq(groq_client, chunk_path, time_offset=offset))
        return all_segments, created_chunks

    return _transcribe_single_file_groq(groq_client, audio_path, time_offset=0.0), created_chunks


def _fallback_transcribe(
    youtube_url: str | None = None,
    local_file_path: str | Path | None = None,
    max_bytes: int = MAX_GROQ_BYTES,
    chunk_seconds: int = CHUNK_DURATION_SECONDS,
    groq_client: Groq | None = None,
) -> list[dict[str, float | str]]:
    """Tier 2: Extract 16kHz mono 32kbps MP3 into temp dir, transcribe via Groq, and delete temp files."""
    ffmpeg_bin = resolve_ffmpeg_path()
    temp_dir = _get_temp_dir()
    temp_mp3 = temp_dir / f"{uuid.uuid4().hex}.mp3"
    chunk_paths: list[Path] = []

    try:
        if local_file_path is not None:
            _extract_audio_from_local_file(Path(local_file_path), temp_mp3, ffmpeg_bin)
        elif youtube_url is not None:
            _extract_audio_from_youtube(youtube_url, temp_mp3, ffmpeg_bin)
        else:
            raise ValueError("Either youtube_url or local_file_path must be provided.")

        segments, chunk_paths = transcribe_audio_with_groq(
            temp_mp3,
            ffmpeg_bin=ffmpeg_bin,
            max_bytes=max_bytes,
            chunk_seconds=chunk_seconds,
            groq_client=groq_client,
        )
        return segments
    finally:
        for path in [temp_mp3, *chunk_paths]:
            try:
                if path.exists():
                    path.unlink()
            except OSError as exc:
                logger.warning("Failed to delete temporary audio file %s: %s", path, exc)


def get_transcript_with_source(
    youtube_url: str | None = None,
    local_file_path: str | Path | None = None,
    languages: tuple[str, ...] = DEFAULT_LANGUAGES,
) -> tuple[list[dict[str, float | str]], str]:
    """Return (segments, source) where source is 'local_file', 'youtube_captions', or 'groq_whisper'."""
    if local_file_path is not None:
        return _fallback_transcribe(local_file_path=local_file_path), "local_file"

    if not youtube_url:
        raise ValueError("Either youtube_url or local_file_path must be provided.")

    video_id = extract_video_id(youtube_url)
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"

    try:
        segments = fetch_youtube_captions(video_id, languages=languages)
        if segments:
            return segments, "youtube_captions"
        logger.info("YouTube captions were empty for %s; falling back to Groq Whisper.", video_id)
    except (TranscriptsDisabled, NoTranscriptFound) as exc:
        logger.info("Tier 1 captions unavailable for %s (%s); falling back to Groq Whisper.", video_id, type(exc).__name__)

    return _fallback_transcribe(youtube_url=canonical_url), "groq_whisper"


def get_transcript(
    youtube_url: str | None = None,
    local_file_path: str | Path | None = None,
    languages: tuple[str, ...] = DEFAULT_LANGUAGES,
) -> list[dict[str, float | str]]:
    """Get normalized transcript segments [{start, duration, text}] via Tier 1 or Tier 2."""
    segments, _ = get_transcript_with_source(
        youtube_url=youtube_url,
        local_file_path=local_file_path,
        languages=languages,
    )
    return segments
