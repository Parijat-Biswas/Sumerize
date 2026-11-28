"""FastAPI backend exposing /health, /api/summarize, and /api/summarize-file."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from youtube_transcript_api import YouTubeTranscriptApiException

from backend.models import (
    HealthResponse,
    SummarizeRequest,
    SummarizeResponse,
    TranscriptSegment,
)
from backend.services.summarizer import parse_raw_transcript, summarize_transcript
from backend.services.transcript import (
    extract_video_id,
    get_transcript_with_source,
    resolve_ffmpeg_path,
)
from backend.services.vision_gate import enrich_transcript_with_vision

load_dotenv(override=True)

_backend_logger = logging.getLogger("backend")
_backend_logger.setLevel(logging.INFO)
if not _backend_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    _backend_logger.addHandler(_handler)
_backend_logger.propagate = False

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Lightweight Multimodal Video Summarizer",
    description=(
        "Transcript-first, zero-disk-bloat video summarizer combining timestamped "
        "transcripts with on-demand in-memory RapidOCR and Gemini 3.8 Flash."
    ),
    version="1.0.0",
)

_raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()] if _raw_origins else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials="*" not in _allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_temp_upload_dir() -> Path:
    if os.name != "nt":
        tmp_dir = Path("/tmp")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir
    return Path(tempfile.gettempdir())


def _count_ocr_annotations(segments: list[dict[str, float | str]]) -> int:
    return sum(1 for seg in segments if str(seg.get("text", "")).startswith("[Screen OCR at "))


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Verify ffmpeg availability and API key configuration."""
    ffmpeg_path: str | None = None
    ffmpeg_available = False
    try:
        ffmpeg_path = resolve_ffmpeg_path()
        ffmpeg_available = True
    except RuntimeError:
        ffmpeg_available = False

    gemini_configured = bool(os.getenv("GEMINI_API_KEY"))
    groq_configured = bool(os.getenv("GROQ_API_KEY"))
    status = "ok" if ffmpeg_available else "degraded"

    return HealthResponse(
        status=status,
        ffmpeg_available=ffmpeg_available,
        ffmpeg_path=ffmpeg_path,
        gemini_configured=gemini_configured,
        groq_configured=groq_configured,
    )


def _summarize_or_raise_http(segments: list[dict[str, float | str]]):
    """Run Gemini summarization and log full tracebacks before raising HTTP errors."""
    logger.info("Summarizing %d transcript segments with Gemini 3.8 Flash.", len(segments))
    try:
        return summarize_transcript(segments)
    except RuntimeError as exc:
        logger.exception("Configuration/runtime error during Gemini summarization.")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("External Gemini summarization step failed.")
        raise HTTPException(status_code=502, detail=f"LLM summarization failed: {exc}") from exc


def _run_summarize_pipeline(payload: SummarizeRequest) -> SummarizeResponse:
    video_id: str | None = None
    source: str
    segments: list[dict[str, float | str]]

    if payload.youtube_url:
        try:
            video_id = extract_video_id(payload.youtube_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        canonical_url = f"https://www.youtube.com/watch?v={video_id}"
        logger.info("Fetching transcript for YouTube video %s.", video_id)
        try:
            segments, source = get_transcript_with_source(youtube_url=canonical_url)
            logger.info("Retrieved %d segments for %s via %s.", len(segments), video_id, source)
        except (YouTubeTranscriptApiException, RuntimeError, Exception) as exc:
            if payload.raw_transcript:
                logger.warning(
                    "YouTube retrieval failed for %s (%s); using raw_transcript fallback.",
                    video_id,
                    exc,
                    exc_info=True,
                )
                segments = parse_raw_transcript(payload.raw_transcript)
                source = "raw_transcript"
            else:
                logger.exception("YouTube transcript/audio retrieval failed for %s.", video_id)
                raise HTTPException(
                    status_code=502,
                    detail=(
                        f"Failed to retrieve YouTube transcript/audio ({exc}). "
                        "If cloud IPs are rate-limited by YouTube, provide 'raw_transcript' "
                        "or upload a local video/audio file via /api/summarize-file."
                    ),
                ) from exc

        if payload.enable_vision and source != "raw_transcript":
            try:
                logger.info("Running 3-gate visual OCR for %s.", video_id)
                segments = enrich_transcript_with_vision(segments, youtube_url=canonical_url)
            except Exception as exc:
                logger.warning("Vision OCR enrichment skipped for %s: %s", video_id, exc, exc_info=True)
    else:
        assert payload.raw_transcript is not None
        segments = parse_raw_transcript(payload.raw_transcript)
        source = "raw_transcript"

    if not segments:
        raise HTTPException(status_code=422, detail="No transcript content found to summarize.")

    summary = _summarize_or_raise_http(segments)

    return SummarizeResponse(
        video_id=video_id,
        source=source,  # type: ignore[arg-type]
        ocr_annotations_count=_count_ocr_annotations(segments),
        summary=summary,
        enriched_transcript=[TranscriptSegment(**seg) for seg in segments],
    )


@app.post("/api/summarize", response_model=SummarizeResponse, tags=["summarize"])
async def summarize_youtube_or_transcript(payload: SummarizeRequest) -> SummarizeResponse:
    """Summarize a YouTube URL (with 3-gate OCR) or a pasted raw transcript."""
    return await run_in_threadpool(_run_summarize_pipeline, payload)


def _run_summarize_file_pipeline(
    temp_file_path: Path,
    enable_vision: bool,
    is_video: bool,
) -> SummarizeResponse:
    logger.info("Transcribing uploaded local file %s.", temp_file_path.name)
    try:
        segments, source = get_transcript_with_source(local_file_path=temp_file_path)
    except RuntimeError as exc:
        logger.exception("Runtime/configuration error transcribing %s.", temp_file_path.name)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("External transcription step failed for %s.", temp_file_path.name)
        raise HTTPException(status_code=502, detail=f"Local file transcription failed: {exc}") from exc

    if not segments:
        raise HTTPException(status_code=422, detail="No speech detected in uploaded media file.")

    if enable_vision and is_video:
        try:
            segments = enrich_transcript_with_vision(segments, local_file_path=temp_file_path)
        except Exception as exc:
            logger.warning("Vision OCR skipped on local file %s: %s", temp_file_path.name, exc, exc_info=True)

    summary = _summarize_or_raise_http(segments)

    return SummarizeResponse(
        video_id=None,
        source=source,  # type: ignore[arg-type]
        ocr_annotations_count=_count_ocr_annotations(segments),
        summary=summary,
        enriched_transcript=[TranscriptSegment(**seg) for seg in segments],
    )


@app.post("/api/summarize-file", response_model=SummarizeResponse, tags=["summarize"])
async def summarize_uploaded_file(
    file: UploadFile = File(...),
    enable_vision: bool = Form(True),
) -> SummarizeResponse:
    """Summarize an uploaded local video or audio file with automatic temp cleanup."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    suffix = Path(file.filename).suffix.lower() or ".bin"
    audio_only_exts = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus"}
    is_video = suffix not in audio_only_exts

    temp_path = _get_temp_upload_dir() / f"upload_{uuid.uuid4().hex}{suffix}"
    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        return await run_in_threadpool(_run_summarize_file_pipeline, temp_path, enable_vision, is_video)
    finally:
        await file.close()
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError as exc:
                logger.warning("Failed to delete uploaded temp file %s: %s", temp_path, exc)
