"""Pydantic request, structured LLM output, and API response schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class SummarizeRequest(BaseModel):
    """Request body for POST /api/summarize."""

    youtube_url: str | None = Field(
        default=None,
        description="YouTube video URL or 11-character video ID.",
    )
    raw_transcript: str | None = Field(
        default=None,
        description="Optional raw transcript fallback if YouTube access is rate-limited.",
    )
    enable_vision: bool = Field(
        default=True,
        description="Run the 3-gate minimal visual OCR pipeline when processing a YouTube URL.",
    )

    @model_validator(mode="after")
    def validate_source(self) -> SummarizeRequest:
        has_url = bool(self.youtube_url and self.youtube_url.strip())
        has_raw = bool(self.raw_transcript and self.raw_transcript.strip())
        if not has_url and not has_raw:
            raise ValueError("Provide either 'youtube_url' or 'raw_transcript'.")
        if has_url and self.youtube_url is not None:
            self.youtube_url = self.youtube_url.strip()
        if has_raw and self.raw_transcript is not None:
            self.raw_transcript = self.raw_transcript.strip()
        return self


class Chapter(BaseModel):
    """Timestamped chapter summary."""

    timestamp_seconds: int = Field(ge=0, description="Start time of the chapter in whole seconds.")
    formatted_time: str = Field(description="Human-readable MM:SS or HH:MM:SS timestamp.")
    heading: str = Field(description="Short descriptive chapter heading.")
    summary: str = Field(description="Concise summary of what happens in this chapter.")


class VideoSummary(BaseModel):
    """Structured JSON output schema enforced on Gemini 3.8 Flash."""

    title: str = Field(description="Concise video title or core topic.")
    tldr: str = Field(description="2-3 sentence executive summary of the video.")
    key_takeaways: list[str] = Field(
        default_factory=list,
        description="Clear, actionable bullet-point takeaways.",
    )
    chapters: list[Chapter] = Field(
        default_factory=list,
        description="Chronological chapters with accurate timestamps.",
    )
    extracted_code_or_commands: list[str] | None = Field(
        default=None,
        description="Clean code snippets or CLI commands recovered via OCR or speech, if any.",
    )


class TranscriptSegment(BaseModel):
    """Normalized transcript segment (or inline OCR annotation)."""

    start: float
    duration: float
    text: str


class SummarizeResponse(BaseModel):
    """API response returned by /api/summarize and /api/summarize-file."""

    video_id: str | None = None
    source: Literal["youtube_captions", "groq_whisper", "raw_transcript", "local_file"]
    ocr_annotations_count: int = 0
    summary: VideoSummary
    enriched_transcript: list[TranscriptSegment] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    status: Literal["ok", "degraded"]
    ffmpeg_available: bool
    ffmpeg_path: str | None = None
    gemini_configured: bool
    groq_configured: bool
