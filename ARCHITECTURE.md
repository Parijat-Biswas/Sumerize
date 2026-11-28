# Lightweight Multimodal Video Summarizer — Architecture

## Core Principles
1. **Transcript-First, Vision-Last**: Always start from timestamped text transcripts. Visual frame extraction is an emergency fallback triggered only by ambiguous deictic cues or long silence gaps.
2. **Zero Disk Bloat (In-Memory Processing)**: Never download full YouTube `.mp4` videos. Frame grabs go straight from `ffmpeg` into RAM (`pipe:1`), run through `RapidOCR`, and are discarded immediately. Any temporary fallback audio in the OS temp directory is deleted in a `finally:` block immediately after Groq Whisper transcription.
3. **Text-Only Summarization LLM**: Extracted screen text is injected inline as `[Screen OCR at MM:SS: ...]` annotations, allowing `gemini-3.8-flash` to summarize using fast, low-cost text tokens with Structured JSON Outputs.

## Module Overview
- `backend/services/transcript.py` — Two-tier transcript engine (`youtube-transcript-api` Tier 1 fast path, `yt-dlp` + `ffmpeg` + Groq `whisper-large-v3` Tier 2 fallback path with automatic 20-minute chunking above 24 MB).
- `backend/services/vision_gate.py` — 3-Gate visual trigger, context completeness filter, and in-memory `ffmpeg` + `RapidOCR` frame extraction.
- `backend/services/summarizer.py` — `google-genai` (`gemini-3.8-flash`) structured JSON summarization.
- `backend/main.py` & `backend/models.py` — FastAPI server, Pydantic schemas, `/health`, `/api/summarize`, and `/api/summarize-file`.
- `frontend/` — Web UI with YouTube URL input, file upload, and clickable timestamps (`https://youtu.be/<id>?t=<seconds>`).
