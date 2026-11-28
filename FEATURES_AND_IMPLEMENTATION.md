# Lightweight Multimodal Video Summarizer — Features & Implementation Guide

This document details every feature built across the backend, OCR pipeline, LLM summarizer, deployment setup, and frontend UI, along with exact implementation details and module references.

---

## 1. Core Architectural Guarantees

1. **Transcript-First, Vision-Last**
   - Videos are never sampled frame-by-frame. Visual frame extraction is treated strictly as an on-demand fallback triggered only when spoken cues are visually ambiguous or when extended dead-air pauses occur.
2. **Zero Disk Bloat (In-Memory Frame Processing)**
   - Full `.mp4` files are never downloaded from YouTube.
   - Visual frames are seeked over HTTP via `ffmpeg` and piped directly into RAM (`-f image2pipe -vcodec mjpeg pipe:1`), passed as raw `bytes` to `RapidOCR`, and immediately discarded.
   - Any temporary fallback audio (`16kHz` mono `.mp3`) or uploaded media file is stored in the OS temp directory (`/tmp` on Linux/Docker) and deleted deterministically inside `finally:` blocks.
3. **Text-Only Summarization LLM**
   - Visual screen context is converted into inline `[Screen OCR at MM:SS: ...]` annotations inside the transcript stream, enabling fast, low-cost text-only summarization via `gemini-3.8-flash` with Structured JSON Outputs instead of heavy multimodal vision token payloads.

---

## 2. Feature Breakdown & Implementation

### Feature A: Two-Tier Transcript Engine (`backend/services/transcript.py`)
- **Flexible YouTube URL / ID Parsing (`extract_video_id`)**
  - Extracts and validates 11-character YouTube video IDs from `youtube.com/watch?v=...`, `youtu.be/...`, `m.youtube.com`, `shorts/`, `embed/`, `live/`, or raw 11-character IDs.
- **Tier 1 — Fast Path (`fetch_youtube_captions`)**
  - Uses `youtube-transcript-api` (`YouTubeTranscriptApi().fetch(...)`) preferring English variants (`en`, `en-US`, `en-GB`, `en-CA`, `en-AU`) and falling back to any available caption track via `.list(video_id)` if preferred languages are absent.
  - Normalizes all snippets into a uniform schema: `[{"start": float, "duration": float, "text": str}]`.
- **Tier 2 — Cloud Whisper Fallback (`_fallback_transcribe`)**
  - Triggered automatically when `youtube-transcript-api` raises `TranscriptsDisabled` or `NoTranscriptFound`, captions are empty, or a local media file is uploaded.
  - **Streamed Low-Bitrate Audio Extraction**:
    - For YouTube URLs (`_extract_audio_from_youtube`), streams `bestaudio/best` from `yt-dlp` (`-o -`, passing `--js-runtimes node:<path>` when Node.js is available) directly over a pipe (`pipe:0`) into `ffmpeg`, writing only a single `16kHz`, `1-channel`, `32kbps` `.mp3` to `/tmp/<uuid>.mp3`.
    - For local files (`_extract_audio_from_local_file`), converts the uploaded file directly via `ffmpeg`.
  - **Automatic 20-Minute Chunking Above 24 MB (`_split_audio_chunks`, `_probe_audio_duration`)**:
    - If the resulting `.mp3` exceeds `24 MB` (`MAX_GROQ_BYTES`), `ffmpeg -f segment -segment_time 1200 -c copy` splits it into 20-minute chunks. Each chunk's exact duration is probed via `ffprobe` (or `ffmpeg` stderr fallback) to accumulate drift-free timestamp offsets.
  - **Groq `whisper-large-v3` Transcription (`transcribe_audio_with_groq`)**:
    - Calls Groq `audio.transcriptions.create(..., model="whisper-large-v3", response_format="verbose_json", timestamp_granularities=["segment"])`, applies chunk offsets, and normalizes segments into `[{"start", "duration", "text"}]`.
  - **Guaranteed Temp Cleanup**:
    - Deletes `/tmp/<uuid>.mp3` and all chunk files inside a `finally:` block regardless of success or error.
- **Cross-Platform `ffmpeg` Discovery (`resolve_ffmpeg_path`)**
  - Resolves `ffmpeg` from `FFMPEG_PATH`, system `PATH`, or common Windows install locations, powering both local Windows development and Linux Docker deployments.

---

### Feature B: 3-Gate Minimal Visual OCR (`backend/services/vision_gate.py`)
`enrich_transcript_with_vision` evaluates every transcript segment sequentially through three strict gates:

- **Gate 1 — Visual Trigger Detection**
  - **Deictic Cue Matching (`has_deictic_cue`)**: Case-insensitive scan for 12 visual cues: `"look at"`, `"on the screen"`, `"as you can see"`, `"this chart"`, `"this graph"`, `"this diagram"`, `"this code"`, `"this command"`, `"right here"`, `"notice how"`, `"let me show"`, `"on this slide"`.
  - **Silence / Dead-Air Detection**: Triggers when `next_segment.start - current_segment.end >= 6.0` seconds mid-video.
  - **15-Second Cooldown**: Enforces `TRIGGER_COOLDOWN_SECONDS = 15.0` between accepted captures to prevent redundant frames.
- **Gate 2 — Context Incompleteness Check (`is_context_self_contained`)**
  - Inspects a 3-sentence/3-segment window centered on the candidate segment.
  - Skips frame extraction if the spoken context already contains explicit metrics/units (e.g., `42ms`, `98.5%`, `$1.5 million`), explicit CLI commands (`pip install ...`, `docker compose up`, `git commit`, `python -m ...`), code syntax/paths/URLs, or paired quantitative numbers.
- **Gate 3 — In-Memory Frame Grab & RapidOCR**
  - **Single-Pass Stream URL Caching (`resolve_video_stream_url`)**: Runs `yt-dlp -g -f "best[height<=720]/bestvideo[height<=720]/best"` once per YouTube request and caches the stream URL across all triggers (or uses the local file path directly).
  - **RAM-Only Frame Capture (`grab_frame_in_memory`)**: Executes `ffmpeg -loglevel error -ss <timestamp + 1.5s> -i <source> -frames:v 1 -f image2pipe -vcodec mjpeg pipe:1`, capturing raw JPEG bytes in memory with zero disk writes.
  - **CPU OCR (`run_ocr_on_bytes`, `get_ocr_engine`)**: Uses a thread-safe, lazily-initialized `RapidOCR` (`rapidocr-onnxruntime`) singleton directly on the JPEG `bytes`, filters detections by confidence (`>= 0.45`), deduplicates adjacent lines, and discards image bytes immediately.
  - **Transcript Injection**: When extracted text length is `>= 6` characters (`> 5`), injects `{"start": capture_timestamp, "duration": 0.0, "text": "[Screen OCR at MM:SS: <extracted_text>]"}` immediately after the triggering segment.

---

### Feature C: Structured Text-Only Summarization (`backend/services/summarizer.py` & `backend/models.py`)
- **Transcript Formatting (`format_transcript_for_llm`)**
  - Formats spoken lines as `[MM:SS] <text>` (or `[HH:MM:SS]` for videos >= 1 hour) and preserves inline `[Screen OCR at MM:SS: ...]` annotations cleanly.
- **Raw Transcript Parser (`parse_raw_transcript`)**
  - Parses both timestamped (`[MM:SS] ...`, `HH:MM:SS ...`) and plain-text pasted transcripts into the standard segment format for cloud fallback use.
- **Gemini 3.8 Flash Structured Output (`summarize_transcript`)**
  - Calls `google.genai.Client.models.generate_content` with `model="gemini-3.8-flash"`, `response_mime_type="application/json"`, and `response_schema=VideoSummary` (`backend/models.py`), enforcing:
    - `title`: Concise video title/topic
    - `tldr`: 2–3 sentence executive summary
    - `key_takeaways`: Actionable bullet points
    - `chapters`: List of `{timestamp_seconds, formatted_time, heading, summary}`
    - `extracted_code_or_commands`: Optional list of clean code snippets or CLI commands recovered from speech or Screen OCR

---

### Feature D: FastAPI Backend & Swagger API (`backend/main.py`)
- **`GET /health`** (`HealthResponse`): Reports live `ffmpeg` availability/path and whether `GEMINI_API_KEY` and `GROQ_API_KEY` are configured.
- **`POST /api/summarize`** (`SummarizeRequest` → `SummarizeResponse`):
  - Accepts `{ youtube_url, raw_transcript, enable_vision }`.
  - Runs Tier 1/2 transcript retrieval, optional 3-gate vision OCR (degrading gracefully if a stream URL is unavailable), and Gemini summarization inside `run_in_threadpool` so the async event loop stays responsive.
  - If YouTube blocks/rate-limits a cloud IP and `raw_transcript` was supplied, seamlessly falls back to `raw_transcript`; otherwise returns an actionable HTTP `502` suggesting `raw_transcript` or `/api/summarize-file`.
- **`POST /api/summarize-file`**:
  - Accepts multipart `UploadFile` + `enable_vision` flag, streams the upload to `/tmp/upload_<uuid><ext>`, runs local transcription + optional video OCR + summarization in `run_in_threadpool`, and deletes the uploaded temp file in a `finally:` block.
- **CORS & OpenAPI**:
  - Configurable via `ALLOWED_ORIGINS` (defaults to `*` for local & Vercel deployment testing), with interactive Swagger UI at `/docs`.

---

### Feature E: Next.js Frontend (`frontend/src/app/page.tsx`)
- **Three Input Modes**:
  - **YouTube URL** (with an optional collapsible raw-transcript fallback field for rate-limited cloud environments).
  - **Upload Video / Audio** (drag-and-drop/picker posting multipart form data to `/api/summarize-file`).
  - **Paste Transcript** (direct raw transcript summarization).
- **Live System Readiness Header**: Queries `GET /health` to display `ffmpeg`, `Gemini`, and `Groq Whisper` status badges.
- **3-Gate OCR Toggle**: Allows enabling/disabling `enable_vision` per request.
- **Interactive Summary View**:
  - Displays source badge (`YouTube Captions`, `Groq Whisper v3`, `Local Upload + Whisper`, or `Raw Transcript`) and `OCR Frames Extracted` count.
  - **TL;DR**, **Key Takeaways**, and one-click **Copy Markdown** export.
  - **Clickable Chapter Timestamps**: For YouTube videos, every chapter timestamp links directly to `https://youtu.be/<id>?t=<seconds>`.
  - **Copyable Code & Commands** cards for snippets recovered from OCR or speech.
  - **Collapsible OCR-Enriched Transcript** highlighting `[Screen OCR at MM:SS: ...]` entries with clickable timestamps.

---

### Feature F: Containerization & Deployment (`backend/Dockerfile`, `.env.example`, `frontend/.env.local.example`)
- **`backend/Dockerfile`**: Built on `python:3.11-slim`, installs `ffmpeg`, `nodejs` (for `yt-dlp` YouTube extraction), and minimal `RapidOCR` runtime libraries (`libgl1`, `libglib2.0-0`), installs `backend/requirements.txt` (without `torch`), and launches `uvicorn backend.main:app --host 0.0.0.0 --port 8000`.
- **Environment Templates**:
  - Root `.env.example`: `GEMINI_API_KEY`, `GROQ_API_KEY`, optional `FFMPEG_PATH`.
  - Frontend `frontend/.env.local.example`: `NEXT_PUBLIC_API_URL=http://localhost:8000`.

---

## 3. Running Locally

### Backend
```powershell
copy .env.example .env
# Fill in GEMINI_API_KEY and GROQ_API_KEY in .env
backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
```
- Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### Frontend
```powershell
cd frontend
copy .env.local.example .env.local
npm.cmd run dev
```
- Web UI: `http://localhost:3000`
