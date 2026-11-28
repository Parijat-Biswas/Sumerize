"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  Check,
  Clock,
  Code2,
  Copy,
  Eye,
  FileAudio,
  FileText,
  Loader2,
  Sparkles,
  Upload,
  Youtube,
} from "lucide-react";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "") || "http://localhost:8000";

interface Chapter {
  timestamp_seconds: number;
  formatted_time: string;
  heading: string;
  summary: string;
}

interface VideoSummary {
  title: string;
  tldr: string;
  key_takeaways: string[];
  chapters: Chapter[];
  extracted_code_or_commands?: string[] | null;
}

interface TranscriptSegment {
  start: number;
  duration: number;
  text: string;
}

interface SummarizeResponse {
  video_id: string | null;
  source: "youtube_captions" | "groq_whisper" | "raw_transcript" | "local_file";
  ocr_annotations_count: number;
  summary: VideoSummary;
  enriched_transcript: TranscriptSegment[];
}

interface HealthResponse {
  status: "ok" | "degraded";
  ffmpeg_available: boolean;
  ffmpeg_path?: string | null;
  gemini_configured: boolean;
  groq_configured: boolean;
}

type InputMode = "youtube" | "file" | "transcript";

function formatMMSS(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hrs > 0) {
    return `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function youtubeTimestampUrl(videoId: string, seconds: number): string {
  return `https://youtu.be/${videoId}?t=${Math.max(0, Math.floor(seconds))}`;
}

const SOURCE_LABELS: Record<SummarizeResponse["source"], string> = {
  youtube_captions: "YouTube Captions (Tier 1)",
  groq_whisper: "Groq Whisper v3 (Tier 2)",
  local_file: "Local Upload + Whisper",
  raw_transcript: "Raw Transcript",
};

export default function HomePage() {
  const [mode, setMode] = useState<InputMode>("youtube");
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [rawTranscript, setRawTranscript] = useState("");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [enableVision, setEnableVision] = useState(true);
  const [showFallbackTranscript, setShowFallbackTranscript] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SummarizeResponse | null>(null);
  const [showTranscript, setShowTranscript] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE}/health`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: HealthResponse | null) => {
        if (active && data) setHealth(data);
      })
      .catch(() => {
        if (active) setHealth(null);
      });
    return () => {
      active = false;
    };
  }, []);

  const markdownExport = useMemo(() => {
    if (!result) return "";
    const { summary, video_id } = result;
    const lines: string[] = [
      `# ${summary.title}`,
      "",
      `> ${summary.tldr}`,
      "",
      "## Key Takeaways",
      ...summary.key_takeaways.map((t) => `- ${t}`),
      "",
      "## Chapters",
      ...summary.chapters.map((c) => {
        const link = video_id
          ? `[${c.formatted_time}](${youtubeTimestampUrl(video_id, c.timestamp_seconds)})`
          : `[${c.formatted_time}]`;
        return `- ${link} **${c.heading}** — ${c.summary}`;
      }),
    ];
    if (summary.extracted_code_or_commands && summary.extracted_code_or_commands.length > 0) {
      lines.push("", "## Extracted Code & Commands");
      for (const snippet of summary.extracted_code_or_commands) {
        lines.push("```", snippet, "```");
      }
    }
    return lines.join("\n");
  }, [result]);

  async function handleCopy(text: string, key: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 1800);
    } catch {
      // Ignore clipboard failures in restricted contexts
    }
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);

    try {
      let response: Response;

      if (mode === "file") {
        if (!selectedFile) {
          throw new Error("Please select a video or audio file to upload.");
        }
        const formData = new FormData();
        formData.append("file", selectedFile);
        formData.append("enable_vision", String(enableVision));
        response = await fetch(`${API_BASE}/api/summarize-file`, {
          method: "POST",
          body: formData,
        });
      } else if (mode === "youtube") {
        if (!youtubeUrl.trim()) {
          throw new Error("Please enter a YouTube URL or 11-character video ID.");
        }
        response = await fetch(`${API_BASE}/api/summarize`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            youtube_url: youtubeUrl.trim(),
            raw_transcript: rawTranscript.trim() || null,
            enable_vision: enableVision,
          }),
        });
      } else {
        if (!rawTranscript.trim()) {
          throw new Error("Please paste a transcript to summarize.");
        }
        response = await fetch(`${API_BASE}/api/summarize`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            youtube_url: null,
            raw_transcript: rawTranscript.trim(),
            enable_vision: false,
          }),
        });
      }

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data?.detail || `Request failed with status ${response.status}`);
      }
      setResult(data as SummarizeResponse);
    } catch (err) {
      setError(err instanceof Error ? err.message : "An unexpected error occurred.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="mx-auto max-w-5xl px-4 py-10 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-8 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-3 py-1 text-xs font-medium text-indigo-300">
            <Sparkles className="h-3.5 w-3.5" />
            Transcript-First • Zero Disk Bloat • RapidOCR + Gemini 3.8 Flash
          </div>
          <h1 className="text-3xl font-bold tracking-tight text-zinc-100 sm:text-4xl">
            Multimodal Video Summarizer
          </h1>
          <p className="mt-1.5 text-sm text-zinc-400">
            Summarize YouTube videos or local media with timestamped chapters and on-demand screen OCR.
          </p>
        </div>

        {/* Backend Health Badges */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 ${
              health?.ffmpeg_available
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-zinc-700 bg-zinc-900 text-zinc-400"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                health?.ffmpeg_available ? "bg-emerald-400" : "bg-zinc-500"
              }`}
            />
            {health ? (health.ffmpeg_available ? "ffmpeg ready" : "ffmpeg missing") : "API offline"}
          </span>
          {health && (
            <>
              <span
                className={`rounded-full border px-2.5 py-1 ${
                  health.gemini_configured
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                }`}
              >
                Gemini {health.gemini_configured ? "✓" : "key missing"}
              </span>
              <span
                className={`rounded-full border px-2.5 py-1 ${
                  health.groq_configured
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : "border-zinc-700 bg-zinc-900 text-zinc-400"
                }`}
              >
                Groq Whisper {health.groq_configured ? "✓" : "not set"}
              </span>
            </>
          )}
        </div>
      </header>

      {/* Input Card */}
      <section className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-5 shadow-xl backdrop-blur">
        {/* Mode Tabs */}
        <div className="mb-5 flex flex-wrap gap-2 border-b border-zinc-800 pb-4">
          <button
            type="button"
            onClick={() => setMode("youtube")}
            className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition ${
              mode === "youtube"
                ? "bg-indigo-600 text-white"
                : "bg-zinc-800/70 text-zinc-300 hover:bg-zinc-800"
            }`}
          >
            <Youtube className="h-4 w-4" />
            YouTube URL
          </button>
          <button
            type="button"
            onClick={() => setMode("file")}
            className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition ${
              mode === "file"
                ? "bg-indigo-600 text-white"
                : "bg-zinc-800/70 text-zinc-300 hover:bg-zinc-800"
            }`}
          >
            <Upload className="h-4 w-4" />
            Upload Video / Audio
          </button>
          <button
            type="button"
            onClick={() => setMode("transcript")}
            className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition ${
              mode === "transcript"
                ? "bg-indigo-600 text-white"
                : "bg-zinc-800/70 text-zinc-300 hover:bg-zinc-800"
            }`}
          >
            <FileText className="h-4 w-4" />
            Paste Transcript
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          {mode === "youtube" && (
            <div className="space-y-3">
              <div>
                <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-zinc-400">
                  YouTube Video URL or ID
                </label>
                <input
                  type="text"
                  value={youtubeUrl}
                  onChange={(e) => setYoutubeUrl(e.target.value)}
                  placeholder="https://www.youtube.com/watch?v=kqtD5dpn9C8"
                  className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-4 py-3 text-sm text-zinc-100 placeholder-zinc-500 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20"
                />
              </div>

              <div>
                <button
                  type="button"
                  onClick={() => setShowFallbackTranscript((v) => !v)}
                  className="text-xs font-medium text-indigo-400 hover:text-indigo-300"
                >
                  {showFallbackTranscript ? "− Hide" : "+ Add"} optional raw transcript fallback
                </button>
                {showFallbackTranscript && (
                  <textarea
                    rows={4}
                    value={rawTranscript}
                    onChange={(e) => setRawTranscript(e.target.value)}
                    placeholder="Optional: paste transcript lines here as fallback if YouTube blocks cloud IPs..."
                    className="mt-2 w-full rounded-xl border border-zinc-700 bg-zinc-950 px-3.5 py-2.5 text-sm text-zinc-100 placeholder-zinc-500 outline-none focus:border-indigo-500"
                  />
                )}
              </div>
            </div>
          )}

          {mode === "file" && (
            <div>
              <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-zinc-400">
                Local Video or Audio File
              </label>
              <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-zinc-700 bg-zinc-950/70 px-6 py-8 text-center transition hover:border-indigo-500/70 hover:bg-zinc-950">
                <FileAudio className="mb-2 h-8 w-8 text-indigo-400" />
                <span className="text-sm font-medium text-zinc-200">
                  {selectedFile ? selectedFile.name : "Click to select an .mp4, .mkv, .mp3, or .wav file"}
                </span>
                <span className="mt-1 text-xs text-zinc-500">
                  {selectedFile
                    ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB`
                    : "Audio is downsampled to 16kHz mono for Groq Whisper and cleaned up immediately"}
                </span>
                <input
                  type="file"
                  accept="video/*,audio/*"
                  className="hidden"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                />
              </label>
            </div>
          )}

          {mode === "transcript" && (
            <div>
              <label className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-zinc-400">
                Raw Transcript (timestamped or plain text)
              </label>
              <textarea
                rows={7}
                value={rawTranscript}
                onChange={(e) => setRawTranscript(e.target.value)}
                placeholder="[00:00] Welcome to this walkthrough&#10;[00:45] Next we run uvicorn backend.main:app"
                className="w-full rounded-xl border border-zinc-700 bg-zinc-950 px-4 py-3 text-sm text-zinc-100 placeholder-zinc-500 outline-none focus:border-indigo-500"
              />
            </div>
          )}

          {/* Controls */}
          <div className="flex flex-col gap-3 pt-1 sm:flex-row sm:items-center sm:justify-between">
            {mode !== "transcript" ? (
              <label className="inline-flex cursor-pointer items-center gap-2.5 text-sm text-zinc-300">
                <input
                  type="checkbox"
                  checked={enableVision}
                  onChange={(e) => setEnableVision(e.target.checked)}
                  className="h-4 w-4 rounded border-zinc-600 bg-zinc-900 accent-indigo-500"
                />
                <Eye className="h-4 w-4 text-amber-400" />
                <span>
                  Enable 3-Gate Visual OCR{" "}
                  <span className="text-xs text-zinc-500">(deictic cues &amp; ≥6s pauses)</span>
                </span>
              </label>
            ) : (
              <div />
            )}

            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-lg shadow-indigo-600/20 transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Processing...
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Summarize Video
                </>
              )}
            </button>
          </div>
        </form>

        {error && (
          <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-red-500/30 bg-red-500/10 p-3.5 text-sm text-red-200">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
            <span>{error}</span>
          </div>
        )}
      </section>

      {/* Summary Results */}
      {result && (
        <section className="mt-8 space-y-6">
          {/* Title & Metadata */}
          <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
              <div>
                <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
                  <span className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-0.5 font-medium text-indigo-300">
                    {SOURCE_LABELS[result.source]}
                  </span>
                  <span className="rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 font-medium text-amber-300">
                    OCR Frames Extracted: {result.ocr_annotations_count}
                  </span>
                  {result.video_id && (
                    <a
                      href={`https://youtu.be/${result.video_id}`}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="rounded-full border border-zinc-700 bg-zinc-800 px-2.5 py-0.5 text-zinc-300 hover:border-zinc-600 hover:text-white"
                    >
                      youtu.be/{result.video_id} ↗
                    </a>
                  )}
                </div>
                <h2 className="text-2xl font-bold text-zinc-100">{result.summary.title}</h2>
              </div>

              <button
                type="button"
                onClick={() => handleCopy(markdownExport, "markdown")}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-700"
              >
                {copiedKey === "markdown" ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-emerald-400" />
                    Copied Markdown
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    Copy Markdown
                  </>
                )}
              </button>
            </div>

            {/* TL;DR */}
            <div className="mt-4 rounded-xl border border-zinc-800 bg-zinc-950/70 p-4">
              <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-indigo-400">
                TL;DR
              </div>
              <p className="text-sm leading-relaxed text-zinc-200">{result.summary.tldr}</p>
            </div>

            {/* Key Takeaways */}
            {result.summary.key_takeaways.length > 0 && (
              <div className="mt-5">
                <h3 className="mb-2.5 text-sm font-semibold uppercase tracking-wider text-zinc-400">
                  Key Takeaways
                </h3>
                <ul className="space-y-2">
                  {result.summary.key_takeaways.map((item, idx) => (
                    <li
                      key={idx}
                      className="flex items-start gap-2.5 text-sm leading-relaxed text-zinc-200"
                    >
                      <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-indigo-400" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* Clickable Chapters */}
          {result.summary.chapters.length > 0 && (
            <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6">
              <h3 className="mb-4 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-zinc-400">
                <Clock className="h-4 w-4 text-indigo-400" />
                Chapters
              </h3>
              <div className="space-y-3">
                {result.summary.chapters.map((chapter, idx) => {
                  const href = result.video_id
                    ? youtubeTimestampUrl(result.video_id, chapter.timestamp_seconds)
                    : null;
                  return (
                    <div
                      key={idx}
                      className="flex flex-col gap-2 rounded-xl border border-zinc-800 bg-zinc-950/60 p-4 sm:flex-row sm:items-start sm:gap-4"
                    >
                      {href ? (
                        <a
                          href={href}
                          target="_blank"
                          rel="noopener noreferrer"
                          title={`Jump to ${chapter.formatted_time} on YouTube`}
                          className="inline-flex w-fit shrink-0 items-center gap-1 rounded-lg border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-1 font-mono text-xs font-semibold text-indigo-300 transition hover:bg-indigo-500/30 hover:text-white"
                        >
                          {chapter.formatted_time} ↗
                        </a>
                      ) : (
                        <span className="inline-flex w-fit shrink-0 rounded-lg border border-zinc-700 bg-zinc-800 px-2.5 py-1 font-mono text-xs font-semibold text-zinc-300">
                          {chapter.formatted_time}
                        </span>
                      )}
                      <div>
                        <h4 className="font-semibold text-zinc-100">{chapter.heading}</h4>
                        <p className="mt-1 text-sm text-zinc-400">{chapter.summary}</p>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Extracted Code & Commands */}
          {result.summary.extracted_code_or_commands &&
            result.summary.extracted_code_or_commands.length > 0 && (
              <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6">
                <h3 className="mb-4 flex items-center gap-2 text-sm font-semibold uppercase tracking-wider text-zinc-400">
                  <Code2 className="h-4 w-4 text-emerald-400" />
                  Extracted Code &amp; Commands
                </h3>
                <div className="space-y-2.5">
                  {result.summary.extracted_code_or_commands.map((snippet, idx) => (
                    <div
                      key={idx}
                      className="flex items-start justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-950 p-3.5"
                    >
                      <pre className="overflow-x-auto font-mono text-xs text-emerald-300">
                        {snippet}
                      </pre>
                      <button
                        type="button"
                        onClick={() => handleCopy(snippet, `code-${idx}`)}
                        className="shrink-0 rounded-md border border-zinc-700 bg-zinc-900 p-1.5 text-zinc-400 hover:text-white"
                        title="Copy snippet"
                      >
                        {copiedKey === `code-${idx}` ? (
                          <Check className="h-3.5 w-3.5 text-emerald-400" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" />
                        )}
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

          {/* Enriched Transcript Accordion */}
          {result.enriched_transcript.length > 0 && (
            <div className="rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6">
              <button
                type="button"
                onClick={() => setShowTranscript((v) => !v)}
                className="flex w-full items-center justify-between text-left"
              >
                <span className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
                  OCR-Enriched Transcript ({result.enriched_transcript.length} entries)
                </span>
                <span className="text-xs font-medium text-indigo-400">
                  {showTranscript ? "Hide" : "Show"}
                </span>
              </button>

              {showTranscript && (
                <div className="mt-4 max-h-96 space-y-2 overflow-y-auto pr-2 text-sm">
                  {result.enriched_transcript.map((seg, idx) => {
                    const isOcr = seg.text.startsWith("[Screen OCR at ");
                    const ts = formatMMSS(seg.start);
                    const href = result.video_id
                      ? youtubeTimestampUrl(result.video_id, seg.start)
                      : null;
                    return (
                      <div
                        key={idx}
                        className={`flex items-start gap-3 rounded-lg p-2 ${
                          isOcr
                            ? "border border-amber-500/30 bg-amber-500/10 text-amber-200"
                            : "text-zinc-300 hover:bg-zinc-800/40"
                        }`}
                      >
                        {href ? (
                          <a
                            href={href}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="shrink-0 font-mono text-xs text-indigo-400 hover:underline"
                          >
                            [{ts}]
                          </a>
                        ) : (
                          <span className="shrink-0 font-mono text-xs text-zinc-500">[{ts}]</span>
                        )}
                        <span className="leading-relaxed">{seg.text}</span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </section>
      )}
    </main>
  );
}
