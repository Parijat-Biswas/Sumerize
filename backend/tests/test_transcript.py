"""Unit and integration tests for backend.services.transcript."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled

from backend.services import transcript


class TestExtractVideoId:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
            ("https://youtu.be/dQw4w9WgXcQ?t=42", "dQw4w9WgXcQ"),
            ("https://m.youtube.com/watch?v=jNQXAC9IVRw&feature=share", "jNQXAC9IVRw"),
            ("https://www.youtube.com/shorts/abcDEF12345", "abcDEF12345"),
            ("https://www.youtube.com/embed/abcDEF12345", "abcDEF12345"),
            ("https://www.youtube.com/live/abcDEF12345", "abcDEF12345"),
            ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ],
    )
    def test_valid_urls(self, url: str, expected: str) -> None:
        assert transcript.extract_video_id(url) == expected

    @pytest.mark.parametrize("bad_url", ["", "https://example.com/watch?v=dQw4w9WgXcQ", "https://youtu.be/short"])
    def test_invalid_urls(self, bad_url: str) -> None:
        with pytest.raises(ValueError):
            transcript.extract_video_id(bad_url)


class TestNormalizeSegments:
    def test_normalizes_caption_and_groq_shapes(self) -> None:
        raw = [
            SimpleNamespace(start=1.2345, duration=2.5, text=" Hello\nworld "),
            {"start": 4.0, "end": 7.25, "text": "Second   line"},
            {"start": 8.0, "duration": 1.0, "text": "   "},
        ]
        result = transcript.normalize_segments(raw)
        assert result == [
            {"start": 1.234, "duration": 2.5, "text": "Hello world"},
            {"start": 4.0, "duration": 3.25, "text": "Second line"},
        ]


class TestTwoTierFallback:
    def test_tier1_returns_captions_without_fallback(self) -> None:
        mock_captions = [{"start": 0.0, "duration": 2.0, "text": "Captioned line"}]
        with (
            patch.object(transcript, "fetch_youtube_captions", return_value=mock_captions) as mock_tier1,
            patch.object(transcript, "_fallback_transcribe") as mock_tier2,
        ):
            res = transcript.get_transcript("https://www.youtube.com/watch?v=jNQXAC9IVRw")

        assert res == mock_captions
        mock_tier1.assert_called_once_with("jNQXAC9IVRw", languages=transcript.DEFAULT_LANGUAGES)
        mock_tier2.assert_not_called()

    @pytest.mark.parametrize("exc_cls", [TranscriptsDisabled, NoTranscriptFound])
    def test_tier2_triggered_when_captions_unavailable(self, exc_cls: type[Exception]) -> None:
        fallback_segments = [{"start": 0.5, "duration": 3.0, "text": "Whisper segment"}]
        exc = (
            TranscriptsDisabled("abcDEF12345")
            if exc_cls is TranscriptsDisabled
            else NoTranscriptFound("abcDEF12345", ["en"], {})
        )
        with (
            patch.object(transcript, "fetch_youtube_captions", side_effect=exc),
            patch.object(transcript, "_fallback_transcribe", return_value=fallback_segments) as mock_tier2,
        ):
            res = transcript.get_transcript("https://youtu.be/abcDEF12345")

        assert res == fallback_segments
        mock_tier2.assert_called_once_with(youtube_url="https://www.youtube.com/watch?v=abcDEF12345")

    def test_temp_audio_always_deleted_in_finally_even_on_error(self, tmp_path: Path) -> None:
        created_mp3: list[Path] = []

        def fake_extract(youtube_url: str, output_mp3_path: Path, ffmpeg_bin: str) -> None:
            output_mp3_path.write_bytes(b"fake-mp3-bytes")
            created_mp3.append(output_mp3_path)

        with (
            patch.object(transcript, "_get_temp_dir", return_value=tmp_path),
            patch.object(transcript, "resolve_ffmpeg_path", return_value="ffmpeg"),
            patch.object(transcript, "_extract_audio_from_youtube", side_effect=fake_extract),
            patch.object(transcript, "transcribe_audio_with_groq", side_effect=RuntimeError("Groq failure")),
        ):
            with pytest.raises(RuntimeError, match="Groq failure"):
                transcript._fallback_transcribe(youtube_url="https://www.youtube.com/watch?v=abcDEF12345")

        assert len(created_mp3) == 1
        assert not created_mp3[0].exists()

    def test_oversized_audio_splits_into_chunks_and_offsets_timestamps(self, tmp_path: Path) -> None:
        mp3_path = tmp_path / "long_audio.mp3"
        mp3_path.write_bytes(b"0" * 1024)  # 1 KB test file with max_bytes=512

        chunk_0 = tmp_path / "long_audio_chunk_000.mp3"
        chunk_1 = tmp_path / "long_audio_chunk_001.mp3"
        chunk_0.write_bytes(b"c0")
        chunk_1.write_bytes(b"c1")

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.side_effect = [
            SimpleNamespace(segments=[SimpleNamespace(start=1.0, end=3.5, text="First chunk")]),
            SimpleNamespace(segments=[SimpleNamespace(start=2.0, end=5.0, text="Second chunk")]),
        ]

        with patch.object(
            transcript,
            "_split_audio_chunks",
            return_value=[(chunk_0, 0.0), (chunk_1, 1200.0)],
        ):
            segments, created_chunks = transcript.transcribe_audio_with_groq(
                mp3_path,
                ffmpeg_bin="ffmpeg",
                max_bytes=512,
                chunk_seconds=1200,
                groq_client=mock_client,
            )

        assert created_chunks == [chunk_0, chunk_1]
        assert segments == [
            {"start": 1.0, "duration": 2.5, "text": "First chunk"},
            {"start": 1202.0, "duration": 3.0, "text": "Second chunk"},
        ]

    def test_local_file_extraction_and_cleanup_with_real_ffmpeg(self, tmp_path: Path) -> None:
        """Generate a tiny 2-second WAV via ffmpeg and verify local MP3 extraction + cleanup."""
        ffmpeg_bin = transcript.resolve_ffmpeg_path()
        sample_wav = tmp_path / "sample.wav"
        import subprocess

        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=2",
                str(sample_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = SimpleNamespace(
            segments=[SimpleNamespace(start=0.0, end=2.0, text="Test tone")]
        )

        with patch.object(transcript, "_get_temp_dir", return_value=tmp_path):
            segments = transcript._fallback_transcribe(
                local_file_path=sample_wav,
                groq_client=mock_client,
            )

        assert segments == [{"start": 0.0, "duration": 2.0, "text": "Test tone"}]
        # Only sample.wav should remain in tmp_path; temp .mp3 must be deleted.
        assert list(tmp_path.glob("*.mp3")) == []

    def test_real_ffmpeg_audio_chunking_and_cleanup(self, tmp_path: Path) -> None:
        """Create a 3-second MP3, force chunking via small max_bytes, and verify offsets + cleanup."""
        import subprocess

        ffmpeg_bin = transcript.resolve_ffmpeg_path()
        sample_mp3 = tmp_path / "three_sec.mp3"
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=3",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-b:a",
                "32k",
                str(sample_mp3),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

        chunks = transcript._split_audio_chunks(sample_mp3, ffmpeg_bin=ffmpeg_bin, chunk_seconds=1)
        assert len(chunks) >= 2
        assert chunks[0][1] == 0.0
        assert chunks[1][1] > 0.5
        for chunk_path, _ in chunks:
            assert chunk_path.is_file()
            chunk_path.unlink()



@pytest.mark.integration
def test_live_captioned_youtube_video() -> None:
    """Live Tier 1 check against 'Me at the zoo' (jNQXAC9IVRw)."""
    segments = transcript.get_transcript("https://www.youtube.com/watch?v=jNQXAC9IVRw")
    assert len(segments) > 0
    assert all({"start", "duration", "text"} <= set(s.keys()) for s in segments)


@pytest.mark.integration
def test_live_uncaptioned_youtube_video_groq_fallback() -> None:
    """Live Tier 2 check if GROQ_API_KEY is configured and a non-captioned URL is provided."""
    if not os.getenv("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY not set in environment; skipping live Groq Whisper test.")
    url = os.getenv("TEST_UNCAPTIONED_YOUTUBE_URL")
    if not url:
        pytest.skip("TEST_UNCAPTIONED_YOUTUBE_URL not set; skipping live uncaptioned YouTube test.")
    segments = transcript.get_transcript(url)
    assert len(segments) > 0
    assert all({"start", "duration", "text"} <= set(s.keys()) for s in segments)
