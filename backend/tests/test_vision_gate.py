"""Unit and integration tests for backend.services.vision_gate."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

from backend.services import transcript, vision_gate


class TestGate1AndGate2:
    def test_deictic_cue_triggers_and_injects_ocr_after_segment(self) -> None:
        segments = [
            {"start": 0.0, "duration": 3.0, "text": "Welcome to the Python tutorial."},
            {"start": 4.0, "duration": 3.0, "text": "Look at this code right here."},
            {"start": 8.0, "duration": 3.0, "text": "It defines the main entrypoint."},
        ]

        with (
            patch.object(vision_gate, "resolve_video_stream_url", return_value="https://stream.invalid/v.mp4") as mock_resolve,
            patch.object(vision_gate, "grab_frame_in_memory", return_value=b"jpeg-bytes") as mock_grab,
            patch.object(vision_gate, "run_ocr_on_bytes", return_value="def main(): return 42"),
        ):
            enriched = vision_gate.enrich_transcript_with_vision(
                segments,
                youtube_url="https://www.youtube.com/watch?v=x7X9w_GIm1s",
                ffmpeg_bin="ffmpeg",
            )

        mock_resolve.assert_called_once()
        mock_grab.assert_called_once_with("https://stream.invalid/v.mp4", 5.5, ffmpeg_bin="ffmpeg")
        assert len(enriched) == 4
        assert enriched[1]["text"] == "Look at this code right here."
        assert enriched[2] == {
            "start": 5.5,
            "duration": 0.0,
            "text": "[Screen OCR at 00:06: def main(): return 42]",
        }

    def test_silence_gap_triggers_only_at_or_above_6_seconds(self) -> None:
        segments = [
            {"start": 0.0, "duration": 2.0, "text": "Now watch the terminal."},
            {"start": 7.5, "duration": 2.0, "text": "Okay that finished."},  # 5.5s gap -> NO trigger
            {"start": 16.0, "duration": 2.0, "text": "Now look closely."},  # 6.5s gap after 9.5 -> trigger
        ]

        with (
            patch.object(vision_gate, "resolve_video_stream_url", return_value="https://stream.invalid/v.mp4"),
            patch.object(vision_gate, "grab_frame_in_memory", return_value=b"jpeg-bytes") as mock_grab,
            patch.object(vision_gate, "run_ocr_on_bytes", return_value="SERVER READY"),
        ):
            enriched = vision_gate.enrich_transcript_with_vision(
                segments,
                youtube_url="https://www.youtube.com/watch?v=x7X9w_GIm1s",
                ffmpeg_bin="ffmpeg",
            )

        # Gap between seg 1 (end=9.5) and seg 2 (start=16.0) is 6.5s -> frame at 9.5 + 1.5 = 11.0s
        # Note: seg 2 has no deictic cue ("look closely" is not in DEICTIC_CUES)
        mock_grab.assert_called_once_with("https://stream.invalid/v.mp4", 11.0, ffmpeg_bin="ffmpeg")
        assert any("[Screen OCR at 00:11: SERVER READY]" in str(s["text"]) for s in enriched)

    def test_15_second_cooldown_blocks_duplicate_triggers_and_caches_stream_url(self) -> None:
        segments = [
            {"start": 10.0, "duration": 2.0, "text": "Look at this diagram."},
            {"start": 18.0, "duration": 2.0, "text": "Notice how it flows right here."},  # +8s -> blocked
            {"start": 26.0, "duration": 2.0, "text": "On this slide we have more."},  # +16s -> allowed
        ]

        with (
            patch.object(vision_gate, "resolve_video_stream_url", return_value="https://stream.invalid/v.mp4") as mock_resolve,
            patch.object(vision_gate, "grab_frame_in_memory", return_value=b"jpeg-bytes") as mock_grab,
            patch.object(vision_gate, "run_ocr_on_bytes", return_value="Architecture Box"),
        ):
            enriched = vision_gate.enrich_transcript_with_vision(
                segments,
                youtube_url="https://www.youtube.com/watch?v=x7X9w_GIm1s",
                ffmpeg_bin="ffmpeg",
            )

        # Stream URL resolved only once across multiple Gate 3 captures
        mock_resolve.assert_called_once()
        assert mock_grab.call_count == 2
        assert [s["start"] for s in enriched if "[Screen OCR" in str(s["text"])] == [11.5, 27.5]

    def test_gate2_skips_self_contained_metrics_and_commands(self) -> None:
        segments = [
            {"start": 0.0, "duration": 3.0, "text": "As you can see, latency dropped to 42ms and accuracy hit 98.5%."},
            {"start": 20.0, "duration": 3.0, "text": "Run this command in your shell: pip install fastapi"},
        ]

        with (
            patch.object(vision_gate, "resolve_video_stream_url") as mock_resolve,
            patch.object(vision_gate, "grab_frame_in_memory") as mock_grab,
        ):
            enriched = vision_gate.enrich_transcript_with_vision(
                segments,
                youtube_url="https://www.youtube.com/watch?v=x7X9w_GIm1s",
                ffmpeg_bin="ffmpeg",
            )

        mock_resolve.assert_not_called()
        mock_grab.assert_not_called()
        assert enriched == segments

    def test_short_ocr_output_under_6_chars_is_ignored(self) -> None:
        segments = [{"start": 5.0, "duration": 2.0, "text": "Look at the screen."}]
        with (
            patch.object(vision_gate, "resolve_video_stream_url", return_value="https://stream.invalid/v.mp4"),
            patch.object(vision_gate, "grab_frame_in_memory", return_value=b"jpeg-bytes"),
            patch.object(vision_gate, "run_ocr_on_bytes", return_value="12:00"),  # len == 5
        ):
            enriched = vision_gate.enrich_transcript_with_vision(
                segments,
                youtube_url="https://www.youtube.com/watch?v=x7X9w_GIm1s",
                ffmpeg_bin="ffmpeg",
            )
        assert enriched == segments


class TestGate3InMemoryFfmpegAndRapidOCR:
    def test_in_memory_frame_grab_and_rapidocr_writes_no_image_files(self, tmp_path: Path) -> None:
        """Create a synthetic local MP4 with text, run full Gate 1-3 in RAM, assert 0 images on disk."""
        ffmpeg_bin = transcript.resolve_ffmpeg_path()

        # Create a 3-second local video from an in-memory generated PNG piped to ffmpeg
        img = Image.new("RGB", (640, 180), "white")
        draw = ImageDraw.Draw(img)
        draw.text((40, 70), "uvicorn backend.main:app --reload", fill="black")

        import io

        png_buf = io.BytesIO()
        img.save(png_buf, format="PNG")
        video_path = tmp_path / "tutorial.mp4"

        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-loop",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-i",
                "pipe:0",
                "-t",
                "3",
                "-pix_fmt",
                "yuv420p",
                str(video_path),
            ],
            input=png_buf.getvalue(),
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr.decode(errors="replace")

        segments = [
            {"start": 0.0, "duration": 2.5, "text": "Look at this command on the screen."},
        ]
        files_before = set(tmp_path.iterdir())
        enriched = vision_gate.enrich_transcript_with_vision(
            segments,
            local_file_path=video_path,
            ffmpeg_bin=ffmpeg_bin,
        )
        files_after = set(tmp_path.iterdir())

        assert files_before == files_after  # Zero image files written to disk
        assert len(enriched) == 2
        ocr_text = str(enriched[1]["text"])
        assert ocr_text.startswith("[Screen OCR at 00:02:")
        assert "uvicorn" in ocr_text.lower()


@pytest.mark.integration
def test_live_coding_tutorial_video_vision_gate() -> None:
    """Live test on a real YouTube coding/tutorial video using Tier 1 captions + Gate 1-3."""
    url = "https://www.youtube.com/watch?v=kqtD5dpn9C8"  # Programming with Mosh: Python for Beginners
    segments = transcript.get_transcript(url)
    assert len(segments) > 160

    # Slice around ~04:50 where the instructor demos running code in the IDE
    sample_segments = segments[135:160]
    enriched = vision_gate.enrich_transcript_with_vision(sample_segments, youtube_url=url)
    ocr_entries = [s for s in enriched if str(s["text"]).startswith("[Screen OCR at ")]
    assert len(enriched) > len(sample_segments)
    assert len(ocr_entries) >= 1
