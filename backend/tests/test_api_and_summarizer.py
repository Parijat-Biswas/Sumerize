"""Unit and FastAPI integration tests for summarizer, models, and main.py."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.models import Chapter, VideoSummary
from backend.services import summarizer


class TestSummarizerFormattingAndParsing:
    def test_format_transcript_for_llm_preserves_ocr_annotations(self) -> None:
        segments = [
            {"start": 5.0, "duration": 2.0, "text": "Hello everyone."},
            {"start": 6.5, "duration": 0.0, "text": "[Screen OCR at 00:07: pip install fastapi]"},
            {"start": 3665.0, "duration": 3.0, "text": "Over one hour mark."},
        ]
        formatted = summarizer.format_transcript_for_llm(segments)
        assert formatted == (
            "[00:05] Hello everyone.\n"
            "[Screen OCR at 00:07: pip install fastapi]\n"
            "[01:01:05] Over one hour mark."
        )

    def test_parse_raw_transcript_supports_timestamped_and_plain_lines(self) -> None:
        raw = "[00:10] Intro topic\n01:25 Deep dive\nPlain line without timestamp"
        parsed = summarizer.parse_raw_transcript(raw)
        assert parsed[0] == {"start": 10.0, "duration": 0.0, "text": "Intro topic"}
        assert parsed[1] == {"start": 85.0, "duration": 0.0, "text": "Deep dive"}
        assert parsed[2]["text"] == "Plain line without timestamp"
        assert float(parsed[2]["start"]) == 90.0

    def test_summarize_transcript_calls_gemini_38_flash_with_schema(self) -> None:
        expected = VideoSummary(
            title="FastAPI Intro",
            tldr="A quick overview of FastAPI setup.",
            key_takeaways=["Install FastAPI", "Run uvicorn"],
            chapters=[
                Chapter(
                    timestamp_seconds=0,
                    formatted_time="00:00",
                    heading="Setup",
                    summary="Installing dependencies.",
                )
            ],
            extracted_code_or_commands=["pip install fastapi"],
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(parsed=expected)

        segments = [
            {"start": 0.0, "duration": 3.0, "text": "Let us set up FastAPI."},
            {"start": 1.5, "duration": 0.0, "text": "[Screen OCR at 00:02: pip install fastapi]"},
        ]
        result = summarizer.summarize_transcript(segments, genai_client=mock_client)

        assert result == expected
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        assert call_kwargs["model"] == "gemini-3.8-flash"
        assert call_kwargs["config"].response_mime_type == "application/json"
        assert call_kwargs["config"].response_schema is VideoSummary

    def test_summarize_falls_back_on_transient_server_error(self) -> None:
        from google.genai import errors

        expected = VideoSummary(
            title="Fallback Model OK",
            tldr="Succeeded via fallback flash model.",
            key_takeaways=["Handled 503"],
            chapters=[],
            extracted_code_or_commands=None,
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            errors.ServerError(503, {"error": {"code": 503, "message": "UNAVAILABLE"}}, None),
            SimpleNamespace(parsed=expected),
        ]

        segments = [{"start": 0.0, "duration": 2.0, "text": "Testing fallback."}]
        result = summarizer.summarize_transcript(segments, genai_client=mock_client)

        assert result == expected
        called_models = [c.kwargs["model"] for c in mock_client.models.generate_content.call_args_list]
        assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash"]


class TestFastAPIEndpoints:
    def test_health_and_swagger_docs(self) -> None:
        client = TestClient(app)
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] in {"ok", "degraded"}
        assert "ffmpeg_available" in body

        docs = client.get("/docs")
        assert docs.status_code == 200
        schema = client.get("/openapi.json")
        assert schema.status_code == 200
        paths = schema.json()["paths"]
        assert "/api/summarize" in paths
        assert "/api/summarize-file" in paths

    def test_summarize_rejects_empty_payload(self) -> None:
        client = TestClient(app)
        resp = client.post("/api/summarize", json={})
        assert resp.status_code == 422

    def test_summarize_youtube_url_pipeline(self) -> None:
        client = TestClient(app)
        fake_summary = VideoSummary(
            title="Python Demo",
            tldr="Demonstrates hello world in PyCharm.",
            key_takeaways=["Create app.py", "Use print()"],
            chapters=[
                Chapter(
                    timestamp_seconds=0,
                    formatted_time="00:00",
                    heading="Hello World",
                    summary="Running print in PyCharm.",
                )
            ],
            extracted_code_or_commands=['print("Hello World")'],
        )
        raw_segments = [{"start": 0.0, "duration": 2.0, "text": "Look at this code."}]
        ocr_segments = [
            {"start": 0.0, "duration": 2.0, "text": "Look at this code."},
            {"start": 1.5, "duration": 0.0, "text": '[Screen OCR at 00:02: print("Hello World")]'},
        ]

        with (
            patch("backend.main.get_transcript_with_source", return_value=(raw_segments, "youtube_captions")),
            patch("backend.main.enrich_transcript_with_vision", return_value=ocr_segments),
            patch("backend.main.summarize_transcript", return_value=fake_summary),
        ):
            resp = client.post(
                "/api/summarize",
                json={"youtube_url": "https://www.youtube.com/watch?v=kqtD5dpn9C8"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["video_id"] == "kqtD5dpn9C8"
        assert data["source"] == "youtube_captions"
        assert data["ocr_annotations_count"] == 1
        assert data["summary"]["title"] == "Python Demo"

    def test_summarize_falls_back_to_raw_transcript_if_youtube_blocked(self) -> None:
        client = TestClient(app)
        fake_summary = VideoSummary(
            title="Fallback Summary",
            tldr="Summarized from pasted raw transcript.",
            key_takeaways=["Fallback works"],
            chapters=[],
            extracted_code_or_commands=None,
        )

        with (
            patch("backend.main.get_transcript_with_source", side_effect=RuntimeError("YouTube 429")),
            patch("backend.main.summarize_transcript", return_value=fake_summary),
        ):
            resp = client.post(
                "/api/summarize",
                json={
                    "youtube_url": "https://www.youtube.com/watch?v=kqtD5dpn9C8",
                    "raw_transcript": "[00:05] Fallback transcript content.",
                },
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["source"] == "raw_transcript"
        assert data["summary"]["title"] == "Fallback Summary"

    def test_summarize_file_endpoint_cleans_up_upload(self) -> None:
        client = TestClient(app)
        fake_summary = VideoSummary(
            title="Local Audio Note",
            tldr="Summary of uploaded audio.",
            key_takeaways=["Key point 1"],
            chapters=[],
            extracted_code_or_commands=None,
        )
        seen_paths = []

        def fake_get_transcript(local_file_path=None, **_kwargs):
            seen_paths.append(local_file_path)
            assert local_file_path.is_file()
            return [{"start": 0.0, "duration": 2.0, "text": "Uploaded speech"}], "local_file"

        with (
            patch("backend.main.get_transcript_with_source", side_effect=fake_get_transcript),
            patch("backend.main.summarize_transcript", return_value=fake_summary),
        ):
            resp = client.post(
                "/api/summarize-file",
                files={"file": ("clip.mp3", b"fake-mp3-data", "audio/mpeg")},
                data={"enable_vision": "true"},
            )

        assert resp.status_code == 200
        assert resp.json()["source"] == "local_file"
        assert len(seen_paths) == 1
        assert not seen_paths[0].exists()


    def test_summarize_logs_traceback_on_502(self, caplog: pytest.LogCaptureFixture) -> None:
        client = TestClient(app)
        with (
            patch("backend.main.get_transcript_with_source", return_value=([{"start": 0.0, "duration": 1.0, "text": "hi"}], "youtube_captions")),
            patch("backend.main.enrich_transcript_with_vision", return_value=[{"start": 0.0, "duration": 1.0, "text": "hi"}]),
            patch("backend.main.summarize_transcript", side_effect=ValueError("Simulated Gemini 400")),
        ):
            with caplog.at_level("ERROR", logger="backend.main"):
                resp = client.post(
                    "/api/summarize",
                    json={"youtube_url": "https://www.youtube.com/watch?v=jNQXAC9IVRw"},
                )
        assert resp.status_code == 502
        assert "External Gemini summarization step failed." in caplog.text
        assert "Simulated Gemini 400" in caplog.text


@pytest.mark.integration
def test_live_gemini_summarization() -> None:
    if not os.getenv("GEMINI_API_KEY"):
        pytest.skip("GEMINI_API_KEY not set; skipping live Gemini test.")
    segments = [
        {"start": 0.0, "duration": 4.0, "text": "Today we build a FastAPI microservice."},
        {"start": 4.0, "duration": 0.0, "text": "[Screen OCR at 00:04: pip install fastapi uvicorn]"},
        {"start": 10.0, "duration": 4.0, "text": "Start the server on port 8000."},
    ]
    res = summarizer.summarize_transcript(segments)
    assert res.title
    assert res.tldr
    assert len(res.key_takeaways) >= 1
