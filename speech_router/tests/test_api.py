"""API tests in offline mock mode: routing decisions, response shape, validation."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from speech_router.app import create_app
from speech_router.mock import (
    MOCK_FOREIGN_TRANSCRIPT,
    MOCK_HINDI_TRANSCRIPT,
    MOCK_TELUGU_TRANSCRIPT,
)

from .helpers import make_settings

EXPECTED_KEYS = {
    "transcript",
    "provider",
    "model",
    "model_id",
    "mode",
    "language",
    "route",
    "latency_ms",
    "duration_ms",
}


def post_audio(client: TestClient, wav: bytes, **form: Any) -> Any:
    """POST a WAV file plus optional form fields to ``/api/transcribe``."""
    data = {key: value for key, value in form.items() if value is not None}
    return client.post(
        "/api/transcribe", files={"file": ("clip.wav", wav, "audio/wav")}, data=data
    )


# ------------------------------------------------------------------ routing via API
@pytest.mark.parametrize(
    ("form", "expected_mode", "expected_route", "expected_model_id", "expected_language"),
    [
        # auto + Indic -> SraVaani
        ({"mode": "auto", "language": "hi"}, "auto", "indic", "mock-indic", "hi"),
        ({"language": "te"}, "auto", "indic", "mock-indic", "te"),
        ({"language": "gu-IN"}, "auto", "indic", "mock-indic", "gu"),
        ({"language": "HINDI"}, "auto", "indic", "mock-indic", "hi"),
        # auto + English / other / missing -> Cohere
        ({"mode": "auto", "language": "en"}, "auto", "foreign", "mock-foreign", "en"),
        ({"language": "en-US"}, "auto", "foreign", "mock-foreign", "en"),
        ({"language": "fr"}, "auto", "foreign", "mock-foreign", "fr"),
        ({}, "auto", "foreign", "mock-foreign", None),
        # explicit indic always wins, even for English
        ({"mode": "indic", "language": "en"}, "indic", "indic", "mock-indic", "en"),
        ({"mode": "indic"}, "indic", "indic", "mock-indic", None),
        # explicit foreign always wins, even for Hindi
        ({"mode": "foreign", "language": "hi"}, "foreign", "foreign", "mock-foreign", "hi"),
        ({"mode": "foreign", "language": "te"}, "foreign", "foreign", "mock-foreign", "te"),
        # case-insensitive mode
        ({"mode": "INDIC", "language": "en"}, "indic", "indic", "mock-indic", "en"),
    ],
)
def test_transcribe_routing_decisions(
    client: TestClient,
    wav_16k: bytes,
    form: dict[str, Any],
    expected_mode: str,
    expected_route: str,
    expected_model_id: str,
    expected_language: str | None,
) -> None:
    response = post_audio(client, wav_16k, **form)
    assert response.status_code == 200, response.text
    body = response.json()

    assert set(body) == EXPECTED_KEYS
    assert body["provider"] == "mock"
    assert body["mode"] == expected_mode
    assert body["route"] == expected_route
    assert body["model_id"] == expected_model_id
    assert body["language"] == expected_language
    assert body["duration_ms"] == 500
    assert isinstance(body["latency_ms"], (int, float)) and body["latency_ms"] >= 0
    assert body["transcript"]


def test_mock_transcripts_by_route_and_language(client: TestClient, wav_16k: bytes) -> None:
    hindi = post_audio(client, wav_16k, language="hi").json()
    assert hindi["transcript"] == MOCK_HINDI_TRANSCRIPT == "नमस्ते, यह स्पीच राउटर का परीक्षण है।"
    assert (hindi["model"], hindi["model_id"]) == ("Mock SraVaani", "mock-indic")

    telugu = post_audio(client, wav_16k, language="te").json()
    assert telugu["transcript"] == MOCK_TELUGU_TRANSCRIPT == "నమస్తే, ఇది స్పీచ్ రౌటర్ పరీక్ష."
    assert (telugu["model"], telugu["model_id"]) == ("Mock SraVaani", "mock-indic")

    # Explicit indic with no language hint falls back to the Hindi sample.
    indic_default = post_audio(client, wav_16k, mode="indic").json()
    assert indic_default["transcript"] == MOCK_HINDI_TRANSCRIPT

    english = post_audio(client, wav_16k, language="en").json()
    assert english["transcript"] == MOCK_FOREIGN_TRANSCRIPT
    assert (english["model"], english["model_id"]) == ("Mock Cohere", "mock-foreign")


def test_mock_accepts_silence_and_reports_its_duration(
    client: TestClient, wav_silence_16k: bytes
) -> None:
    body = post_audio(client, wav_silence_16k, language="en").json()
    assert body["duration_ms"] == 250
    assert body["transcript"] == MOCK_FOREIGN_TRANSCRIPT


# ------------------------------------------------------------------ health / models
def test_health_reports_mock_mode_and_missing_hex(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"  # mock keeps the service usable without Hex
    assert body["service"] == "speech-router"
    assert body["mode"] == "auto"
    assert body["mock_enabled"] is True
    assert body["default_provider"] == "mock"
    assert isinstance(body["ffmpeg_available"], bool)
    hex_info = body["hex"]
    assert hex_info["reachable"] is False
    assert hex_info["models"] is None
    assert hex_info["base_url"] is None
    assert "local-api.json" in hex_info["error"]
    assert "AFFECTAR_SPEECH_MOCK=1" in hex_info["hint"]


def test_models_endpoint_lists_controllers(client: TestClient) -> None:
    body = client.get("/api/models").json()
    assert body["mode"] == "auto"
    assert body["mock_enabled"] is True
    assert body["default_provider"] == "mock"
    assert "hi" in body["indic_languages"] and "te" in body["indic_languages"]
    assert "en" not in body["indic_languages"]

    indic = body["controllers"]["indic"]
    assert indic == {
        "model": "SraVaani-Q8",
        "model_id": "custom-4d5a80ac254fcd52",
        "configured_model_ids": ["custom-4d5a80ac254fcd52"],
        "available": None,
    }
    foreign = body["controllers"]["foreign"]
    assert foreign == {
        "model": "Cohere Transcribe",
        "model_id": "cohere_transcribe",
        "configured_model_ids": ["cohere_transcribe", "cohere_transcribe_2_nano"],
        "available": None,
    }
    assert body["hex"] == {"reachable": False, "models": None, "error": body["hex"]["error"]}
    assert "local-api.json" in body["hex"]["error"]


# ------------------------------------------------------------------ mode toggle
def test_mode_get_post_and_per_request_override(client: TestClient, wav_16k: bytes) -> None:
    assert client.get("/api/mode").json() == {"mode": "auto"}

    response = client.post("/api/mode", json={"mode": "indic"})
    assert response.status_code == 200
    assert response.json() == {"mode": "indic"}
    assert client.get("/api/mode").json() == {"mode": "indic"}
    assert client.get("/api/health").json()["mode"] == "indic"
    assert client.get("/api/models").json()["mode"] == "indic"

    # Stored mode applies to requests that omit `mode`.
    body = post_audio(client, wav_16k, language="en").json()
    assert body["mode"] == "indic" and body["route"] == "indic"

    # A per-request override wins for that request only.
    body = post_audio(client, wav_16k, mode="foreign", language="hi").json()
    assert body["mode"] == "foreign" and body["route"] == "foreign"
    assert client.get("/api/mode").json() == {"mode": "indic"}

    assert client.post("/api/mode", json={"mode": "AUTO"}).json() == {"mode": "auto"}


def test_mode_post_rejects_invalid_mode(client: TestClient) -> None:
    response = client.post("/api/mode", json={"mode": "klingon"})
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_mode"
    assert "auto, indic, foreign" in detail["message"]
    assert client.get("/api/mode").json() == {"mode": "auto"}

    assert client.post("/api/mode", json={}).status_code == 422


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize(
    ("form", "expected_code"),
    [
        ({"mode": "klingon"}, "invalid_mode"),
        ({"provider": "cloud"}, "invalid_provider"),
        ({"language": "not a language!"}, "invalid_language"),
        ({"model": "bad model id"}, "invalid_model"),
    ],
)
def test_transcribe_validation_errors(
    client: TestClient, wav_16k: bytes, form: dict[str, str], expected_code: str
) -> None:
    response = post_audio(client, wav_16k, **form)
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert detail["code"] == expected_code
    assert detail["message"]


def test_empty_file_is_rejected(client: TestClient) -> None:
    response = post_audio(client, b"", language="en")
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "empty_audio"


def test_missing_file_is_a_validation_error(client: TestClient) -> None:
    response = client.post("/api/transcribe", data={"language": "en"})
    assert response.status_code == 422


def test_file_too_large_returns_413(tmp_path: Path, wav_16k: bytes) -> None:
    settings = make_settings(tmp_path, max_upload_mb=0.001)  # 1048 bytes
    with TestClient(create_app(settings)) as client:
        response = post_audio(client, wav_16k, language="en")
    assert response.status_code == 413
    detail = response.json()["detail"]
    assert detail["code"] == "file_too_large"
    assert "0.001 MB" in detail["message"]


def test_provider_mock_override_works_without_mock_env(tmp_path: Path, wav_16k: bytes) -> None:
    settings = make_settings(tmp_path, mock=False)
    with TestClient(create_app(settings)) as client:
        response = post_audio(client, wav_16k, provider="mock", language="te")
    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "mock"
    assert body["route"] == "indic"
    assert body["transcript"] == MOCK_TELUGU_TRANSCRIPT


def test_cors_allows_any_origin(client: TestClient) -> None:
    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers.get("access-control-allow-origin") == "*"


# ------------------------------------------------------------------ conversion via API
def test_non_target_audio_is_converted_before_mock_transcription(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wav_8k_stereo: bytes, wav_16k: bytes
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(cmd, 0, stdout=wav_16k, stderr=b"")

    monkeypatch.setattr("speech_router.audio.subprocess.run", fake_run)
    with TestClient(create_app(make_settings(tmp_path))) as client:
        response = post_audio(client, wav_8k_stereo, language="en")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["duration_ms"] == 500  # measured from the converted WAV, not the 250 ms input
    assert body["transcript"] == MOCK_FOREIGN_TRANSCRIPT


def test_conversion_failure_returns_clear_400(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wav_8k_stereo: bytes
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"Invalid data found when processing input")

    monkeypatch.setattr("speech_router.audio.subprocess.run", fake_run)
    with TestClient(create_app(make_settings(tmp_path))) as client:
        response = post_audio(client, wav_8k_stereo, language="en")
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "audio_conversion_failed"
    assert "Invalid data found" in detail["message"]
    assert "hint" in detail
