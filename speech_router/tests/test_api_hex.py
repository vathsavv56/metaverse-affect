"""Hex-provider orchestration tests using FakeHexClient (no network) and real missing discovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from speech_router.app import create_app
from speech_router.errors import SpeechRouterError
from speech_router.hex_client import HexAPIError, HexTranscript

from .helpers import FakeHexClient, make_settings
from .test_api import post_audio

SRAVAANI_ID = "custom-4d5a80ac254fcd52"
NANO_ID = "cohere_transcribe_2_nano"


def hex_client(tmp_path: Path, fake: FakeHexClient, **overrides: Any) -> TestClient:
    settings = make_settings(tmp_path, mock=False, **overrides)
    return TestClient(create_app(settings, hex_client=fake))


def test_auto_english_routes_to_cohere_and_forwards_wav_untouched(
    tmp_path: Path, wav_16k: bytes
) -> None:
    fake = FakeHexClient(models=["cohere_transcribe", NANO_ID])
    with hex_client(tmp_path, fake) as client:
        response = post_audio(client, wav_16k, language="en")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"] == "hex"
    assert body["route"] == "foreign"
    assert body["model_id"] == "cohere_transcribe"
    assert body["model"] == "Cohere Transcribe"
    assert body["transcript"] == "hex transcript from cohere_transcribe"
    assert body["duration_ms"] == 1234
    assert body["mode"] == "auto" and body["language"] == "en"
    assert len(fake.calls) == 1
    assert fake.calls[0]["model_id"] == "cohere_transcribe"
    assert fake.calls[0]["language"] == "en"
    assert fake.calls[0]["wav"] == wav_16k  # already 16 kHz mono PCM WAV: byte-identical passthrough


def test_auto_hindi_routes_to_sravaani_when_installed(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(models=["cohere_transcribe", SRAVAANI_ID])
    with hex_client(tmp_path, fake) as client:
        body = post_audio(client, wav_16k, language="hi").json()

    assert body["provider"] == "hex"
    assert body["route"] == "indic"
    assert body["model_id"] == SRAVAANI_ID
    assert body["model"] == "SraVaani-Q8"
    assert body["language"] == "hi"
    assert [call["model_id"] for call in fake.calls] == [SRAVAANI_ID]
    assert fake.calls[0]["language"] == "hi"
    assert body["duration_ms"] == 1234


def test_hex_duration_falls_back_to_wav_duration_when_absent(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(
        models=["cohere_transcribe"],
        transcripts={"cohere_transcribe": HexTranscript(transcript="hi", duration_ms=None)},
    )
    with hex_client(tmp_path, fake) as client:
        body = post_audio(client, wav_16k, language="en").json()
    assert body["transcript"] == "hi"
    assert body["duration_ms"] == 500


def test_auto_hindi_without_sravaani_returns_clear_503(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(models=["cohere_transcribe", NANO_ID])
    with hex_client(tmp_path, fake) as client:
        response = post_audio(client, wav_16k, language="hi")

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "model_unavailable"
    assert detail["route"] == "indic"
    assert detail["configured_models"] == [SRAVAANI_ID]
    assert detail["available_models"] == ["cohere_transcribe", NANO_ID]
    assert "setup_hex_sravaani" in detail["hint"]
    assert "custom-4d5a80ac254fcd52" in detail["message"]
    assert fake.calls == []  # never sends a doomed request to Hex


def test_foreign_falls_back_to_nano_when_primary_is_missing(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(models=[NANO_ID])
    with hex_client(tmp_path, fake) as client:
        body = post_audio(client, wav_16k, language="en").json()

    assert body["model_id"] == NANO_ID
    assert body["model"] == "Cohere Transcribe 2 Nano"
    assert body["provider"] == "hex"
    assert [call["model_id"] for call in fake.calls] == [NANO_ID]


def test_indic_fallback_models_can_be_configured(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(models=["custom-fallback123"])
    with hex_client(tmp_path, fake, hex_indic_fallbacks=("custom-fallback123",)) as client:
        body = post_audio(client, wav_16k, language="te").json()
    assert body["model_id"] == "custom-fallback123"
    assert body["model"] == "SraVaani-Q8"
    assert body["route"] == "indic" and body["language"] == "te"


def test_runtime_fallback_when_models_list_is_unknown(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(
        models=None,
        transcripts={"cohere_transcribe": HexAPIError(404, "model_not_found", "model missing")},
    )
    with hex_client(tmp_path, fake) as client:
        response = post_audio(client, wav_16k, language="en")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_id"] == NANO_ID
    assert [call["model_id"] for call in fake.calls] == ["cohere_transcribe", NANO_ID]


def test_runtime_fallback_after_connection_drop(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(
        models=None,
        transcripts={
            "cohere_transcribe": SpeechRouterError(
                "hex_unavailable", "Could not reach Hex", status_code=503
            )
        },
    )
    with hex_client(tmp_path, fake) as client:
        response = post_audio(client, wav_16k, language="en")

    assert response.status_code == 200, response.text
    assert response.json()["model_id"] == NANO_ID
    assert [call["model_id"] for call in fake.calls] == ["cohere_transcribe", NANO_ID]


def test_connection_drop_on_last_candidate_is_reported_as_503(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(
        models=["cohere_transcribe"],
        transcripts={
            "cohere_transcribe": SpeechRouterError(
                "hex_unavailable", "Could not reach Hex", status_code=503
            )
        },
    )
    with hex_client(tmp_path, fake) as client:
        response = post_audio(client, wav_16k, language="en")

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "hex_unavailable"
    assert len(fake.calls) == 1


def test_all_candidates_rejected_returns_model_unavailable(tmp_path: Path, wav_16k: bytes) -> None:
    rejected = HexAPIError(400, "invalid_model", "model is not installed")
    fake = FakeHexClient(
        models=None, transcripts={"cohere_transcribe": rejected, NANO_ID: rejected}
    )
    with hex_client(tmp_path, fake) as client:
        response = post_audio(client, wav_16k, language="en")

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "model_unavailable"
    assert detail["route"] == "foreign"
    assert detail["configured_models"] == ["cohere_transcribe", NANO_ID]
    assert detail["upstream_code"] == "invalid_model"
    assert "available_models" not in detail
    assert [call["model_id"] for call in fake.calls] == ["cohere_transcribe", NANO_ID]


def test_non_model_upstream_error_becomes_502_without_fallback(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(
        models=["cohere_transcribe", NANO_ID],
        transcripts={"cohere_transcribe": HexAPIError(500, "internal_error", "boom")},
    )
    with hex_client(tmp_path, fake) as client:
        response = post_audio(client, wav_16k, language="en")

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["code"] == "hex_error"
    assert detail["upstream_status"] == 500
    assert detail["upstream_code"] == "internal_error"
    assert "boom" in detail["message"]
    assert [call["model_id"] for call in fake.calls] == ["cohere_transcribe"]


def test_hex_timeout_becomes_504(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(
        models=["cohere_transcribe"],
        transcripts={
            "cohere_transcribe": SpeechRouterError(
                "hex_timeout", "Hex did not answer in time.", status_code=504
            )
        },
    )
    with hex_client(tmp_path, fake) as client:
        response = post_audio(client, wav_16k, language="en")

    assert response.status_code == 504
    assert response.json()["detail"]["code"] == "hex_timeout"


def test_explicit_model_override_skips_route_model_selection(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(models=["cohere_transcribe", NANO_ID])
    with hex_client(tmp_path, fake) as client:
        body = post_audio(client, wav_16k, language="hi", model=NANO_ID).json()

    assert body["provider"] == "hex"
    assert body["route"] == "indic"  # routing policy is unchanged by the model override
    assert body["mode"] == "auto" and body["language"] == "hi"
    assert body["model_id"] == NANO_ID
    assert body["model"] == "Cohere Transcribe 2 Nano"
    assert [call["model_id"] for call in fake.calls] == [NANO_ID]


def test_explicit_model_not_installed_returns_model_unavailable(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(models=["cohere_transcribe"])
    with hex_client(tmp_path, fake) as client:
        response = post_audio(client, wav_16k, language="en", model=NANO_ID)

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "model_unavailable"
    assert detail["requested_model"] == NANO_ID
    assert detail["available_models"] == ["cohere_transcribe"]
    assert fake.calls == []


def test_provider_mock_override_bypasses_hex(tmp_path: Path, wav_16k: bytes) -> None:
    fake = FakeHexClient(models=["cohere_transcribe"])
    with hex_client(tmp_path, fake) as client:
        body = post_audio(client, wav_16k, provider="mock", language="hi").json()
    assert body["provider"] == "mock"
    assert body["route"] == "indic"
    assert body["model_id"] == "mock-indic"
    assert fake.calls == []


def test_models_endpoint_reflects_hex_availability(tmp_path: Path) -> None:
    fake = FakeHexClient(models=[NANO_ID])
    with hex_client(tmp_path, fake) as client:
        body = client.get("/api/models").json()

    assert body["mode"] == "auto"
    assert body["mock_enabled"] is False
    assert body["default_provider"] == "hex"
    indic = body["controllers"]["indic"]
    assert indic == {
        "model": "SraVaani-Q8",
        "model_id": SRAVAANI_ID,
        "configured_model_ids": [SRAVAANI_ID],
        "available": False,
    }
    foreign = body["controllers"]["foreign"]
    assert foreign == {
        "model": "Cohere Transcribe 2 Nano",
        "model_id": NANO_ID,
        "configured_model_ids": ["cohere_transcribe", NANO_ID],
        "available": True,
    }
    assert body["hex"] == {"reachable": True, "models": [NANO_ID], "error": None}


def test_health_reports_hex_details_without_leaking_token(tmp_path: Path) -> None:
    fake = FakeHexClient(models=["cohere_transcribe", SRAVAANI_ID])
    with hex_client(tmp_path, fake) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["mode"] == "auto"
    assert body["mock_enabled"] is False
    assert body["default_provider"] == "hex"
    assert body["hex"] == {
        "reachable": True,
        "base_url": "http://127.0.0.1:59999",
        "api_version": "2",
        "hex_version": "3.9.1",
        "models": ["cohere_transcribe", SRAVAANI_ID],
        "models_error": None,
        "error": None,
        "hint": None,
    }
    assert "test-token" not in json.dumps(body)


def test_health_is_degraded_when_hex_is_unreachable(tmp_path: Path) -> None:
    fake = FakeHexClient(
        models=None, reachable=False, health_error="Could not connect to Hex at http://127.0.0.1:59999."
    )
    with hex_client(tmp_path, fake) as client:
        body = client.get("/api/health").json()
    assert body["status"] == "degraded"
    assert body["hex"]["reachable"] is False
    assert body["hex"]["models"] is None
    assert body["hex"]["error"].startswith("Could not connect to Hex")


def test_missing_hex_discovery_returns_503_with_setup_hint(tmp_path: Path, wav_16k: bytes) -> None:
    # Real HexClient, discovery path that cannot exist: no socket is ever opened.
    with TestClient(create_app(make_settings(tmp_path, mock=False))) as client:
        response = post_audio(client, wav_16k, language="en")
        health = client.get("/api/health").json()
        models = client.get("/api/models").json()

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["code"] == "hex_unavailable"
    assert "local-api.json" in detail["message"]
    assert "AFFECTAR_SPEECH_MOCK=1" in detail["hint"]
    assert health["status"] == "degraded"
    assert health["default_provider"] == "hex"
    assert health["hex"]["reachable"] is False
    assert health["hex"]["models"] is None
    assert models["controllers"]["indic"]["available"] is None
    assert models["hex"]["reachable"] is False


def test_provider_hex_override_wins_over_mock_env(tmp_path: Path, wav_16k: bytes) -> None:
    with TestClient(create_app(make_settings(tmp_path, mock=True))) as client:
        response = post_audio(client, wav_16k, provider="hex", language="en")
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "hex_unavailable"


def test_hex_transcription_with_discovery_file_present(tmp_path: Path, wav_16k: bytes) -> None:
    discovery = tmp_path / "local-api.json"
    discovery.write_text(
        json.dumps({"port": 51888, "token": "local-secret", "apiVersion": 2}), encoding="utf-8"
    )
    fake = FakeHexClient(models=[SRAVAANI_ID])
    with hex_client(tmp_path, fake, hex_discovery_path=discovery) as client:
        body = post_audio(client, wav_16k, language="hi").json()
    assert body["model_id"] == SRAVAANI_ID
    assert body["provider"] == "hex"


@pytest.mark.parametrize(
    ("form", "expected_model_id", "expected_route"),
    [
        ({"mode": "auto", "language": "hi"}, SRAVAANI_ID, "indic"),  # auto Indic -> SraVaani
        ({"mode": "auto", "language": "en"}, "cohere_transcribe", "foreign"),  # auto English -> Cohere
        ({"mode": "indic", "language": "en"}, SRAVAANI_ID, "indic"),  # explicit indic + en -> SraVaani
        ({"mode": "foreign", "language": "hi"}, "cohere_transcribe", "foreign"),  # foreign + hi -> Cohere
    ],
)
def test_required_routing_decisions_with_hex_models(
    tmp_path: Path,
    wav_16k: bytes,
    form: dict[str, str],
    expected_model_id: str,
    expected_route: str,
) -> None:
    fake = FakeHexClient(models=["cohere_transcribe", NANO_ID, SRAVAANI_ID])
    with hex_client(tmp_path, fake) as client:
        body = post_audio(client, wav_16k, **form).json()

    assert body["provider"] == "hex"
    assert body["model_id"] == expected_model_id
    assert body["route"] == expected_route
    assert body["language"] == form["language"]
    assert [call["model_id"] for call in fake.calls] == [expected_model_id]
    assert fake.calls[0]["language"] == form["language"]
