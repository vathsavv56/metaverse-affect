"""HexClient HTTP behaviour tests using a fake requests session (no network)."""

from __future__ import annotations

import json
from typing import Any

import pytest
import requests

from speech_router.config import Settings
from speech_router.errors import SpeechRouterError
from speech_router.hex_client import HexAPIError, HexClient, HexConnection

BASE = "http://127.0.0.1:59999"
TRANSCRIBE_URL = f"{BASE}/transcriptions"


class FakeResponse:
    """Minimal ``requests.Response`` stand-in."""

    def __init__(self, status_code: int = 200, payload: Any = None, text: str | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        if text is not None:
            self.text = text
        elif payload is not None:
            self.text = json.dumps(payload)
        else:
            self.text = ""

    def json(self) -> Any:
        if self._payload is None:
            raise ValueError("Response has no JSON body")
        return self._payload


class FakeSession:
    """Records calls and serves queued responses/exceptions per (method, url)."""

    def __init__(self, handlers: dict[tuple[str, str], Any]) -> None:
        self.handlers = dict(handlers)
        self.calls: list[dict[str, Any]] = []

    def _handle(self, method: str, url: str, **kwargs: Any) -> Any:
        self.calls.append({"method": method, "url": url, **kwargs})
        handler = self.handlers[(method, url)]
        if isinstance(handler, list):
            handler = handler.pop(0)
        if isinstance(handler, BaseException):
            raise handler
        return handler

    def get(self, url: str, **kwargs: Any) -> Any:
        return self._handle("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> Any:
        return self._handle("POST", url, **kwargs)


def make_conn() -> HexConnection:
    return HexConnection(base_url=BASE, token="tok-123", api_version="2", source="discovery")


def make_client(session: FakeSession) -> HexClient:
    settings = Settings(hex_timeout_s=7.5, hex_connect_timeout_s=1.5, hex_probe_timeout_s=1.0)
    return HexClient(settings, session=session)  # type: ignore[arg-type]


# ----------------------------------------------------------------------- health
def test_check_health_reads_version_and_api_version() -> None:
    session = FakeSession(
        {("GET", f"{BASE}/health"): FakeResponse(200, {"version": "3.9.1", "apiVersion": "2"})}
    )
    result = make_client(session).check_health(make_conn())
    assert result == {"reachable": True, "hex_version": "3.9.1", "api_version": "2", "error": None}
    call = session.calls[0]
    assert call["headers"]["Authorization"] == "Bearer tok-123"
    assert call["timeout"] == 1.0


def test_check_health_connection_error_is_not_raised() -> None:
    session = FakeSession({("GET", f"{BASE}/health"): requests.ConnectionError("connection refused")})
    result = make_client(session).check_health(make_conn())
    assert result["reachable"] is False
    assert "Could not connect to Hex" in result["error"]
    assert result["api_version"] == "2"  # discovery fallback kept


def test_check_health_unauthorized_is_reported() -> None:
    session = FakeSession({("GET", f"{BASE}/health"): FakeResponse(401, {"code": "unauthorized"})})
    result = make_client(session).check_health(make_conn())
    assert result["reachable"] is False
    assert "rejected the API token" in result["error"]


def test_check_health_falls_back_to_models_when_health_is_missing() -> None:
    session = FakeSession(
        {
            ("GET", f"{BASE}/health"): FakeResponse(404, {"code": "not_found"}),
            ("GET", f"{BASE}/models"): FakeResponse(200, [{"id": "cohere_transcribe", "installed": True}]),
        }
    )
    result = make_client(session).check_health(make_conn())
    assert result["reachable"] is True
    assert result["error"] is None


def test_check_health_server_error_is_reported() -> None:
    session = FakeSession(
        {("GET", f"{BASE}/health"): FakeResponse(500, {"code": "internal_error", "message": "boom"})}
    )
    result = make_client(session).check_health(make_conn())
    assert result["reachable"] is False
    assert "HTTP 500" in result["error"] and "boom" in result["error"]


# ----------------------------------------------------------------------- models
def test_probe_models_returns_only_installed_models() -> None:
    payload = [
        {"id": "parakeet_unified_en", "installed": True, "verified": True},
        {"id": "cohere_transcribe", "installed": True, "verified": True},
        {"id": "cohere_transcribe_2_nano", "installed": False, "verified": False},
    ]
    session = FakeSession({("GET", f"{BASE}/models"): FakeResponse(200, payload)})
    models, error = make_client(session).probe_models(make_conn())
    assert models == ["parakeet_unified_en", "cohere_transcribe"]
    assert error is None
    assert make_client(session).list_models(make_conn()) == models


def test_probe_models_error_returns_none_and_message() -> None:
    session = FakeSession(
        {("GET", f"{BASE}/models"): FakeResponse(404, {"code": "not_found", "message": "no route"})}
    )
    models, error = make_client(session).probe_models(make_conn())
    assert models is None
    assert "HTTP 404" in error and "no route" in error


def test_probe_models_rejects_non_json_and_unknown_shapes() -> None:
    session = FakeSession({("GET", f"{BASE}/models"): FakeResponse(200, text="<html>hi</html>")})
    models, error = make_client(session).probe_models(make_conn())
    assert models is None and "non-JSON" in error

    session = FakeSession({("GET", f"{BASE}/models"): FakeResponse(200, {"unexpected": True})})
    models, error = make_client(session).probe_models(make_conn())
    assert models is None and "unrecognised" in error


# ------------------------------------------------------------------ transcriptions
def test_transcribe_posts_wav_with_required_headers_and_params() -> None:
    session = FakeSession(
        {("POST", TRANSCRIBE_URL): FakeResponse(200, {"transcript": "hello world", "durationMs": 420})}
    )
    wav = b"RIFF\x00\x00\x00\x00WAVEfake-body"
    result = make_client(session).transcribe(
        make_conn(), wav, model_id="cohere_transcribe", language="en"
    )
    assert result.transcript == "hello world"
    assert result.duration_ms == 420

    call = session.calls[0]
    assert call["params"] == {"model": "cohere_transcribe", "language": "en"}
    assert call["data"] == wav
    assert call["headers"]["Authorization"] == "Bearer tok-123"
    assert call["headers"]["Content-Type"] == "audio/wav"
    assert call["headers"]["Content-Length"] == str(len(wav))
    assert call["timeout"] == (1.5, 7.5)


def test_transcribe_omits_language_when_not_given_and_accepts_processed_alias() -> None:
    session = FakeSession(
        {("POST", TRANSCRIBE_URL): FakeResponse(200, {"processed": "नमस्ते", "durationMs": 300.4})}
    )
    result = make_client(session).transcribe(
        make_conn(), b"wav", model_id="custom-4d5a80ac254fcd52", language=None
    )
    assert result.transcript == "नमस्ते"
    assert result.duration_ms == 300
    assert session.calls[0]["params"] == {"model": "custom-4d5a80ac254fcd52"}


def test_transcribe_empty_transcript_and_missing_duration() -> None:
    session = FakeSession({("POST", TRANSCRIBE_URL): FakeResponse(200, {"transcript": ""})})
    result = make_client(session).transcribe(make_conn(), b"wav", model_id="cohere_transcribe")
    assert result.transcript == ""
    assert result.duration_ms is None


def test_transcribe_error_json_becomes_hex_api_error() -> None:
    session = FakeSession(
        {("POST", TRANSCRIBE_URL): FakeResponse(404, {"code": "model_not_found"})}
    )
    with pytest.raises(HexAPIError) as excinfo:
        make_client(session).transcribe(make_conn(), b"wav", model_id="missing")
    error = excinfo.value
    assert error.upstream_status == 404
    assert error.upstream_code == "model_not_found"
    assert error.status_code == 502
    assert "model_not_found" in error.message


def test_transcribe_non_json_error_body_uses_http_status_code() -> None:
    session = FakeSession(
        {("POST", TRANSCRIBE_URL): FakeResponse(502, text="<html>bad gateway</html>")}
    )
    with pytest.raises(HexAPIError) as excinfo:
        make_client(session).transcribe(make_conn(), b"wav", model_id="cohere_transcribe")
    assert excinfo.value.upstream_status == 502
    assert excinfo.value.upstream_code == "http_502"


def test_transcribe_error_payload_with_http_200_becomes_hex_api_error() -> None:
    session = FakeSession(
        {("POST", TRANSCRIBE_URL): FakeResponse(200, {"code": "model_not_found", "message": "gone"})}
    )
    with pytest.raises(HexAPIError) as excinfo:
        make_client(session).transcribe(make_conn(), b"wav", model_id="missing")
    assert excinfo.value.upstream_code == "model_not_found"
    assert excinfo.value.upstream_message == "gone"


@pytest.mark.parametrize(
    "payload",
    [{"durationMs": 10}, {"transcript": 123}, ["not", "an", "object"]],
)
def test_transcribe_unusable_payloads_become_hex_bad_response(payload: Any) -> None:
    session = FakeSession({("POST", TRANSCRIBE_URL): FakeResponse(200, payload)})
    with pytest.raises(SpeechRouterError) as excinfo:
        make_client(session).transcribe(make_conn(), b"wav", model_id="cohere_transcribe")
    assert excinfo.value.code == "hex_bad_response"
    assert excinfo.value.status_code == 502


def test_transcribe_non_json_success_body_becomes_hex_bad_response() -> None:
    session = FakeSession({("POST", TRANSCRIBE_URL): FakeResponse(200, text="plain text")})
    with pytest.raises(SpeechRouterError) as excinfo:
        make_client(session).transcribe(make_conn(), b"wav", model_id="cohere_transcribe")
    assert excinfo.value.code == "hex_bad_response"


def test_transcribe_timeout_becomes_504() -> None:
    session = FakeSession({("POST", TRANSCRIBE_URL): requests.ReadTimeout("read timed out")})
    with pytest.raises(SpeechRouterError) as excinfo:
        make_client(session).transcribe(make_conn(), b"wav", model_id="cohere_transcribe")
    assert excinfo.value.code == "hex_timeout"
    assert excinfo.value.status_code == 504


def test_transcribe_connection_error_becomes_503() -> None:
    session = FakeSession(
        {("POST", TRANSCRIBE_URL): requests.ConnectionError("connection reset by peer")}
    )
    with pytest.raises(SpeechRouterError) as excinfo:
        make_client(session).transcribe(make_conn(), b"wav", model_id="cohere_transcribe")
    error = excinfo.value
    assert error.code == "hex_unavailable"
    assert error.status_code == 503
    assert BASE in error.message
    assert error.hint is not None and "local-api.json" in error.hint


def test_resolve_rereads_discovery_file_on_each_call(tmp_path: Any) -> None:
    path = tmp_path / "local-api.json"
    path.write_text(json.dumps({"port": 51001, "token": "t1", "apiVersion": 2}), encoding="utf-8")
    client = HexClient(Settings(hex_discovery_path=path))
    first = client.resolve()
    path.write_text(json.dumps({"port": 51002, "token": "t2", "apiVersion": 2}), encoding="utf-8")
    second = client.resolve()
    assert (first.base_url, first.token) == ("http://127.0.0.1:51001", "t1")
    assert (second.base_url, second.token) == ("http://127.0.0.1:51002", "t2")
