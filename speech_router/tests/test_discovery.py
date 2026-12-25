"""Hex discovery, ``/models`` parsing and model-unavailable classification (offline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from speech_router.config import Settings
from speech_router.errors import SpeechRouterError
from speech_router.hex_client import (
    HexAPIError,
    extract_model_ids,
    is_model_unavailable,
    resolve_connection,
)


def write_discovery(tmp_path: Path, **overrides: Any) -> Path:
    """Write a Hex ``local-api.json`` (valid by default) and return its path."""
    payload: dict[str, Any] = {"port": 51234, "token": "secret-token", "apiVersion": 2}
    payload.update(overrides)
    path = tmp_path / "local-api.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_resolve_connection_reads_discovery_file(tmp_path: Path) -> None:
    path = write_discovery(tmp_path)
    conn = resolve_connection(Settings(hex_discovery_path=path))
    assert conn.base_url == "http://127.0.0.1:51234"
    assert conn.token == "secret-token"
    assert conn.api_version == "2"  # integer apiVersion is stringified
    assert conn.source == "discovery"


def test_resolve_connection_tolerates_missing_api_version(tmp_path: Path) -> None:
    path = write_discovery(tmp_path, apiVersion=None)
    conn = resolve_connection(Settings(hex_discovery_path=path))
    assert conn.api_version is None


def test_missing_discovery_file_gives_setup_hint(tmp_path: Path) -> None:
    missing = tmp_path / "nope" / "local-api.json"
    with pytest.raises(SpeechRouterError) as excinfo:
        resolve_connection(Settings(hex_discovery_path=missing))
    error = excinfo.value
    assert error.code == "hex_unavailable"
    assert error.status_code == 503
    assert str(missing) in error.message
    assert error.hint is not None
    assert "AFFECTAR_SPEECH_MOCK=1" in error.hint
    assert "HEX_BASE_URL" in error.hint


@pytest.mark.parametrize(
    "raw",
    [
        "{not valid json",
        json.dumps(["not", "an", "object"]),
        json.dumps({"token": "t"}),
        json.dumps({"port": 0, "token": "t"}),
        json.dumps({"port": 70000, "token": "t"}),
        json.dumps({"port": True, "token": "t"}),
        json.dumps({"port": "58808", "token": "t"}),
        json.dumps({"port": 1234}),
        json.dumps({"port": 1234, "token": "   "}),
    ],
)
def test_invalid_discovery_files_are_reported_clearly(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "local-api.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(SpeechRouterError) as excinfo:
        resolve_connection(Settings(hex_discovery_path=path))
    error = excinfo.value
    assert error.code == "hex_unavailable"
    assert error.status_code == 503
    assert error.hint is not None
    # The token value must never leak into error messages.
    assert "secret" not in error.message.lower()


def test_full_env_override_needs_no_discovery_file(tmp_path: Path) -> None:
    settings = Settings(
        hex_discovery_path=tmp_path / "missing.json",
        hex_base_url="http://127.0.0.1:7777/",
        hex_token="env-token",
    )
    conn = resolve_connection(settings)
    assert conn.base_url == "http://127.0.0.1:7777"
    assert conn.token == "env-token"
    assert conn.api_version is None
    assert conn.source == "env"


def test_env_base_url_combines_with_discovered_token(tmp_path: Path) -> None:
    path = write_discovery(tmp_path)
    settings = Settings(hex_discovery_path=path, hex_base_url="http://127.0.0.1:7777")
    conn = resolve_connection(settings)
    assert conn.base_url == "http://127.0.0.1:7777"
    assert conn.token == "secret-token"
    assert conn.api_version == "2"
    assert conn.source == "env+discovery"


def test_env_token_combines_with_discovered_port(tmp_path: Path) -> None:
    path = write_discovery(tmp_path)
    settings = Settings(hex_discovery_path=path, hex_token="my-token")
    conn = resolve_connection(settings)
    assert conn.base_url == "http://127.0.0.1:51234"
    assert conn.token == "my-token"
    assert conn.api_version == "2"
    assert conn.source == "env+discovery"


def test_env_base_url_without_token_and_missing_discovery(tmp_path: Path) -> None:
    settings = Settings(
        hex_discovery_path=tmp_path / "missing.json", hex_base_url="http://127.0.0.1:7777"
    )
    with pytest.raises(SpeechRouterError) as excinfo:
        resolve_connection(settings)
    assert excinfo.value.code == "hex_unavailable"
    assert "HEX_TOKEN" in excinfo.value.message


def test_invalid_env_base_url_is_rejected() -> None:
    settings = Settings(hex_base_url="ftp://example", hex_token="t")
    with pytest.raises(SpeechRouterError) as excinfo:
        resolve_connection(settings)
    assert excinfo.value.code == "hex_unavailable"
    assert "HEX_BASE_URL" in excinfo.value.message


# ------------------------------------------------------------------ /models parsing
def test_extract_model_ids_native_hex_payload() -> None:
    payload = [
        {"id": "parakeet_unified_en", "installed": True, "verified": True},
        {"id": "parakeet_v2", "installed": False, "verified": False},
        {"id": "cohere_transcribe", "installed": True, "verified": True},
        {"id": "custom-4d5a80ac254fcd52", "installed": True, "verified": True},
        {"id": "broken_custom", "installed": True, "verified": False},
        {"id": "legacy_entry"},  # no flags: assume usable
    ]
    assert extract_model_ids(payload) == [
        "parakeet_unified_en",
        "cohere_transcribe",
        "custom-4d5a80ac254fcd52",
        "legacy_entry",
    ]


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ([], []),
        (["a", "b", "a"], ["a", "b"]),
        ({"models": [{"id": "a"}, {"id": "b", "installed": False}]}, ["a"]),
        ({"data": ["x", "y", "x"]}, ["x", "y"]),
        ({"items": [{"model": "m1"}, {"model": {"id": "m2"}}]}, ["m1", "m2"]),
        ({"m1": {"installed": True}, "m2": {"installed": False}}, ["m1"]),
        ({"models": {"a": {"installed": True}, "b": {"installed": False}}}, ["a"]),
        ({"models": {"a": {}, "b": "description"}}, ["a", "b"]),
    ],
)
def test_extract_model_ids_variants(payload: Any, expected: list[str]) -> None:
    assert extract_model_ids(payload) == expected


@pytest.mark.parametrize("payload", [None, 42, "text", {"status": "ok"}, {"id": "x"}, [{"name": "no id"}]])
def test_extract_model_ids_unknown_shapes_return_none(payload: Any) -> None:
    assert extract_model_ids(payload) is None


# ------------------------------------------------- model-unavailable classification
@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (404, "model_not_found", ""),
        (400, "invalid_model", ""),
        (404, "not_found", "Model custom-xyz not found"),
        (400, "bad_request", "model is not installed"),
        (422, "unprocessable", "Unknown model 'foo'"),
        (500, "model_not_found", ""),
    ],
)
def test_is_model_unavailable_true(status: int, code: str, message: str) -> None:
    assert is_model_unavailable(HexAPIError(status, code, message)) is True


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (500, "internal_error", "boom"),
        (400, "invalid_audio", "audio too short"),
        (400, "invalid_language", "unsupported language"),
        (404, "not_found", "route not found"),
        (503, "busy", "model is loading"),  # 503 is not treated as model-specific
    ],
)
def test_is_model_unavailable_false(status: int, code: str, message: str) -> None:
    assert is_model_unavailable(HexAPIError(status, code, message)) is False


def test_hex_api_error_carries_upstream_fields() -> None:
    error = HexAPIError(404, "model_not_found", "no such model")
    assert isinstance(error, SpeechRouterError)
    assert error.code == "hex_error"
    assert error.status_code == 502
    assert error.upstream_status == 404
    assert error.upstream_code == "model_not_found"
    assert error.to_payload()["detail"] == {
        "code": "hex_error",
        "message": "Hex returned HTTP 404 (model_not_found): no such model",
        "upstream_status": 404,
        "upstream_code": "model_not_found",
    }
