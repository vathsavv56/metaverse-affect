"""Settings and discovery-path tests (pure, offline)."""

from __future__ import annotations

from pathlib import Path

import pytest

from speech_router.config import (
    DEFAULT_FOREIGN_FALLBACK_MODEL_IDS,
    DEFAULT_FOREIGN_MODEL_ID,
    DEFAULT_HOST,
    DEFAULT_INDIC_MODEL_ID,
    DEFAULT_PORT,
    Settings,
    default_discovery_path,
)


def test_defaults_match_the_documented_values() -> None:
    settings = Settings()
    assert settings.host == DEFAULT_HOST == "127.0.0.1"
    assert settings.port == DEFAULT_PORT == 8790
    assert settings.mock is False
    assert settings.default_mode == "auto"
    assert settings.hex_indic_model == DEFAULT_INDIC_MODEL_ID == "custom-4d5a80ac254fcd52"
    assert settings.hex_foreign_model == DEFAULT_FOREIGN_MODEL_ID == "cohere_transcribe"
    assert DEFAULT_FOREIGN_FALLBACK_MODEL_IDS == ("cohere_transcribe_2_nano",)
    assert settings.hex_foreign_fallbacks == ("cohere_transcribe_2_nano",)
    assert settings.hex_indic_fallbacks == ()
    assert {"hi", "te", "bn", "ta"} <= settings.indic_languages
    assert "en" not in settings.indic_languages


def test_from_env_with_empty_mapping_equals_defaults() -> None:
    settings = Settings.from_env({})
    assert settings == Settings()
    assert settings.hex_discovery_path is None
    assert settings.max_upload_bytes == 50 * 1024 * 1024


def test_from_env_reads_all_overrides() -> None:
    env = {
        "HOST": "0.0.0.0",
        "PORT": "9001",
        "AFFECTAR_SPEECH_MOCK": "1",
        "AFFECTAR_SPEECH_DEFAULT_MODE": "Indic",
        "HEX_API_DISCOVERY": "/tmp/hex/local-api.json",
        "HEX_BASE_URL": "http://127.0.0.1:1234/",
        "HEX_TOKEN": "secret",
        "HEX_INDIC_MODEL": "custom-abc",
        "HEX_INDIC_FALLBACK_MODELS": "custom-fallback",
        "HEX_FOREIGN_MODEL": "cohere_transcribe_2_nano",
        "HEX_FOREIGN_FALLBACK_MODELS": "cohere_transcribe, cohere_transcribe_2 ,,",
        "HEX_TIMEOUT_SECONDS": "30.5",
        "HEX_PROBE_TIMEOUT_SECONDS": "1.5",
        "HEX_CONNECT_TIMEOUT_SECONDS": "2",
        "AFFECTAR_SPEECH_FFMPEG": "C:/tools/ffmpeg.exe",
        "AFFECTAR_SPEECH_FFMPEG_TIMEOUT_SECONDS": "12",
        "AFFECTAR_SPEECH_MAX_UPLOAD_MB": "10",
        "HEX_INDIC_LANGUAGES": "hi, TE ,bn",
    }
    settings = Settings.from_env(env)
    assert settings.host == "0.0.0.0"
    assert settings.port == 9001
    assert settings.mock is True
    assert settings.default_mode == "indic"
    assert settings.hex_discovery_path == Path("/tmp/hex/local-api.json")
    assert settings.hex_base_url == "http://127.0.0.1:1234/"
    assert settings.hex_token == "secret"
    assert settings.hex_indic_model == "custom-abc"
    assert settings.hex_indic_fallbacks == ("custom-fallback",)
    assert settings.hex_foreign_model == "cohere_transcribe_2_nano"
    assert settings.hex_foreign_fallbacks == ("cohere_transcribe", "cohere_transcribe_2")
    assert settings.hex_timeout_s == 30.5
    assert settings.hex_probe_timeout_s == 1.5
    assert settings.hex_connect_timeout_s == 2.0
    assert settings.ffmpeg_bin == "C:/tools/ffmpeg.exe"
    assert settings.ffmpeg_timeout_s == 12.0
    assert settings.max_upload_mb == 10.0
    assert settings.max_upload_bytes == 10 * 1024 * 1024
    assert settings.indic_languages == frozenset({"hi", "te", "bn"})


def test_empty_foreign_fallback_list_disables_fallback() -> None:
    settings = Settings.from_env({"HEX_FOREIGN_FALLBACK_MODELS": ""})
    assert settings.hex_foreign_fallbacks == ()


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", "on"])
def test_mock_truthy_values(raw: str) -> None:
    assert Settings.from_env({"AFFECTAR_SPEECH_MOCK": raw}).mock is True


@pytest.mark.parametrize("raw", ["0", "false", "no", "off", ""])
def test_mock_falsy_values(raw: str) -> None:
    assert Settings.from_env({"AFFECTAR_SPEECH_MOCK": raw}).mock is False


@pytest.mark.parametrize(
    "env",
    [
        {"AFFECTAR_SPEECH_DEFAULT_MODE": "klingon"},
        {"PORT": "not-a-port"},
        {"PORT": "70000"},
        {"HEX_TIMEOUT_SECONDS": "0"},
        {"HEX_TIMEOUT_SECONDS": "abc"},
        {"AFFECTAR_SPEECH_MAX_UPLOAD_MB": "-1"},
    ],
)
def test_invalid_env_values_raise_value_error(env: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        Settings.from_env(env)


def test_blank_indic_languages_env_falls_back_to_defaults() -> None:
    settings = Settings.from_env({"HEX_INDIC_LANGUAGES": " , "})
    assert "hi" in settings.indic_languages and "en" not in settings.indic_languages


def test_from_env_uses_os_environ_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AFFECTAR_SPEECH_MOCK", "1")
    monkeypatch.setenv("PORT", "8899")
    settings = Settings.from_env()
    assert settings.mock is True
    assert settings.port == 8899


def test_default_discovery_path_windows() -> None:
    env = {"APPDATA": r"C:\Users\me\AppData\Roaming"}
    path = default_discovery_path(env, platform="win32", home=Path("/ignored"))
    assert path == Path(env["APPDATA"]) / "hex" / "local-api.json"


def test_default_discovery_path_windows_without_appdata() -> None:
    path = default_discovery_path({}, platform="win32", home=Path("/home/me"))
    assert path == Path("/home/me/AppData/Roaming/hex/local-api.json")


def test_default_discovery_path_macos() -> None:
    path = default_discovery_path({}, platform="darwin", home=Path("/Users/me"))
    assert path == Path("/Users/me/Library/Application Support/hex/local-api.json")


def test_default_discovery_path_linux_uses_xdg_data_home() -> None:
    path = default_discovery_path({"XDG_DATA_HOME": "/xdg/data"}, platform="linux", home=Path("/home/me"))
    assert path == Path("/xdg/data/hex/local-api.json")


def test_default_discovery_path_linux_default() -> None:
    path = default_discovery_path({}, platform="linux", home=Path("/home/me"))
    assert path == Path("/home/me/.local/share/hex/local-api.json")
