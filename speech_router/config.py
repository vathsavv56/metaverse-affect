"""Environment-driven configuration for the speech router."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .routing import INDIC_LANGUAGES, VALID_MODES

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8790
DEFAULT_INDIC_MODEL_ID = "custom-4d5a80ac254fcd52"
DEFAULT_FOREIGN_MODEL_ID = "cohere_transcribe"
DEFAULT_FOREIGN_FALLBACK_MODEL_IDS: tuple[str, ...] = ("cohere_transcribe_2_nano",)

_TRUTHY = {"1", "true", "yes", "on"}


def _env_str(env: Mapping[str, str], name: str) -> str | None:
    value = env.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _env_bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    value = _env_str(env, name)
    if value is None:
        return default
    return value.lower() in _TRUTHY


def _env_list(env: Mapping[str, str], name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    value = env.get(name)
    if value is None:
        return default
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    value = _env_str(env, name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than 0, got {value!r}.")
    return parsed


def _env_int(env: Mapping[str, str], name: str, default: int, *, minimum: int, maximum: int) -> int:
    value = _env_str(env, name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}.") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value!r}.")
    return parsed


def default_discovery_path(
    env: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    home: Path | None = None,
) -> Path:
    """Return the per-OS location of Hex's ``local-api.json`` discovery file.

    Windows: ``%APPDATA%\\hex\\local-api.json``; macOS: ``~/Library/Application
    Support/hex/local-api.json``; Linux/other: ``$XDG_DATA_HOME/hex/local-api.json``
    or ``~/.local/share/hex/local-api.json``.
    """
    env = os.environ if env is None else env
    platform = sys.platform if platform is None else platform
    home = Path.home() if home is None else home

    if platform.startswith("win"):
        appdata = env.get("APPDATA")
        base = Path(appdata) if appdata else home / "AppData" / "Roaming"
        return base / "hex" / "local-api.json"
    if platform == "darwin":
        return home / "Library" / "Application Support" / "hex" / "local-api.json"
    xdg_data_home = env.get("XDG_DATA_HOME")
    base = Path(xdg_data_home) if xdg_data_home else home / ".local" / "share"
    return base / "hex" / "local-api.json"


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings.

    Use :meth:`from_env` in production and keyword arguments in tests.
    """

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT

    # Offline mock provider (AFFECTAR_SPEECH_MOCK=1).
    mock: bool = False

    # Routing.
    default_mode: str = "auto"
    indic_languages: frozenset[str] = INDIC_LANGUAGES

    # Hex discovery / connection.
    hex_discovery_path: Path | None = None
    hex_base_url: str | None = None
    hex_token: str | None = None

    # Hex models per route (first = primary, rest = fallbacks).
    hex_indic_model: str = DEFAULT_INDIC_MODEL_ID
    hex_indic_fallbacks: tuple[str, ...] = ()
    hex_foreign_model: str = DEFAULT_FOREIGN_MODEL_ID
    hex_foreign_fallbacks: tuple[str, ...] = DEFAULT_FOREIGN_FALLBACK_MODEL_IDS

    # Timeouts (seconds).
    hex_timeout_s: float = 120.0
    hex_connect_timeout_s: float = 3.0
    hex_probe_timeout_s: float = 2.5
    ffmpeg_timeout_s: float = 60.0

    # Audio conversion.
    ffmpeg_bin: str = "ffmpeg"
    max_upload_mb: float = 50.0

    def __post_init__(self) -> None:
        if self.default_mode not in VALID_MODES:
            raise ValueError(
                f"default_mode must be one of {', '.join(VALID_MODES)}, got {self.default_mode!r}."
            )
        if not 1 <= self.port <= 65535:
            raise ValueError(f"port must be between 1 and 65535, got {self.port!r}.")
        if not self.indic_languages:
            raise ValueError("indic_languages must not be empty.")

    @property
    def max_upload_bytes(self) -> int:
        """Maximum accepted upload size in bytes."""
        return int(self.max_upload_mb * 1024 * 1024)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        """Build settings from environment variables (see README for the table)."""
        env = os.environ if env is None else env

        raw_mode = (_env_str(env, "AFFECTAR_SPEECH_DEFAULT_MODE") or "auto").lower()
        if raw_mode not in VALID_MODES:
            raise ValueError(
                f"AFFECTAR_SPEECH_DEFAULT_MODE must be one of {', '.join(VALID_MODES)}, got {raw_mode!r}."
            )

        discovery = _env_str(env, "HEX_API_DISCOVERY")
        indic_override = _env_list(env, "HEX_INDIC_LANGUAGES")

        return cls(
            host=_env_str(env, "HOST") or DEFAULT_HOST,
            port=_env_int(env, "PORT", DEFAULT_PORT, minimum=1, maximum=65535),
            mock=_env_bool(env, "AFFECTAR_SPEECH_MOCK"),
            default_mode=raw_mode,
            indic_languages=(
                frozenset(code.lower() for code in indic_override) if indic_override else INDIC_LANGUAGES
            ),
            hex_discovery_path=Path(discovery).expanduser() if discovery else None,
            hex_base_url=_env_str(env, "HEX_BASE_URL"),
            hex_token=_env_str(env, "HEX_TOKEN"),
            hex_indic_model=_env_str(env, "HEX_INDIC_MODEL") or DEFAULT_INDIC_MODEL_ID,
            hex_indic_fallbacks=_env_list(env, "HEX_INDIC_FALLBACK_MODELS"),
            hex_foreign_model=_env_str(env, "HEX_FOREIGN_MODEL") or DEFAULT_FOREIGN_MODEL_ID,
            hex_foreign_fallbacks=_env_list(
                env, "HEX_FOREIGN_FALLBACK_MODELS", DEFAULT_FOREIGN_FALLBACK_MODEL_IDS
            ),
            hex_timeout_s=_env_float(env, "HEX_TIMEOUT_SECONDS", 120.0),
            hex_connect_timeout_s=_env_float(env, "HEX_CONNECT_TIMEOUT_SECONDS", 3.0),
            hex_probe_timeout_s=_env_float(env, "HEX_PROBE_TIMEOUT_SECONDS", 2.5),
            ffmpeg_bin=_env_str(env, "AFFECTAR_SPEECH_FFMPEG") or "ffmpeg",
            ffmpeg_timeout_s=_env_float(env, "AFFECTAR_SPEECH_FFMPEG_TIMEOUT_SECONDS", 60.0),
            max_upload_mb=_env_float(env, "AFFECTAR_SPEECH_MAX_UPLOAD_MB", 50.0),
        )
