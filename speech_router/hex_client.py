"""Minimal client for the local Hex transcription API (Hex 3.9.x, local API v2).

Discovered facts this client relies on:

* ``local-api.json`` contains ``port``, ``token`` and ``apiVersion``.
* ``GET /health``    -> ``{"version": "3.9.1", "apiVersion": "2"}``
* ``GET /models``    -> list of model objects with ``id`` and ``installed``
  (the list also contains catalog models that are *not* installed).
* ``POST /transcriptions?model=<id>&language=<code>`` with
  ``Authorization: Bearer <token>``, ``Content-Type: audio/wav`` and a raw
  16 kHz mono 16-bit PCM WAV body -> ``{"transcript": "...", "durationMs": ...}``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

import requests

from .config import Settings, default_discovery_path
from .errors import SpeechRouterError

DISCOVERY_HINT = (
    "Start the Hex app (v3.x) so it writes its local-api.json discovery file, "
    "set HEX_BASE_URL and HEX_TOKEN to connect manually, or enable the offline "
    "mock with AFFECTAR_SPEECH_MOCK=1."
)

_MODEL_ERROR_CODES = {
    "model_not_found",
    "unknown_model",
    "model_unavailable",
    "invalid_model",
    "unsupported_model",
    "model_not_installed",
    "model_missing",
}
_MODEL_NEGATIVE_HINTS = (
    "not found",
    "unavailable",
    "unknown",
    "not installed",
    "no such",
    "does not exist",
    "missing",
    "unsupported",
    "invalid",
    "not available",
    "not imported",
    "not loaded",
    "no model",
)


class HexAPIError(SpeechRouterError):
    """Hex answered a request with an error status or an error payload."""

    def __init__(self, upstream_status: int, upstream_code: str, upstream_message: str = "") -> None:
        self.upstream_status = upstream_status
        self.upstream_code = (upstream_code or f"http_{upstream_status}").strip()
        self.upstream_message = (upstream_message or "").strip()
        detail = f"Hex returned HTTP {upstream_status} ({self.upstream_code})"
        if self.upstream_message:
            detail += f": {self.upstream_message}"
        super().__init__(
            "hex_error",
            detail,
            status_code=502,
            extra={"upstream_status": upstream_status, "upstream_code": self.upstream_code},
        )


def is_model_unavailable(error: HexAPIError) -> bool:
    """Heuristic: does this upstream error mean the requested model id is unusable?"""
    code = error.upstream_code.lower()
    if code in _MODEL_ERROR_CODES:
        return True
    if error.upstream_status not in (400, 404, 409, 422):
        return False
    text = f"{code} {error.upstream_message.lower()}"
    return "model" in text and any(hint in text for hint in _MODEL_NEGATIVE_HINTS)


@dataclass(frozen=True)
class HexConnection:
    """Resolved connection details for the local Hex API."""

    base_url: str
    token: str
    api_version: str | None
    source: str  # "env", "discovery" or "env+discovery"


@dataclass(frozen=True)
class HexTranscript:
    """Transcript returned by Hex."""

    transcript: str
    duration_ms: int | None


class HexBackend(Protocol):
    """Interface implemented by :class:`HexClient` (and by test doubles)."""

    def resolve(self) -> HexConnection: ...

    def check_health(self, conn: HexConnection) -> dict[str, Any]: ...

    def probe_models(self, conn: HexConnection) -> tuple[list[str] | None, str | None]: ...

    def list_models(self, conn: HexConnection) -> list[str] | None: ...

    def transcribe(
        self, conn: HexConnection, wav: bytes, *, model_id: str, language: str | None = None
    ) -> HexTranscript: ...


def normalize_base_url(url: str) -> str:
    """Validate and normalise an http(s) base URL."""
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise SpeechRouterError(
            "hex_unavailable",
            f"HEX_BASE_URL must be an http(s) URL, got {url!r}.",
            status_code=503,
            hint=DISCOVERY_HINT,
        )
    return cleaned


def read_discovery_file(path: Path) -> dict[str, Any]:
    """Load and validate Hex's ``local-api.json``.

    Returns ``{"port": int, "token": str, "api_version": str | None}``.
    Raises :class:`SpeechRouterError` (503, ``hex_unavailable``) with a setup hint.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise SpeechRouterError(
            "hex_unavailable",
            f"Hex discovery file not found at {path}.",
            status_code=503,
            hint=DISCOVERY_HINT,
        ) from exc
    except OSError as exc:
        raise SpeechRouterError(
            "hex_unavailable",
            f"Could not read Hex discovery file at {path}: {exc}",
            status_code=503,
            hint=DISCOVERY_HINT,
        ) from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SpeechRouterError(
            "hex_unavailable",
            f"Hex discovery file at {path} is not valid JSON: {exc}",
            status_code=503,
            hint=DISCOVERY_HINT,
        ) from exc
    if not isinstance(payload, dict):
        raise SpeechRouterError(
            "hex_unavailable",
            f"Hex discovery file at {path} does not contain a JSON object.",
            status_code=503,
            hint=DISCOVERY_HINT,
        )

    port = payload.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise SpeechRouterError(
            "hex_unavailable",
            f"Hex discovery file at {path} has a missing or invalid 'port'.",
            status_code=503,
            hint=DISCOVERY_HINT,
        )
    token = payload.get("token")
    if not isinstance(token, str) or not token.strip():
        raise SpeechRouterError(
            "hex_unavailable",
            f"Hex discovery file at {path} has a missing or invalid 'token'.",
            status_code=503,
            hint=DISCOVERY_HINT,
        )
    api_version = payload.get("apiVersion")
    return {
        "port": port,
        "token": token.strip(),
        "api_version": str(api_version) if api_version is not None else None,
    }


def resolve_connection(settings: Settings, *, discovery_path: Path | None = None) -> HexConnection:
    """Resolve Hex connection details from env overrides and/or the discovery file.

    The discovery file is re-read on every call, so a Hex restart on a new port
    (or with a new token) is picked up automatically. ``HEX_BASE_URL`` and
    ``HEX_TOKEN`` each override the corresponding discovered value.
    """
    env_base = (settings.hex_base_url or "").strip() or None
    env_token = (settings.hex_token or "").strip() or None
    if env_base and env_token:
        return HexConnection(normalize_base_url(env_base), env_token, None, "env")

    path = discovery_path or settings.hex_discovery_path or default_discovery_path()
    discovery_error: SpeechRouterError | None = None
    discovered: dict[str, Any] | None = None
    try:
        discovered = read_discovery_file(path)
    except SpeechRouterError as exc:
        discovery_error = exc

    base_url = normalize_base_url(env_base) if env_base else None
    token = env_token
    api_version: str | None = None
    if discovered is not None:
        if base_url is None:
            base_url = f"http://127.0.0.1:{discovered['port']}"
        if token is None:
            token = discovered["token"]
        api_version = discovered["api_version"]

    if base_url is not None and token is not None:
        source = "discovery" if discovered is not None and not env_base and not env_token else "env+discovery"
        return HexConnection(base_url, token, api_version, source)

    if discovery_error is not None:
        if env_base and not env_token:
            raise SpeechRouterError(
                "hex_unavailable",
                f"HEX_TOKEN is not set and the discovery file could not supply a token. {discovery_error.message}",
                status_code=503,
                hint=DISCOVERY_HINT,
            ) from discovery_error
        raise discovery_error

    missing = "HEX_BASE_URL" if base_url is None else "HEX_TOKEN"
    raise SpeechRouterError(
        "hex_unavailable",
        f"Hex discovery file at {path} was found but no {missing} is available.",
        status_code=503,
        hint=DISCOVERY_HINT,
    )


def _entry_available(entry: Mapping[str, Any]) -> bool:
    """Hex marks uninstalled catalog entries with ``installed: false``."""
    return entry.get("installed") is not False and entry.get("verified") is not False


def _id_from_entry(entry: Any) -> tuple[bool, str | None]:
    """Return ``(recognised, usable_model_id)`` for one ``/models`` list entry."""
    if isinstance(entry, str):
        model_id = entry.strip()
        return (bool(model_id), model_id or None)
    if not isinstance(entry, Mapping):
        return (False, None)
    raw_id: Any = entry.get("id", entry.get("modelId", entry.get("model")))
    if isinstance(raw_id, Mapping):
        raw_id = raw_id.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return (False, None)
    return (True, raw_id.strip() if _entry_available(entry) else None)


def extract_model_ids(payload: Any) -> list[str] | None:
    """Extract installed model ids from a ``GET /models`` payload.

    Handles Hex's native list of model objects (``[{"id", "installed", ...}]``)
    as well as common wrappers (``{"models": [...]}``, ``{"data": [...]}`` or a
    mapping of id to metadata). Entries explicitly marked ``installed: false``
    or ``verified: false`` are skipped. Returns ``None`` for unknown shapes.
    """
    items: Any = payload
    if isinstance(payload, Mapping):
        for key in ("models", "data", "items"):
            if key in payload:
                items = payload[key]
                break
        else:
            # Mapping of model id -> metadata, e.g. {"cohere_transcribe": {"installed": true}}
            if not payload or not all(isinstance(value, Mapping) for value in payload.values()):
                return None
            ids: list[str] = []
            for model_id, meta in payload.items():
                if not _entry_available(meta):
                    continue
                if str(model_id) not in ids:
                    ids.append(str(model_id))
            return ids

    if isinstance(items, Mapping):
        ids = []
        for model_id, meta in items.items():
            if isinstance(meta, Mapping) and not _entry_available(meta):
                continue
            if str(model_id) not in ids:
                ids.append(str(model_id))
        return ids
    if not isinstance(items, list):
        return None

    ids: list[str] = []
    recognised = 0
    for entry in items:
        entry_recognised, model_id = _id_from_entry(entry)
        recognised += int(entry_recognised)
        if model_id is not None and model_id not in ids:
            ids.append(model_id)
    if items and recognised == 0:
        return None
    return ids


def _safe_json(resp: Any) -> Any:
    try:
        return resp.json()
    except ValueError:
        return None


def _short_reason(exc: Exception) -> str:
    text = str(exc).strip()
    return text[:300] if text else exc.__class__.__name__


def _error_fields_from_payload(payload: Any, status: int, fallback_text: str = "") -> tuple[str, str]:
    if isinstance(payload, Mapping):
        raw_code = payload.get("code")
        code = str(raw_code).strip() if isinstance(raw_code, (str, int)) and not isinstance(raw_code, bool) else ""
        message = ""
        for key in ("message", "error", "detail"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                message = value.strip()
                break
            if isinstance(value, Mapping):
                inner = value.get("message") or value.get("code")
                if isinstance(inner, str) and inner.strip():
                    message = inner.strip()
                    break
        return code or f"http_{status}", message
    snippet = " ".join((fallback_text or "").split())
    return f"http_{status}", snippet[:300]


def _describe_request_error(exc: requests.RequestException, base_url: str) -> str:
    if isinstance(exc, requests.Timeout):
        return f"Timed out talking to Hex at {base_url}."
    if isinstance(exc, requests.ConnectionError):
        return f"Could not connect to Hex at {base_url}: {_short_reason(exc)}"
    return f"Request to Hex at {base_url} failed: {_short_reason(exc)}"


class HexClient:
    """Thin HTTP client for Hex's local API. Safe to share across threads."""

    def __init__(self, settings: Settings, session: requests.Session | None = None) -> None:
        self._settings = settings
        self._fixed_session = session
        self._local = threading.local()

    def _session(self) -> requests.Session:
        if self._fixed_session is not None:
            return self._fixed_session
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            self._local.session = session
        return session

    def resolve(self) -> HexConnection:
        """Resolve the current connection (re-reads the discovery file)."""
        return resolve_connection(self._settings)

    @staticmethod
    def _headers(conn: HexConnection, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {conn.token}", "Accept": "application/json"}
        if extra:
            headers.update(extra)
        return headers

    def check_health(self, conn: HexConnection) -> dict[str, Any]:
        """Probe ``GET /health`` (falling back to ``GET /models``). Never raises."""
        result: dict[str, Any] = {
            "reachable": False,
            "hex_version": None,
            "api_version": conn.api_version,
            "error": None,
        }
        url = f"{conn.base_url}/health"
        try:
            resp = self._session().get(url, headers=self._headers(conn), timeout=self._settings.hex_probe_timeout_s)
        except requests.RequestException as exc:
            result["error"] = _describe_request_error(exc, conn.base_url)
            return result

        if 200 <= resp.status_code < 300:
            payload = _safe_json(resp)
            if isinstance(payload, Mapping):
                version = payload.get("version")
                api_version = payload.get("apiVersion", payload.get("api_version"))
                if version is not None:
                    result["hex_version"] = str(version)
                if api_version is not None:
                    result["api_version"] = str(api_version)
            result["reachable"] = True
            return result

        if resp.status_code in (401, 403):
            result["error"] = (
                f"Hex rejected the API token (HTTP {resp.status_code}). "
                "Re-read the token from local-api.json or check HEX_TOKEN."
            )
            return result

        if resp.status_code in (404, 405):
            # /health is optional in some Hex builds; a working /models proves reachability.
            models, models_error = self.probe_models(conn)
            if models is not None:
                result["reachable"] = True
            else:
                result["error"] = models_error or f"Hex /health returned HTTP {resp.status_code}."
            return result

        code, message = _error_fields_from_payload(_safe_json(resp), resp.status_code, getattr(resp, "text", ""))
        detail = f"Hex /health returned HTTP {resp.status_code} ({code})"
        result["error"] = f"{detail}: {message}" if message else detail
        return result

    def probe_models(self, conn: HexConnection) -> tuple[list[str] | None, str | None]:
        """Return ``(installed_model_ids, error)``; ``models`` is None if unreadable."""
        url = f"{conn.base_url}/models"
        try:
            resp = self._session().get(url, headers=self._headers(conn), timeout=self._settings.hex_probe_timeout_s)
        except requests.RequestException as exc:
            return None, _describe_request_error(exc, conn.base_url)
        if not 200 <= resp.status_code < 300:
            code, message = _error_fields_from_payload(_safe_json(resp), resp.status_code, getattr(resp, "text", ""))
            detail = f"Hex /models returned HTTP {resp.status_code} ({code})"
            return None, f"{detail}: {message}" if message else detail
        try:
            payload = resp.json()
        except ValueError:
            return None, "Hex /models returned a non-JSON response."
        models = extract_model_ids(payload)
        if models is None:
            return None, "Hex /models returned an unrecognised payload shape."
        return models, None

    def list_models(self, conn: HexConnection) -> list[str] | None:
        """Installed model ids reported by Hex, or ``None`` if the list is unavailable."""
        models, _ = self.probe_models(conn)
        return models

    def transcribe(
        self, conn: HexConnection, wav: bytes, *, model_id: str, language: str | None = None
    ) -> HexTranscript:
        """POST raw WAV bytes to ``/transcriptions`` and return the parsed transcript.

        Raises:
            HexAPIError: Hex answered with an error status/payload.
            SpeechRouterError: ``hex_unavailable`` / ``hex_timeout`` /
                ``hex_bad_response`` / ``hex_error`` for transport problems.
        """
        params: dict[str, str] = {"model": model_id}
        if language:
            params["language"] = language
        headers = self._headers(
            conn, {"Content-Type": "audio/wav", "Content-Length": str(len(wav))}
        )
        timeout = (self._settings.hex_connect_timeout_s, self._settings.hex_timeout_s)
        try:
            resp = self._session().post(
                f"{conn.base_url}/transcriptions", params=params, data=wav, headers=headers, timeout=timeout
            )
        except requests.Timeout as exc:
            raise SpeechRouterError(
                "hex_timeout",
                f"Hex did not return a transcription within {self._settings.hex_timeout_s:g} seconds.",
                status_code=504,
                hint="Try a shorter clip, raise HEX_TIMEOUT_SECONDS, or check that Hex is responsive.",
            ) from exc
        except requests.ConnectionError as exc:
            raise SpeechRouterError(
                "hex_unavailable",
                f"Could not reach Hex at {conn.base_url}: {_short_reason(exc)}",
                status_code=503,
                hint=(
                    "Is Hex running? Its port/token are re-read from local-api.json on every request. "
                    + DISCOVERY_HINT
                ),
            ) from exc
        except requests.RequestException as exc:
            raise SpeechRouterError(
                "hex_error", f"Request to Hex failed: {_short_reason(exc)}", status_code=502
            ) from exc

        if not 200 <= resp.status_code < 300:
            code, message = _error_fields_from_payload(
                _safe_json(resp), resp.status_code, getattr(resp, "text", "")
            )
            raise HexAPIError(resp.status_code, code, message)

        try:
            payload = resp.json()
        except ValueError as exc:
            raise SpeechRouterError(
                "hex_bad_response", "Hex returned a non-JSON response for /transcriptions.", status_code=502
            ) from exc
        if not isinstance(payload, Mapping):
            raise SpeechRouterError(
                "hex_bad_response",
                "Hex returned an unexpected /transcriptions payload (expected a JSON object).",
                status_code=502,
            )

        transcript: str | None = None
        for key in ("transcript", "text", "processed"):
            value = payload.get(key)
            if isinstance(value, str):
                transcript = value
                break
        if transcript is None:
            payload_code = payload.get("code")
            if isinstance(payload_code, str) and payload_code.strip():
                _, message = _error_fields_from_payload(payload, resp.status_code)
                raise HexAPIError(resp.status_code, payload_code, message)
            raise SpeechRouterError(
                "hex_bad_response",
                "Hex response did not include a 'transcript' field.",
                status_code=502,
            )

        duration_raw = payload.get("durationMs", payload.get("duration_ms"))
        duration_ms: int | None = None
        if isinstance(duration_raw, (int, float)) and not isinstance(duration_raw, bool) and duration_raw >= 0:
            duration_ms = int(round(duration_raw))
        return HexTranscript(transcript=transcript, duration_ms=duration_ms)
