"""Routing, provider selection and Hex fallback orchestration."""

from __future__ import annotations

import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import __version__
from .audio import PreparedAudio, prepare_wav
from .config import Settings
from .errors import SpeechRouterError
from .hex_client import HexAPIError, HexBackend, HexClient, is_model_unavailable
from .mock import mock_transcribe
from .routing import (
    MODEL_ID_RE,
    VALID_MODES,
    VALID_PROVIDERS,
    Route,
    RouteDecision,
    configured_candidates,
    decide_route,
    model_label,
    normalize_language,
    select_candidates,
)

_INDIC_SETUP_HINT = (
    "Run speech_router/scripts/setup_hex_sravaani.sh (Linux/macOS) or "
    "speech_router/scripts/setup_hex_sravaani.ps1 (Windows) to import SraVaani into Hex, "
    "or point HEX_INDIC_MODEL at a model id that is installed in Hex."
)
_FOREIGN_SETUP_HINT = (
    "Install a Cohere model in Hex (for example: hex model install cohere_transcribe), "
    "or point HEX_FOREIGN_MODEL / HEX_FOREIGN_FALLBACK_MODELS at models that are installed."
)


@dataclass(frozen=True)
class TranscriptResult:
    """Provider-independent result of one transcription."""

    transcript: str
    model: str
    model_id: str
    duration_ms: int


class SpeechService:
    """Stateful service behind the FastAPI app: holds the mode and calls providers."""

    def __init__(self, settings: Settings, hex_client: HexBackend | None = None) -> None:
        self.settings = settings
        self.hex: HexBackend = hex_client or HexClient(settings)
        self._mode: str = settings.default_mode

    # ------------------------------------------------------------------ mode
    @property
    def mode(self) -> str:
        """Current default routing mode (runtime-mutable via ``POST /api/mode``)."""
        return self._mode

    def set_mode(self, mode: str) -> str:
        """Validate and store the default routing mode; returns the stored value."""
        value = (mode or "").strip().lower()
        if value not in VALID_MODES:
            raise SpeechRouterError(
                "invalid_mode",
                f"Invalid mode {mode!r}. Expected one of: {', '.join(VALID_MODES)}.",
                status_code=400,
            )
        self._mode = value
        return self._mode

    @property
    def default_provider(self) -> str:
        """Provider used when a request does not override ``provider``."""
        return "mock" if self.settings.mock else "hex"

    def route_models(self, route: Route) -> tuple[str, tuple[str, ...]]:
        """Return ``(primary_model_id, fallback_model_ids)`` configured for a route."""
        if route == "indic":
            return self.settings.hex_indic_model, self.settings.hex_indic_fallbacks
        return self.settings.hex_foreign_model, self.settings.hex_foreign_fallbacks

    # ------------------------------------------------------------- transcribe
    def transcribe(
        self,
        audio: bytes,
        *,
        mode: str | None = None,
        language: str | None = None,
        model: str | None = None,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Route one audio clip and return the ``TranscribeResponse`` fields."""
        started = time.perf_counter()

        effective_mode = self._validate_mode(mode) if mode and mode.strip() else self.mode
        selected_provider = self._resolve_provider(provider)
        try:
            normalized_language = normalize_language(language)
        except ValueError as exc:
            raise SpeechRouterError("invalid_language", str(exc), status_code=400) from exc

        decision: RouteDecision = decide_route(
            effective_mode, normalized_language, indic_languages=self.settings.indic_languages
        )

        explicit_model: str | None = None
        if model and model.strip():
            explicit_model = model.strip()
            if not MODEL_ID_RE.match(explicit_model):
                raise SpeechRouterError(
                    "invalid_model",
                    f"Invalid model id {model!r}; expected letters, digits, '.', '_', ':' or '-' (max 128 characters).",
                    status_code=400,
                )

        prepared = prepare_wav(
            audio, ffmpeg_bin=self.settings.ffmpeg_bin, timeout_s=self.settings.ffmpeg_timeout_s
        )

        if selected_provider == "mock":
            result = self._transcribe_mock(prepared, decision)
        else:
            result = self._transcribe_hex(prepared, decision, explicit_model=explicit_model)

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "transcript": result.transcript,
            "provider": selected_provider,
            "model": result.model,
            "model_id": result.model_id,
            "mode": decision.mode,
            "language": decision.language,
            "route": decision.route,
            "latency_ms": latency_ms,
            "duration_ms": result.duration_ms,
        }

    def _validate_mode(self, mode: str) -> str:
        value = mode.strip().lower()
        if value not in VALID_MODES:
            raise SpeechRouterError(
                "invalid_mode",
                f"Invalid mode {mode!r}. Expected one of: {', '.join(VALID_MODES)}.",
                status_code=400,
            )
        return value

    def _resolve_provider(self, provider: str | None) -> str:
        choice = (provider or "").strip().lower() or "auto"
        if choice not in VALID_PROVIDERS:
            raise SpeechRouterError(
                "invalid_provider",
                f"Invalid provider {provider!r}. Expected one of: {', '.join(VALID_PROVIDERS)}.",
                status_code=400,
            )
        return self.default_provider if choice == "auto" else choice

    def _transcribe_mock(self, prepared: PreparedAudio, decision: RouteDecision) -> TranscriptResult:
        mock = mock_transcribe(
            route=decision.route, language=decision.language, duration_ms=prepared.info.duration_ms
        )
        return TranscriptResult(
            transcript=mock.transcript,
            model=mock.model,
            model_id=mock.model_id,
            duration_ms=mock.duration_ms,
        )

    def _transcribe_hex(
        self, prepared: PreparedAudio, decision: RouteDecision, *, explicit_model: str | None
    ) -> TranscriptResult:
        conn = self.hex.resolve()
        available = self.hex.list_models(conn)  # None => availability unknown
        primary, fallbacks = self.route_models(decision.route)

        if explicit_model is not None:
            candidates = [explicit_model]
            if available is not None and explicit_model not in available:
                raise self._model_unavailable(
                    decision.route, available=available, requested=explicit_model
                )
        else:
            configured = configured_candidates(primary, fallbacks)
            candidates = select_candidates(configured, available)
            if not candidates:
                raise self._model_unavailable(
                    decision.route, available=available, configured=configured
                )

        last_model_error: HexAPIError | None = None
        for index, model_id in enumerate(candidates):
            is_last = index == len(candidates) - 1
            try:
                response = self.hex.transcribe(
                    conn, prepared.wav, model_id=model_id, language=decision.language
                )
            except HexAPIError as exc:
                if not is_model_unavailable(exc):
                    raise
                last_model_error = exc
                continue
            except SpeechRouterError as exc:
                # Hex can drop the connection when a model id is unusable. If another
                # candidate remains, try it; otherwise surface the original error.
                if exc.code == "hex_unavailable" and not is_last:
                    continue
                raise

            return TranscriptResult(
                transcript=response.transcript,
                model=model_label(decision.route, model_id),
                model_id=model_id,
                duration_ms=(
                    response.duration_ms if response.duration_ms is not None else prepared.info.duration_ms
                ),
            )

        if last_model_error is not None:
            raise self._model_unavailable(
                decision.route,
                available=available,
                configured=candidates if explicit_model is None else None,
                requested=explicit_model,
                last_error=last_model_error,
            )
        # Unreachable: the final candidate either returned or raised above.
        raise SpeechRouterError("hex_error", "Hex did not return a transcription.", status_code=502)

    def _model_unavailable(
        self,
        route: Route,
        *,
        available: list[str] | None,
        configured: Sequence[str] | None = None,
        requested: str | None = None,
        last_error: HexAPIError | None = None,
    ) -> SpeechRouterError:
        route_name = "Indic (SraVaani)" if route == "indic" else "foreign (Cohere)"
        setup_hint = _INDIC_SETUP_HINT if route == "indic" else _FOREIGN_SETUP_HINT
        extra: dict[str, Any] = {"route": route}
        if requested is not None:
            message = f"Model '{requested}' is not available in Hex for the {route_name} route."
            hint = f"Omit the 'model' field to use automatic model selection, or make '{requested}' available. {setup_hint}"
            extra["requested_model"] = requested
        else:
            wanted = ", ".join(configured or [])
            message = f"No configured model for the {route_name} route is installed in Hex (looked for: {wanted})."
            hint = setup_hint
            extra["configured_models"] = list(configured or [])
        if available is not None:
            extra["available_models"] = list(available)
        if last_error is not None:
            extra["upstream_status"] = last_error.upstream_status
            extra["upstream_code"] = last_error.upstream_code
        return SpeechRouterError("model_unavailable", message, status_code=503, hint=hint, extra=extra)

    # ---------------------------------------------------------- introspection
    def hex_status(self) -> dict[str, Any]:
        """Probe Hex discovery, health and installed models. Never raises."""
        status: dict[str, Any] = {
            "reachable": False,
            "base_url": None,
            "api_version": None,
            "hex_version": None,
            "models": None,
            "models_error": None,
            "error": None,
            "hint": None,
        }
        try:
            conn = self.hex.resolve()
        except SpeechRouterError as exc:
            status["error"] = exc.message
            status["hint"] = exc.hint
            return status

        status["base_url"] = conn.base_url
        status["api_version"] = conn.api_version
        health = self.hex.check_health(conn)
        if health.get("hex_version"):
            status["hex_version"] = health["hex_version"]
        if health.get("api_version"):
            status["api_version"] = health["api_version"]
        if not health.get("reachable"):
            status["error"] = health.get("error") or "Hex is not reachable."
            return status

        status["reachable"] = True
        models, models_error = self.hex.probe_models(conn)
        status["models"] = models
        status["models_error"] = models_error
        return status

    def health(self) -> dict[str, Any]:
        """Payload for ``GET /api/health``."""
        hex_status = self.hex_status()
        healthy = self.settings.mock or bool(hex_status["reachable"])
        return {
            "status": "ok" if healthy else "degraded",
            "service": "speech-router",
            "version": __version__,
            "mode": self.mode,
            "mock_enabled": self.settings.mock,
            "default_provider": self.default_provider,
            "ffmpeg_available": shutil.which(self.settings.ffmpeg_bin) is not None,
            "hex": hex_status,
        }

    def models_info(self) -> dict[str, Any]:
        """Payload for ``GET /api/models``."""
        hex_status = self.hex_status()
        available: list[str] | None = hex_status["models"] if hex_status["reachable"] else None

        controllers: dict[str, Any] = {}
        for route in ("indic", "foreign"):
            primary, fallbacks = self.route_models(route)
            configured = configured_candidates(primary, fallbacks)
            if available is not None:
                usable = select_candidates(configured, available)
                selected = usable[0] if usable else primary
                is_available: bool | None = bool(usable)
            else:
                selected = primary
                is_available = None
            controllers[route] = {
                "model": model_label(route, selected),
                "model_id": selected,
                "configured_model_ids": configured,
                "available": is_available,
            }

        return {
            "mode": self.mode,
            "mock_enabled": self.settings.mock,
            "default_provider": self.default_provider,
            "indic_languages": sorted(self.settings.indic_languages),
            "controllers": controllers,
            "hex": {
                "reachable": hex_status["reachable"],
                "models": hex_status["models"],
                "error": hex_status["error"] or hex_status["models_error"],
            },
        }
