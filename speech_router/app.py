"""FastAPI application exposing the speech routing endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import __version__
from .config import Settings
from .errors import SpeechRouterError
from .hex_client import HexBackend
from .schemas import ModeState, ModeUpdate, TranscribeResponse
from .service import SpeechService


def create_app(settings: Settings | None = None, *, hex_client: HexBackend | None = None) -> FastAPI:
    """Create the FastAPI application.

    ``settings`` defaults to :meth:`Settings.from_env`; ``hex_client`` can be
    injected with an offline double in tests.
    """
    settings = settings or Settings.from_env()
    service = SpeechService(settings, hex_client=hex_client)

    app = FastAPI(
        title="Affectar Speech Router",
        version=__version__,
        description=(
            "Routes speech-to-text requests between the SraVaani GGUF model (Indic languages) "
            "and Cohere Transcribe (other languages), both served locally by Hex."
        ),
    )
    app.state.service = service

    # The frontend runs on a different local port, so CORS is open for local development.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(SpeechRouterError)
    async def handle_speech_router_error(_: Request, exc: SpeechRouterError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        """Service status, current mode, Hex reachability/version/installed models."""
        return service.health()

    @app.get("/api/models")
    def models() -> dict[str, Any]:
        """Routing controllers, configured model ids and installed Hex models."""
        return service.models_info()

    @app.get("/api/mode", response_model=ModeState)
    def get_mode() -> ModeState:
        """Return the current default routing mode."""
        return ModeState(mode=service.mode)

    @app.post("/api/mode", response_model=ModeState)
    def set_mode(update: ModeUpdate) -> ModeState:
        """Change the default routing mode in memory (not persisted across restarts)."""
        return ModeState(mode=service.set_mode(update.mode))

    @app.post("/api/transcribe", response_model=TranscribeResponse)
    def transcribe(
        file: UploadFile = File(
            ...,
            description=(
                "Audio file. 16 kHz mono 16-bit PCM WAV is sent as-is; "
                "any other format is converted with ffmpeg."
            ),
        ),
        mode: str | None = Form(None, description="Routing mode for this request: auto, indic or foreign."),
        language: str | None = Form(None, description="Language hint such as hi, te, en or hi-IN (drives auto mode)."),
        model: str | None = Form(None, description="Explicit Hex model id override (skips route model selection)."),
        provider: str | None = Form(None, description="Provider for this request: auto, hex or mock."),
    ) -> TranscribeResponse:
        """Transcribe one uploaded audio clip."""
        limit = settings.max_upload_bytes
        try:
            audio = file.file.read(limit + 1)
        finally:
            file.file.close()
        if len(audio) > limit:
            raise SpeechRouterError(
                "file_too_large",
                f"Uploaded file exceeds the {settings.max_upload_mb:g} MB limit.",
                status_code=413,
                hint="Send a shorter clip or raise AFFECTAR_SPEECH_MAX_UPLOAD_MB.",
            )
        result = service.transcribe(audio, mode=mode, language=language, model=model, provider=provider)
        return TranscribeResponse(**result)

    return app


app = create_app()
