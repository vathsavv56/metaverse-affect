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

# Optional v2 face emotion model (one model). Loaded lazily.
_FACE = {"sess": None, "labels": None}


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

    @app.post("/api/predict_face")
    def predict_face(
        file: UploadFile = File(..., description="Face image (jpg/png). Cropped face or full frame."),
    ) -> dict[str, Any]:
        """v2: ONE pretrained face emotion model (EmotiEffLib/HSEmotion enet_b0_8 ONNX)."""
        import io
        try:
            import numpy as np
            from PIL import Image
            import onnxruntime as ort
        except Exception as e:
            return {"ok": False, "error": f"missing dependency: {e}"}

        if _FACE["sess"] is None:
            from pathlib import Path
            model_path = Path(__file__).resolve().parent.parent / "models" / "enet_b0_8_best_vgaf.onnx"
            if not model_path.exists():
                return {"ok": False, "error": f"model not found: {model_path}"}
            _FACE["sess"] = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            # AffectNet 8-class order used by HSEmotion enet_b0_8
            _FACE["labels8"] = ["anger", "contempt", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

        try:
            raw = file.file.read()
        finally:
            file.file.close()
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB").resize((224, 224))
        except Exception as e:
            return {"ok": False, "error": f"bad image: {e}"}

        x = np.asarray(img).astype(np.float32) / 255.0
        # ImageNet normalization (HSEmotion/EmotiEffLib preprocessing)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
        x = np.transpose(x, (2, 0, 1))[None, ...]  # NCHW
        sess = _FACE["sess"]
        inp = sess.get_inputs()[0].name
        logits = sess.run(None, {inp: x})[0][0]
        # softmax
        ex = np.exp(logits - np.max(logits))
        probs8 = (ex / ex.sum()).tolist()
        labels8 = _FACE["labels8"]
        p8 = dict(zip(labels8, probs8))
        # map to app's 7 classes (drop contempt, renormalize)
        labels7 = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
        raw7 = np.array([p8[k] for k in labels7], dtype=np.float32)
        s = float(raw7.sum()) or 1.0
        probs7 = (raw7 / s).tolist()
        top = int(np.argmax(raw7))
        return {
            "ok": True,
            "model": "enet_b0_8_best_vgaf.onnx (HSEmotion/EmotiEffLib)",
            "labels": labels7,
            "probs": probs7,
            "top": labels7[top],
            "confidence": float(probs7[top]),
        }

    return app


app = create_app()
