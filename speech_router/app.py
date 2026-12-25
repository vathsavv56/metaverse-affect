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
        """v3: ONE pretrained face emotion model (HSEmotion/EmotiEffLib enet_b2_8 ONNX)."""
        import io
        try:
            import numpy as np
            from PIL import Image
            import onnxruntime as ort
        except Exception as e:
            return {"ok": False, "error": f"missing dependency: {e}"}

        if _FACE["sess"] is None:
            from pathlib import Path
            # prefer v3 model, fallback to v2
            root = Path(__file__).resolve().parent.parent / "models"
            model_path = root / "enet_b2_8.onnx"
            if not model_path.exists():
                model_path = root / "enet_b0_8_best_vgaf.onnx"
            if not model_path.exists():
                return {"ok": False, "error": f"model not found in {root}"}
            _FACE["sess"] = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            _FACE["model_name"] = model_path.name
            _FACE["labels8"] = ["anger", "contempt", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

        try:
            raw = file.file.read()
        finally:
            file.file.close()
        try:
            size = 224
            try:
                shp = _FACE["sess"].get_inputs()[0].shape
                if len(shp) >= 4 and isinstance(shp[2], int) and shp[2] > 0:
                    size = int(shp[2])
            except Exception:
                size = 224
            img = Image.open(io.BytesIO(raw)).convert("RGB").resize((size, size))
        except Exception as e:
            return {"ok": False, "error": f"bad image: {e}"}

        x = np.asarray(img).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
        x = np.transpose(x, (2, 0, 1))[None, ...]
        sess = _FACE["sess"]
        inp = sess.get_inputs()[0].name
        logits = sess.run(None, {inp: x})[0][0]
        ex = np.exp(logits - np.max(logits))
        probs8 = (ex / ex.sum()).tolist()
        p8 = dict(zip(_FACE["labels8"], probs8))
        labels7 = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
        raw7 = np.array([p8[k] for k in labels7], dtype=np.float32)
        ssum = float(raw7.sum()) or 1.0
        probs7 = (raw7 / ssum).tolist()
        top = int(np.argmax(raw7))
        return {
            "ok": True,
            "model": _FACE.get("model_name", "enet_b2_8.onnx") + " (HSEmotion/EmotiEffLib)",
            "labels": labels7,
            "probs": probs7,
            "top": labels7[top],
            "confidence": float(probs7[top]),
        }

    @app.post("/api/predict_voice")
    def predict_voice(
        file: UploadFile = File(..., description="WAV audio (any sr/channels; will be converted to 16k mono)."),
    ) -> dict[str, Any]:
        """v3: ONE pretrained voice emotion model (wav2vec2 emotion ONNX, q4)."""
        import io, wave
        try:
            import numpy as np
            import onnxruntime as ort
        except Exception as e:
            return {"ok": False, "error": f"missing dependency: {e}"}

        if _FACE.get("voice_sess") is None:
            from pathlib import Path
            root = Path(__file__).resolve().parent.parent / "models"
            # v3.1: prefer higher-quality quantization for accuracy (fits 8GB RAM)
            candidates = [
                "wav2vec2_emotion_fp16.onnx",
                "wav2vec2_emotion_q4f16.onnx",
                "wav2vec2_emotion_q4.onnx",
            ]
            model_path = None
            for name in candidates:
                if (root / name).exists():
                    model_path = root / name
                    break
            if model_path is None:
                return {"ok": False, "error": f"voice model not found in {root}"}
            _FACE["voice_sess"] = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            _FACE["voice_model_name"] = model_path.name
            # model labels: angry, calm, disgust, fearful, happy, sad, surprised
            _FACE["voice_labels_src"] = ["angry","calm","disgust","fearful","happy","sad","surprised"]

        try:
            raw = file.file.read()
        finally:
            file.file.close()

        # decode WAV (PCM 16-bit). For other formats, try ffmpeg via service if available.
        audio = None
        sr = 16000
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                sr = wf.getframerate()
                n = wf.getnframes()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                data = wf.readframes(n)
            if sw == 2:
                a = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 1:
                a = (np.frombuffer(data, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                a = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                a = a.reshape(-1, ch).mean(axis=1)
            audio = a
        except Exception:
            # try ffmpeg conversion to 16k mono wav
            try:
                import subprocess, tempfile, os
                with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
                    f.write(raw); src = f.name
                dst = src + ".wav"
                subprocess.run(["ffmpeg","-y","-i",src,"-ac","1","-ar","16000","-f","wav",dst], capture_output=True, timeout=30)
                with wave.open(dst, "rb") as wf:
                    sr = wf.getframerate(); n = wf.getnframes(); data = wf.readframes(n)
                audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                try: os.remove(src); os.remove(dst)
                except: pass
            except Exception as e:
                return {"ok": False, "error": f"could not decode audio: {e}"}

        if audio is None or len(audio) < 1600:
            return {"ok": False, "error": "audio too short"}

        # resample to 16k if needed (simple linear)
        if sr != 16000:
            x_old = np.linspace(0, 1, len(audio), endpoint=False)
            n_new = int(len(audio) * 16000 / sr)
            x_new = np.linspace(0, 1, n_new, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)

        # limit to ~10 seconds
        max_len = 16000 * 10
        if len(audio) > max_len:
            audio = audio[-max_len:]
        # normalize
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if peak > 0:
            audio = audio / max(peak, 1e-6) * 0.9

        sess = _FACE["voice_sess"]
        inp = sess.get_inputs()[0].name
        logits = sess.run(None, {inp: audio[None, :].astype(np.float32)})[0][0]
        ex = np.exp(logits - np.max(logits))
        p = ex / ex.sum()
        src_labels = _FACE["voice_labels_src"]
        pmap = dict(zip(src_labels, p.tolist()))
        # map to 7-class app labels
        labels7 = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
        mapped = {
            "anger": pmap.get("angry", 0.0),
            "disgust": pmap.get("disgust", 0.0),
            "fear": pmap.get("fearful", 0.0),
            "joy": pmap.get("happy", 0.0),
            "neutral": pmap.get("calm", 0.0),
            "sadness": pmap.get("sad", 0.0),
            "surprise": pmap.get("surprised", 0.0),
        }
        raw7 = np.array([mapped[k] for k in labels7], dtype=np.float32)
        ssum = float(raw7.sum()) or 1.0
        probs7 = (raw7 / ssum).tolist()
        top = int(np.argmax(raw7))
        return {
            "ok": True,
            "model": _FACE.get("voice_model_name", "wav2vec2_emotion") + " (wav2vec2 SER)",
            "labels": labels7,
            "probs": probs7,
            "top": labels7[top],
            "confidence": float(probs7[top]),
        }

    return app


app = create_app()