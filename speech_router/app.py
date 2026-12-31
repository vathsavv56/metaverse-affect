"""FastAPI application exposing the speech routing endpoints."""

from __future__ import annotations

import os
import threading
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

# Face emotion model (one model). Loaded lazily.
# Preferred: BEiT-Large (Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large)
# running on CUDA when available. Fallback: HSEmotion enet_b2_8 ONNX on CPU.
_FACE = {"backend": None, "sess": None, "labels": None}
_FACE_LOCK = threading.RLock()
_FACE_LABELS7 = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
_FACE_LABELS8 = ["anger", "contempt", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]


def _preferred_device(torch) -> tuple[str, str]:
    """Explicitly select the NVIDIA RTX 2050 CUDA device by name when present.

    PyTorch CUDA enumeration only ever lists NVIDIA devices (the Intel iGPU is not
    a CUDA device), but we still select by name so the intent is hard-coded and
    verifiable: prefer any device whose name contains "2050", else cuda:0.
    Returns (device_string, device_name).
    """
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            if "2050" in name:
                return f"cuda:{i}", name
        return "cuda:0", torch.cuda.get_device_name(0)
    return "cpu", "cpu"


def _load_face_onnx() -> bool:
    """Load the HSEmotion enet ONNX face fallback once (CPU)."""
    if _FACE.get("backend") == "onnx":
        return True
    with _FACE_LOCK:
        if _FACE.get("backend") == "onnx":
            return True
        try:
            import onnxruntime as ort
            from pathlib import Path
            root = Path(__file__).resolve().parent.parent / "models"
            model_path = root / "enet_b2_8.onnx"
            if not model_path.exists():
                model_path = root / "enet_b0_8_best_vgaf.onnx"
            if model_path.exists():
                _FACE["sess"] = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
                _FACE["model_name"] = model_path.name + " (HSEmotion/EmotiEffLib)"
                _FACE["labels8"] = _FACE_LABELS8
                _FACE["backend"] = "onnx"
                return True
        except Exception as e:
            _FACE["onnx_error"] = str(e)
            print(f"[face] ONNX fallback load failed: {e}", flush=True)
        return False


def _load_face_backend() -> bool:
    """Load the face emotion model once: BEiT-Large (CUDA only), else ONNX fallback."""
    if _FACE["backend"] == "failed":
        return False
    if _FACE["backend"] is not None:
        return True
    with _FACE_LOCK:
        if _FACE["backend"] == "failed":
            return False
        if _FACE["backend"] is not None:
            return True
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent / "models"

        # 1) BEiT-Large via transformers + PyTorch (CUDA if available)
        beit_dir = root / "hf_beit_large"
        if (beit_dir / "model.safetensors").exists() or (beit_dir / "pytorch_model.bin").exists():
            try:
                import torch
                from transformers import BeitForImageClassification
                device, device_name = _preferred_device(torch)
                if not device.startswith("cuda"):
                    raise RuntimeError("BEiT-Large requires CUDA; using ONNX CPU fallback")
                model = BeitForImageClassification.from_pretrained(str(beit_dir))
                model.eval()
                if device.startswith("cuda"):
                    model = model.to(device).half()
                _FACE["torch"] = torch
                _FACE["beit_model"] = model
                _FACE["beit_device"] = device
                _FACE["beit_dtype"] = torch.float16 if device.startswith("cuda") else torch.float32
                _FACE["beit_device_name"] = device_name
                _FACE["model_name"] = "BEiT-Large (AffectNet+RAF-DB+FER-2013) [" + device + " " + device_name + "]"
                _FACE["backend"] = "beit"
                return True
            except Exception as e:
                _FACE["beit_error"] = str(e)
                print(f"[face] BEiT load failed ({e}); trying ONNX fallback", flush=True)

        # 2) Existing HSEmotion enet ONNX fallback (CPU)
        if _load_face_onnx():
            return True

        _FACE["load_error"] = _FACE.get("beit_error") or _FACE.get("onnx_error") or "model files not found"
        _FACE["backend"] = "failed"  # cache failure: don't retry expensive loads per request
        return False


# Voice emotion (v6): audEERING dimensional wav2vec2-large-robust-12 (MSP-Podcast,
# V/A/D regression) via PyTorch, mapped to the 7 app classes by a fixed Gaussian
# prototype rule. Preferred path; the wav2vec2 SER ONNX below remains the fallback.
_VAD_PROTO7 = [  # (valence, arousal, dominance) per _FACE_LABELS7 class
    (0.25, 0.82, 0.62),  # anger
    (0.30, 0.52, 0.48),  # disgust
    (0.35, 0.78, 0.30),  # fear
    (0.80, 0.65, 0.52),  # joy
    (0.50, 0.40, 0.45),  # neutral
    (0.25, 0.30, 0.35),  # sadness
    (0.55, 0.85, 0.45),  # surprise
]
_VAD_SIGMA = 0.25


def _load_audEERING_voice() -> bool:
    """Load the audEERING V/A/D model once (CUDA fp16 if available, else CPU fp32)."""
    if _FACE.get("voice_backend") is not None:
        return _FACE["voice_backend"] == "audeering"
    with _FACE_LOCK:
        if _FACE.get("voice_backend") is not None:
            return _FACE["voice_backend"] == "audeering"
        from pathlib import Path
        cand_dir = Path(__file__).resolve().parent.parent / "models" / "audeering-wav2vec2-large-robust-12-msp-dim"
        if not (cand_dir / "model.safetensors").exists():
            _FACE["voice_backend"] = "unavailable"
            return False
        try:
            import torch
            import torch.nn as nn
            from safetensors.torch import load_file
            from transformers import AutoConfig, Wav2Vec2Model

            cfg = AutoConfig.from_pretrained(str(cand_dir))
            backbone = Wav2Vec2Model(cfg)
            sd = load_file(str(cand_dir / "model.safetensors"))
            bsd = {k[len("wav2vec2."):]: v for k, v in sd.items() if k.startswith("wav2vec2.")}
            missing, unexpected = backbone.load_state_dict(bsd, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"audEERING backbone load mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
            dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
            out_proj = nn.Linear(cfg.hidden_size, 3)
            with torch.no_grad():
                dense.weight.copy_(sd["classifier.dense.weight"]); dense.bias.copy_(sd["classifier.dense.bias"])
                out_proj.weight.copy_(sd["classifier.out_proj.weight"]); out_proj.bias.copy_(sd["classifier.out_proj.bias"])
            device, device_name = _preferred_device(torch)
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            _FACE["vad_torch"] = torch
            _FACE["vad_backbone"] = backbone.to(device=device, dtype=dtype).eval()
            _FACE["vad_dense"] = dense.to(device=device, dtype=dtype).eval()
            _FACE["vad_out"] = out_proj.to(device=device, dtype=dtype).eval()
            _FACE["vad_device"] = device
            _FACE["vad_device_name"] = device_name
            _FACE["vad_dtype"] = dtype
            _FACE["voice_backend"] = "audeering"
            return True
        except Exception as e:
            _FACE["vad_error"] = str(e)
            print(f"[voice] audEERING load failed ({e}); using next fallback", flush=True)
            _FACE["voice_backend"] = "unavailable"
            return False


# Voice emotion (fallback 1): tiantiaf/wavlm-large-categorical-emotion
# (WavLM-large fine-tuned on MSP-Podcast with the Interspeech-2025 SAILER recipe;
# 9 classes incl. contempt/other, dropped+renormalised to the 7 app classes).
_TIANTIAF_MAP9TO7 = [0, 2, 3, 4, 5, 6, 7]  # Anger, Disgust, Fear, Happiness, Neutral, Sadness, Surprise


def _load_tiantiaf_voice() -> bool:
    """Load the tiantiaf WavLM-large categorical model once (CUDA fp16 if available)."""
    if _FACE.get("tiantiaf_backend") is not None:
        return bool(_FACE["tiantiaf_backend"])
    with _FACE_LOCK:
        if _FACE.get("tiantiaf_backend") is not None:
            return bool(_FACE["tiantiaf_backend"])
        from pathlib import Path
        cand_dir = Path(__file__).resolve().parent.parent / "models" / "tiantiaf-wavlm-large-categorical-emotion"
        if not (cand_dir / "model.safetensors").exists():
            _FACE["tiantiaf_backend"] = False
            return False
        try:
            import torch
            import torch.nn as nn
            from safetensors.torch import load_file
            from transformers import AutoConfig, WavLMModel

            _local_cfg = cand_dir / "wavlm_large_config.json"
            cfg = AutoConfig.from_pretrained(str(_local_cfg) if _local_cfg.exists() else "microsoft/wavlm-large")
            backbone = WavLMModel(cfg)
            sd = load_file(str(cand_dir / "model.safetensors"))
            bsd = {k[len("backbone_model."):]: v for k, v in sd.items() if k.startswith("backbone_model.")}
            missing, unexpected = backbone.load_state_dict(bsd, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"tiantiaf backbone load mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
            model_seq = nn.Sequential(
                nn.Conv1d(cfg.hidden_size, 256, 1), nn.ReLU(), nn.Dropout(p=0.1),
                nn.Conv1d(256, 256, 1), nn.ReLU(), nn.Dropout(p=0.1),
                nn.Conv1d(256, 256, 1),
            )
            emotion_layer = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 9))
            model_seq.load_state_dict({k[len("model_seq."):]: v for k, v in sd.items() if k.startswith("model_seq.")})
            emotion_layer.load_state_dict({k[len("emotion_layer."):]: v for k, v in sd.items() if k.startswith("emotion_layer.")})
            layer_weights = nn.Parameter(sd["weights"].clone())
            del sd
            device, device_name = _preferred_device(torch)
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            _FACE["tia_torch"] = torch
            _FACE["tia_backbone"] = backbone.to(device=device, dtype=dtype).eval()
            _FACE["tia_seq"] = model_seq.to(device=device, dtype=dtype).eval()
            _FACE["tia_head"] = emotion_layer.to(device=device, dtype=dtype).eval()
            _FACE["tia_weights"] = layer_weights.to(device=device, dtype=dtype)
            _FACE["tia_device"] = device
            _FACE["tia_device_name"] = device_name
            _FACE["tia_dtype"] = dtype
            _FACE["tiantiaf_backend"] = True
            return True
        except Exception as e:
            _FACE["tiantiaf_error"] = str(e)
            print(f"[voice] tiantiaf load failed ({e}); using next fallback", flush=True)
            _FACE["tiantiaf_backend"] = False
            return False


def _predict_voice_tiantiaf(audio16k) -> list[float] | None:
    """Return 7-class probs from the tiantiaf WavLM categorical model, or None if unavailable."""
    if not _load_tiantiaf_voice():
        return None
    import numpy as np
    import torch
    import torch.nn.functional as F
    x = np.asarray(audio16k, dtype=np.float32)
    x = (x - float(x.mean())) / (float(x.std()) + 1e-8)  # processor normalization (do_normalize=true)
    iv = torch.tensor(x[None, :], dtype=_FACE["tia_dtype"], device=_FACE["tia_device"])
    with torch.no_grad():
        hidden = _FACE["tia_backbone"](input_values=iv, output_hidden_states=True).hidden_states
        stacked = torch.stack(hidden, dim=0)  # (layers+1, B, T, D)
        w = F.softmax(_FACE["tia_weights"].float(), dim=-1).to(stacked.dtype)
        feats = (w[:, None, None, None] * stacked).sum(dim=0)  # (B, T, D)
        feats = _FACE["tia_seq"](feats.transpose(1, 2)).transpose(1, 2)  # (B, T, 256)
        pooled = feats.mean(dim=1)
        logits = _FACE["tia_head"](pooled)[0].float().cpu().numpy()
    e = np.exp(logits - logits.max()); p9 = e / e.sum()
    p7 = p9[_TIANTIAF_MAP9TO7]
    p7 = p7 / p7.sum()
    return p7.astype(float).tolist()


def _predict_voice_audEERING(audio16k) -> list[float] | None:
    """Return 7-class probs via V/A/D prototype rule, or None if the model is unavailable."""
    if not _load_audEERING_voice():
        return None
    import numpy as np
    torch = _FACE["vad_torch"]
    x = np.asarray(audio16k, dtype=np.float32)
    x = (x - float(x.mean())) / (float(x.std()) + 1e-8)  # HF processor normalization (do_normalize=true)
    iv = torch.tensor(x[None, :], dtype=_FACE["vad_dtype"], device=_FACE["vad_device"])
    with torch.no_grad():
        hs = _FACE["vad_backbone"](input_values=iv).last_hidden_state
        logits = _FACE["vad_out"](torch.tanh(_FACE["vad_dense"](hs.mean(dim=1))))[0].float().cpu().numpy()
    arousal, dominance, valence = (float(v) for v in logits)
    vad = np.array([valence, arousal, dominance], dtype=np.float64)
    vad = np.clip(vad, 0.0, 1.0)
    protos = np.array(_VAD_PROTO7, dtype=np.float64)
    d2 = ((vad[None, :] - protos) ** 2).sum(axis=1)
    p = np.exp(-d2 / (2 * _VAD_SIGMA ** 2))
    p = p / p.sum()
    return p.astype(float).tolist()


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

    @app.get("/api/config")
    def runtime_config() -> dict[str, Any]:
        """Fixed modality mode selected in start_demo.py."""
        face_only = os.environ.get("AFFECTAR_FACE_ONLY", "0") == "1"
        voice_only = os.environ.get("AFFECTAR_VOICE_ONLY", "0") == "1"
        return {"face_only": face_only, "voice_only": voice_only,
                "mode": "face-only" if face_only else ("voice-only" if voice_only else "face+voice")}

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
        """ONE face emotion model: BEiT-Large (CUDA GPU when available), else enet_b2_8 ONNX."""
        import io
        try:
            import numpy as np
            from PIL import Image
        except Exception as e:
            return {"ok": False, "error": f"missing dependency: {e}"}

        if _FACE.get("backend") in (None, "failed"):
            if not _load_face_backend():
                return {"ok": False, "error": f"face model not available: {_FACE.get('load_error')}"}

        try:
            raw = file.file.read(settings.max_upload_bytes + 1)
        finally:
            file.file.close()
        if len(raw) > settings.max_upload_bytes:
            return {"ok": False, "error": "upload too large"}
        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as e:
            return {"ok": False, "error": f"bad image: {e}"}

        if _FACE["backend"] == "beit":
            try:
                torch = _FACE["torch"]
                arr = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255.0
                arr = (arr - 0.5) / 0.5
                x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...])
                x = x.to(device=_FACE["beit_device"], dtype=_FACE["beit_dtype"])
                with torch.inference_mode():
                    logits = _FACE["beit_model"](pixel_values=x).logits[0]
                probs7 = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                top = int(np.argmax(probs7))
                return {
                    "ok": True,
                    "model": _FACE["model_name"],
                    "device": _FACE["beit_device"],
                    "labels": _FACE_LABELS7,
                    "probs": probs7,
                    "top": _FACE_LABELS7[top],
                    "confidence": float(probs7[top]),
                }
            except Exception as e:
                print(f"[face] BEiT inference failed ({e}); falling back to ONNX", flush=True)
                if not _load_face_onnx():
                    return {"ok": False, "error": f"beit inference failed: {e}"}
                # fall through to the ONNX branch below

        # ONNX fallback (HSEmotion enet_b2_8): 8-class output -> drop contempt -> 7 classes
        try:
            size = 224
            try:
                shp = _FACE["sess"].get_inputs()[0].shape
                if len(shp) >= 4 and isinstance(shp[2], int) and shp[2] > 0:
                    size = int(shp[2])
            except Exception:
                size = 224
            img = img.resize((size, size))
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
            raw7 = np.array([p8[k] for k in _FACE_LABELS7], dtype=np.float32)
            ssum = float(raw7.sum()) or 1.0
            probs7 = (raw7 / ssum).tolist()
            top = int(np.argmax(raw7))
            return {
                "ok": True,
                "model": _FACE["model_name"],
                "device": "cpu",
                "labels": _FACE_LABELS7,
                "probs": probs7,
                "top": _FACE_LABELS7[top],
                "confidence": float(probs7[top]),
            }
        except Exception as e:
            return {"ok": False, "error": f"onnx inference failed: {e}"}

    @app.post("/api/predict_voice")
    def predict_voice(
        file: UploadFile = File(..., description="WAV audio (any sr/channels; will be converted to 16k mono)."),
    ) -> dict[str, Any]:
        """v6: audEERING dimensional voice model (V/A/D -> prototype 7-class probs) preferred;
        wav2vec2 SER ONNX remains the fallback when the torch model/files are unavailable."""
        import io, wave
        try:
            import numpy as np
        except Exception as e:
            return {"ok": False, "error": f"missing dependency: {e}"}

        try:
            raw = file.file.read(settings.max_upload_bytes + 1)
        finally:
            file.file.close()
        if len(raw) > settings.max_upload_bytes:
            return {"ok": False, "error": "upload too large"}

        # decode WAV (PCM 8/16/24/32-bit). For other formats, try ffmpeg via service if available.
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
            elif sw == 3:  # 24-bit little-endian PCM
                b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
                v24 = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
                v24 = np.where(v24 >= 8388608, v24 - 16777216, v24)
                a = v24.astype(np.float32) / 8388608.0
            elif sw == 4:
                a = np.frombuffer(data, dtype=np.int32).astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"unsupported WAV sample width: {sw}")
            if ch > 1:
                a = a.reshape(-1, ch).mean(axis=1)
            audio = a
        except Exception:
            # try ffmpeg conversion to 16k mono wav
            try:
                import subprocess, tempfile, os
                src = dst = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
                        f.write(raw); src = f.name
                    dst = src + ".wav"
                    r = subprocess.run([settings.ffmpeg_bin, "-y", "-i", src, "-ac", "1", "-ar", "16000", "-f", "wav", dst],
                                       capture_output=True, timeout=settings.ffmpeg_timeout_s)
                    if r.returncode != 0:
                        raise RuntimeError(f"ffmpeg failed rc={r.returncode}")
                    with wave.open(dst, "rb") as wf:
                        sr = wf.getframerate(); n = wf.getnframes(); data = wf.readframes(n)
                    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                finally:
                    for _p in (src, dst):
                        try: os.remove(_p)
                        except Exception: pass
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
        if len(audio) < 1600:
            return {"ok": False, "error": "audio too short after resampling"}

        # Primary path (best measured on unseen-IEMOCAP probe, 0.675 restricted-4):
        # audEERING V/A/D -> prototype Gaussian 7-class probs
        try:
            vad_probs = _predict_voice_audEERING(audio)
        except Exception as e:
            print(f"[voice] audEERING inference failed ({e}); trying next fallback", flush=True)
            vad_probs = None
        if vad_probs is not None:
            top = int(np.argmax(vad_probs))
            return {
                "ok": True,
                "model": f"audeering-wav2vec2-large-robust-12-msp-dim (VAD->prototype) [{_FACE.get('vad_device', '?')} {_FACE.get('vad_device_name', '')}]",
                "labels": _FACE_LABELS7,
                "probs": vad_probs,
                "top": _FACE_LABELS7[top],
                "confidence": float(vad_probs[top]),
            }

        # Fallback 1: tiantiaf WavLM-large categorical (MSP-Podcast) -> 7-class probs
        try:
            tia_probs = _predict_voice_tiantiaf(audio)
        except Exception as e:
            print(f"[voice] tiantiaf inference failed ({e}); trying ONNX fallback", flush=True)
            tia_probs = None
        if tia_probs is not None:
            top = int(np.argmax(tia_probs))
            return {
                "ok": True,
                "model": f"tiantiaf-wavlm-large-categorical-emotion (WavLM-large MSP) [{_FACE.get('tia_device', '?')} {_FACE.get('tia_device_name', '')}]",
                "labels": _FACE_LABELS7,
                "probs": tia_probs,
                "top": _FACE_LABELS7[top],
                "confidence": float(tia_probs[top]),
            }

        # Fallback: wav2vec2 SER ONNX (v3.1 path)
        if _FACE.get("voice_sess") is None:
            with _FACE_LOCK:
                if _FACE.get("voice_sess") is None:
                    try:
                        import onnxruntime as ort
                    except Exception as e:
                        return {"ok": False, "error": f"missing dependency: {e}"}
                    from pathlib import Path
                    root = Path(__file__).resolve().parent.parent / "models"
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
                    try:
                        _FACE["voice_sess"] = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
                    except Exception as e:
                        print(f"[voice] ONNX session load failed ({e})", flush=True)
                        return {"ok": False, "error": f"onnx load failed: {e}"}
                    _FACE["voice_model_name"] = model_path.name
                    _FACE["voice_labels_src"] = ["angry", "calm", "disgust", "fearful", "happy", "sad", "surprised"]
        # normalize
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if peak > 0:
            audio = audio / max(peak, 1e-6) * 0.9

        try:
            sess = _FACE["voice_sess"]
            inp = sess.get_inputs()[0].name
            logits = sess.run(None, {inp: audio[None, :].astype(np.float32)})[0][0]
        except Exception as e:
            print(f"[voice] ONNX inference failed ({e})", flush=True)
            return {"ok": False, "error": f"onnx inference failed: {e}"}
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