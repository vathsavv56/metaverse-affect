# AffectAR - Real-time Multimodal Affect (v5)

Local-first, real-time affect demo for WebAR/Metaverse-style use.  
**Camera + voice only** (no cloud emotion inference). Shows a predicted emotion label/confidence and drives a premade 3D avatar on a local GPU.

> Research/demo only - predicts expressed affect from observable signals, not inner feelings or diagnoses.

## Current demo (v5, final)
- **Live camera + mic** (one Start/Stop button). No replay mode.
- **Face emotion (v5):** [BEiT-Large](https://huggingface.co/Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large) (303 M params, 7 classes, Apache-2.0) in `/api/predict_face`, fp16 on CUDA via `torch 2.11.0+cu128`. The browser crops the detected face with MediaPipe landmark bounds (square, 1.35x margin, 288x288 JPEG) before sending. Automatic fallback to HSEmotion `enet_b2_8.onnx` on CPU when CUDA/model files are unavailable. Measured on RTX 2050: ~34 ms/image inference, ~41 ms warm endpoint, ~1.27 GB VRAM.
- **Voice emotion:** `wav2vec2` speech-emotion ONNX (fp16, 7 classes). Runs only when speech is detected.
- **Fusion:** confidence-weighted face+voice merge (quality x entropy+margin confidence), log-prob agreement blending, disagreement down-weighting, adaptive EMA/hysteresis, silence/no-face gating.
- **Avatar (v5):** 5 premade single-file TalkingHead GLBs with ARKit blendshapes - Avaturn, Avatar SDK, Ready Player Me Brunette, MPFB (MakeHuman), VRoid - selectable with the top-right dropdown / arrows or `?avatar=<id>`; expression follows detected emotion. Open `?view=avatar` to start in Avatar view. Licences: Avaturn / Avatar SDK non-commercial, RPM CC BY-NC 4.0, MPFB CC0, VRoid anime-style.
- **Stability:** mic noise suppression/echo cancellation/auto gain + high-pass/compressor; silence gating.
- **Speech router (separate):** `speech_router/` FastAPI for transcription routing (foreign -> Cohere Transcribe, Indic -> SraVaani via Hex). Not used for emotion prediction.

## Run locally
```bash
python start_demo.py
# web:    http://127.0.0.1:8000
# router: http://127.0.0.1:8790
```

Requirements: Python deps (`onnxruntime`, `fastapi`, `uvicorn`, `python-multipart`, `numpy`, etc.), MediaPipe WASM/model assets in `web/`, and local model files in `models/` (gitignored):
- `models/wav2vec2_emotion_fp16.onnx` (voice)
- `models/enet_b2_8.onnx` (face fallback)
- `models/hf_beit_large/` (`model.safetensors`, `config.json`, `preprocessor_config.json`) plus CUDA build of `torch` and `transformers` for the GPU face model. Without these the demo falls back to `enet_b2_8.onnx` on CPU.

## Repo layout
- `web/` - browser demo (camera/mic UI, 5-avatar switcher, fusion/display logic)
- `speech_router/` - local FastAPI router + BEiT-Large/ONNX face and voice endpoints
- `affectar/` - small Python package (models/filters/fusion/metrics utilities)
- `experiments/` - measurement scripts (incl. `eval_face_biet_large.py`)
- `results/` - measured JSON outputs
- `paper/` - IEEE LaTeX + compiled PDFs (latest: `AffectAR_IEEE.pdf` = v5)
- `reports/` - version reports (v1-v5) and `gpu_face_model_analysis.md`

## Measured results (honest)
| Experiment | Result |
|---|---:|
| Text (GoEmotions 7-class, TF-IDF+LR) | acc 0.614, macro-F1 0.515, ECE 0.044->0.020 |
| Face (RAF-DB blendshapes, 3 seeds) | clean macro-F1 0.450 (found-only 0.486); degraded under glasses/bar/dim |
| MELD fusion (text+prosody, noisy audio) | 0 dB: equal 0.215 vs Q+E 0.234 |
| MUStARD conflict flag | AUC 0.527, acc 0.535 vs majority 0.540 (negative) |
| Tracking sim | Q-OneEuro dim jitter 1.20 px vs fixed 2.28 px |
| **v5 face sanity (30 FER-2013 test imgs, tiny/biased)** | `enet_b2_8` CPU: acc 0.400, F1 0.355, 16.9 ms; BEiT-Large GPU fp16: acc 0.567, F1 0.437, 34.0 ms |

The 30-image v5 sample is deliberately small and biased toward BEiT-Large (it was trained on FER-2013; BEiT CPU fp32 scored 0.600/0.461). It verifies labels/latency/plumbing only, not a fair accuracy benchmark. v2-v5 face/voice accuracy otherwise references external model cards/author benchmarks (AffectNet / SER validation); no new in-the-wild webcam study.

## Privacy / limits
- Local-first: no cloud emotion inference. Camera/mic are handled in the browser; the local backend runs on `127.0.0.1`. Face crop JPEGs are sent only to the local backend.
- Not a diagnosis tool. Real-world accuracy varies with lighting, pose, occlusion, noise, accent, and domain shift.
- ONNX/HF models and datasets are not committed; respect upstream licenses and avatar licences listed above.
