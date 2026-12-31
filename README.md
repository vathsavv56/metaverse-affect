# AffectAR - Real-time Multimodal Affect (v6)

Local-first, real-time affect demo for WebAR/Metaverse-style use.  
**Camera + voice only** (no cloud emotion inference). Shows a predicted emotion label/confidence and drives a premade 3D avatar on a local GPU.

> Research/demo only - predicts expressed affect from observable signals, not inner feelings or diagnoses.

## Current demo (v6)
- **Live camera + mic** (one Start/Stop button). No replay mode.
- **Face emotion (v5):** [BEiT-Large](https://huggingface.co/Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large) (303 M params, 7 classes, Apache-2.0) in `/api/predict_face`, fp16 on CUDA via `torch 2.11.0+cu128`. The browser crops the detected face with MediaPipe landmark bounds (square, 1.35x margin, 288x288 JPEG) before sending. Automatic fallback to HSEmotion `enet_b2_8.onnx` on CPU when CUDA/model files are unavailable. Measured on RTX 2050: ~34 ms/image inference, ~41 ms warm endpoint, ~1.27 GB VRAM.
- **Voice emotion (v6):** audEERING `wav2vec2-large-robust-12-ft-emotion-msp-dim` (165M, MSP-Podcast V/A/D regression) in torch fp16 on CUDA + fixed Gaussian V/A/D-prototype formula -> 7-class probs. Measured on an unseen-IEMOCAP probe (120 clips): restricted-4 accuracy 0.675 vs 0.475 for the previous wav2vec2-base ONNX, ~46 ms/clip, 0.48 GB VRAM. Fallbacks: tiantiaf WavLM-large categorical, then wav2vec2 ONNX. Runs only when speech is detected.
- **Fusion:** confidence-weighted face+voice merge (quality x entropy+margin confidence), log-prob agreement blending, disagreement down-weighting, adaptive EMA/hysteresis, silence/no-face gating.
- **Avatar (v5):** 5 premade single-file TalkingHead GLBs with ARKit blendshapes - Avaturn, Avatar SDK, Ready Player Me Brunette, MPFB (MakeHuman), VRoid - selectable with the top-right dropdown / arrows or `?avatar=<id>`; expression follows detected emotion. Open `?view=avatar` to start in Avatar view. Licences: Avaturn / Avatar SDK non-commercial, RPM CC BY-NC 4.0, MPFB CC0, VRoid anime-style.
- **Stability/responsiveness:** raw mic tap for emotion (browser NS/AGC off; analyser cleanup is display-only), proper 16k OfflineAudioContext resampling, VAD/silence gating; voice-only uses a ~2s trailing window and 500ms prediction cadence.
- **Speech router (separate):** `speech_router/` FastAPI for transcription routing (foreign -> Cohere Transcribe, Indic -> SraVaani via Hex). Not used for emotion prediction.

## Run locally
```bash
python start_demo.py
# web:    http://127.0.0.1:8000
# router: http://127.0.0.1:8790
```

Requirements: Python deps (`onnxruntime`, `transformers`, `safetensors`, `fastapi`, `uvicorn`, `python-multipart`, `numpy`, etc.; see `requirements.txt`), MediaPipe WASM/model assets in `web/`, and local model files in `models/` (gitignored):
- `models/audeering-wav2vec2-large-robust-12-msp-dim/` (primary voice, v6)
- `models/tiantiaf-wavlm-large-categorical-emotion/` (voice fallback 1)
- `models/wav2vec2_emotion_fp16.onnx` (voice fallback 2)
- `models/enet_b2_8.onnx` (face fallback)
- `models/hf_beit_large/` (`model.safetensors`, `config.json`, `preprocessor_config.json`) plus CUDA build of `torch` and `transformers` for the GPU face/voice models (RTX 2050 selected by name). Without these the demo falls back to ONNX models on CPU.

## Repo layout
- `web/` - browser demo (camera/mic UI, 5-avatar switcher, fusion/display logic)
- `speech_router/` - local FastAPI router + BEiT-Large/ONNX face and voice endpoints
- `affectar/` - small Python package (models/filters/fusion/metrics utilities)
- `experiments/` - measurement scripts (incl. `eval_face_biet_large.py`)
- `results/` - measured JSON outputs
- `paper/` - IEEE LaTeX + compiled PDFs (latest compiled PDF: `AffectAR_IEEE.pdf` = v5; `main.tex` updated to v6, v6 PDF compile pending)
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
