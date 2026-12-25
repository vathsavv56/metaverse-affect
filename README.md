# AffectAR — Real-time Multimodal Affect (v4.2)

Local-first, real-time affect demo for WebAR/Metaverse-style use.  
**Camera + voice only** (no cloud emotion inference). Shows a predicted emotion label/confidence and can drive a premade 3D avatar.

> Research/demo only — predicts expressed affect from observable signals, not inner feelings or diagnoses.

## Current demo (v4.2, final)
- **Live camera + mic** (one Start/Stop button). No replay mode.
- **1 face model:** HSEmotion/EmotiEffLib `enet_b2_8` ONNX (AffectNet-pretrained; 8-class output mapped to 7 app classes).
- **1 voice model:** `wav2vec2` speech-emotion ONNX (fp16, 7 classes). Runs only when speech is detected.
- **Fusion:** confidence-weighted face+voice merge (quality × entropy+margin confidence), log-prob agreement blending, disagreement down-weighting, adaptive EMA/hysteresis.
- **Stability:** silence/no-face gating, mic noise suppression/echo cancellation/auto gain + high-pass/compressor.
- **Avatar:** premade ReadyPlayerMe "Kate" (Three.js/ARKit morph targets) with **Camera / Avatar** toggle; avatar expression reacts to detected emotion.
- **Speech router (separate):** `speech_router/` FastAPI for transcription routing (foreign -> Cohere Transcribe, Indic -> SraVaani via Hex). Not used for emotion prediction.

## Run locally
```bash
python start_demo.py
# web:    http://127.0.0.1:8000
# router: http://127.0.0.1:8790
```

Requirements: Python deps (`onnxruntime`, `fastapi`, `uvicorn`, `python-multipart`, `numpy`, etc.) and local ONNX model files in `models/` (gitignored):
- `models/enet_b2_8.onnx`
- `models/wav2vec2_emotion_fp16.onnx`

## Repo layout
- `web/` — browser demo (camera/mic UI, avatar, fusion/display logic)
- `speech_router/` — local FastAPI router + face/voice ONNX endpoints
- `affectar/` — small Python package (models/filters/fusion/metrics utilities)
- `experiments/` — v1 measurement scripts
- `results/` — measured JSON outputs
- `paper/` — IEEE LaTeX + compiled PDFs
- `reports/` — version reports (v1-v4.2)

## Measured v1 results (honest)
| Experiment | Result |
|---|---:|
| Text (GoEmotions 7-class, TF-IDF+LR) | acc 0.614, macro-F1 0.515, ECE 0.044->0.020 |
| Face (RAF-DB blendshapes, 3 seeds) | clean macro-F1 0.450 (found-only 0.486); degraded under glasses/bar/dim |
| MELD fusion (text+prosody, noisy audio) | 0 dB: equal 0.215 vs Q+E 0.234 |
| MUStARD conflict flag | AUC 0.527, acc 0.535 vs majority 0.540 (negative) |
| Tracking sim | Q-OneEuro dim jitter 1.20 px vs fixed 2.28 px |

v3/v4 model accuracy also references external model cards/author benchmarks (AffectNet / SER validation); no new in-the-wild webcam study.

## Privacy / limits
- Local-first: no cloud emotion inference. Camera/mic handled in browser; local backend runs on `127.0.0.1`.
- Not a diagnosis tool. Real-world accuracy varies with lighting, pose, occlusion, noise, accent, and domain shift.
- ONNX models and datasets are not committed; respect upstream licenses.
