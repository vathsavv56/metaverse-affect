# STATUS — AffectAR (Metaverse Affect)

**Last updated:** 2026-12-25 (v4.2 final pushed)

## Current state (v4.2 final)
- Repo: `https://github.com/vathsavv56/metaverse-affect` (`main`, public). Latest: `ca2e5d1` (code) / `caeff23` (v4.2 paper PDF).
- Demo: **live camera + voice only** (no replay), one **Start/Stop** button. Camera/Avatar toggle shows either live camera or a premade 3D avatar (ReadyPlayerMe "Kate") whose expression reacts to detected emotion.
- Prediction uses **1 face model + 1 voice model** (local ONNX, via FastAPI backend):
  - Face: HSEmotion/EmotiEffLib `enet_b2_8.onnx` (AffectNet 8-class -> app 7 classes; contempt dropped). Reported 66.29% 7-class / 63.03% 8-class (model authors).
  - Voice: wav2vec2 speech-emotion ONNX `wav2vec2_emotion_fp16.onnx` (7 classes). ~79.9% validation accuracy (model card). Runs only when speech detected.
- Fusion (v4.2): confidence-weighted (quality × entropy+margin confidence), log-prob agreement blend, disagreement down-weighting, silence/no-face gating, adaptive EMA+hysteresis.
- Voice stability/cleanup: VAD/RMS speech gate (no prediction on silence), browser noiseSuppression/echoCancellation/autoGainControl + WebAudio high-pass + compressor. Voice window ~5s, update ~2s.
- Speech router (`speech_router/`, FastAPI): transcription only. Foreign -> Cohere Transcribe, Indic -> SraVaani 1.0 GGUF via Hex (`custom-4d5a80ac254fcd52`). Indic never routed to Cohere. Not used in v3+ emotion prediction path.
- Models are local/gitignored (`models/*.onnx`); fresh clone needs model files.

## Version history
- v1 (`31a2351`): baseline (blendshape MLP face + 12-feature prosody MLP voice + TF-IDF text, Q+E fusion). See `reports/v1_report.md`.
- v2 (`1ae4227`): face swapped to HSEmotion `enet_b0_8_best_vgaf` ONNX (one model). Paper v2. See `reports/v2_report.md`.
- v3 (`2d96714`): camera+voice only; face `enet_b2_8`; voice wav2vec2 SER ONNX; single Start.
- v3.1 (`912b2aa`): voice upgraded to fp16 wav2vec2 + 5s window. Paper v3.1.
- v4.1 (`5ef8e4b`/`5a4d3d6`): premade Kate avatar + Camera/Avatar toggle; voice silence gate + mic noise cleanup. Paper v4.1.
- v4.2 final (`f12610b`/`caeff23`/`ca2e5d1`): confidence-weighted face+voice fusion merge + adaptive smoothing. Paper v4.2.

## Real measured results (v1 experiments, honest)
- GoEmotions text (7-class, 4k TF-IDF+LR): acc 0.614, macro-F1 0.515 [0.490,0.540], ECE 0.044->0.020.
- RAF-DB blendshapes (3 seeds): clean macro-F1 0.450 (found-only 0.486); glasses 0.290; bar 0.091; dim 0.377. Region-dropout did NOT help (negative).
- RAVDESS speech-gate probe (Actor_01): small/no clip-F1 gain; target not met (negative/partial).
- MELD fusion (text+prosody, noisy audio): clean text F1 0.237, audio 0.145; at 0 dB equal 0.215 vs Q+E 0.234 (+1.9 pts).
- MUStARD conflict flag: dv AUC 0.527, flag@0.25 acc 0.535 vs majority 0.540 (negative; mismatch signal, not sarcasm detector).
- Tracking sim: Q-OneEuro dim jitter 1.20 px vs fixed 2.28 px (-47%) at +27 ms lag.

## Paper
- Source: `paper/main.tex` (IEEEtran). Compiled PDFs: `paper/AffectAR_IEEE.pdf` (latest=v4.2), plus versioned `AffectAR_IEEE_v2/v3_1/v4_1/v4_2.pdf`.
- Compiled in Codespace with Tectonic.

## How to run
```bash
python start_demo.py
# web:    http://127.0.0.1:8000
# router: http://127.0.0.1:8790
```
Requires local ONNX models in `models/` (`enet_b2_8.onnx`, `wav2vec2_emotion_fp16.onnx`) and Python deps (onnxruntime, fastapi, uvicorn, etc.).

## OpenCode / resources
- No quota meter; limits show only as errors. Keep work lightweight.
- Codespace `shiny-halibut-975qg6666j5q3p7xx` (4-core/16GB/32GB) used for paper compile; stop when idle.

## Known limits (honest)
- Real webcam/mic emotion can be wrong (lighting, occlusion, pose, noise, accent, domain shift).
- v2/v3/v4 face+voice accuracy partly based on model-card/author benchmarks, not a new in-the-wild user study.
- MUStARD sarcasm/conflict not solved; text dropped in v3+.
- No cloud emotion inference; local-only. ONNX models not committed.
