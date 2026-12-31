# STATUS — AffectAR (Metaverse Affect)

**Last updated:** 2026-12-31 (v6: audEERING dimensional voice model on CUDA + V/A/D-prototype formula; paper v6)

## Current state (v6)
- **v5:** face emotion upgraded from HSEmotion `enet_b2_8` to **BEiT-Large** (`Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large`, 303M params, 7 classes, Apache-2.0) in `/api/predict_face`, running **fp16 on CUDA** (RTX 2050 4GB) via `torch 2.11.0+cu128`; automatic fallback to `enet_b2_8.onnx` on CPU. Frontend now sends a **cropped face** (MediaPipe landmark bbox, square 1.35x margin, 288x288 JPEG) instead of the full frame and skips backend calls with no face. Measured: ~34 ms/img GPU inference (vs ~614 ms CPU fp32), ~41 ms warm endpoint, ~1.27 GB VRAM. 30-image FER-2013 sanity sample: BEiT-Large GPU 56.7% acc / 0.437 F1 vs current enet_b2_8 40% / 0.355 - tiny/biased (BEiT trained on FER-2013), not a real benchmark. See `reports/v5_report.md`, `reports/gpu_face_model_analysis.md`.
- Repo: `https://github.com/vathsavv56/metaverse-affect` (`main`, public). Latest: v5 release commit.
- Demo: **live camera + voice only** (no replay), one **Start/Stop** button. Camera/Avatar toggle shows either live camera or a premade 3D avatar from TalkingHead (5 faces: Avaturn, Avatar SDK, Brunette, MPFB, VRoid; ARKit blendshapes; non-commercial/CC0 mix) whose expression reacts to detected emotion; a dropdown + arrows at the top-right with `?avatar=<id>` switches all 5 faces (no manual emotion-preview bar). Old ReadyPlayerMe "Kate" assets remain but are unused.
- Prediction uses **1 face model + 1 voice model** (local backend via FastAPI):
  - Face: BEiT-Large fp16 on CUDA (preferred); fallback HSEmotion/EmotiEffLib `enet_b2_8.onnx` (AffectNet 8-class -> app 7 classes; contempt dropped; reported 66.29% 7-class / 63.03% 8-class by model authors).
  - Voice (v6): audEERING `wav2vec2-large-robust-12-ft-emotion-msp-dim` (165M, MSP-Podcast V/A/D regression) in torch fp16 on CUDA + fixed Gaussian V/A/D-prototype formula (sigma=0.25) -> 7-class posterior for the unchanged v4.2 fusion. Unseen-IEMOCAP probe (120 clips): restricted-4 0.675 vs previous wav2vec2-base ONNX 0.475; 46 ms/clip, 0.48 GB peak VRAM. Fallback order after audEERING: tiantiaf WavLM-large categorical (`models/tiantiaf-wavlm-large-categorical-emotion/`), then wav2vec2 ONNX (`wav2vec2_emotion_fp16.onnx`, Dpngtm base). See `experiments/bench_ser_audeering.py`, `results/ser_audeering_bench.json`.
- Fusion (v4.2): confidence-weighted (quality × entropy+margin confidence), log-prob agreement blend, disagreement down-weighting, silence/no-face gating, adaptive EMA+hysteresis.
- Avatar (v5): 5 TalkingHead GLBs (`avaturn`, `avatarsdk`, `brunette`, `mpfb`, `vroid`) with in-page switch + loading overlay + `?view=avatar&avatar=<id>` deep links; `vroid.glb` uses Three.js `MeshoptDecoder`; per-avatar auto-framing; `eyesLookDown` aliased to split eye-look morphs on heads lacking it.
- Voice stability/cleanup: VAD/RMS speech gate (no prediction on silence), browser noiseSuppression/echoCancellation/autoGainControl + WebAudio high-pass + compressor. Voice-only window ~2s trailing, 500ms timer/min-gap (camera+voice remains 1.5s min-gap); GPU inference ~30–50ms warm.
- Speech router (`speech_router/`, FastAPI): transcription only. Foreign -> Cohere Transcribe, Indic -> SraVaani 1.0 GGUF via Hex (`custom-4d5a80ac254fcd52`). Indic never routed to Cohere. Not used in v3+ emotion prediction path.
- Models are local/gitignored (`models/*.onnx`, `models/hf_beit_large/`, `models/audeering-wav2vec2-large-robust-12-msp-dim/`, `models/tiantiaf-wavlm-large-categorical-emotion/`); fresh clone needs model files.

## Version history
- v1 (`31a2351`): baseline (blendshape MLP face + 12-feature prosody MLP voice + TF-IDF text, Q+E fusion). See `reports/v1_report.md`.
- v2 (`1ae4227`): face swapped to HSEmotion `enet_b0_8_best_vgaf` ONNX (one model). Paper v2. See `reports/v2_report.md`.
- v3 (`2d96714`): camera+voice only; face `enet_b2_8`; voice wav2vec2 SER ONNX; single Start.
- v3.1 (`912b2aa`): voice upgraded to fp16 wav2vec2 + 5s window. Paper v3.1.
- v4.1 (`5ef8e4b`/`5a4d3d6`): premade Kate avatar + Camera/Avatar toggle; voice silence gate + mic noise cleanup. Paper v4.1.
- v4.2 final (`f12610b`/`caeff23`/`ca2e5d1`): confidence-weighted face+voice fusion merge + adaptive smoothing. Paper v4.2.
- v5: BEiT-Large face emotion on CUDA GPU (fp16) + MediaPipe face crop + ONNX fallback; 5 TalkingHead avatars with switcher; paper v5 + PDF. See `reports/v5_report.md`.
- v6: voice model replaced (audEERING dimensional + V/A/D-prototype Eq.) after unseen-IEMOCAP probe beat both the previous base ONNX and a larger RAVDESS-only model; ensembles with the old voice model hurt and were rejected; paper v6.

## Real measured results (honest)
- GoEmotions text (7-class, 4k TF-IDF+LR): acc 0.614, macro-F1 0.515 [0.490,0.540], ECE 0.044->0.020.
- RAF-DB blendshapes (3 seeds): clean macro-F1 0.450 (found-only 0.486); glasses 0.290; bar 0.091; dim 0.377. Region-dropout did NOT help (negative).
- RAVDESS speech-gate probe (Actor_01): small/no clip-F1 gain; target not met (negative/partial).
- MELD fusion (text+prosody, noisy audio): clean text F1 0.237, audio 0.145; at 0 dB equal 0.215 vs Q+E 0.234 (+1.9 pts).
- MUStARD conflict flag: dv AUC 0.527, flag@0.25 acc 0.535 vs majority 0.540 (negative; mismatch signal, not sarcasm detector).
- Tracking sim: Q-OneEuro dim jitter 1.20 px vs fixed 2.28 px (-47%) at +27 ms lag.
- v5 face sanity (30 FER-2013 test images, tiny/biased): enet_b2_8 CPU acc 0.400 / F1 0.355 / 16.9 ms; BEiT-Large GPU fp16 acc 0.567 / F1 0.437 / 34.0 ms (BEiT CPU fp32 0.600 / 0.461 / 613.7 ms). Not a benchmark.

## Paper
- Source: `paper/main.tex` (IEEEtran). Compiled PDFs: `paper/AffectAR_IEEE.pdf` (latest=v5), plus versioned `AffectAR_IEEE_v2/v3_1/v4_1/v4_2/v5.pdf`.
- Compiled in Codespace with Tectonic.

## How to run
```bash
python start_demo.py
# web:    http://127.0.0.1:8000
# router: http://127.0.0.1:8790
```
Requires local models in `models/`: ONNX voice (`wav2vec2_emotion_fp16.onnx`), face fallback (`enet_b2_8.onnx`), and for GPU face emotion the HF folder `models/hf_beit_large/` (`model.safetensors`, `config.json`, `preprocessor_config.json`) plus a CUDA build of `torch` (installed: `2.11.0+cu128`) and `transformers`. Python deps: onnxruntime, fastapi, uvicorn, etc.

## OpenCode / resources
- No quota meter; limits show only as errors. Keep work lightweight.
- Codespace `shiny-halibut-975qg6666j5q3p7xx` (4-core/16GB/32GB) used for paper compile; stop when idle.

## Known limits (honest)
- Real webcam/mic emotion can be wrong (lighting, occlusion, pose, noise, accent, domain shift).
- v2/v3/v4 face+voice accuracy partly based on model-card/author benchmarks, not a new in-the-wild user study.
- MUStARD sarcasm/conflict not solved; text dropped in v3+.
- No cloud emotion inference; local-only. ONNX models not committed.
