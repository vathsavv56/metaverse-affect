# AffectAR — Quality-aware multimodal affect for WebAR / Metaverse

A lightweight, **local-first** affect-sensing prototype for WebAR avatars. It combines face blendshapes, prosody, and optional speech-to-text into a calibrated, quality-aware emotion estimate — and it shows the *measurement layer* (confidence, quality, drift, latency) instead of pretending affect is certain.

> **Research demo for expressed affect, not inner feelings or diagnoses.** Real benchmark results are modest and some claims are negative/partial; see `results/` and the paper.

## What this repo contains

- `web/` — browser demo (MediaPipe Face Landmarker + tiny MLPs + quality-aware One Euro + VAD speech gate + quality/entropy fusion + hysteresis). Runs as a **replay demo** (no hardware) or **live camera**.
- `affectar/` — small Python package: One Euro / quality-aware filter, tiny MLP, calibration (temperature scaling/ECE), quality+entropy fusion, hysteresis, conflict flag, prosody features.
- `speech_router/` — local FastAPI router for the Hex speech engine: **foreign → Cohere Transcribe**, **Indic → SraVaani 1.0 (GGUF) imported into Hex**. Mock mode included.
- `experiments/` — reproducible scripts for the reported measurements (text/GoEmotions, RAF-DB blendshape face model, MELD text+prosody fusion under noise, MUStARD conflict probe, tracking simulation).
- `results/` — measured JSON outputs used in the paper/UI.
- `paper/` — IEEE-style LaTeX source and figures.
- `notebooks/` — Colab demo notebook (runs from committed lightweight artifacts).

## Quick start (web demo)

```bash
cd web
python -m http.server 8000
# open http://localhost:8000
```

- Click **Start replay** for the no-hardware demo (24 s scripted scenario: bright/dim/speech/occlusion/sarcasm-style mismatch).
- Toggle **Baseline / Proposed** to see the effect of quality-aware filtering, speech gating, quality+entropy fusion, and hysteresis.
- **Run both modes** computes jitter/lag/label-flips on the same replay.

Live camera needs the MediaPipe face-landmarker model/WASM (not committed because of size). See `web/README.md`.

## Speech router (Hex)

```bash
pip install -r speech_router/requirements.txt
python -m speech_router.server   # http://127.0.0.1:8790
```

- Mock (no Hex): `AFFECTAR_SPEECH_MOCK=1 python -m speech_router.server`
- Real Hex: install Hex desktop, then import SraVaani:

```bash
# Linux/macOS
./speech_router/scripts/setup_hex_sravaani.sh
# Windows PowerShell
./speech_router/scripts/setup_hex_sravaani.ps1
```

Routing policy (enforced): `auto` + Indic language hint → SraVaani; foreign/unknown → Cohere Transcribe. Indic audio is never routed to Cohere.

## Reproduce measurements (Codespace/Colab)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# datasets are downloaded by scripts into AFFECTAR_DATA (default ~/job/data)
PYTHONPATH=. python experiments/run_text_goemotions.py
PYTHONPATH=. python experiments/face_extract.py --rafdb-only
PYTHONPATH=. python experiments/train_face.py
PYTHONPATH=. python experiments/run_meld_fusion.py
PYTHONPATH=. python experiments/run_mustard_conflict.py
PYTHONPATH=. python experiments/run_tracking_sim.py
```

## Real results (honest)

| Experiment | Result (real) |
|---|---:|
| Text (GoEmotions 7-class, browser 4k TF‑IDF+LR) | acc 0.614, macro‑F1 0.515 [0.490, 0.540], ECE 0.044→0.020 |
| Face (RAF‑DB blendshapes, 7-class, 3 seeds) | clean macro‑F1 0.450 (found-only 0.486); glasses 0.290; occluded 0.091; dim 0.377 |
| Region-dropout (G3) | did **not** improve RAF‑DB occlusion/dim (negative) |
| RAVDESS speech-gate (G2, Actor_01 unseen) | small/no clip-F1 gain; +3pt target not met (negative/partial) |
| MELD fusion (text+prosody, noisy audio) | clean text F1 0.237, audio 0.145; at 0 dB: equal 0.215 vs Q+E 0.234 (+1.9 pts) |
| MUStARD conflict flag (G5) | dv AUC 0.527, flag@0.25 acc 0.535 vs majority 0.540 (negative) |
| Tracking sim (G1, T1–T4) | Q-OneEuro: dim jitter 1.20 px vs fixed 2.28 px (−47%) at +27 ms lag; similar dim jitter to MindAR-style with ~100 ms less lag |

## Privacy

- Camera frames, mic audio, and face/blendshape features are processed in the browser tab for the demo; no frames/audio are uploaded by the web app.
- The speech router runs on `127.0.0.1` and only receives audio you explicitly upload.
- No analytics, no accounts, no cloud emotion inference in the demo path.

## Limitations (reported, not hidden)

- Affect is inferred from observable signals (face/voice/text), not ground-truth inner emotion.
- RAF-DB/MELD/MUStARD are acted/curated; in-the-wild WebAR performance will differ.
- The blendshape→emotion face model is modest (7-class, small MLP) and domain-shifted from RAF-DB to MediaPipe blendshapes.
- SraVaani/Cohere routing is implemented and verified on small samples; large multilingual WER/latency evaluation is future work.
- MUStARD conflict flag did not separate sarcasm; it should be presented as a mismatch signal, not a sarcasm detector.

## License

MIT (code). Dataset/model licenses remain with their original owners (see paper/README notes).
