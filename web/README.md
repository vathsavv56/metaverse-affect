# AffectAR web demo (live)

Simple live demo: webcam face emotion + mic voice-tone + optional words (typed or transcribed by local router).

## Run

```bash
cd web
python -m http.server 8000
# open http://127.0.0.1:8000
```

## What is real-time

- **Face (real-time):** webcam -> MediaPipe Face Landmarker blendshapes -> tiny MLP (local, in browser).
- **Voice tone (real-time):** mic -> local prosody features/VAD -> tiny MLP. This is **not** speech-to-text.
- **Words (only when you provide them):** type text and click Analyze, or click **Record 4s & transcribe** to send a recorded clip to the local speech router.

## Speech router (for transcription)

```bash
pip install -r speech_router/requirements.txt
python -m speech_router.server
# http://127.0.0.1:8790
```

- Mock (no Hex/models): set `AFFECTAR_SPEECH_MOCK=1`
- Real routing: Indic language -> SraVaani (Hex). Foreign/unknown -> Cohere Transcribe (Hex). See `speech_router/README.md`.

## MediaPipe assets (required for face)

The large MediaPipe WASM/model binaries are not committed. Download them into `web/` (see commands in the root README / previous setup notes). The page will load but face analysis will show an error until the model files are present.
