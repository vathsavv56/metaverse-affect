# AffectAR web demo (live)

Simple live demo: webcam face emotion + mic voice-tone + optional words (typed or transcribed by local router).

## Run

```bash
# from repo root (serves web on :8000 and local backend on :8790)
python start_demo.py
# open http://127.0.0.1:8000
```

## What is real-time

- **Face emotion (v5):** webcam -> MediaPipe Face Landmarker landmarks/blendshapes -> cropped face (square, 1.35x margin, 288x288 JPEG) -> local `/api/predict_face` -> **BEiT-Large** fp16 on CUDA (automatic fallback: HSEmotion `enet_b2_8` ONNX on CPU).
- **Voice tone:** mic -> VAD-gated 5 s window -> local `/api/predict_voice` -> wav2vec2 speech-emotion ONNX (fp16, 7 classes), updated ~2 s while speaking. This is **not** speech-to-text.
- **Fusion:** confidence-weighted face+voice merge with adaptive smoothing/hysteresis; silence and no-face frames are gated.
- **Avatar:** 5 premade TalkingHead GLBs (Avaturn, Avatar SDK, Brunette, MPFB, VRoid) switchable at top-right; expression follows detected emotion. Use `?view=avatar` or `?view=avatar&avatar=<id>`.
- **Words (only when you provide them):** local speech router transcription / typed text (separate from the v3+ emotion path).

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

## Avatar

The Avatar view uses premade single-file GLBs with ARKit blendshapes from
[`met4citizen/TalkingHead`](https://github.com/met4citizen/TalkingHead/tree/main/avatars):
`web/assets/avatar/` contains `avaturn.glb`, `avatarsdk.glb`, `brunette.glb`,
`mpfb.glb` and `vroid.glb`.

- **Switcher:** use the dropdown (or `‹` / `›` arrows) at the top right of the avatar to switch between all 5 premade faces; each loads in place without reloading the page.
- **Licences:** Avaturn / Avatar SDK are free for **non-commercial** use; Ready Player Me (Brunette) is CC BY-NC 4.0; MPFB is CC0; VRoid is anime-style. Check upstream before commercial use. The old ReadyPlayerMe `SK_Kate_*.glb` files remain but are unused.
- **Expressions:** neutral, joy, sadness, anger, fear, disgust, surprise. They follow the live detected emotion (the caption shows the active one); there is no manual emotion-preview bar.
- **Links:** `?view=avatar` opens Avatar view directly; add `&avatar=<id>` (`avaturn`, `avatarsdk`, `brunette`, `mpfb`, `vroid`) to pick a face.
- **Code:** expression morphs and per-avatar framing live in `web/avatar.js`; `vroid.glb` needs Three.js `MeshoptDecoder`, which is enabled in the loader.
