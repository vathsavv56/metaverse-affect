# AffectAR web demo

## Run

The replay demo works on a local static server (module/imports and camera require HTTP, not `file://`).

```bash
cd web
python -m http.server 8000
# open http://localhost:8000
```

## Modes

- **Replay demo** (default): scripted 24 s scenario (bright / joy / dim sadness / speaking-while-angry text / surprise / occlusion / sarcasm-style mismatch). Runs fully in-browser with no camera/mic.
- **Live camera**: uses your webcam + microphone locally. Requires the MediaPipe model files below. Nothing is uploaded.

## MediaPipe assets (for Live camera)

The git repo excludes the large MediaPipe WASM/model binaries. Replay works without them. For live camera, place:

- `web/models/face_landmarker.task` — from Google MediaPipe (`face_landmarker.task`, float16)
- `web/vendor/mediapipe/wasm/vision_wasm_internal.{js,wasm}`
- `web/vendor/mediapipe/wasm/vision_wasm_nosimd_internal.{js,wasm}` (optional)

The JS loader/bundle is already included at `web/vendor/mediapipe/vision_bundle.mjs`.

Quick download (PowerShell):

```powershell
mkdir -Force web\models, web\vendor\mediapipe\wasm
curl.exe -L -o web\models\face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
$tmp = "$env:TEMP\mp"; mkdir -Force $tmp; cd $tmp
npm pack @mediapipe/tasks-vision@latest
tar xzf mediapipe-tasks-vision-*.tgz
copy package\wasm\vision_wasm_internal.* <repo>\web\vendor\mediapipe\wasm\
```

## Speech router (optional)

```bash
python -m speech_router.server
# router: http://127.0.0.1:8790
```

Then use the "Speech & text" panel to upload audio or type text. The router uses Hex + SraVaani for Indic languages and Hex + Cohere Transcribe for foreign languages (see `speech_router/README.md`).
