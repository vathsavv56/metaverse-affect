# AffectAR v5 - Final report

## What changed since v4.2 (what is better)
- **Stronger face model on the local GPU:** `/api/predict_face` now uses **BEiT-Large** (`Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large`, 303 M params, 7 classes, Apache-2.0) in **fp16 on CUDA** (RTX 2050 4 GB, `torch 2.11.0+cu128`), replacing the HSEmotion `enet_b2_8.onnx` CPU model as the preferred path.
- **Automatic CPU fallback:** if CUDA/torch/transformers or `models/hf_beit_large/` is missing, the endpoint falls back to HSEmotion `enet_b2_8.onnx` on CPU with the same response shape.
- **Face crop input:** the browser now sends a **cropped face** (MediaPipe landmark bbox, square, 1.35x margin, 288x288 JPEG, quality 0.9) instead of the full 320x240 webcam frame; backend calls are skipped when no face is detected. This matches the classifier's training framing and cuts wasted inference.
- **Measured GPU latency (RTX 2050, fp16, batch 1):** ~34.0 ms/image inference (vs ~613.7 ms for BEiT-Large on CPU fp32, ~18x faster); ~41 ms warm `/api/predict_face` end-to-end; ~1269 MiB VRAM (CUDA context included); first call ~9.8 s model load/init.
- **Avatar choice:** replaced the single ReadyPlayerMe Kate avatar with **5 premade TalkingHead GLBs** (Avaturn, Avatar SDK, Ready Player Me Brunette, MPFB, VRoid) selectable via a top-right dropdown/arrows or `?avatar=<id>`; expression morphs react to detected emotion; removed the manual emotion-preview chips and the `brunette-t` duplicate. `vroid.glb` is supported via Three.js `MeshoptDecoder`; each avatar is auto-framed on its head mesh/bone. Old ReadyPlayerMe `SK_Kate_*.glb` files remain unused.
- **UI/robustness:** loading overlay while switching avatars, credit label updates per avatar, `?view=avatar` deep link, URL reflects selected avatar; caption shows the active expression; `eyesLookDown` aliased to split eye-look shapes on heads that lack it.

## Sanity check (small; not a benchmark)
30 balanced FER-2013 test images (5 each for anger/fear/joy/neutral/sadness/surprise; 48x48 grayscale; disgust absent). `results/face_model_compare_fer_sample.json`.

| Model | Device | Accuracy | Macro-F1 | Avg latency |
|---|---|---:|---:|---:|
| HSEmotion `enet_b2_8.onnx` | CPU | 0.400 | 0.355 | 16.9 ms/img |
| BEiT-Large | CPU fp32 | 0.600 | 0.461 | 613.7 ms/img |
| BEiT-Large | CUDA fp16 | 0.567 | 0.437 | 34.0 ms/img |

**Caveat:** sample is tiny and biased toward BEiT-Large (trained on FER-2013; `enet_b2_8` was not). It verifies label mapping, speed and GPU integration only. No new in-the-wild webcam benchmark is claimed; held-out webcam validation remains future work.

## Models
- Face: BEiT-Large fp16 CUDA (preferred) / HSEmotion `enet_b2_8` ONNX CPU (fallback)
- Voice: wav2vec2 SER fp16 ONNX (unchanged)
- Avatars: 5 TalkingHead GLBs (`avaturn`, `avatarsdk`, `brunette`, `mpfb`, `vroid`)
- Fusion: confidence-weighted face+voice + adaptive smoothing (unchanged from v4.2)
