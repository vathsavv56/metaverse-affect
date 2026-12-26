# GPU Analysis & Better Face-Emotion Model Recommendation

Date: 2026-12-26  
Scope: Analyze the local GPU and recommend a higher-accuracy pretrained face **emotion** model to replace/supplement the current HSEmotion `enet_b2_8.onnx` face model. (Face **detection**/cropping stays MediaPipe Face Landmarker; this is about face emotion recognition accuracy.)

---

## 1. System / GPU analysis (measured on this machine)

| Component | What this machine has |
|---|---|
| dGPU | **NVIDIA GeForce RTX 2050 (Laptop)** — Ampere GA107, 2048 CUDA cores, 16 SMs, 64 Tensor cores, 32 RT cores, **4 GB GDDR6**, 64-bit / 112 GB/s, TGP 30–45 W, **compute capability 8.6 (sm_86)** |
| Clock / compute | base 735–1185 MHz, boost ~1245–1477 MHz; ~5.1–6.05 TFLOPS FP32, ~10.2–12.1 TFLOPS FP16 |
| iGPU | Intel Iris Xe Graphics (1 GB shared) — not useful for ML acceleration |
| CPU | Intel Core i5-11320H, 4 cores / 8 threads, 3.20 GHz base |
| RAM | 7.8 GB |
| Driver | NVIDIA 576.28, supports **CUDA up to 12.9** |
| Current ML stack | Python 3.12.10; `onnxruntime 1.32.0` (**CPUExecutionProvider only**); `torch 2.15.0+cpu`; `transformers 5.24.1` |
| Disk | ~200 GB free |

### Key conclusions
- **The RTX 2050 is currently unused** by the demo: `speech_router/app.py` creates ONNX sessions with `providers=["CPUExecutionProvider"]`, and PyTorch is the CPU-only build. There is real GPU headroom to spend on a larger face model.
- **4 GB VRAM is the hard limit.** It comfortably fits *inference* (batch 1, fp16) of ViT-Base/Large, BEiT-Large (303 M params), or ConvNeXt-V2-Large, but not fine-tuning those models or large batches. The browser/Three.js avatar shares the same 4 GB.
- **7.8 GB system RAM is tight** when loading a ~1.2 GB fp32 model plus browser/camera — fine for one model, but close other heavy apps.
- Measured latency (this CPU, ONNX Runtime CPU):
  - Current `enet_b2_8.onnx` (260×260): **~22–38 ms/image**.
  - Candidate BEiT-Large (224×224, fp32, CPU): **~614 ms/image** (~17–28× slower on CPU).
  - Therefore a large transformer model needs GPU execution (target ~20–60 ms/image in fp16 on RTX 2050 — to be confirmed after CUDA install).

---

## 2. Candidate face-emotion models

Current: **HSEmotion/EmotiEffLib `enet_b2_8.onnx`** — EfficientNet-B2, 30 MB, AffectNet **66.29 % (7-class) / 63.03 % (8-class)** reported; 191 ms on Snapdragon 888 CPU.

| Candidate | Params / size | Reported accuracy | Fits 4 GB? | Verdict |
|---|---|---|---|---|
| HSEmotion `enet_b2_8_best` | ~30 MB | 66.51 % AffectNet-7 (+0.22) | yes | Not worth changing — negligible gain |
| **POSTER++** (ViT + landmark fusion) | 43.7 M | **67.49 % AffectNet-7**, 92.21 % RAF-DB (standard benchmarks) | yes | Only +1.2 pts; MIT code but checkpoint via Google Drive/Baidu; needs 68-landmark preprocessing and its own codebase → more integration work |
| S2D (ViT-B/16) | ~86 M | 67.62 % AffectNet-7 (standard) | yes | +1.3 pts; weights/reproducibility unclear |
| **Tanneru / BEiT-Large — AffectNet** | 303 M, 1.16 GB fp32 (0.58 GB fp16) | 74.6 % on cleaned/balanced AffectNet test (self-reported, own split) | yes (fp16) | Solid alternative if you want AffectNet-only lineage; Apache-2.0 |
| **Tanneru / BEiT-Large — FER + RAF-DB + AffectNet** ⭐ | **303 M, 1.16 GB fp32 (0.58 GB fp16)** | **76.2 % best val / 73.6 % acc, 0.6965 F1 on blended holdout** (self-reported) | **yes (fp16)** | **Recommended** — strongest available pretrained backbone (BEiT-Large), trained on 3 FER datasets, Apache-2.0, runs with installed `transformers` (no custom code) |
| DrGM ConvNeXt-V2-Large | 198 M, 749 MB | claims 90.4 % (evaluation looks leaky, 98 % full-dataset) | yes | **Avoid** — non-commercial CC-BY-NC-4.0 + unreliable metrics |
| ViT-Base FER blends (dima806, mo-thecreator, etc.) | ~86 M, 330 MB | 82–84 % claims on FER-2013/mixed holdouts | yes | FER-2013 (48×48 grayscale) is saturated; weaker in-the-wild evidence than the BEiT-Large candidate |
| Huuffy/VisageCNN (EffNet-B2 + MediaPipe landmarks) | ~8 M, ~90 MB | 87.9 % val (claim) | yes | No weights published at time of check → not usable |

### Recommendation
**`Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large`** (BEiT-Large, 303 M params, Apache-2.0) as the accuracy upgrade target:
- Strongest practical pretrained model currently downloadable on Hugging Face for 7-class FER, with a much larger backbone than EfficientNet-B2.
- Label order confirmed in card: `anger, disgust, fear, joy, neutral, sadness, surprise` (alphabetical; config labels are generic `LABEL_0..6`).
- Preprocessing: 224×224 RGB, rescale 1/255, normalize mean=0.5 / std=0.5.
- Fit on RTX 2050: fp16 weights ~0.58 GB + activations → comfortably under the 4 GB VRAM budget at batch 1.
- Apache-2.0 license; already downloaded locally to `models/hf_beit_large/` (1.16 GB, gitignored).

### Honest caveats
- The 73–76 % accuracy figures are **self-reported on cleaned/balanced/blended splits**, not the official AffectNet validation set. They are not apples-to-apples with HSEmotion's 66.29 % AffectNet-7 number, and no independent benchmark exists for this checkpoint yet.
- The only **standard-benchmark-verified** public option with weights is POSTER++ (+1.2 pts) — real but small, and more work to integrate.
- Recommended next step: benchmark BEiT-Large against `enet_b2_8` on ~100+ held-out frames from the actual webcam pipeline before advertising the gain in the paper.

### Quick sanity check (small sample; not a benchmark)
`experiments/eval_face_biet_large.py` ran both models on 30 FER-2013 test images (5 each for anger/fear/joy/neutral/sadness/surprise; 48×48 grayscale; disgust absent due to sampling):

| Model | Accuracy | Macro-F1 | Latency (this CPU) |
|---|---:|---:|---:|
| HSEmotion `enet_b2_8.onnx` (current) | 0.400 | 0.355 | 21.8 ms/img |
| BEiT-Large candidate | 0.600 | 0.461 | 613.7 ms/img |

This sample is **biased toward BEiT** (the candidate was trained on FER-2013; the current model was not) and is very small. It only confirms the candidate loads/works with label mapping and is stronger in practice; it is not a fair accuracy claim. Full output: `results/face_model_compare_fer_sample.json`.

---

## 3. GPU integration — done (measured on RTX 2050)

- Installed CUDA PyTorch: **`torch 2.11.0+cu128`** (2.75 GB wheel, replaces prior CPU build). `torch.cuda.is_available() == True`, device `NVIDIA GeForce RTX 2050`.
- `speech_router/app.py` `/api/predict_face` now loads **BEiT-Large** from `models/hf_beit_large` in fp16 on CUDA when available, with automatic fallback to HSEmotion `enet_b2_8.onnx` on CPU (if torch/CUDA/model missing). Response shape unchanged (`ok, model, device, labels, probs, top, confidence`).
- `web/app.js` now **crops the detected face** (MediaPipe landmark bounding box + 35 % margin, 288×288 JPEG) and sends that to the backend instead of the full 320×240 frame; it also skips backend calls when no face is detected.
- Measured on RTX 2050 (fp16, batch 1):
  - **~34.0 ms/image** inference (vs **613.7 ms** CPU fp32 → ~18× faster).
  - `/api/predict_face` end-to-end **~41 ms** warm (HTTP + resize + tensor + inference); first call ~9.8 s (one-time model load + CUDA init).
  - VRAM: **~1269 MiB / 4096 MiB** (includes CUDA context; leaves ~2.8 GB for OS/browser/avatar).
- 30-image FER-2013 sanity sample on GPU fp16: accuracy **0.567** / F1 **0.437** (CPU fp32 got 0.600 / 0.461 — tiny numerical change from fp16; same bias caveat: BEiT trained on FER-2013, tiny sample).

### Remaining / next steps
1. Live browser test with a real webcam (crop framing, lighting, latency, avatar VRAM).
2. Held-out in-the-wild validation against `enet_b2_8` (100+ labeled frames; this is the honest number to cite).
3. If webcam gain is small or VRAM is tight with the avatar, consider ONNX fp16 export or keep `enet_b2_8` as default with BEiT-Large optional.
4. Update paper/report wording (currently still v4.2) once validated.

## Files
- `experiments/eval_face_biet_large.py` — comparison script (small FER-2013 sample, runs current ONNX + BEiT-Large on CPU/GPU, saves JSON).
- `results/face_model_compare_fer_sample.json` — measured sanity-check output (GPU fp16).
- `models/hf_beit_large/` — downloaded candidate model files (1.16 GB; gitignored).
- `reports/gpu_face_model_analysis.md` — this report.
- Modified: `speech_router/app.py` (BEiT-Large GPU endpoint + ONNX fallback), `web/app.js` (face crop + model label), `web/index.html` (model note).
