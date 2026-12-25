# AffectAR v2 — Report (upgrade over v1)

Date: 2025-12-25
Status: v2-dev (model plugged in)

## What changed (v1 -> v2)
**Rule followed:** ONE model for face, ONE model for voice, ONE model for words.

### Face (REPLACED with 1 better pretrained model)
- **v1:** Tiny MLP trained by us on RAF-DB blendshapes (small, domain-shifted). Macro-F1 0.450 (RAF-DB test).
- **v2:** **HSEmotion / EmotiEffLib `enet_b0_8_best_vgaf.onnx`** (EfficientNet-B0, ONNX, ~16 MB) — pretrained on AffectNet (large in-the-wild dataset).
  - Reported by EmotiEffLib: AffectNet 8-class **61.32% / 7-class 64.57%** (and better VGAF/AFEW behavior than v1 tiny model).
  - Integrated as the ONLY face emotion model in the demo (backend `/api/predict_face`, local ONNX Runtime). Old blendshape MLP is only a fallback if backend is unavailable.
  - Labels mapped to our 7 classes (AffectNet contempt dropped/renormalized).

### Voice (kept as 1 model)
- **Still ONE model:** Tiny MLP prosody model (`prosody.js`, 12 audio features) for real-time voice tone.
- No extra voice models added.

### Words/text (kept as 1 model)
- **Still ONE model:** TF-IDF + Logistic Regression (`text_goemotions.js`).
- No extra text models added.

### Speech-to-text (not emotion model)
- SraVaani (Indic) / Cohere Transcribe (foreign) via local Hex router — unchanged (transcription only).

## Why v2 is better than v1
- **Face accuracy expected much better:** pretrained AffectNet EfficientNet-B0 (61-65% class accuracy reported) vs v1 tiny RAF-DB MLP (45% macro-F1). Bigger training data, stronger image model, real image input (not only blendshapes).
- **Same real-time/local design:** still local-first; ONNX runs on CPU; no cloud emotion inference.
- **Same simple fusion:** quality + uncertainty weighted fusion, smoothing, mixed-signal warning.
- **No model clutter:** exactly 1 face + 1 voice + 1 text emotion model.

## Improvement vs the 23 base-paper limitations

| Base-paper limitation | v1 | v2 |
|---|---|---|
| Raw face emotion accuracy weak in lightweight demo | Modest (0.45 macro-F1) | **Improved**: pretrained HSEmotion AffectNet model (reported 64.57% 7-class / 61.32% 8-class). |
| Not deployable real-time WebAR pipeline | Improved | **Kept/improved** (same local pipeline, better face model). |
| Heavy/cloud models | Improved | **Kept** (16 MB ONNX, CPU, local). |
| Tracking jitter/lag tradeoff | Improved (QA One Euro) | **Kept**. |
| Noisy modality hurts fusion | Partially improved | **Kept** (same quality+entropy fusion). |
| Overconfident outputs | Improved (text ECE) | **Kept** (text calibrated); face uses softmax probs from stronger model. |
| Speech-mouth motion corrupts face | Partial | **Partially improved**: image model sees full face context; still harder while speaking (quality down-weighted). |
| Occlusion/poor lighting | Not solved | **Still limited** (better model helps some, but not solved). |
| Sarcasm/conflict | Not solved | **Still not solved** (flag is mismatch indicator only). |
| Multilingual speech support | Improved | **Kept** (SraVaani/Cohere router). |
| Privacy/local execution | Improved | **Kept** (local). |
| Honest evaluation | Improved | **Kept**. |

## Honest limits (still true)
- Not SOTA-perfect; real-world webcam emotion is noisy.
- Voice model is still the weak/lightweight one (12 prosody features).
- Text model is still lightweight TF-IDF (good enough, not transformer).
- No large in-the-wild user study; no WER/latency benchmark.
- Contempt class from 8-class model is merged away (our UI uses 7 classes).

## How to run v2
```bash
python start_demo.py
```
This starts web (8000) + router (8790). The face endpoint `/api/predict_face` uses `models/enet_b0_8_best_vgaf.onnx`.

If model file is missing, download:
`models/enet_b0_8_best_vgaf.onnx` from HSEmotion/EmotiEffLib (AffectNet enet_b0_8_best_vgaf ONNX).
