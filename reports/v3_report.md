# AffectAR v3 — Report (upgrade over v1/v2)

Date: 2025-12-25

## What changed (v2 -> v3)
**Rule:** ONE face model + ONE voice model. Text model removed from prediction.

### Face (1 model, upgraded)
- **v1:** tiny RAF-DB blendshape MLP (macro-F1 0.450 on RAF-DB test).
- **v2:** HSEmotion `enet_b0_8_best_vgaf.onnx` (EfficientNet-B0, AffectNet-pretrained). Reported 64.57% (7-class) / 61.32% (8-class).
- **v3:** HSEmotion `enet_b2_8.onnx` (EfficientNet-B2, AffectNet-pretrained, ONNX, 260x260). Reported **66.29% (7-class) / 63.03% (8-class)** (EmotiEffLib). Stronger than v2 face model, still local ONNX.

### Voice (1 model, upgraded)
- **v1/v2:** tiny prosody MLP (12 handcrafted features) — weak/noisy.
- **v3:** pretrained `wav2vec2` speech-emotion model (ONNX q4, local backend). Labels mapped to 7 classes (angry/calm/disgust/fearful/happy/sad/surprised -> anger/neutral/disgust/fear/joy/sadness/surprise). Reported ~79.9% val accuracy by model card (RAVDESS/SER benchmark context) — much stronger than handcrafted 12-feature MLP.

### Text
- **v1/v2:** TF-IDF + Logistic Regression (GoEmotions 7-class, macro-F1 0.515).
- **v3:** **Dropped from prediction/UI** (camera + voice only), as requested.

### UI
- Single **Start/Stop** button (starts camera + mic together).
- Camera left, final prediction + emotion-mix bars right.
- No separate camera/mic/transcribe controls.

## v1 -> v3 difference (summary)
| Area | v1 | v3 |
|---|---|---|
| Face model | Tiny RAF-DB blendshape MLP | Pretrained HSEmotion EfficientNet-B2 ONNX (AffectNet) |
| Face accuracy (reference) | 0.450 macro-F1 (RAF-DB test) | 66.29% 7-class / 63.03% 8-class (model-reported, AffectNet) |
| Voice model | 12-feature prosody MLP (weak) | Pretrained wav2vec2 SER ONNX (q4) |
| Voice accuracy (reference) | ~0.145 MELD / noisy | ~79.9% reported val acc (model card; different benchmark) |
| Text model | TF-IDF+LR used | Dropped |
| Inputs used | face+voice+text | face+voice only |
| Fusion | quality+entropy (3 inputs) | quality+entropy (2 inputs) |
| UI | multiple controls | single Start button |
| Local-first | yes | yes (ONNX local backend) |

## Honest limits
- v3 face/voice "accuracy" references are model-card/reported benchmarks, not a new in-the-wild webcam benchmark on our users.
- Real webcam/mic conditions still noisy; lighting, occlusion, silence, accents affect results.
- Voice model is stronger than v2 prosody MLP but still not perfect for spontaneous real speech.
- No text/channel now means no speech-content cue (by design in v3).
