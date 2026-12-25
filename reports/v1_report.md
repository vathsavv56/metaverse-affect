# AffectAR v1 (current) — Report

Date: 2025-12-25
Repo: https://github.com/vathsavv56/metaverse-affect
Commit baseline: v1 (this report)

## What v1 is (simple)
- Live browser demo (webcam + mic). Local-first, no cloud emotion inference.
- 3 inputs, 1 final combined emotion (7 classes: anger, disgust, fear, joy, neutral, sadness, surprise).
- **Face model (1):** Tiny MLP on MediaPipe face blendshapes (`face_full.js`).
- **Voice tone model (1):** Tiny MLP on 12 prosody/audio features (`prosody.js`, real-time mic tone, not words).
- **Words/text model (1):** TF-IDF + Logistic Regression (`text_goemotions.js`) on typed/transcribed words.
- **Speech-to-text (not emotion):** local router (`speech_router/`) auto-routes Indic -> SraVaani, foreign -> Cohere Transcribe via Hex.
- Fusion: quality + uncertainty (entropy) weighted; smoothed output; mixed-signal warning.

## Measured results (real)
- **Text (GoEmotions 7-class, test 5427):** acc **0.614**, macro-F1 **0.515** (95% bootstrap CI [0.490, 0.540]). Calibrated confidence: ECE **0.044 -> 0.020**.
- **Face (RAF-DB 7-class, test 3068):** macro-F1 **0.450** (found subset 2991: 0.486). Corruptions: dim 0.377, glasses 0.290, bar 0.091 (severe). Region-dropout training did NOT help (negative).
- **MELD fusion (test 2610):** text-only 0.237, audio-only 0.145 (clean) / 0.093 (0 dB noise). Quality+entropy fusion **0.243** clean / **0.234** @0 dB vs equal-weight 0.215 @0 dB (+1.9 pts, modest).
- **MUStARD conflict/sarcasm flag:** AUC **0.527**, acc **0.535** vs majority 0.540 (negative; not a sarcasm detector).
- **Tracking (synthetic, n=30):** Quality-Aware One Euro dim jitter **1.20 px** vs fixed One Euro **2.28 px** / no filter **4.06 px**; lag **6.7/33.3 ms** vs MindAR-like 133.3 ms.

## How v1 improves on the 23 base paper limitations (honest)

| Base-paper limitation (from 23-paper review) | v1 status | What we did / evidence |
|---|---|---|
| Demos show accuracy but not real-time deployable WebAR pipeline | **Improved** | Real browser demo (camera+mic+router), local-first, runs on normal laptop. |
| Heavy models / cloud dependence | **Improved** | Tiny MLPs + TF-IDF + MediaPipe; no cloud emotion inference; local router. |
| Tracking jitter/lag tradeoff (smoothing vs responsiveness) | **Improved (measured)** | Quality-Aware One Euro: dim jitter 4.06->1.20 px with 33 ms lag (vs 133 ms). |
| Fixed fusion / noisy modality hurts result | **Partially improved** | Quality+entropy fusion: better than audio-only/equal under 0 dB noise (+1.9 pts), but gain modest. |
| Overconfident predictions | **Improved (text)** | Temperature scaling: ECE 0.044->0.020. |
| Speech-mouth motion corrupts face emotion | **Partial/limited** | Speech-safe face split implemented; small/no gain (negative/limited). |
| Occlusion/poor lighting robustness | **Not solved** | RAF-DB corruptions show big drops; region-dropout did not help. |
| Sarcasm/conflict detection | **Not solved** | MUStARD AUC 0.527 (near chance). |
| Multilingual speech support (esp. Indic) | **Improved (engineering)** | SraVaani for Indic, Cohere for foreign, auto-routing via local Hex router. |
| Privacy / local execution | **Improved** | Camera/mic processed locally; no frame/audio upload by web app. |
| Honest evaluation / reporting failure cases | **Improved** | Reports jitter, lag, ECE, noise, corruption, and negative results. |
| Raw emotion accuracy vs strong SOTA | **Not better** | v1 accuracy is modest (face 0.45 macro-F1, voice weak). This is the main v2 target. |

## Main v1 limitations (to fix in v2)
- Face accuracy modest/domain-shifted (RAF-DB tiny model -> webcam blendshapes).
- Voice tone model weak (12 handcrafted features).
- Text model lightweight but limited.
- No in-the-wild user study; no large WER/latency benchmark for SraVaani/Cohere.

## v2 plan (next)
- Plug in **ONE better pretrained face emotion model** (EmotiEffLib/HSEmotion enet_b0 ONNX, 8-class, real-time).
- Keep **ONE voice model** and **ONE text model** (do not add model clutter).
- Keep same UI/fusion/router/local-first design; measure improvement against v1.
