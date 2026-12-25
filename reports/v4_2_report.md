# AffectAR v4.2 — Final report

## What changed (fusion/accuracy)
- **Confidence-weighted fusion**: face+voice merged using signal quality * model confidence (entropy + top-margin), not fixed weights.
- **Log-prob (geometric) blend**: agrees more strongly when face and voice match; reduces random flips when they disagree.
- **Disagreement handling**: weaker/less-confident signal is down-weighted when signals conflict.
- **Voice quality from model confidence**: voice weight reflects wav2vec2 confidence + speech/loudness (not constant).
- **Face quality includes model confidence**: uncertain face frames contribute less.
- **No-face gate**: when no face is detected, face does not guess.
- **Silence gate (kept)**: voice runs only during/just after speech; stale voice decays to zero.
- **Adaptive smoothing**: reacts faster when confident, more stable when uncertain.

## Models (unchanged)
- Face: HSEmotion `enet_b2_8` ONNX (1 model)
- Voice: wav2vec2 SER fp16 ONNX (1 model)
- Avatar: premade Kate (ReadyPlayerMe) with Camera/Avatar toggle (UI only)

## Small follow-up
- Voice update interval set to ~2s (keeps 5s audio context) for faster response while speaking.
