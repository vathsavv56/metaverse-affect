# AffectAR v4.1 — Report

## Added
- Premade 3D avatar: **Kate (ReadyPlayerMe)** from EkaterinaGorbunova/3D-avatar-generator (Three.js + ARKit morph targets).
- **Camera / Avatar** toggle button (same detection keeps running).
- Avatar expression changes from detected emotion (anger/disgust/fear/joy/neutral/sadness/surprise).

## Stability fix
- Voice emotion prediction now runs only when real speech is detected (VAD/RMS gate), preventing random flips during silence/background noise.

## Models (unchanged from v3.1)
- Face: HSEmotion `enet_b2_8` ONNX (1 model)
- Voice: wav2vec2 SER fp16 ONNX (1 model)
- Text: dropped
