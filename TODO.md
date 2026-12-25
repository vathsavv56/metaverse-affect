# TODO

## Done
- [x] Repo scaffold + speech router + experiments + results (v1 baseline).
- [x] v1 report/paper baseline.
- [x] v2: HSEmotion enet_b0_8 ONNX face model (1 face + 1 voice + 1 text) + paper.
- [x] v3: camera+voice only, enet_b2_8 face + wav2vec2 SER voice, single Start button.
- [x] v3.1: wav2vec2 fp16 + 5s/3s voice window + paper.
- [x] v4.1: premade Kate (ReadyPlayerMe) avatar + Camera/Avatar toggle + emotion reaction; silence gate + mic noise cleanup; paper.
- [x] v4.2 (final): confidence-weighted face+voice fusion merge (log-prob agreement, disagreement handling, adaptive smoothing) + paper.
- [x] Papers compiled (v2/v3.1/v4.1/v4.2 PDFs) and pushed.
- [x] Codespace stopped after compiles.

## Optional / future (not required now)
- [ ] Small in-the-wild browser user study (real webcam/mic) with consent.
- [ ] Accent-robust voice calibration / evaluation.
- [ ] Measured SraVaani/Cohere WER+latency on real multilingual clips.
- [ ] Package ONNX model download script (models are gitignored).
