# TODO

## Done
- [x] Repo scaffold + speech router + experiments + results (v1 baseline).
- [x] v1 report/paper baseline.
- [x] v2: HSEmotion enet_b0_8 ONNX face model (1 face + 1 voice + 1 text) + paper.
- [x] v3: camera+voice only, enet_b2_8 face + wav2vec2 SER voice, single Start button.
- [x] v3.1: wav2vec2 fp16 + 5s/3s voice window + paper.
- [x] v4.1: premade Kate (ReadyPlayerMe) avatar + Camera/Avatar toggle + emotion reaction; silence gate + mic noise cleanup; paper.
- [x] v4.2 (final): confidence-weighted face+voice fusion merge (log-prob agreement, disagreement handling, adaptive smoothing) + paper.
- [x] v4.3/v5 (final): BEiT-Large face emotion on CUDA GPU (fp16, 303M params) + MediaPipe face crop in frontend + automatic `enet_b2_8` ONNX CPU fallback; measured ~34 ms/img GPU vs ~614 ms CPU fp32, ~41 ms warm endpoint, ~1.27 GB VRAM; 30-image FER-2013 sanity check only (biased/tiny).
- [x] v5 avatar switcher: 5 TalkingHead premade GLBs (Avaturn, Avatar SDK, Brunette, MPFB, VRoid) via dropdown/arrows + `?avatar=<id>`, MeshoptDecoder for VRoid, per-avatar framing; manual emotion-preview bar removed.
- [x] v5 paper + PDFs compiled (`AffectAR_IEEE.pdf` = v5, `AffectAR_IEEE_v5.pdf`) and pushed; docs/reports updated.
- [ ] Held-out in-the-wild webcam validation: BEiT-Large vs `enet_b2_8` on 100+ labeled frames (real face-crop pipeline), live browser run; needed before citing any accuracy gain.
- [x] Papers compiled (v2/v3.1/v4.1/v4.2/v5 PDFs) and pushed.
- [x] Codespace stopped after compiles.

## Optional / future (not required now)
- [ ] Small in-the-wild browser user study (real webcam/mic) with consent.
- [ ] Accent-robust voice calibration / evaluation.
- [ ] Measured SraVaani/Cohere WER+latency on real multilingual clips.
- [ ] Package ONNX model download script (models are gitignored).
