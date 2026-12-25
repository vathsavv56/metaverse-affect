# STATUS — AffectAR (Metaverse Affect)

**Last updated:** 2026-12-25 (paper compiled in Codespace)

## Goal
Lightweight, local-first, real-time multimodal affect for WebAR/Metaverse:
- Browser demo: MediaPipe Face Landmarker blendshapes + tiny MLPs + quality-aware One Euro + speech gating + quality/entropy fusion + hysteresis; Baseline/Proposed toggle; replay + live camera.
- Hex speech router: foreign → `cohere_transcribe`; Indic → SraVaani 1.0 GGUF imported as Hex custom model (`custom-4d5a80ac254fcd52`). Done by subagent; 200 tests pass.
- Experiments in `results/` + paper with all 23 papers' limitations, what is solved/partial/not solved, multilingual + privacy.
- Colab notebook + README + public GitHub push.

## OpenCode / resources (user asked to watch limits)
- Free tier has NO remaining-quota meter; daily request cap is unpublished and capacity-dependent. Today: ~9 prompts / ~190 steps / 18.1M tokens / $0 before this turn; no limit/429 errors today (limit was hit 2026-12-24 ~14:25 IST).
- Keep one subagent max; speech-router subagent finished. No parallel subagents running.
- Codespace: `shiny-halibut-975qg6666j5q3p7xx` (4 cores, 15 GB RAM, 32 GB disk; standardLinux32gb = 4 core-hours/hour). Used since ~06:44 UTC (12:14 IST); stop once remote work is done. ~10 GB disk free; data in `~/job/data` (not in repo).

## Verified facts
- Hex 3.9.1 local API verified English Cohere; SraVaani GGUF imported + Hindi/Telugu transcribed in Codespace via Hex CLI.
- Local Cohere with `language=hi` reset connection earlier → never route Indic to Cohere; router handles this.

## Done (code + results)
- `affectar/`: constants, models (TinyMLP + temperature calibration), filters (One Euro + quality-aware; **alpha formula fixed** to `r/(1+r)`), fusion (equal/entropy/quality/quality+entropy, hysteresis, valence/conflict), metrics, text (TF-IDF + LR), audio (12 handcrafted prosody features).
- `speech_router/`: complete FastAPI service + setup scripts + 200 tests (subagent). Local setup scripts exist.
- `experiments/`: prepare_data, inspect, face_extract, train_face, run_text_goemotions, run_meld_fusion, run_mustard_conflict, run_tracking_sim, probe scripts.
- Results (downloaded to `results/`):
  - Text GoEmotions: test acc 61.4%, macro-F1 0.515 [0.490,0.540], ECE 0.044→0.020 (browser 4k).
  - RAF-DB blendshapes (3 seeds, 490 test, 7 classes): full_base clean F1 0.450, glasses 0.290, bar 0.091, dim 0.377; found-only clean 0.486; region-dropout did NOT help (full_drop clean 0.416, glasses 0.253, dim 0.319) → negative result for G3 augmentation. Reliability q separates low-quality: low-q accuracy 0.10–0.22 vs high-q 0.29–0.45.
  - RAVDESS Actor_01 (52 unique full-AV clips, 1947 frames, unseen actor): full_base frame F1 0.186 / clip 0.171; full_drop 0.178/0.206; safe 0.148/0.093; VAD gate 0.184/0.203 (drop) or 0.197/0.202 (base) → tiny/no gain, target +3 not met. Honest negative/partial for G2.
  - MELD test (2610 clips): text-only F1 0.237; prosody-only clean 0.145 → 0.093 at 0 dB; equal fusion 0.241 clean / 0.215 at 0 dB; Q+E 0.243 clean / 0.234 at 0 dB (+1.9 F1 pts over equal at 0 dB; target +3 not fully met). Prosody MLP val F1 0.160 (weak; max_iter warning). Clean text/prosody numbers low due 7-class MELD + GoEmotions→dialogue domain shift.
  - MUStARD (200 clips, 92 sarcastic): conflict dv AUC 0.527, flag@0.25 acc 0.535 vs majority 0.540 → conflict flag does NOT detect sarcasm. Negative result for G5 claim; flag only flags valence mismatch.
  - Tracking sim (local, `results/tracking_sim.json`, figures in `paper/figures/`): T1 jitter 1.80/4.06 px (bright/dim), lag 0; T2 MindAR-style 0.54/1.25 px, lag 133 ms; T3 fixed tuned (f0=3, beta=60) 0.93/2.28 px, lag 0/6.7 ms; T4 quality-aware (f0=3, beta=60, kappa=0.15, k=2.2) 0.87/1.20 px, lag 6.7/33.3 ms. T4 cuts dim jitter 47% vs T3 at +27 ms lag; similar dim jitter to T2 with ~100 ms less lag. Python throughput ~50k fps for T4.
- Exported browser weights in `web/assets/`: face_full_base.js, face_full.js, face_safe.js, text_goemotions.js, prosody.js, blendshape_names.json.
- Demo fixtures: `artifacts/meld_demo.npz`, `mustard_demo.npz`, `tracking_demo.npz`, `prosody_meld.json`, `text_goemotions_browser4k.joblib`.

## Paper
- `paper/main.tex` written (IEEEtran conference style, 23-paper limitation/gap table, real measured results, negative/partial results marked, multilingual Hex/SraVaani/Cohere routing + privacy/ethics sections, tracking figures included).
- Compiled in Codespace `shiny-halibut-975qg6666j5q3p7xx` with Tectonic to `paper/AffectAR_IEEE.pdf` (copied back to local).

## Next (in order)
1. Browser app (`web/index.html`, `styles.css`, `app.js`, `audio_features.js`) + vendor MediaPipe + model; test via Playwright replay mode; screenshots.
2. README, tests for `affectar`, license, update requirements (joblib maybe).
3. Colab notebook (runs from committed artifacts/demo npz; test execute).
4. Push all to GitHub; verify repo/preview; stop Codespace; report resource usage.

## Notes / gotchas
- Remote shell helper mangles nested quotes/pipes; upload scripts instead.
- Codespace data paths: `~/job/data`, venv `~/job/venv`, src `~/job/src`.
- Local Python 3.12 has numpy/matplotlib; Node 24/npm 11; no LaTeX locally (use Tectonic or Codespace).
- Always `PYTHONPATH=.` for experiments in remote.
