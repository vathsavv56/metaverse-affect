"""Unseen-IEMOCAP probe: current wav2vec2-base SER ONNX (CPU) vs audEERING dimensional
(wav2vec2-large-robust-12, MSP-Podcast) + fixed V/A/D-prototype Gaussian formula (torch).

Sample: first 30 clips per class (angry/happy/sad/neutral by major_emotion) from
AbstractTTS/IEMOCAP sequential rows -- deterministic but session-ordered (early sessions
over-represented); treat as a paired probe, not a speaker-disjoint benchmark.
Prototypes and sigma=0.25 are fixed a priori (circumplex norms), NOT tuned on this sample.

Usage:
  python experiments/bench_ser_audeering.py [--per-class 30] [--device auto|cuda|cpu]
                                             [--out results/ser_audeering_bench.json]
Requires: models/wav2vec2_emotion_fp16.onnx (current model); audEERING model is
downloaded from HF to models/audeering-wav2vec2-large-robust-12-msp-dim (CC-BY-NC-SA).
"""
from __future__ import annotations

import argparse, io, json, time, urllib.parse, urllib.request, wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
APP7 = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
CUR_SRC = ["angry", "calm", "disgust", "fearful", "happy", "sad", "surprised"]
CUR_MAP = {"anger": "angry", "disgust": "disgust", "fear": "fearful", "joy": "happy",
           "neutral": "calm", "sadness": "sad", "surprise": "surprised"}
TARGETS = ["angry", "happy", "sad", "neutral"]
COMMON4 = {"angry": "anger", "happy": "joy", "sad": "sadness", "neutral": "neutral"}
PROTO = {  # valence, arousal, dominance per app7 class (fixed a priori)
    "anger": (0.25, 0.82, 0.62), "disgust": (0.30, 0.52, 0.48), "fear": (0.35, 0.78, 0.30),
    "joy": (0.80, 0.65, 0.52), "neutral": (0.50, 0.40, 0.45), "sadness": (0.25, 0.30, 0.35),
    "surprise": (0.55, 0.85, 0.45),
}
SIGMA = 0.25
CAND_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
CAND_DIR = ROOT / "models" / "audeering-wav2vec2-large-robust-12-msp-dim"


def softmax(z):
    z = np.asarray(z, dtype=np.float64); e = np.exp(z - z.max()); return e / e.sum()


def decode_wav(data: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(data), "rb") as wf:
        sr, ch, sw, n = wf.getframerate(), wf.getnchannels(), wf.getsampwidth(), wf.getnframes()
        raw = wf.readframes(n)
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        xo = np.linspace(0, 1, len(a), endpoint=False)
        xn = np.linspace(0, 1, int(len(a) * 16000 / sr), endpoint=False)
        a = np.interp(xn, xo, a).astype(np.float32)
    return a[:16000 * 10]


def collect(cache_dir: Path, per_class: int):
    cache = cache_dir / "picked_rows.json"
    clips_dir = cache_dir / "clips"; clips_dir.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        picked = json.loads(cache.read_text())
    else:
        picked = {t: [] for t in TARGETS}; offset = 0
        while offset < 4000 and any(len(picked[t]) < per_class for t in TARGETS):
            u = ("https://datasets-server.huggingface.co/rows?dataset="
                 + urllib.parse.quote("AbstractTTS/IEMOCAP")
                 + f"&config=default&split=train&offset={offset}&length=100")
            d = json.load(urllib.request.urlopen(u, timeout=60))
            for r in d["rows"]:
                lab = r["row"].get("major_emotion")
                if lab in picked and len(picked[lab]) < per_class:
                    picked[lab].append(r["row"])
            offset += 100
        cache.write_text(json.dumps(picked))
    clips = []
    for lab, rows in picked.items():
        for i, row in enumerate(rows):
            p = clips_dir / f"{lab}_{i}_{Path(row['file']).stem}.wav"
            if not p.exists():
                p.write_bytes(urllib.request.urlopen(row["audio"][0]["src"], timeout=60).read())
            clips.append((lab, decode_wav(p.read_bytes())))
    return clips


def metrics7(pred, truth):
    acc = float(np.mean([p == t for p, t in zip(pred, truth)])); f1s = []
    for c in range(7):
        tp = sum(1 for p, t in zip(pred, truth) if p == c and t == c)
        fp = sum(1 for p, t in zip(pred, truth) if p == c and t != c)
        fn = sum(1 for p, t in zip(pred, truth) if p != c and t == c)
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return acc, float(np.mean(f1s))


def report(probs, truth7):
    idx4 = [APP7.index(COMMON4[t]) for t in TARGETS]
    full = probs.argmax(axis=1).tolist()
    restr = [idx4[int(np.argmax(probs[i][idx4]))] for i in range(len(truth7))]
    fa, ff = metrics7(full, truth7); ra, _ = metrics7(restr, truth7)
    rf = []
    for c in idx4:
        tp = sum(1 for p, t in zip(restr, truth7) if p == c and t == c)
        fp = sum(1 for p, t in zip(restr, truth7) if p == c and t != c)
        fn = sum(1 for p, t in zip(restr, truth7) if p != c and t == c)
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        rf.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return {"full_acc": fa, "full_macroF1": ff, "restricted4_acc": ra,
            "restricted4_macroF1": float(np.mean(rf))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", default=str(ROOT / "results" / "ser_audeering_bench.json"))
    ap.add_argument("--cache-dir", default=str(ROOT / "results" / "ser_bench_cache"))
    args = ap.parse_args()

    import torch, torch.nn as nn
    import onnxruntime as ort
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    device = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"device={device} dtype={dtype}", flush=True)

    clips = collect(Path(args.cache_dir), args.per_class)
    truth7 = [APP7.index(COMMON4[l]) for l, _ in clips]
    print("clips:", len(clips), {t: sum(1 for c in clips if c[0] == t) for t in TARGETS}, flush=True)

    # current model, app.py preprocessing (peak-norm 0.9)
    sess = ort.InferenceSession(str(ROOT / "models" / "wav2vec2_emotion_fp16.onnx"),
                                providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name; cur, cur_t = [], []
    for _, a in clips:
        x = a.copy(); pk = float(np.max(np.abs(x))) if len(x) else 0.0
        if pk > 0: x = x / max(pk, 1e-6) * 0.9
        if len(x) < 1600: x = np.pad(x, (0, 1600 - len(x)))
        t0 = time.perf_counter()
        pm = dict(zip(CUR_SRC, softmax(sess.run(None, {inp: x[None, :].astype(np.float32)})[0][0]).tolist()))
        cur_t.append((time.perf_counter() - t0) * 1000)
        v = np.array([pm[CUR_MAP[k]] for k in APP7]); cur.append(v / v.sum())
    cur = np.array(cur)

    # audEERING dimensional model, README-exact head (mean pool -> dense -> tanh -> out_proj)
    snapshot_download(CAND_ID, local_dir=str(CAND_DIR))
    cfg = AutoConfig.from_pretrained(str(CAND_DIR))
    fe = Wav2Vec2FeatureExtractor.from_pretrained(str(CAND_DIR))
    backbone = Wav2Vec2Model(cfg)
    sd = load_file(str(CAND_DIR / "model.safetensors"))
    bsd = {k[len("wav2vec2."):]: v for k, v in sd.items() if k.startswith("wav2vec2.")}
    miss, unexp = backbone.load_state_dict(bsd, strict=False)
    assert not miss and not unexp, (miss, unexp)
    dense = nn.Linear(cfg.hidden_size, cfg.hidden_size); outp = nn.Linear(cfg.hidden_size, 3)
    with torch.no_grad():
        dense.weight.copy_(sd["classifier.dense.weight"]); dense.bias.copy_(sd["classifier.dense.bias"])
        outp.weight.copy_(sd["classifier.out_proj.weight"]); outp.bias.copy_(sd["classifier.out_proj.bias"])
    nparams = sum(p.numel() for p in backbone.parameters())
    backbone = backbone.to(device=device, dtype=dtype).eval()
    dense = dense.to(device=device, dtype=dtype).eval(); outp = outp.to(device=device, dtype=dtype).eval()
    if device == "cuda": torch.cuda.reset_peak_memory_stats()

    vad, times = [], []
    with torch.no_grad():
        for _, a in clips:
            iv = torch.tensor(np.asarray(fe(a, sampling_rate=16000)["input_values"]),
                              dtype=dtype, device=device)
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            hs = backbone(input_values=iv).last_hidden_state
            logits = outp(torch.tanh(dense(hs.mean(dim=1))))[0].float().cpu().numpy()  # arousal, dominance, valence
            if device == "cuda": torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
            vad.append([logits[2], logits[0], logits[1]])  # valence, arousal, dominance
    vad = np.clip(np.array(vad), 0.0, 1.0)
    protos = np.array([PROTO[k] for k in APP7])
    d2 = ((vad[:, None, :] - protos[None, :, :]) ** 2).sum(axis=2)
    aud = np.exp(-d2 / (2 * SIGMA ** 2)); aud = aud / aud.sum(axis=1, keepdims=True)

    out = {"n": len(clips), "per_class": args.per_class, "device": device,
           "candidate": CAND_ID, "candidate_params_M": nparams / 1e6,
           "candidate_peak_vram_GB": (torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None),
           "current_ms_mean": float(np.mean(cur_t)), "candidate_ms_mean": float(np.mean(times)),
           "candidate_ms_p50": float(np.median(times)),
           "vad_mean_by_truth": {t: np.round(vad[[i for i, (l, _) in enumerate(clips) if l == t]].mean(axis=0), 3).tolist()
                                 for t in TARGETS},
           "results": {"current": report(cur, truth7), "audeering_vad_prototype": report(aud, truth7)}}
    print(json.dumps(out, indent=2))
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
