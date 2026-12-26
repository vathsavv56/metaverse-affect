#!/usr/bin/env python3
"""Sanity-check face-emotion models on a small balanced FER-2013 test sample.

Compares the current HSEmotion enet_b2_8 ONNX model with the larger BEiT-Large
candidate (Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large).

NOTE: This is a quick smoke/sanity check, not the official AffectNet benchmark.
FER-2013 is 48x48 grayscale and the BEiT candidate was trained on FER-2013, so
this sample favours BEiT. Use it to verify labels/accuracy plausibility and
latency, not as a paper-grade comparison.

Usage: python experiments/eval_face_biet_large.py [--per-class 5]
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
BEIT_DIR = ROOT / "models" / "hf_beit_large"
OUT_PATH = ROOT / "results" / "face_model_compare_fer_sample.json"

DATASET = "Piro17/fer2013test"
API = "https://datasets-server.huggingface.co/rows"
# FER-2013 label order used by this mirror.
FER_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
# App label order.
APP_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
FER_TO_APP = {
    "angry": "anger",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "joy",
    "neutral": "neutral",
    "sad": "sadness",
    "surprise": "surprise",
}


def fetch_candidates(per_class: int) -> list[dict]:
    """Pull rows in pages, then pick per_class distinct images per label."""
    picked: dict[int, list[dict]] = {i: [] for i in range(7)}
    offsets = list(range(0, 7100, 400))
    for off in offsets:
        r = requests.get(
            API,
            params={"dataset": DATASET, "config": "default", "split": "train", "offset": off, "length": 100},
            timeout=30,
        )
        r.raise_for_status()
        for row in r.json()["rows"]:
            label = int(row["row"]["label"])
            if len(picked[label]) < per_class:
                picked[label].append({"row_idx": row["row_idx"], "label": label, "src": row["row"]["image"]["src"]})
        if all(len(v) >= per_class for v in picked.values()):
            break
    samples: list[dict] = []
    for label, rows in picked.items():
        for item in rows[:per_class]:
            img_r = requests.get(item["src"], timeout=30)
            img_r.raise_for_status()
            item["bytes"] = img_r.content
            samples.append(item)
    return samples


def run_current_onnx(samples: list[dict]) -> dict:
    import onnxruntime as ort
    from PIL import Image

    sess = ort.InferenceSession(str(ROOT / "models" / "enet_b2_8.onnx"), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 260
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    labels8 = ["anger", "contempt", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

    preds: list[str] = []
    times: list[float] = []
    for s in samples:
        img = Image.open(io.BytesIO(s["bytes"])).convert("RGB").resize((size, size))
        x = np.asarray(img).astype(np.float32) / 255.0
        x = ((x - mean) / std).transpose(2, 0, 1)[None, ...]
        t = time.perf_counter()
        logits = sess.run(None, {inp.name: x})[0][0]
        times.append((time.perf_counter() - t) * 1000)
        ex = np.exp(logits - logits.max())
        probs8 = ex / ex.sum()
        p8 = dict(zip(labels8, probs8))
        raw7 = np.array([p8[k] for k in APP_LABELS], dtype=np.float32)
        preds.append(APP_LABELS[int(raw7.argmax())])
    return {"model": "enet_b2_8.onnx (HSEmotion/EmotiEffLib)", "preds": preds, "avg_ms": round(float(np.mean(times)), 1)}


def run_beit(samples: list[dict]) -> dict:
    import torch
    from PIL import Image
    from transformers import BeitForImageClassification

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = BeitForImageClassification.from_pretrained(str(BEIT_DIR))
    model.eval()
    if device == "cuda":
        model = model.to(device).half()
    n_params = sum(p.numel() for p in model.parameters())

    # The checkpoint config has generic LABEL_0..LABEL_6; the model card lists
    # classes alphabetically (anger, disgust, fear, happy, neutral, sad, surprise).
    beit_labels = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

    def prep(sample: dict) -> "torch.Tensor":
        img = Image.open(io.BytesIO(sample["bytes"])).convert("RGB").resize((224, 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...]).to(device=device, dtype=dtype)

    preds: list[str] = []
    times: list[float] = []
    with torch.inference_mode():
        warm = prep(samples[0])
        model(pixel_values=warm)  # warm-up (CUDA init / kernel autotune)
        if device == "cuda":
            torch.cuda.synchronize()
        for s in samples:
            x = prep(s)
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            logits = model(pixel_values=x).logits[0].float()
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
            preds.append(beit_labels[int(logits.argmax())])
    return {
        "model": "BEiT-Large (Tanneru/Facial-Emotion-Detection-FER-RAFDB-AffectNet-BEIT-Large)",
        "device": device,
        "torch": torch.__version__,
        "params_m": round(n_params / 1e6, 1),
        "preds": preds,
        "avg_ms": round(float(np.mean(times)), 1),
    }


def score(preds: list[str], truth: list[str]) -> dict:
    n = len(truth)
    acc = sum(p == t for p, t in zip(preds, truth)) / n
    per = {}
    for lab in APP_LABELS:
        idx = [i for i, t in enumerate(truth) if t == lab]
        if idx:
            per[lab] = round(sum(preds[i] == truth[i] for i in idx) / len(idx), 3)
    f1s = []
    for lab in APP_LABELS:
        tp = sum(p == lab and t == lab for p, t in zip(preds, truth))
        fp = sum(p == lab and t != lab for p, t in zip(preds, truth))
        fn = sum(p != lab and t == lab for p, t in zip(preds, truth))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {"n": n, "accuracy": round(acc, 3), "macro_f1": round(float(np.mean(f1s)), 3), "per_class_acc": per}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=5)
    args = ap.parse_args()

    samples = fetch_candidates(args.per_class)
    truth = [FER_TO_APP[FER_LABELS[s["label"]]] for s in samples]
    print(f"sample: {len(samples)} images, per-class={args.per_class}")

    current = run_current_onnx(samples)
    print("current done:", current["avg_ms"], "ms/img")
    beit = run_beit(samples)
    print("beit done:", beit["avg_ms"], "ms/img")

    out = {
        "note": "Quick balanced FER-2013 test sample (48x48); BEiT was trained on FER-2013, current model was not. Sanity check only.",
        "dataset": DATASET,
        "sample_rows": [s["row_idx"] for s in samples],
        "truth": truth,
        "current": {**{k: v for k, v in current.items() if k != "preds"}, "scores": score(current["preds"], truth), "preds": current["preds"]},
        "beit_large": {**{k: v for k, v in beit.items() if k != "preds"}, "scores": score(beit["preds"], truth), "preds": beit["preds"]},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("current", "beit_large")}, indent=2)[:4000])
    print("saved", OUT_PATH)


if __name__ == "__main__":
    main()
