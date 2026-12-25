"""MELD test fusion experiment (G6): text + prosody under audio noise.

Text branch: TF-IDF + logistic regression fitted on GoEmotions (browser 4k vocab).
Audio branch: 12 handcrafted prosody features -> 12-32-16-7 tiny MLP fitted on
MELD train audio.  Test conditions: clean, white noise at 20/10/0 dB SNR.
Fusion modes: equal, entropy, quality, quality+entropy (proposed).

Outputs:
  results/meld_fusion.json
  artifacts/prosody_meld.json, artifacts/text_goemotions_browser4k.joblib
  artifacts/meld_demo.npz (compact arrays for the Colab notebook)
  web/assets/prosody.js
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affectar.audio import (  # noqa: E402
    AUDIO_FEATURE_NAMES,
    add_white_noise,
    estimate_snr_db,
    quality_from_snr,
    resample_to_16k,
    utterance_features,
)
from affectar.constants import EMOTIONS  # noqa: E402
from affectar.fusion import entropy_norm  # noqa: E402
from affectar.metrics import bootstrap_ci, classification_metrics, save_json  # noqa: E402
from affectar.models import TinyMLP, softmax  # noqa: E402
from affectar.text import fit_linear_text, load_goemotions_tsv  # noqa: E402

DATA = Path(os.environ.get("AFFECTAR_DATA", Path.home() / "job" / "data"))
ART = ROOT / "artifacts"
RES = ROOT / "results"
WEB = ROOT / "web" / "assets"
CONDITIONS = [("clean", None), ("snr20", 20.0), ("snr10", 10.0), ("snr0", 0.0)]
MODES = ["equal", "entropy", "quality", "quality_entropy"]
EPS = 1e-4


def _load_audio(path: str) -> tuple[np.ndarray, int]:
    x, sr = sf.read(path, dtype="float64", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, int(sr)


def _train_job(path: str) -> np.ndarray:
    x, sr = _load_audio(path)
    return utterance_features(x, sr)


def _test_job(args: tuple[int, str]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Return features (4 conditions, 12), SNR estimates (4,), and labels placeholder."""
    idx, path = args
    x, sr = _load_audio(path)
    feats, snrs = [], []
    # clean
    feats.append(utterance_features(x, sr))
    snrs.append(estimate_snr_db(x, sr))
    rng = np.random.default_rng(20261225 + idx)
    for _, snr in CONDITIONS[1:]:
        y = add_white_noise(x, float(snr), rng)
        feats.append(utterance_features(y, sr))
        snrs.append(estimate_snr_db(y, sr))
    return idx, np.asarray(feats, dtype=np.float64), np.asarray(snrs, dtype=np.float64), np.asarray([len(x) / sr])


def fusion_weights(P: np.ndarray, Q: np.ndarray, mode: str, gamma: float = 1.0) -> np.ndarray:
    H = entropy_norm(P)
    if mode == "equal":
        W = np.ones_like(Q)
    elif mode == "entropy":
        W = (1.0 - H) ** gamma + EPS
    elif mode == "quality":
        W = Q + EPS
    elif mode == "quality_entropy":
        W = Q * (1.0 - H) ** gamma + EPS
    else:
        raise ValueError(mode)
    return W / W.sum(axis=0, keepdims=True)


def main() -> None:
    t0 = time.time()
    ART.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)

    # ---------------- text branch (GoEmotions) ----------------
    g = DATA / "goemotions"
    tr_x, tr_y = load_goemotions_tsv(g / "train.tsv")
    dv_x, dv_y = load_goemotions_tsv(g / "dev.tsv")
    text_model = fit_linear_text(tr_x, tr_y, max_features=4000, C=4.0, seed=0)
    T_text = text_model.fit_temperature(dv_x, dv_y)
    joblib.dump(text_model, ART / "text_goemotions_browser4k.joblib")
    print(f"text model ready: T={T_text:.3f} ({time.time() - t0:.1f}s)", flush=True)

    # ---------------- MELD files & labels ----------------
    def load_split(split: str) -> tuple[pd.DataFrame, list[str]]:
        df = pd.read_csv(DATA / "meld" / f"{split}.csv", encoding="latin-1")
        files = {p.name: str(p) for p in (DATA / "meld" / split).rglob("*.flac")}
        paths = [files.get(f"dia{int(r.Dialogue_ID)}_utt{int(r.Utterance_ID)}.flac") for r in df.itertuples()]
        df = df.assign(path=paths).dropna(subset=["path"]).reset_index(drop=True)
        df["y"] = df["Emotion"].map({e: i for i, e in enumerate(EMOTIONS)}).astype(int)
        return df, df["path"].tolist()

    train_df, train_paths = load_split("train")
    test_df, test_paths = load_split("test")
    print(f"MELD train matched {len(train_df)} clips, test matched {len(test_df)} clips", flush=True)

    # ---------------- prosody features ----------------
    ctx = mp.get_context("fork")
    t1 = time.time()
    with ctx.Pool(4) as pool:
        X_train = np.vstack(list(pool.imap(_train_job, train_paths, chunksize=64)))
    print(f"train prosody features {X_train.shape} in {time.time() - t1:.1f}s", flush=True)

    t1 = time.time()
    n_test = len(test_df)
    X_test = np.zeros((n_test, len(CONDITIONS), len(AUDIO_FEATURE_NAMES)), dtype=np.float64)
    snr_test = np.zeros((n_test, len(CONDITIONS)), dtype=np.float64)
    dur_test = np.zeros(n_test, dtype=np.float64)
    with ctx.Pool(4) as pool:
        for idx, feats, snrs, dur in pool.imap_unordered(_test_job, list(enumerate(test_paths)), chunksize=16):
            X_test[idx], snr_test[idx], dur_test[idx] = feats, snrs, dur
    print(f"test prosody features {X_test.shape} in {time.time() - t1:.1f}s", flush=True)

    # ---------------- prosody MLP ----------------
    y_train = train_df["y"].to_numpy()
    y_test = test_df["y"].to_numpy()
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.12, stratify=y_train, random_state=7)
    prosody = TinyMLP(classes=list(EMOTIONS), input_names=list(AUDIO_FEATURE_NAMES), hidden=(32, 16),
                      alpha=1e-2, seed=0, balance=True)
    prosody.fit(X_fit, y_fit, X_val, y_val)
    prosody.save_json(ART / "prosody_meld.json")
    prosody.save_js(WEB / "prosody.js", "PROSODY_MODEL")
    print(f"prosody MLP: val macro-F1={classification_metrics(y_val, prosody.predict(X_val))['macro_f1']:.3f} T={prosody.temperature:.2f} params={prosody.to_dict()['n_params']}", flush=True)

    # ---------------- text predictions on MELD test ----------------
    p_text = text_model.predict_proba(test_df["Utterance"].astype(str).tolist())
    q_text = np.ones(n_test, dtype=np.float64)

    results: dict[str, object] = {
        "n_train": int(len(train_df)),
        "n_test": int(n_test),
        "text_model": {"vocab": 4000, "temperature": float(T_text), "goemotions_dev_f1": None},
        "prosody_model": {"hidden": [32, 16], "temperature": float(prosody.temperature),
                          "n_params": int(prosody.to_dict()["n_params"]),
                          "features": AUDIO_FEATURE_NAMES},
        "test_duration_s": {"mean": float(dur_test.mean()), "median": float(np.median(dur_test))},
        "conditions": {},
    }
    demo_arrays: dict[str, np.ndarray] = {
        "y_test": y_test, "p_text": p_text, "q_text": q_text,
        "snr_test": snr_test, "dur_test": dur_test,
    }

    for ci, (cname, snr_added) in enumerate(CONDITIONS):
        p_audio = prosody.predict_proba(X_test[:, ci, :])
        q_audio = np.asarray([quality_from_snr(s) for s in snr_test[:, ci]], dtype=np.float64)
        demo_arrays[f"p_audio_{cname}"] = p_audio
        demo_arrays[f"q_audio_{cname}"] = q_audio
        cond_res: dict[str, object] = {
            "added_noise_snr_db": snr_added,
            "estimated_snr_db_mean": float(snr_test[:, ci].mean()),
            "estimated_snr_db_median": float(np.median(snr_test[:, ci])),
            "q_audio_mean": float(q_audio.mean()),
            "models": {},
        }
        pred_audio = p_audio.argmax(axis=1)
        pred_text = p_text.argmax(axis=1)
        cond_res["models"]["audio_only"] = classification_metrics(y_test, pred_audio, p_audio)
        cond_res["models"]["text_only"] = classification_metrics(y_test, pred_text, p_text)
        P = np.stack([p_text, p_audio], axis=0)  # (2, N, 7)
        Q = np.stack([q_text, q_audio], axis=0)  # (2, N)
        for mode in MODES:
            W = fusion_weights(P, Q, mode)
            p_fused = (W[:, :, None] * P).sum(axis=0)
            pred = p_fused.argmax(axis=1)
            m = classification_metrics(y_test, pred, p_fused)
            m["mean_weight_text"] = float(W[0].mean())
            m["mean_weight_audio"] = float(W[1].mean())
            cond_res["models"][f"fused_{mode}"] = m
            if cname in ("clean", "snr0") and mode in ("equal", "quality_entropy"):
                point, lo, hi = bootstrap_ci(y_test, pred, n_boot=500, seed=0)
                m["macro_f1_ci95"] = [point, lo, hi]
        # missing-audio check: quality of audio forced to 0
        P_missing = P.copy()
        Wm = fusion_weights(P_missing, np.stack([q_text, np.zeros(n_test)]), "quality_entropy")
        p_missing = (Wm[:, :, None] * P_missing).sum(axis=0)
        mm = classification_metrics(y_test, p_missing.argmax(axis=1), p_missing)
        mm["mean_weight_text"] = float(Wm[0].mean())
        cond_res["models"]["fused_quality_entropy_audio_missing"] = mm
        results["conditions"][cname] = cond_res
        print(f"[{cname}] snr_est={snr_test[:, ci].mean():.1f}dB q_a={q_audio.mean():.2f} | "
              f"textF1={cond_res['models']['text_only']['macro_f1']:.3f} "
              f"audioF1={cond_res['models']['audio_only']['macro_f1']:.3f} "
              + " ".join(f"{m[:4]}={cond_res['models'][f'fused_{m}']['macro_f1']:.3f}" for m in MODES), flush=True)

    save_json(RES / "meld_fusion.json", results)
    np.savez_compressed(ART / "meld_demo.npz", **demo_arrays)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
