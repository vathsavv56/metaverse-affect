"""MUStARD conflict flag experiment (G5, M5).

Uses text emotion probabilities (GoEmotions model) and prosody probabilities
(prosody MLP trained on MELD) to compute valence disagreement

    dv = |v(p_text) - v(p_audio)|,   C = 1[dv > theta]

and checks whether C separates sarcastic from non-sarcastic MUStARD test clips.
No MUStARD labels are used to fit any model or threshold (theta=0.25 fixed).
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affectar.audio import AUDIO_FEATURE_NAMES, estimate_snr_db, quality_from_snr, utterance_features  # noqa: E402
from affectar.constants import EMOTIONS  # noqa: E402
from affectar.fusion import entropy_norm, fuse, valence  # noqa: E402
from affectar.metrics import save_json  # noqa: E402
from affectar.models import TinyMLP  # noqa: E402
from affectar.text import fit_linear_text, load_goemotions_tsv  # noqa: E402

DATA = Path(os.environ.get("AFFECTAR_DATA", Path.home() / "job" / "data"))
ART = ROOT / "artifacts"
RES = ROOT / "results"
THETA = 0.25


def decode_audio(audio_obj) -> tuple[np.ndarray, int]:
    raw = audio_obj.get("bytes") if isinstance(audio_obj, dict) else audio_obj
    if not raw:
        return np.zeros(0), 16000
    try:
        x, sr = sf.read(io.BytesIO(raw), dtype="float64", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return x, int(sr)
    except Exception:
        p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1",
                            "-ar", "16000", "pipe:1"], input=raw, capture_output=True)
        if p.returncode != 0 or len(p.stdout) == 0:
            return np.zeros(0), 16000
        return np.frombuffer(p.stdout, dtype=np.float32).astype(np.float64), 16000


def main() -> None:
    RES.mkdir(exist_ok=True)
    table = pq.read_table(DATA / "mustard" / "test.parquet")
    df = table.to_pandas()
    print("MUStARD rows", len(df), "columns", list(df.columns))
    prosody = TinyMLP.load_json(ART / "prosody_meld.json")
    text_path = ART / "text_goemotions_browser4k.joblib"
    if text_path.exists():
        text_model = joblib.load(text_path)
    else:
        g = DATA / "goemotions"
        tr_x, tr_y = load_goemotions_tsv(g / "train.tsv")
        dv_x, dv_y = load_goemotions_tsv(g / "dev.tsv")
        text_model = fit_linear_text(tr_x, tr_y, max_features=4000, C=4.0, seed=0)
        text_model.fit_temperature(dv_x, dv_y)

    feats, snrs, durations, texts, labels, keep = [], [], [], [], [], []
    for i, row in df.iterrows():
        x, sr = decode_audio(row["audio"])
        if len(x) < 1600:  # < 0.1 s
            continue
        feats.append(utterance_features(x, sr))
        snrs.append(estimate_snr_db(x, sr))
        durations.append(len(x) / float(sr))
        texts.append(str(row["utterance"]))
        labels.append(bool(row["label"]))
        keep.append(i)
    X = np.asarray(feats, dtype=np.float64)
    snr = np.asarray(snrs, dtype=np.float64)
    q_audio = np.asarray([quality_from_snr(s) for s in snr], dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    p_audio = prosody.predict_proba(X)
    p_text = text_model.predict_proba(texts)
    q_text = np.ones(len(y), dtype=np.float64)
    P = np.stack([p_text, p_audio], axis=0)
    Q = np.stack([q_text, q_audio], axis=0)

    v_text = valence(p_text)
    v_audio = valence(p_audio)
    dv = np.abs(v_text - v_audio)
    flag = (dv > THETA).astype(int)
    auc = float(roc_auc_score(y, dv))
    flag_metrics = {
        "theta": THETA,
        "accuracy": float(accuracy_score(y, flag)),
        "precision": float(precision_score(y, flag, zero_division=0)),
        "recall": float(recall_score(y, flag, zero_division=0)),
        "f1": float(f1_score(y, flag, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, flag)),
        "predicted_positive_rate": float(flag.mean()),
        "majority_baseline_accuracy": float(max(y.mean(), 1 - y.mean())),
    }
    sweep = []
    for theta in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
        f = (dv > theta).astype(int)
        sweep.append({"theta": theta, "accuracy": float(accuracy_score(y, f)),
                      "f1": float(f1_score(y, f, zero_division=0)),
                      "balanced_accuracy": float(balanced_accuracy_score(y, f)),
                      "positive_rate": float(f.mean())})

    valences = {}
    for lab, name in [(0, "non_sarcastic"), (1, "sarcastic")]:
        m = y == lab
        valences[name] = {
            "n": int(m.sum()),
            "v_text_mean": float(v_text[m].mean()),
            "v_audio_mean": float(v_audio[m].mean()),
            "dv_mean": float(dv[m].mean()),
            "dv_median": float(np.median(dv[m])),
            "flag_rate_theta025": float(flag[m].mean()),
            "text_pos_rate": float((v_text[m] > 0).mean()),
            "audio_neg_rate": float((v_audio[m] < 0).mean()),
        }

    # Unsupervised valence detection: does the text/audio pair show mismatch on sarcastic lines?
    results = {
        "n_valid": int(len(y)),
        "n_sarcastic": int((y == 1).sum()),
        "n_non_sarcastic": int((y == 0).sum()),
        "valid_audio_rate": float(len(y) / len(df)),
        "duration_s": {"mean": float(np.mean(durations)), "median": float(np.median(durations))},
        "snr_est_db": {"mean": float(snr.mean()), "median": float(np.median(snr))},
        "q_audio_mean": float(q_audio.mean()),
        "delta_v_auc": auc,
        "flag_at_theta": flag_metrics,
        "theta_sweep": sweep,
        "valences": valences,
        "valid_rows": [int(k) for k in keep],
    }
    print(f"valid audio {len(y)}/{len(df)} (sarcastic={int((y == 1).sum())}), dv AUC={auc:.3f}, "
          f"flag@0.25 acc={flag_metrics['accuracy']:.3f} bal_acc={flag_metrics['balanced_accuracy']:.3f} "
          f"F1={flag_metrics['f1']:.3f}")
    for name, v in valences.items():
        print(name, {k: round(val, 3) for k, val in v.items()})

    # Fusion comparisons on the same subset (for completeness; no ground-truth emotion labels)
    fusion_stats = {}
    for mode in ["equal", "entropy", "quality", "quality_entropy"]:
        pf = fuse([p_text, p_audio], [q_text, q_audio], mode=mode)
        vf = valence(pf)
        H = entropy_norm(P)
        if mode == "equal":
            w = np.ones_like(Q)
        elif mode == "entropy":
            w = (1 - H) + 1e-4
        elif mode == "quality":
            w = Q + 1e-4
        else:
            w = Q * (1 - H) + 1e-4
        w = w / w.sum(axis=0, keepdims=True)
        fusion_stats[mode] = {
            "mean_weight_text": float(w[0].mean()), "mean_weight_audio": float(w[1].mean()),
            "fused_valence_mean": float(vf.mean()),
            "fused_valence_sarcastic_mean": float(vf[y == 1].mean()),
            "fused_valence_non_sarcastic_mean": float(vf[y == 0].mean()),
            "fused_valence_sign_vs_model_audio_agreement": float(np.mean(np.sign(vf) == np.sign(v_audio))),
        }
    results["fusion_stats"] = fusion_stats
    save_json(RES / "mustard_conflict.json", results)
    np.savez_compressed(
        ART / "mustard_demo.npz", y=y, p_text=p_text, p_audio=p_audio, q_text=q_text, q_audio=q_audio,
        v_text=v_text, v_audio=v_audio, dv=dv, flag=flag,
    )
    print("saved results/mustard_conflict.json")


if __name__ == "__main__":
    main()
