"""Face experiments (G2, G3): RAF-DB blendshape MLPs + RAVDESS speech-aware gating.

Trains tiny 52/30 -> 64 -> 32 -> 7 MLPs on MediaPipe blendshapes extracted from a
balanced RAF-DB subset, with three seeds.  Compares:
  full_base : all 52 blendshapes, no occlusion augmentation
  safe_base : speech-safe blendshapes only (drops jaw/lip-shape blendshapes)
  full_drop : all 52 + random eye/mouth region dropout during training
  safe_drop : speech-safe + region dropout

Outputs:
  results/face_rafdb.json
  web/assets/face_full_base.js, face_full.js, face_safe.js, blendshape_names.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affectar.constants import (  # noqa: E402
    BLENDSHAPE_NAMES,
    EMOTIONS,
    EYE_REGION_IDX,
    MOUTH_REGION_IDX,
    SPEECH_SAFE_IDX,
    SPEECH_SAFE_NAMES,
)
from affectar.metrics import bootstrap_ci, classification_metrics, save_json  # noqa: E402
from affectar.models import TinyMLP, softmax  # noqa: E402

ART = ROOT / "artifacts"
RES = ROOT / "results"
WEB = ROOT / "web" / "assets"
CONDITIONS = ["clean", "glasses", "bar", "dim"]
SEEDS = [0, 1, 2]


def load_condition(cond: str) -> dict[str, np.ndarray]:
    z = np.load(ART / f"rafdb_blendshapes_{cond}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def augment_region_dropout(X: np.ndarray, y: np.ndarray, input_idx: list[int], seed: int, copies: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Randomly zero eye/mouth regions and add mild noise (simulates glasses/dim noise)."""
    rng = np.random.default_rng(seed + 101)
    all_cols = np.arange(X.shape[1])
    eye_set, mouth_set = set(EYE_REGION_IDX), set(MOUTH_REGION_IDX)
    eye_local = np.asarray([k for k, gi in enumerate(input_idx) if gi in eye_set], dtype=int)
    mouth_local = np.asarray([k for k, gi in enumerate(input_idx) if gi in mouth_set], dtype=int)
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xa = X.copy()
        for i in range(len(Xa)):
            mode = rng.integers(0, 5)
            if mode == 0:
                Xa[i, all_cols] = 0.0
            elif mode == 1 and len(eye_local):
                Xa[i, eye_local] = 0.0
            elif mode == 2 and len(mouth_local):
                Xa[i, mouth_local] = 0.0
            elif mode == 3:
                if len(eye_local):
                    Xa[i, eye_local] = 0.0
                if len(mouth_local):
                    Xa[i, mouth_local] = 0.0
            else:
                Xa[i, all_cols] = np.clip(Xa[i, all_cols] + rng.normal(0.0, 0.03, X.shape[1]), 0.0, 1.0)
        Xs.append(Xa)
        ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


def reliability(luma: np.ndarray, yaw_deg: np.ndarray, found: np.ndarray) -> np.ndarray:
    """M3 reliability: brightness x head-pose cosine x face-found indicator."""
    L = np.clip((luma - 0.08) / (0.55 - 0.08), 0.0, 1.0)
    cos_yaw = np.clip(np.cos(np.deg2rad(yaw_deg)), 0.0, 1.0)
    return L * cos_yaw * (found > 0.5)


def train_one(model_name: str, Xtr: np.ndarray, ytr: np.ndarray, input_idx: list[int], augment: bool, seed: int) -> tuple[TinyMLP, dict[str, float]]:
    X = Xtr[:, input_idx]
    y = ytr
    names = [BLENDSHAPE_NAMES[i] for i in input_idx]
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed + 7)
    if augment:
        X_fit, y_fit = augment_region_dropout(X_fit, y_fit, list(input_idx), seed)
    model = TinyMLP(classes=list(EMOTIONS), input_names=names, hidden=(64, 32), alpha=3e-3,
                    seed=seed, balance=True)
    model.fit(X_fit, y_fit, X_val, y_val)
    val_pred = model.predict(X_val)
    val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
    return model, {"n_train": int(len(X_fit)), "n_val": int(len(X_val)), "val_macro_f1": val_f1,
                   "temperature": model.temperature, "n_params": int(model.to_dict()["n_params"])}


def model_cols(model: TinyMLP) -> list[int]:
    return [BLENDSHAPE_NAMES.index(n) for n in model.input_names]


def evaluate(model: TinyMLP, d: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, float]:
    X, y, found = d["X"], d["y"], d["found"]
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    cols = model_cols(model)
    probs = model.predict_proba(X[mask][:, cols])
    pred = probs.argmax(axis=1)
    m = classification_metrics(y[mask], pred, probs)
    return m


def main() -> None:
    clean = load_condition("clean")
    tr_mask = (clean["split"] == "train") & (clean["found"] > 0.5)
    Xtr, ytr = clean["X"][tr_mask], clean["y"][tr_mask]
    print("RAF-DB train rows with detected face:", len(ytr), "of", int((clean["split"] == "train").sum()))

    specs = {
        "full_base": (list(range(52)), False),
        "safe_base": (SPEECH_SAFE_IDX, False),
        "full_drop": (list(range(52)), True),
        "safe_drop": (SPEECH_SAFE_IDX, True),
    }
    all_models: dict[str, list[TinyMLP]] = {k: [] for k in specs}
    training_meta: dict[str, list[dict[str, float]]] = {k: [] for k in specs}
    for name, (idx, aug) in specs.items():
        for seed in SEEDS:
            model, meta = train_one(name, Xtr, ytr, idx, aug, seed)
            all_models[name].append(model)
            training_meta[name].append(meta)
            print(f"  {name} seed={seed} val_f1={meta['val_macro_f1']:.3f} T={meta['temperature']:.2f}")

    conditions = {c: load_condition(c) for c in CONDITIONS}
    # Verify test labels line up across conditions
    for c in CONDITIONS[1:]:
        assert np.array_equal(conditions["clean"]["y"][conditions["clean"]["split"] == "test"],
                              conditions[c]["y"]), c

    rafdb_results: dict[str, dict] = {}
    for name in specs:
        rafdb_results[name] = {}
        for cond, d in conditions.items():
            mask = d["split"] == "test"
            per_seed = [evaluate(m, d, mask) for m in all_models[name]]
            found = d["found"][mask] > 0.5
            found_metrics = [evaluate(m, d, mask & (d["found"] > 0.5)) for m in all_models[name]] if found.sum() else []
            agg = {}
            for key in ("accuracy", "macro_f1", "weighted_f1", "ece"):
                vals = [p[key] for p in per_seed]
                agg[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "values": vals}
            # CI for seed 0
            pred0 = all_models[name][0].predict_proba(d["X"][mask][:, model_cols(all_models[name][0])]).argmax(axis=1)
            point, lo, hi = bootstrap_ci(d["y"][mask], pred0, n_boot=1000, seed=0)
            rafdb_results[name][cond] = {
                "n_test": int(mask.sum()),
                "found_rate": float(found.mean()),
                "metrics": agg,
                "macro_f1_ci95_seed0": [point, lo, hi],
                "found_only_macro_f1_mean": float(np.mean([p["macro_f1"] for p in found_metrics])) if found_metrics else None,
                "found_only_accuracy_mean": float(np.mean([p["accuracy"] for p in found_metrics])) if found_metrics else None,
            }
            print(f"{name:9s} {cond:7s} F1={agg['macro_f1']['mean']:.3f}±{agg['macro_f1']['std']:.3f} "
                  f"acc={agg['accuracy']['mean']:.3f} ECE={agg['ece']['mean']:.3f}")

    # --- Reliability / selective prediction analysis (full_drop, seed 0) ---
    rel_model = all_models["full_drop"][0]
    reliability_analysis = {}
    for cond, d in conditions.items():
        mask = d["split"] == "test"
        X, y = d["X"][mask], d["y"][mask]
        probs = rel_model.predict_proba(X)
        pred = probs.argmax(axis=1)
        conf = probs.max(axis=1)
        correct = (pred == y).astype(float)
        q = reliability(d["luma"][mask], d["yaw"][mask], d["found"][mask])
        bins = []
        for lo, hi in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0001)]:
            m = (q >= lo) & (q < hi)
            if m.any():
                bins.append({"lo": lo, "hi": min(hi, 1.0), "n": int(m.sum()), "coverage": float(m.mean()),
                             "accuracy": float(correct[m].mean()), "mean_confidence": float(conf[m].mean()),
                             "mean_q": float(q[m].mean())})
        sel = {}
        for cov in (0.5, 0.8):
            k = max(1, int(round(cov * len(y))))
            order_q = np.argsort(-q)[:k]
            order_c = np.argsort(-conf)[:k]
            sel[f"coverage_{int(cov * 100)}"] = {
                "accuracy_by_q": float(correct[order_q].mean()),
                "accuracy_by_confidence": float(correct[order_c].mean()),
                "all_accuracy": float(correct.mean()),
            }
        reliability_analysis[cond] = {"bins": bins, "selective": sel,
                                      "mean_q": float(q.mean()), "low_q_rate": float((q < 0.3).mean())}

    # --- RAVDESS Actor_01 (unseen actor): full vs speech-safe vs VAD-gated ---
    rav = np.load(ART / "ravdess_actor01_blendshapes.npz", allow_pickle=True)
    names = np.asarray([str(n) for n in rav["clip_names"]])
    keep_clip = np.asarray([n.split("-")[0] == "01" for n in names])  # full-AV only; avoid video-only duplicates
    frame_clip = rav["frame_clip"]
    keep_frame = keep_clip[frame_clip]
    Xr = rav["X"][keep_frame]
    vr = rav["vad"][keep_frame]
    fc = frame_clip[keep_frame]
    clip_labels = rav["clip_labels"][keep_clip]
    uniq_clips = np.unique(fc)
    remap = {c: i for i, c in enumerate(uniq_clips)}
    clip_idx = np.asarray([remap[c] for c in fc])
    y_frame = clip_labels[clip_idx]
    print("RAVDESS unique full-AV clips:", len(uniq_clips), "frames:", len(y_frame))

    rav_results: dict[str, dict] = {}
    for model_key in ("full_base", "safe_base", "full_drop", "safe_drop"):
        preds = []
        probs_clip = []
        for model in all_models[model_key]:
            p = model.predict_proba(Xr[:, model_cols(model)])
            preds.append(p)
            pc = np.zeros((len(uniq_clips), 7))
            for ci in range(len(uniq_clips)):
                pc[ci] = p[clip_idx == ci].mean(axis=0)
            probs_clip.append(pc)
        # frame level (seed averaged probabilities -> hard prediction per seed, then mean)
        f1s = [float(f1_score(y_frame, p.argmax(axis=1), average="macro", zero_division=0)) for p in preds]
        accs = [float((p.argmax(axis=1) == y_frame).mean()) for p in preds]
        clip_f1s = [float(f1_score(clip_labels, pc.argmax(axis=1), average="macro", zero_division=0)) for pc in probs_clip]
        clip_accs = [float((pc.argmax(axis=1) == clip_labels).mean()) for pc in probs_clip]
        rav_results[model_key] = {
            "frame_macro_f1": {"mean": float(np.mean(f1s)), "std": float(np.std(f1s)), "values": f1s},
            "frame_accuracy": {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "values": accs},
            "clip_macro_f1": {"mean": float(np.mean(clip_f1s)), "std": float(np.std(clip_f1s)), "values": clip_f1s},
            "clip_accuracy": {"mean": float(np.mean(clip_accs)), "std": float(np.std(clip_accs)), "values": clip_accs},
        }
        print(f"RAVDESS {model_key:9s} frameF1={np.mean(f1s):.3f}±{np.std(f1s):.3f} "
              f"clipF1={np.mean(clip_f1s):.3f}±{np.std(clip_f1s):.3f}")

    # VAD-gated blend: (1-s) * p_full + s * p_safe, averaged over seeds
    for gate_src, full_key, safe_key in [("full_drop+safe_drop", "full_drop", "safe_drop"),
                                         ("full_base+safe_base", "full_base", "safe_base")]:
        frame_f1s, clip_f1s, frame_accs, clip_accs = [], [], [], []
        for mf, ms in zip(all_models[full_key], all_models[safe_key]):
            pf = mf.predict_proba(Xr[:, model_cols(mf)])
            ps = ms.predict_proba(Xr[:, model_cols(ms)])
            s = vr[:, None]
            pg = (1.0 - s) * pf + s * ps
            frame_f1s.append(float(f1_score(y_frame, pg.argmax(axis=1), average="macro", zero_division=0)))
            frame_accs.append(float((pg.argmax(axis=1) == y_frame).mean()))
            pc = np.zeros((len(uniq_clips), 7))
            for ci in range(len(uniq_clips)):
                pc[ci] = pg[clip_idx == ci].mean(axis=0)
            clip_f1s.append(float(f1_score(clip_labels, pc.argmax(axis=1), average="macro", zero_division=0)))
            clip_accs.append(float((pc.argmax(axis=1) == clip_labels).mean()))
        rav_results[f"vad_gate[{gate_src}]"] = {
            "frame_macro_f1": {"mean": float(np.mean(frame_f1s)), "std": float(np.std(frame_f1s)), "values": frame_f1s},
            "frame_accuracy": {"mean": float(np.mean(frame_accs)), "std": float(np.std(frame_accs)), "values": frame_accs},
            "clip_macro_f1": {"mean": float(np.mean(clip_f1s)), "std": float(np.std(clip_f1s)), "values": clip_f1s},
            "clip_accuracy": {"mean": float(np.mean(clip_accs)), "std": float(np.std(clip_accs)), "values": clip_accs},
        }
        print(f"RAVDESS gate[{gate_src}] frameF1={np.mean(frame_f1s):.3f} clipF1={np.mean(clip_f1s):.3f}")

    results = {
        "rafdb": {
            "n_train_detected": int(len(ytr)),
            "n_train_total": int((clean["split"] == "train").sum()),
            "n_test": int((clean["split"] == "test").sum()),
            "conditions": {c: {"found_rate_test": float((conditions[c]["found"][conditions[c]["split"] == "test"] > 0.5).mean()),
                               "mean_luma": float(conditions[c]["luma"][conditions[c]["split"] == "test"].mean())} for c in CONDITIONS},
            "training": training_meta,
            "models": rafdb_results,
            "reliability": reliability_analysis,
        },
        "ravdess": {
            "n_unique_clips": int(len(uniq_clips)),
            "n_frames": int(len(y_frame)),
            "class_counts": {EMOTIONS[i]: int((clip_labels == i).sum()) for i in range(7)},
            "frame_mean_vad": float(vr.mean()),
            "models": rav_results,
        },
    }
    save_json(RES / "face_rafdb.json", results)

    # Export seed-0 weights for the browser demo.
    WEB.mkdir(parents=True, exist_ok=True)
    all_models["full_base"][0].save_js(WEB / "face_full_base.js", "FACE_MODEL_FULL_BASE")
    all_models["full_drop"][0].save_js(WEB / "face_full.js", "FACE_MODEL_FULL")
    all_models["safe_drop"][0].save_js(WEB / "face_safe.js", "FACE_MODEL_SAFE")
    (WEB / "blendshape_names.json").write_text(json.dumps(BLENDSHAPE_NAMES), encoding="utf-8")
    for name in ("full_base", "full_drop", "safe_drop"):
        m = all_models[name][0]
        print(f"exported {name}: {m.to_dict()['n_params']} params, {len(m.input_names)} inputs, T={m.temperature:.3f}")


if __name__ == "__main__":
    main()
