"""Text branch: GoEmotions -> 7 Ekman labels, TF-IDF + logistic regression."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from affectar.constants import EMOTIONS
from affectar.metrics import bootstrap_ci, classification_metrics, save_json
from affectar.models import ece, softmax
from affectar.text import fit_linear_text, load_goemotions_tsv

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AFFECTAR_DATA", Path.home() / "job" / "data"))


def main() -> None:
    g = DATA / "goemotions"
    tr_x, tr_y = load_goemotions_tsv(g / "train.tsv")
    dv_x, dv_y = load_goemotions_tsv(g / "dev.tsv")
    te_x, te_y = load_goemotions_tsv(g / "test.tsv")
    print("splits", len(tr_x), len(dv_x), len(te_x))

    results = {}
    for name, max_features in [("full30k", 30000), ("browser4k", 4000)]:
        model = fit_linear_text(tr_x, tr_y, max_features=max_features, C=4.0, seed=0)
        T = model.fit_temperature(dv_x, dv_y)
        logits = model.logits(te_x)
        pred = logits.argmax(axis=1)
        probs = model.predict_proba(te_x)
        m_raw = classification_metrics(te_y, pred, softmax(logits, 1.0))
        m_cal = classification_metrics(te_y, pred, probs)
        point, lo, hi = bootstrap_ci(te_y, pred)
        results[name] = {
            "max_features": max_features,
            "vocab_size": len(model.vectorizer.vocabulary_),
            "temperature": T,
            "accuracy": m_cal["accuracy"],
            "macro_f1": m_cal["macro_f1"],
            "macro_f1_ci95": [lo, hi],
            "weighted_f1": m_cal["weighted_f1"],
            "ece_raw": m_raw["ece"],
            "ece_calibrated": m_cal["ece"],
            "n_test": len(te_y),
            "per_class": classification_report(te_y, pred, target_names=EMOTIONS, output_dict=True, zero_division=0),
            "size_kb_float32": round((max_features * 7 + max_features) * 4 / 1024, 1),
        }
        print(name, {k: results[name][k] for k in ("temperature", "accuracy", "macro_f1", "macro_f1_ci95", "ece_raw", "ece_calibrated")})
        if name == "browser4k":
            model.save_js(ROOT / "web" / "assets" / "text_goemotions.js")
            model.save_json(ROOT / "artifacts" / "text_goemotions.json")
    save_json(ROOT / "results" / "text_goemotions.json", results)


if __name__ == "__main__":
    main()
