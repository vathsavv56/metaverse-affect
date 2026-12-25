"""Metrics, bootstrap intervals and small result helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .models import ece


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None = None,
                           labels: list[int] | None = None) -> dict[str, float]:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "n": int(len(y_true)),
    }
    if probs is not None:
        out["ece"] = float(ece(probs, y_true))
    return out


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric: Callable[[np.ndarray, np.ndarray], float] | None = None,
                 n_boot: int = 1000, alpha: float = 0.05, groups: np.ndarray | None = None, seed: int = 0) -> tuple[float, float, float]:
    """Bootstrap CI. If `groups` is given, resample whole groups (actors/dialogues)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if metric is None:
        metric = lambda yt, yp: float(f1_score(yt, yp, average="macro", zero_division=0))
    point = float(metric(y_true, y_pred))
    vals: list[float] = []
    if groups is not None:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([np.where(groups == g)[0] for g in pick])
            vals.append(float(metric(y_true[idx], y_pred[idx])))
    else:
        n = len(y_true)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            vals.append(float(metric(y_true[idx], y_pred[idx])))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def fmt_ci(triple: tuple[float, float, float], digits: int = 3) -> str:
    p, lo, hi = triple
    return f"{p:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def save_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=lambda o: np.asarray(o).tolist()), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
