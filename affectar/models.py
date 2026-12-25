"""Tiny calibrated MLPs: train, evaluate, export to JSON for the browser.

A 52 -> 64 -> 32 -> 7 network has ~6k parameters (~25 KB of float32), which is
three orders of magnitude smaller than a CNN/ViT FER backbone and runs in plain
JavaScript at hundreds of inferences per second.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    p = softmax(logits, temperature)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit a single temperature on held-out data (validation split)."""
    res = minimize_scalar(lambda t: nll(logits, y, float(t)), bounds=(0.2, 20.0), method="bounded")
    return float(res.x)


def balanced_indices(y: np.ndarray, max_ratio: float = 3.0, seed: int = 0) -> np.ndarray:
    """Oversample minority classes up to `max_ratio` x the smallest class."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    target = int(min(counts.max(), counts.min() * max_ratio))
    out: list[np.ndarray] = []
    for c, n in zip(classes, counts):
        idx = np.where(y == c)[0]
        if n < target:
            extra = rng.choice(idx, size=target - n, replace=True)
            idx = np.concatenate([idx, extra])
        out.append(idx)
    result = np.concatenate(out)
    rng.shuffle(result)
    return result


@dataclass
class TinyMLP:
    """Two-hidden-layer MLP with a fitted input scaler and calibration temperature."""

    classes: list[str]
    input_names: list[str]
    hidden: tuple[int, int] = (64, 32)
    alpha: float = 1e-3
    seed: int = 0
    balance: bool = True
    scaler: StandardScaler = field(default_factory=StandardScaler)
    model: MLPClassifier | None = None
    temperature: float = 1.0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "TinyMLP":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        idx = balanced_indices(y, seed=self.seed) if self.balance else np.arange(len(y))
        self.scaler.fit(X[idx])
        Xs = self.scaler.transform(X)
        self.model = MLPClassifier(
            hidden_layer_sizes=self.hidden,
            activation="relu",
            solver="adam",
            alpha=self.alpha,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=400,
            early_stopping=X_val is None,
            validation_fraction=0.12,
            n_iter_no_change=18,
            random_state=self.seed,
        )
        self.model.fit(Xs[idx], y[idx])
        self.temperature = 1.0
        if X_val is not None and y_val is not None and len(X_val) > 0:
            self.temperature = fit_temperature(self.logits(X_val), np.asarray(y_val, dtype=np.int64))
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        Xs = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return self._forward(Xs)

    def _forward(self, Xs: np.ndarray) -> np.ndarray:
        assert self.model is not None
        h = Xs
        for W, b in zip(self.model.coefs_[:-1], self.model.intercepts_[:-1]):
            h = np.maximum(0.0, h @ W + b)
        return h @ self.model.coefs_[-1] + self.model.intercepts_[-1]

    def predict_proba(self, X: np.ndarray, calibrated: bool = True) -> np.ndarray:
        return softmax(self.logits(X), self.temperature if calibrated else 1.0)

    def predict(self, X: np.ndarray, calibrated: bool = True) -> np.ndarray:
        return self.predict_proba(X, calibrated).argmax(axis=1)

    def to_dict(self) -> dict[str, Any]:
        assert self.model is not None
        return {
            "format": "affectar.tinymlP.v1",
            "classes": self.classes,
            "input_names": self.input_names,
            "hidden": list(self.hidden),
            "temperature": self.temperature,
            "mean": self.scaler.mean_.tolist(),
            "scale": self.scaler.scale_.tolist(),
            "weights": [w.tolist() for w in self.model.coefs_],
            "biases": [b.tolist() for b in self.model.intercepts_],
            "n_params": int(sum(w.size for w in self.model.coefs_) + sum(b.size for b in self.model.intercepts_)),
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    def save_js(self, path: str | Path, var_name: str) -> None:
        """Write weights as a tiny JS file so the browser app works from file:// too."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
        Path(path).write_text(f"window.{var_name}={payload};\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TinyMLP":
        obj = cls(classes=list(d["classes"]), input_names=list(d["input_names"]),
                  hidden=tuple(d.get("hidden", (64, 32))), balance=False)
        obj.temperature = float(d.get("temperature", 1.0))
        mean = np.asarray(d["mean"], dtype=np.float64)
        scale = np.asarray(d["scale"], dtype=np.float64)
        obj.scaler.mean_ = mean
        obj.scaler.scale_ = scale
        obj.scaler.var_ = scale ** 2
        obj.scaler.n_features_in_ = len(mean)

        class _Weights:
            pass

        w = _Weights()
        w.coefs_ = [np.asarray(a, dtype=np.float64) for a in d["weights"]]
        w.intercepts_ = [np.asarray(b, dtype=np.float64) for b in d["biases"]]
        obj.model = w  # type: ignore[assignment]
        return obj

    @classmethod
    def load_json(cls, path: str | Path) -> "TinyMLP":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def mlp_forward_dict(d: dict[str, Any], X: np.ndarray, temperature: float | None = None) -> np.ndarray:
    """Pure-numpy forward pass directly from an exported model dict (no sklearn needed)."""
    X = np.asarray(X, dtype=np.float64)
    mean = np.asarray(d["mean"], dtype=np.float64)
    scale = np.asarray(d["scale"], dtype=np.float64)
    h = (X - mean) / np.where(scale == 0, 1.0, scale)
    for W, b in zip(d["weights"][:-1], d["biases"][:-1]):
        h = np.maximum(0.0, h @ np.asarray(W) + np.asarray(b))
    logits = h @ np.asarray(d["weights"][-1]) + np.asarray(d["biases"][-1])
    return softmax(logits, d.get("temperature", 1.0) if temperature is None else temperature)


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (equal-width bins)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(out)
