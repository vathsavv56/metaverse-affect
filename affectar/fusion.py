"""Quality- and entropy-weighted late fusion, hysteresis and conflict flag.

Implements M5-M7 of the specification:
  p_m = softmax(z_m / T_m)
  H_m = -sum_k p_mk log p_mk / log K
  w_m = (q_m * (1 - H_m)^gamma + eps) / sum_j (...)
  p   = sum_m w_m p_m
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .constants import EMOTION_TO_IDX, EMOTIONS, NUM_CLASSES
from .models import softmax

EPS = 1e-8


def entropy_norm(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=-1) / np.log(p.shape[-1])


def fuse(probs: Sequence[np.ndarray], qualities: Sequence[float] | np.ndarray | None = None,
         mode: str = "quality_entropy", gamma: float = 1.0, eps: float = 1e-4) -> np.ndarray:
    """Fuse per-channel probability rows.

    probs: sequence of (N, K) arrays (one per channel), or (M, N, K).
    mode: equal | entropy | quality | quality_entropy
    """
    P = np.stack([np.asarray(p, dtype=np.float64) for p in probs], axis=0)  # (M, N, K)
    M, N, K = P.shape
    if qualities is None:
        Q = np.ones((M, N), dtype=np.float64)
    else:
        Q = np.asarray(qualities, dtype=np.float64)
        if Q.ndim == 1:
            Q = np.broadcast_to(Q[:, None], (M, N)).copy()
    H = entropy_norm(P)  # (M, N)
    if mode == "equal":
        W = np.ones((M, N))
    elif mode == "entropy":
        W = (1.0 - H) ** gamma + eps
    elif mode == "quality":
        W = Q + eps
    elif mode == "quality_entropy":
        W = Q * (1.0 - H) ** gamma + eps
    else:
        raise ValueError(f"unknown fusion mode: {mode}")
    W = W / W.sum(axis=0, keepdims=True)
    return (W[:, :, None] * P).sum(axis=0)


def valence(probs: np.ndarray) -> np.ndarray:
    """v(p) = p_joy - (p_anger + p_disgust + p_fear + p_sadness)."""
    p = np.asarray(probs, dtype=np.float64)
    joy = p[..., EMOTION_TO_IDX["joy"]]
    neg = sum(p[..., EMOTION_TO_IDX[k]] for k in ("anger", "disgust", "fear", "sadness"))
    return joy - neg


def conflict_flag(p_a: np.ndarray, p_b: np.ndarray, theta: float = 0.25) -> np.ndarray:
    return np.abs(valence(p_a) - valence(p_b)) > theta


def confidence(p: np.ndarray) -> np.ndarray:
    return np.asarray(p, dtype=np.float64).max(axis=-1)


@dataclass
class HysteresisConfig:
    tau_h: float = 0.45       # s, exponential probability smoothing time constant
    delta: float = 0.12       # probability margin to switch labels
    hold: float = 0.30        # s, new label must lead for this long


class HysteresisSmoother:
    """Probability EMA + margin + hold-time label lock (M7)."""

    def __init__(self, cfg: HysteresisConfig | None = None) -> None:
        self.cfg = cfg or HysteresisConfig()
        self.p_hat: np.ndarray | None = None
        self.label: int | None = None
        self._candidate: int | None = None
        self._candidate_since: float | None = None
        self.flips: int = 0
        self.last_t: float | None = None

    def reset(self) -> None:
        self.p_hat = None
        self.label = None
        self._candidate = None
        self._candidate_since = None
        self.flips = 0
        self.last_t = None

    def step(self, p: np.ndarray, t: float) -> tuple[int, np.ndarray]:
        p = np.asarray(p, dtype=np.float64)
        if self.p_hat is None or self.last_t is None:
            self.p_hat = p.copy()
            self.label = int(p.argmax())
            self.last_t = t
            return self.label, self.p_hat.copy()
        dt = max(t - self.last_t, 1e-6)
        lam = float(np.exp(-dt / max(self.cfg.tau_h, 1e-3)))
        self.p_hat = lam * self.p_hat + (1.0 - lam) * p
        self.last_t = t
        top = int(self.p_hat.argmax())
        if self.label is None:
            self.label = top
        if top != self.label:
            second = np.sort(self.p_hat)[-2]
            lead = self.p_hat[top] - second
            if lead >= self.cfg.delta:
                if self._candidate != top:
                    self._candidate = top
                    self._candidate_since = t
                if self._candidate_since is not None and (t - self._candidate_since) >= self.cfg.hold - 1e-9:
                    self.label = top
                    self.flips += 1
                    self._candidate = None
                    self._candidate_since = None
            else:
                self._candidate = None
                self._candidate_since = None
        else:
            self._candidate = None
            self._candidate_since = None
        return self.label, self.p_hat.copy()


def label_switches(labels: np.ndarray) -> int:
    labels = np.asarray(labels)
    return int(np.sum(labels[1:] != labels[:-1])) if len(labels) > 1 else 0


def majority_smooth(labels: np.ndarray, window: int = 3) -> np.ndarray:
    """Optional vote filter for comparison."""
    labels = np.asarray(labels)
    out = labels.copy()
    h = window // 2
    for i in range(len(labels)):
        lo, hi = max(0, i - h), min(len(labels), i + h + 1)
        vals, counts = np.unique(labels[lo:hi], return_counts=True)
        out[i] = vals[counts.argmax()]
    return out
