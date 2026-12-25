"""One Euro filter and the proposed quality-aware (brightness/noise) variant.

Reference: Casiez, Roussel & Vogel, "1€ filter", CHI 2012.
The quality-aware variant follows M1 in the project specification:

    alpha(fc) = 1 / (1 + 1 / (2*pi*fc*dt))
    x_hat_t   = alpha*x_t + (1-alpha)*x_hat_{t-1}
    fmin(t)   = f0 * clip(L_t / L_ref, kappa, 1)
    fc(t)     = fmin(t) + beta * max(0, |dx_hat_t| - k * sigma(L_t))

where L_t is face-crop luma in [0, 1] and sigma(L) is the speed-noise level
measured while the head is still at that brightness (a short calibration).
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def smoothing_factor(dt: float, cutoff: float) -> float:
    """alpha = 1 / (1 + 1 / (2*pi*fc*dt)) = r / (1 + r), r = 2*pi*fc*dt."""
    r = 2.0 * math.pi * max(float(cutoff), 1e-4) * max(float(dt), 1e-6)
    return r / (1.0 + r)


class OneEuroFilter:
    """Standard vectorised One Euro filter with independent axes."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0,
                 freq: float | None = None) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.freq = freq
        self.reset()

    def reset(self) -> None:
        self._x_hat: np.ndarray | None = None
        self._dx_hat: np.ndarray | None = None
        self._x_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def step(self, x: np.ndarray, timestamp: float, dt: float | None = None,
             min_cutoff: float | None = None, beta: float | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if dt is None:
            dt = (timestamp - self._t_prev) if self._t_prev is not None else (1.0 / self.freq if self.freq else 1 / 30)
        dt = max(float(dt), 1e-6)
        if self._x_prev is None or self._x_hat is None or self._dx_hat is None:
            self._x_prev = x.copy()
            self._x_hat = x.copy()
            self._dx_hat = np.zeros_like(x)
            self._t_prev = timestamp
            return x.copy()
        dx = (x - self._x_prev) / dt
        a_d = smoothing_factor(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_hat
        fc = (self.min_cutoff if min_cutoff is None else float(min_cutoff)) + (
            self.beta if beta is None else float(beta)
        ) * np.abs(dx_hat)
        a = np.array([smoothing_factor(dt, float(f)) for f in fc])
        x_hat = a * x + (1.0 - a) * self._x_hat
        self._x_prev = x.copy()
        self._dx_hat = dx_hat
        self._x_hat = x_hat
        self._t_prev = timestamp
        return x_hat.copy()

    def __call__(self, x: np.ndarray, timestamp: float, dt: float | None = None) -> np.ndarray:
        return self.step(x, timestamp, dt)


class QualityAwareOneEuroFilter:
    """One Euro whose base cutoff and noise dead-zone follow measured quality.

    Parameters
    ----------
    f0 : float
        Base cutoff at reference brightness (Hz).
    beta : float
        Speed coefficient (Hz per unit speed).
    l_ref : float
        Reference luma (bright desk condition, e.g. 0.55).
    kappa : float
        Lower bound of the brightness scale fmin/f0 in dim light.
    k : float
        Noise dead-zone multiplier in units of sigma(L).
    noise_fn : callable
        sigma(L) -> speed-noise standard deviation (units/second) calibrated
        while the head is still, e.g. from 0.5 s of still frames at startup.
    """

    def __init__(self, f0: float = 2.2, beta: float = 18.0, d_cutoff: float = 1.0,
                 l_ref: float = 0.55, kappa: float = 0.22, k: float = 1.8,
                 noise_fn: Callable[[float], float] | None = None, freq: float | None = None) -> None:
        self.f0 = float(f0)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.l_ref = float(l_ref)
        self.kappa = float(kappa)
        self.k = float(k)
        self.noise_fn = noise_fn or (lambda L: 40.0 + 160.0 * max(0.0, 1.0 - float(L)) ** 2)
        self.freq = freq
        self.reset()

    def reset(self) -> None:
        self._x_hat: np.ndarray | None = None
        self._dx_hat: np.ndarray | None = None
        self._x_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def cutoff(self, luma: float, dx_hat: np.ndarray | float) -> np.ndarray:
        L = float(np.clip(luma, 0.0, 1.0))
        f_min = self.f0 * float(np.clip(L / self.l_ref, self.kappa, 1.0))
        sigma = float(self.noise_fn(L))
        speed = np.abs(np.asarray(dx_hat, dtype=np.float64))
        return f_min + self.beta * np.maximum(0.0, speed - self.k * sigma)

    def step(self, x: np.ndarray, timestamp: float, luma: float, dt: float | None = None) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if dt is None:
            dt = (timestamp - self._t_prev) if self._t_prev is not None else (1.0 / self.freq if self.freq else 1 / 30)
        dt = max(float(dt), 1e-6)
        if self._x_prev is None or self._x_hat is None or self._dx_hat is None:
            self._x_prev = x.copy()
            self._x_hat = x.copy()
            self._dx_hat = np.zeros_like(x)
            self._t_prev = timestamp
            return x.copy()
        dx = (x - self._x_prev) / dt
        a_d = smoothing_factor(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_hat
        fc = self.cutoff(luma, dx_hat)
        a = np.array([smoothing_factor(dt, float(f)) for f in fc])
        x_hat = a * x + (1.0 - a) * self._x_hat
        self._x_prev = x.copy()
        self._dx_hat = dx_hat
        self._x_hat = x_hat
        self._t_prev = timestamp
        return x_hat.copy()

    def __call__(self, x: np.ndarray, timestamp: float, luma: float, dt: float | None = None) -> np.ndarray:
        return self.step(x, timestamp, luma, dt)


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation for unit quaternions (x, y, z, w)."""
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / (np.linalg.norm(q) + 1e-12)
    th0 = math.acos(dot)
    th = th0 * t
    q2 = q1 - q0 * dot
    q2 = q2 / (np.linalg.norm(q2) + 1e-12)
    return q0 * math.cos(th) + q2 * math.sin(th)
