"""Lightweight prosody/audio features (12 numbers) shared by Python and the browser.

The same recipe is implemented in `web/audio_features.js` so a WAV recorded in
the browser can be scored locally by the tiny prosody MLP without a server.

Frame setup: 25 ms Hann window, 10 ms hop, 512-point FFT at 16 kHz.
Features (mean/std over active frames):
  log_rms_mean, log_rms_std, zcr_mean, zcr_std,
  centroid_mean, centroid_std, rolloff85_mean, flatness_mean,
  flux_mean, flux_std, bandwidth_mean, spectral_entropy_mean
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

SR = 16000
WIN_MS = 25.0
HOP_MS = 10.0
N_FFT = 512

AUDIO_FEATURE_NAMES: list[str] = [
    "log_rms_mean", "log_rms_std", "zcr_mean", "zcr_std",
    "centroid_mean", "centroid_std", "rolloff85_mean", "flatness_mean",
    "flux_mean", "flux_std", "bandwidth_mean", "spectral_entropy_mean",
]


def resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr == SR:
        return x
    from scipy.signal import resample_poly
    from math import gcd

    g = gcd(int(sr), SR)
    return resample_poly(x, SR // g, int(sr) // g).astype(np.float64)


def _frames(x: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n = 1 + (len(x) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def frame_energies(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Frame mean-square energies (used for VAD / SNR / quality)."""
    frame_len = int(round(sr * WIN_MS / 1000.0))
    hop = int(round(sr * HOP_MS / 1000.0))
    fr = _frames(np.asarray(x, dtype=np.float64), frame_len, hop)
    return np.mean(fr * fr, axis=1)


def estimate_snr_db(x: np.ndarray, sr: int = SR) -> float:
    """Simple energy-percentile SNR estimate in dB (speech P90 over floor P10)."""
    e = frame_energies(x, sr)
    p90, p10 = np.percentile(e, 90), np.percentile(e, 10)
    return float(10.0 * np.log10(max(p90 - p10, 1e-12) / max(p10, 1e-12)))


def quality_from_snr(snr_db: float, ref_db: float = 20.0) -> float:
    """Map estimated SNR in dB to a [0, 1] audio quality value."""
    return float(np.clip(float(snr_db) / max(ref_db, 1e-6), 0.0, 1.0))


def add_white_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    noise_rms = rms / (10.0 ** (float(snr_db) / 20.0))
    return x + rng.normal(0.0, noise_rms, size=x.shape)


def utterance_features(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Return the 12 prosody features for one utterance (float64)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = resample_to_16k(x, sr)
    frame_len = int(round(SR * WIN_MS / 1000.0))
    hop = int(round(SR * HOP_MS / 1000.0))
    fr = _frames(x, frame_len, hop)
    n_frames = len(fr)
    window = np.hanning(frame_len)
    energy = np.mean(fr * fr, axis=1)
    # zero-crossing rate
    signs = np.signbit(fr)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1).astype(np.float64)
    # spectra
    spec = np.fft.rfft(fr * window, n=N_FFT, axis=1)
    power = (np.abs(spec) ** 2) / N_FFT
    mag = np.sqrt(power)
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    mag_sum = mag.sum(axis=1) + 1e-12
    centroid = (mag * freqs[None, :]).sum(axis=1) / mag_sum
    power_sum = power.sum(axis=1) + 1e-12
    bandwidth = np.sqrt((power * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / power_sum)
    cum = np.cumsum(power, axis=1)
    rolloff_idx = np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)
    rolloff = freqs[rolloff_idx]
    flatness = np.exp(np.mean(np.log(power + 1e-12), axis=1)) / (np.mean(power, axis=1) + 1e-12)
    p_norm = power / power_sum[:, None]
    spectral_entropy = -(p_norm * np.log(p_norm + 1e-12)).sum(axis=1) / np.log(power.shape[1])
    # normalised positive spectral flux
    dmag = np.diff(mag, axis=0, prepend=mag[:1])
    flux = np.sqrt(np.sum(np.maximum(dmag, 0.0) ** 2, axis=1)) / mag_sum
    # active frames: above 10% of the 90th percentile energy
    e90 = float(np.percentile(energy, 90))
    active = energy > max(1e-9, 0.1 * e90)
    if active.sum() < 3:
        active = np.ones(n_frames, dtype=bool)
    log_rms = 10.0 * np.log10(energy[active] + 1e-12)
    feats = np.array([
        log_rms.mean(), log_rms.std(),
        zcr[active].mean(), zcr[active].std(),
        centroid[active].mean(), centroid[active].std(),
        rolloff[active].mean(), flatness[active].mean(),
        flux[active].mean(), flux[active].std(),
        bandwidth[active].mean(), spectral_entropy[active].mean(),
    ], dtype=np.float64)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
