import numpy as np

from affectar.filters import OneEuroFilter, QualityAwareOneEuroFilter, smoothing_factor
from affectar.fusion import entropy_norm, fuse, valence, HysteresisSmoother, HysteresisConfig
from affectar.models import TinyMLP, mlp_forward_dict, fit_temperature
from affectar.audio import utterance_features, estimate_snr_db, quality_from_snr, add_white_noise


def test_smoothing_factor_monotonic():
    assert smoothing_factor(1 / 30, 0.5) < smoothing_factor(1 / 30, 5.0)


def test_one_euro_reduces_jitter():
    rng = np.random.default_rng(0)
    true = np.zeros((120, 2))
    noisy = true + rng.normal(0, 0.01, size=true.shape)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    out = np.vstack([f.step(noisy[i], i / 30) for i in range(len(noisy))])
    assert np.std(out[10:, 0]) < np.std(noisy[10:, 0])


def test_quality_aware_reduces_more_in_dim():
    rng = np.random.default_rng(0)
    n = 240
    t = np.arange(n) / 30
    true = np.zeros((n, 2))
    noisy = true + rng.normal(0, 0.01, size=true.shape)
    f_fixed = OneEuroFilter(min_cutoff=3.0, beta=0.0)  # no speed boost => same smoothing always
    f_q = QualityAwareOneEuroFilter(f0=3.0, beta=0.0, l_ref=0.55, kappa=0.15, k=2.2,
                                    noise_fn=lambda L: 0.003 + 0.0126 * (1 - L) ** 2)
    o_fixed = np.vstack([f_fixed.step(noisy[i], t[i]) for i in range(n)])
    o_q = np.vstack([f_q.step(noisy[i], t[i], luma=0.15) for i in range(n)])
    jitter_fixed = np.std(o_fixed[60:, 0])
    jitter_q = np.std(o_q[60:, 0])
    assert jitter_q < jitter_fixed


def test_fusion_quality_entropy_downweights_noisy():
    # text confident joy, audio uncertain/noisy
    p_text = np.array([[0.05, 0.02, 0.02, 0.82, 0.05, 0.02, 0.02]])
    p_audio = np.array([[0.15, 0.14, 0.14, 0.15, 0.14, 0.14, 0.14]])
    fused_eq = fuse([p_text, p_audio], [1.0, 0.1], mode="equal")
    fused_q = fuse([p_text, p_audio], [1.0, 0.1], mode="quality_entropy")
    assert fused_q[0, 3] > fused_eq[0, 3]


def test_valence_and_conflict():
    joy = np.array([0, 0, 0, 1, 0, 0, 0], dtype=float)
    anger = np.array([1, 0, 0, 0, 0, 0, 0], dtype=float)
    neutral = np.array([0, 0, 0, 0, 1, 0, 0], dtype=float)
    assert valence(joy[None, :])[0] == 1.0
    assert valence(anger[None, :])[0] == -1.0
    assert valence(neutral[None, :])[0] == 0.0
    # uniform: joy positive minus 4 negatives = 1/7 - 4/7
    assert np.isclose(valence(np.full((1, 7), 1 / 7))[0], -3 / 7)


def test_hysteresis_reduces_flips():
    rng = np.random.default_rng(0)
    base = np.array([0.30, 0.05, 0.05, 0.30, 0.1, 0.1, 0.1])
    h = HysteresisSmoother(HysteresisConfig(tau_h=0.45, delta=0.12, hold=0.30))
    raw_flips = 0
    prev = None
    t = 0.0
    for i in range(90):  # 3 seconds of noisy alternation
        p = base.copy()
        p[0] += rng.normal(0, 0.08)
        p[3] += rng.normal(0, 0.08)
        p = np.clip(p, 0.01, None); p /= p.sum()
        lbl = int(p.argmax())
        if prev is not None and lbl != prev:
            raw_flips += 1
        prev = lbl
        h.step(p, t)
        t += 1 / 30
    assert h.flips <= raw_flips


def test_mlp_roundtrip():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(180, 6))
    y = (X[:, 0] + X[:, 1] * 0.5 > 0).astype(int)
    # make 3 classes
    y = np.where(X[:, 2] > 0.8, 2, y)
    m = TinyMLP(classes=["a", "b", "c"], input_names=[f"f{i}" for i in range(6)], hidden=(8,), seed=0)
    m.fit(X[:120], y[:120], X[120:], y[120:])
    p = m.predict_proba(X[120:])
    assert p.shape == (60, 3)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
    d = m.to_dict()
    p2 = mlp_forward_dict(d, X[120:])
    assert np.allclose(p, p2, atol=1e-5)


def test_audio_features_shape_and_snr():
    rng = np.random.default_rng(0)
    sr = 16000
    t = np.arange(0, 1.0, 1 / sr)
    # bursty signal (speech-like): silence then tone
    x = np.zeros_like(t)
    x[sr//4:3*sr//4] = 0.1 * np.sin(2 * np.pi * 220 * t[sr//4:3*sr//4])
    x += rng.normal(0, 1e-4, size=x.shape)  # tiny floor
    f = utterance_features(x, sr)
    assert f.shape == (12,)
    assert np.all(np.isfinite(f))
    noisy = add_white_noise(x, 0.0, rng)
    assert estimate_snr_db(noisy, sr) < estimate_snr_db(x, sr)
    assert 0.0 <= quality_from_snr(10.0) <= 1.0
    assert quality_from_snr(-5.0) == 0.0
    assert quality_from_snr(40.0) == 1.0
