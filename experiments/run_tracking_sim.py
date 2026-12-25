"""Controlled tracking simulation for G1 (T1-T4 ablation, M1).

A 2-D nose anchor moves on a 1280-px-wide screen (normalised coordinates).
Sessions are 12 s at 30 fps: 6 s still (jitter) then 6 s of 0.5 Hz side-to-side
motion (phase lag).  Landmark noise grows in dim light according to
sigma_px(L) = 0.7 + 3.0 * (1 - L)^2.

Filters compared:
  T1 none
  T2 MindAR-style default (f0 = 1 Hz, beta = 1.0 in normalised screen units)
  T3 fixed One Euro, tuned on bright calibration sessions
  T4 quality-aware One Euro (same f0/beta as T3 + brightness scale + calibrated
     noise dead-zone); kappa and k tuned on bright+dim calibration sessions.

Outputs: results/tracking_sim.json, artifacts/tracking_demo.npz,
         paper/figures/tracking_timeseries.png, paper/figures/tracking_tradeoff.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from affectar.filters import OneEuroFilter, QualityAwareOneEuroFilter, smoothing_factor  # noqa: E402
from affectar.metrics import save_json  # noqa: E402

RES = ROOT / "results"
ART = ROOT / "artifacts"
FIG = ROOT / "paper" / "figures"

FS = 30.0
DT = 1.0 / FS
SCREEN_W = 1280.0
L_REF = 0.55
L_DIM = 0.15
F_MOTION = 0.5
AMPLITUDE = 0.07  # 7% of screen width
T_STILL = 6.0
T_MOTION = 6.0


def sigma_px(luma: float) -> float:
    return 0.7 + 3.0 * (1.0 - float(luma)) ** 2


def simulate_session(seed: int, luma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, true [N,2], noisy measurement [N,2]) for one 12 s session."""
    rng = np.random.default_rng(seed)
    n = int(round((T_STILL + T_MOTION) * FS))
    t = np.arange(n) * DT
    true = np.full((n, 2), 0.5, dtype=np.float64)
    m = t >= T_STILL
    true[m, 0] = 0.5 + AMPLITUDE * np.sin(2.0 * np.pi * F_MOTION * (t[m] - T_STILL))
    true[m, 1] = 0.5 + 0.35 * AMPLITUDE * np.sin(2.0 * np.pi * F_MOTION * (t[m] - T_STILL) + 0.6)
    sig = sigma_px(luma) / SCREEN_W
    noisy = true + rng.normal(0.0, sig, size=true.shape)
    return t, true, noisy


def run_filter(kind: str, t: np.ndarray, noisy: np.ndarray, luma: float,
               params: dict | None = None, sigma_fn=None) -> np.ndarray:
    params = params or {}
    out = np.zeros_like(noisy)
    if kind == "none":
        return noisy.copy()
    if kind == "fixed":
        f = OneEuroFilter(min_cutoff=params["f0"], beta=params["beta"], d_cutoff=1.0)
        for i in range(len(t)):
            out[i] = f.step(noisy[i], t[i], dt=DT)
        return out
    if kind == "quality":
        f = QualityAwareOneEuroFilter(f0=params["f0"], beta=params["beta"], d_cutoff=1.0,
                                      l_ref=L_REF, kappa=params["kappa"], k=params["k"],
                                      noise_fn=sigma_fn)
        for i in range(len(t)):
            out[i] = f.step(noisy[i], t[i], luma=luma, dt=DT)
        return out
    raise ValueError(kind)


def metrics(out: np.ndarray, true: np.ndarray, t: np.ndarray) -> dict[str, float]:
    still = (t >= 1.0) & (t < T_STILL)
    o = out[still] - out[still].mean(axis=0)
    jitter_px = float(np.sqrt(np.mean(np.sum(o * o, axis=1))) * SCREEN_W)
    motion = t >= T_STILL + 1.0  # skip 1 s transient after motion starts
    om, tm = out[motion], true[motion]
    n = len(om)
    max_shift = int(round(0.5 * FS))  # +-500 ms
    best_s, best_c = 0, -1e9
    for s in range(-max_shift, max_shift + 1):
        if s >= 0:
            a, b = om[s:], tm[: n - s]
        else:
            a, b = om[: n + s], tm[-s:]
        # correlation summed over both axes, centred
        ac = a - a.mean(axis=0)
        bc = b - b.mean(axis=0)
        c = float(np.sum(ac * bc))
        if c > best_c:
            best_c, best_s = c, s
    lag_ms = float(best_s * 1000.0 / FS)
    rmse_motion_px = float(np.sqrt(np.mean(np.sum((om - tm) ** 2, axis=1))) * SCREEN_W)
    return {"jitter_rms_px": jitter_px, "phase_lag_ms": lag_ms, "motion_rmse_px": rmse_motion_px}


def evaluate(kind: str, seeds: list[int], luma: float, params: dict | None = None, sigma_fn=None) -> dict[str, float]:
    ms = []
    for seed in seeds:
        t, true, noisy = simulate_session(seed, luma)
        out = run_filter(kind, t, noisy, luma, params, sigma_fn)
        ms.append(metrics(out, true, t))
    return {
        "jitter_rms_px_mean": float(np.mean([m["jitter_rms_px"] for m in ms])),
        "jitter_rms_px_std": float(np.std([m["jitter_rms_px"] for m in ms])),
        "phase_lag_ms_mean": float(np.mean([m["phase_lag_ms"] for m in ms])),
        "phase_lag_ms_std": float(np.std([m["phase_lag_ms"] for m in ms])),
        "motion_rmse_px_mean": float(np.mean([m["motion_rmse_px"] for m in ms])),
    }


def calibrate_noise() -> tuple[callable, list[dict]]:
    """Measure low-pass derivative noise sigma(L) during still calibration."""
    table = []
    for L in np.linspace(0.10, 0.65, 12):
        vals = []
        for seed in range(5):
            rng = np.random.default_rng(9000 + seed + int(L * 1000))
            n = int(10 * FS)
            sig = sigma_px(float(L)) / SCREEN_W
            x = rng.normal(0.0, sig, size=(n, 2))
            a_d = smoothing_factor(DT, 1.0)
            dx_hat = np.zeros(2)
            prev = x[0]
            rec = []
            for i in range(1, n):
                dx = (x[i] - prev) / DT
                dx_hat = a_d * dx + (1 - a_d) * dx_hat
                prev = x[i]
                if i > 60:
                    rec.append(dx_hat.copy())
            vals.append(np.std(np.asarray(rec), axis=0))
        arr = np.asarray(vals)  # (seeds, 2)
        table.append({"luma": float(L), "sigma_speed": float(arr.mean())})
    xs = np.asarray([(1.0 - r["luma"]) ** 2 for r in table])
    ys = np.asarray([r["sigma_speed"] for r in table])
    c1, c0 = np.polyfit(xs, ys, 1)
    c0, c1 = float(max(c0, 0.0)), float(max(c1, 0.0))

    def sigma_fn(luma: float) -> float:
        return c0 + c1 * (1.0 - float(luma)) ** 2

    return sigma_fn, table, (c0, c1)


def bench_throughput(kind: str, params: dict | None = None, sigma_fn=None, n: int = 1500) -> float:
    rng = np.random.default_rng(0)
    xs = rng.normal(0.5, 0.01, size=(n + 50, 2))
    ts = np.arange(n + 50) * DT
    if kind == "fixed":
        f = OneEuroFilter(min_cutoff=params["f0"], beta=params["beta"], d_cutoff=1.0)
        fn = lambda i: f.step(xs[i], ts[i], dt=DT)
    elif kind == "quality":
        f = QualityAwareOneEuroFilter(f0=params["f0"], beta=params["beta"], d_cutoff=1.0,
                                      l_ref=L_REF, kappa=params["kappa"], k=params["k"], noise_fn=sigma_fn)
        fn = lambda i: f.step(xs[i], ts[i], luma=0.55, dt=DT)
    else:
        return float("inf")
    for i in range(50):
        fn(i)
    t0 = time.perf_counter()
    for i in range(50, 50 + n):
        fn(i)
    el = time.perf_counter() - t0
    return float(n / el)


def main() -> None:
    RES.mkdir(exist_ok=True)
    ART.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    sigma_fn, sigma_table, (c0, c1) = calibrate_noise()
    print(f"calibrated sigma(L) = {c0:.4f} + {c1:.4f} (1-L)^2  [normalised units/s]")

    cal_bright, cal_dim = list(range(101, 104)), list(range(201, 204))
    test_bright, test_dim = list(range(301, 306)), list(range(401, 406))
    lam = 0.015  # px + 0.015 * ms  (50 ms = 0.75 px)

    # ---- T3: tune fixed One Euro on bright calibration ----
    best = None
    for f0 in [0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
        for beta in [0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0]:
            m = evaluate("fixed", cal_bright, L_REF, {"f0": f0, "beta": beta})
            obj = m["jitter_rms_px_mean"] + lam * m["phase_lag_ms_mean"]
            if best is None or obj < best[0]:
                best = (obj, {"f0": f0, "beta": beta}, m)
    t3_params = best[1]
    print("T3 tuned on bright:", t3_params, "objective", round(best[0], 3))

    # ---- T4: tune kappa, k on bright+dim calibration with same f0, beta ----
    best4 = None
    for kappa in [0.15, 0.22, 0.30, 0.40, 0.50]:
        for k in [1.0, 1.5, 1.8, 2.2, 2.8]:
            p = {"f0": t3_params["f0"], "beta": t3_params["beta"], "kappa": kappa, "k": k}
            mb = evaluate("quality", cal_bright, L_REF, p, sigma_fn)
            md = evaluate("quality", cal_dim, L_DIM, p, sigma_fn)
            obj = 0.5 * (mb["jitter_rms_px_mean"] + md["jitter_rms_px_mean"]) + lam * 0.5 * (
                mb["phase_lag_ms_mean"] + md["phase_lag_ms_mean"])
            if best4 is None or obj < best4[0]:
                best4 = (obj, p, mb, md)
    t4_params = best4[1]
    print("T4 tuned on bright+dim:", t4_params, "objective", round(best4[0], 3))

    setups = {
        "T1_none": ("none", None, None),
        "T2_mindar_default": ("fixed", {"f0": 1.0, "beta": 1.0}, None),
        "T3_fixed_tuned": ("fixed", t3_params, None),
        "T4_quality_aware": ("quality", t4_params, sigma_fn),
    }
    results = {
        "simulation": {
            "fps": FS, "duration_s": T_STILL + T_MOTION, "still_s": T_STILL, "motion_s": T_MOTION,
            "motion_hz": F_MOTION, "amplitude_px": AMPLITUDE * SCREEN_W, "screen_width_px": SCREEN_W,
            "luma_bright": L_REF, "luma_dim": L_DIM, "sigma_px_bright": sigma_px(L_REF),
            "sigma_px_dim": sigma_px(L_DIM), "objective": "jitter_px + 0.015 * lag_ms",
            "calibration": {"c0": c0, "c1": c1, "table": sigma_table},
            "t3_params": t3_params, "t4_params": t4_params,
            "calibration_seeds": {"bright": cal_bright, "dim": cal_dim},
            "test_seeds": {"bright": test_bright, "dim": test_dim},
        },
        "setups": {},
    }
    for name, (kind, params, sfn) in setups.items():
        bright = evaluate(kind, test_bright, L_REF, params, sfn)
        dim = evaluate(kind, test_dim, L_DIM, params, sfn)
        fps = bench_throughput(kind, params, sfn) if kind != "none" else float("inf")
        results["setups"][name] = {"params": params, "bright": bright, "dim": dim, "throughput_fps_py": fps}
        print(f"{name:18s} bright jitter={bright['jitter_rms_px_mean']:.2f}px lag={bright['phase_lag_ms_mean']:.1f}ms | "
              f"dim jitter={dim['jitter_rms_px_mean']:.2f}px lag={dim['phase_lag_ms_mean']:.1f}ms | py_fps={fps:.0f}")

    # ---- example traces for figure / Colab ----
    ex = {}
    for cond, luma, seed in [("bright", L_REF, 301), ("dim", L_DIM, 401)]:
        t, true, noisy = simulate_session(seed, luma)
        out3 = run_filter("fixed", t, noisy, luma, t3_params)
        out4 = run_filter("quality", t, noisy, luma, t4_params, sigma_fn)
        ex[cond] = {"t": t, "true": true, "noisy": noisy, "t3": out3, "t4": out4}
        np.savez_compressed(ART / f"tracking_example_{cond}.npz", **ex[cond])
    # save a compact demo file with both conditions
    np.savez_compressed(
        ART / "tracking_demo.npz",
        t=ex["bright"]["t"],
        bright_true=ex["bright"]["true"], bright_noisy=ex["bright"]["noisy"],
        bright_t3=ex["bright"]["t3"], bright_t4=ex["bright"]["t4"],
        dim_true=ex["dim"]["true"], dim_noisy=ex["dim"]["noisy"],
        dim_t3=ex["dim"]["t3"], dim_t4=ex["dim"]["t4"],
        params_t3=np.asarray([t3_params["f0"], t3_params["beta"]]),
        params_t4=np.asarray([t4_params["f0"], t4_params["beta"], t4_params["kappa"], t4_params["k"]]),
        sigma_coefs=np.asarray([c0, c1]),
    )
    save_json(RES / "tracking_sim.json", results)

    # ---- figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # timeseries: still (left) and motion (right) for dim light, x axis only
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    d = ex["dim"]
    for ax, (lo, hi, title) in zip(axes, [(0, 6.0, "dim: still (jitter)"), (6.0, 12.0, "dim: 0.5 Hz motion (lag)")]):
        m = (d["t"] >= lo) & (d["t"] <= hi)
        ax.plot(d["t"][m], (d["noisy"][m, 0] - 0.5) * SCREEN_W, color="#9aa0a6", lw=0.7, label="raw (T1)")
        ax.plot(d["t"][m], (d["t3"][m, 0] - 0.5) * SCREEN_W, color="#1a73e8", lw=1.2, label="fixed One Euro (T3)")
        ax.plot(d["t"][m], (d["t4"][m, 0] - 0.5) * SCREEN_W, color="#d93025", lw=1.4, label="quality-aware (T4)")
        ax.plot(d["t"][m], (d["true"][m, 0] - 0.5) * SCREEN_W, color="black", lw=0.8, ls="--", label="true")
        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("horizontal error from centre (px)")
    axes[0].legend(fontsize=6.5, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "tracking_timeseries.png", dpi=220)
    plt.close(fig)

    # trade-off scatter: jitter vs lag for bright and dim
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    colors = {"T1_none": "#9aa0a6", "T2_mindar_default": "#f9ab00", "T3_fixed_tuned": "#1a73e8", "T4_quality_aware": "#d93025"}
    labels = {"T1_none": "T1 none", "T2_mindar_default": "T2 MindAR-style", "T3_fixed_tuned": "T3 fixed tuned", "T4_quality_aware": "T4 quality-aware"}
    for name, r in results["setups"].items():
        ax.scatter(r["bright"]["phase_lag_ms_mean"], r["bright"]["jitter_rms_px_mean"], color=colors[name], marker="o", s=38, label=labels[name] + " (bright)")
        ax.scatter(r["dim"]["phase_lag_ms_mean"], r["dim"]["jitter_rms_px_mean"], color=colors[name], marker="s", s=38, facecolors="none", linewidths=1.3, label=labels[name] + " (dim)")
    ax.set_xlabel("phase lag (ms)")
    ax.set_ylabel("jitter RMS (px)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=5.5, frameon=False, ncol=1, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "tracking_tradeoff.png", dpi=220)
    plt.close(fig)
    print("saved figures")


if __name__ == "__main__":
    main()
