"""Calibrate phantom_b difficulty so a general smooth-basis oracle lands in the
16%–24% fair headroom sweet spot on all 5 binding axes, while strong baselines fail."""
from __future__ import annotations

import sys
sys.path.insert(0, "/tests")
sys.path.insert(0, "/sol")

import numpy as np
import torch
import estimator
from phantom_b import CohortSpec, generate_cohort, COHORT_SPECS
from verify_b import _decode_and_score, CEILINGS_MEAN, CEILINGS_SINGLE, METRIC_KEYS


def estimate_general(eeg, maps):
    """Same estimator.py pipeline with general smooth basis [1, tau, tau^2-1/3, sin(pi*tau)]
    and scale-invariant regularization."""
    n, w, m, _ = eeg.shape
    a = maps.astype(float)[:, None]
    spec = np.fft.rfft(eeg, axis=-1) * (np.sqrt(2) / 200)
    band = spec[..., estimator.BANDS]
    y = np.stack([band.real, band.imag], axis=-1).reshape(n, w, m, 20).astype(float)
    hf = np.mean(abs(spec[..., 55:95]) ** 2, -1) * 10000
    floor = np.median(hf, (1, 2), keepdims=True)
    good = (hf > floor * 0.05) & (hf < floor * 3.8)
    variance = floor / 20000
    gram = y @ y.swapaxes(-1, -2)
    tau = np.linspace(-1.0, 1.0, w)
    basis = np.stack([np.ones(w), tau, tau ** 2 - 1.0 / 3.0, np.sin(np.pi * tau)], 1)
    K = basis.shape[1]
    weights = good.astype(float)
    for _ in range(4):
        wa = weights[..., None] * a
        inv = np.linalg.solve(a.swapaxes(-1, -2) @ wa + 1e-6 * np.eye(5), wa.swapaxes(-1, -2))
        p = weights[..., None] * (np.eye(m) - a @ inv)
        h = gram * p - (20 * variance[..., None]) * np.eye(m) * p
        system = np.einsum("wkl,nwij->nkilj", basis[:, :, None] * basis[:, None, :], h, optimize=True).reshape(n, K * m, K * m)
        tr = np.maximum(np.trace(system, axis1=1, axis2=2) / (K * m), 1.0)
        reg_base = np.repeat([1e-5, 2e-4, 5e-4, 5e-4], m)
        b = np.zeros(K * m)
        b[:m] = 1.0
        sys_r = system + tr[:, None, None] * (np.diag(reg_base)[None] + np.outer(b, b)[None] * 1.0)
        rhs = (tr[:, None] * b[None, :] * m)[..., None]
        q = np.linalg.solve(sys_r, rhs).reshape(n, K, m)
        scale = np.clip(basis @ q, 0.25, 3.0)
        scale /= np.exp(np.log(scale).mean(2, keepdims=True))
        residual = p @ (y * scale[..., None])
        err = np.mean(residual ** 2, -1)
        weights = good / (scale ** 2 + 0.2 + err / (8 * variance))
    filt = inv * scale[..., None, :]
    x = filt @ y
    power = np.sum(x[:, :, :3].reshape(n, w, 3, 2, 10) ** 2, -1)
    noise = 10 * variance * np.sum(filt[:, :, :3] ** 2, -1)
    power = power.transpose(0, 1, 3, 2).reshape(n, w, 6)
    noise = np.tile(noise, (1, 1, 2))
    z = 0.5 * np.log(np.maximum(power - noise, 0.25) / estimator.REF ** 2)
    var = np.clip(0.0004 + noise / (10 * np.maximum(power - noise, 0.5)), 0.0002, 0.6)
    return z, var


def eval_specs(specs, label):
    cohorts = [generate_cohort(s) for s in specs]
    for mode in ["general_oracle", "role_a_oracle"]:
        orig = estimator.estimate
        if mode == "general_oracle":
            estimator.estimate = estimate_general
        ms = []
        for c in cohorts:
            g, p, lp = estimator.prepare(c["query_eeg"], c["query_maps"], c["cal"])
            ok, msg, met = _decode_and_score(g, p, lp, c["query_C"], c["query_S"])
            ms.append((c["spec"].name, met))
        estimator.estimate = orig
        print(f"\n=== {label} :: {mode} ===", flush=True)
        for k in METRIC_KEYS:
            vals = [m[k] for _, m in ms]
            mn, mx = float(np.mean(vals)), float(np.max(vals))
            wn = ms[int(np.argmax(vals))][0]
            print(f"  {k:15s}: mean={mn:.5f} (ceil {CEILINGS_MEAN[k]:.4f}, hr={(1-mn/CEILINGS_MEAN[k])*100:+.1f}%) | "
                  f"max={mx:.5f} ({wn}, ceil {CEILINGS_SINGLE[k]:.4f}, hr={(1-mx/CEILINGS_SINGLE[k])*100:+.1f}%)", flush=True)


# Stronger realistic noise & overlap specs aiming for ~18-24% headroom on general_oracle
TUNED_SPECS = [
    CohortSpec(0, "nominal_a", "nominal_multisession", 70101,
               0.54, 0.60, 0.00, -0.05, 0.36, 0.50, 0.96, 0.55, False,
               0.26, 0.16, 11.0, 11.0, 0.18, 1.85, 0.06, 0.08),
    CohortSpec(1, "nominal_b", "nominal_multisession", 70102,
               0.56, 0.62, 0.00, -0.08, 0.38, 0.52, 0.98, 0.60, False,
               0.28, 0.18, 12.5, 12.0, 0.20, 1.95, 0.07, 0.10),
    CohortSpec(2, "gain_drift_a", "severe_gain_drift", 70201,
               0.55, 0.61, 0.00, -0.06, 0.36, 0.52, 0.98, 0.55, False,
               0.38, 0.26, 12.5, 12.5, 0.18, 1.85, 0.07, 0.10),
    CohortSpec(3, "gain_drift_b", "severe_gain_drift", 70202,
               0.57, 0.63, 0.00, -0.10, 0.38, 0.54, 1.02, 0.65, False,
               0.42, 0.30, 14.0, 14.0, 0.22, 1.90, 0.07, 0.10),
    CohortSpec(4, "heavy_interf_a", "overlapping_interference", 70301,
               0.60, 0.66, 0.00, -0.05, 0.36, 0.52, 0.98, 0.55, False,
               0.27, 0.18, 22.0, 20.0, 0.30, 1.70, 0.06, 0.08),
    CohortSpec(5, "heavy_interf_b", "overlapping_interference", 70302,
               0.62, 0.68, 0.00, -0.08, 0.37, 0.54, 1.02, 0.60, False,
               0.29, 0.20, 26.0, 24.0, 0.35, 1.75, 0.06, 0.08),
    CohortSpec(6, "contact_faults_a", "contact_faults_steps", 70401,
               0.55, 0.61, 0.00, -0.04, 0.36, 0.52, 0.98, 0.55, False,
               0.27, 0.18, 12.5, 13.0, 0.20, 1.80, 0.12, 0.26),
    CohortSpec(7, "contact_faults_b", "contact_faults_steps", 70402,
               0.56, 0.62, 0.00, -0.06, 0.37, 0.54, 1.00, 0.60, False,
               0.29, 0.20, 14.0, 14.5, 0.22, 1.85, 0.14, 0.30),
    CohortSpec(8, "low_snr_a", "low_snr_deep_suppression", 70501,
               0.54, 0.60, 0.00, -0.18, 0.36, 0.58, 1.06, 0.50, False,
               0.25, 0.16, 12.0, 12.0, 0.18, 2.05, 0.07, 0.09),
    CohortSpec(9, "low_snr_b", "low_snr_deep_suppression", 70502,
               0.55, 0.61, 0.00, -0.20, 0.38, 0.60, 1.10, 0.55, False,
               0.26, 0.17, 13.0, 13.0, 0.20, 2.15, 0.07, 0.10),
    CohortSpec(10, "combined_rapid_a", "rapid_dipolar_combined", 70601,
               0.56, 0.62, 0.18, -0.08, 0.37, 0.55, 1.04, 0.72, True,
               0.31, 0.22, 16.0, 16.0, 0.25, 1.85, 0.09, 0.18),
    CohortSpec(11, "combined_rapid_b", "rapid_dipolar_combined", 70602,
               0.58, 0.64, 0.22, -0.10, 0.38, 0.56, 1.06, 0.76, True,
               0.33, 0.24, 18.0, 18.0, 0.28, 1.90, 0.10, 0.20),
]

eval_specs(TUNED_SPECS, "TUNED_18_24")
