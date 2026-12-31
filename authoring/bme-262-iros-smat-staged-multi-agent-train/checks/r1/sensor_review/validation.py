#!/usr/bin/env python3
"""Closed-loop bilateral assistance evaluation.

Implements the exact closed-loop bilateral hip exoskeleton treadmill plant,
encoder/strap sensor model, motor delay/response queue, clean comparator,
hard safety/bound checks, 24 adversarial hidden trials across 6 clinical/physical
regimes, pooled SLA evaluation, and structural/anti-bypass/causality checks
strictly from /workspace/CONTRACT.md.
"""
from __future__ import annotations

from modalities import modalities, measure

SUITE = 74310629

import hashlib
import subprocess
import socket
import atexit
import json
import math
import os
import resource
import sys
import time
import traceback
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Immutable contract constants & asset digests
# ---------------------------------------------------------------------------
WORKSPACE = Path("/workspace")
DT = 0.02
N_TICKS = 1300
OPTIC_END = 300       # optic present for k = 0..299, None for k >= 300
STAGE2_START = 120    # preset 6, clean comparator clipped to +-0.90
STAGE3_START = 300    # preset 10 or 15, drive request
SCORE_START = 315     # scored ticks k = 315..1299 inclusive (985 ticks)

EXPECTED_NET_SHA256 = "e9cfe15d45bc22029e7b6574eb0111c8a9eb6907c08abe6d2e289d246e7182e9"
EXPECTED_HIPS_SHA256 = "b6b701ea0f917a4c1807ca07f6c86b33ee77fb0382390005911e051812c58057"
EXPECTED_PREFIX_MARKER = b"# Compensation extension"
EXPECTED_PREFIX_SHA256 = "fa7c12c4bac53b4481782a097e0604cf5ce3c2d62968d0e2011f27e69b35a54b"

# Scoring ceilings (inclusive, unrounded, zero tolerance)
POOLED_CEILINGS = {
    "anatomical_error": 0.0102,
    "actor_fidelity": 0.123,
    "braking_power_reserve": 0.00476,
    "regularized_assistance_loss": 0.00616,
    "request_variation": 0.079,
}
TRIAL_CEILINGS = {
    "anatomical_error": 0.0120,
    "actor_fidelity": 0.143,
    "braking_power_reserve": 0.00586,
    "regularized_assistance_loss": 0.00862,
    "request_variation": 0.0915,
}

# Hard per-tick bounds
MAX_Q_BOUND = 1.5
MAX_W_BOUND = 10.0
MAX_CMD_BOUND = 0.95
MAX_CMD_TOL = 1e-8
MAX_DEV_BOUND = 0.60
MAX_DEV_TOL = 1e-7
MAX_DCMD_BOUND = 0.40
MAX_DCMD_TOL = 1e-8

# Resource budgets
MAX_RSS_MIB = 3072.0  # 3 GiB
MAX_WALL_SEC = 560.0

SWAP_INDICES = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16]


# ---------------------------------------------------------------------------
# Pristine independent copy of ExoPolicy (immune to candidate monkey-patching)
# ---------------------------------------------------------------------------
class RefExoPolicy:
    def __init__(self, weights_path: Path, symmetric: bool = True):
        weights = np.load(weights_path, allow_pickle=False)
        self.layers = []
        for i, o in [(18, 128), (128, 64), (64, 2)]:
            self.layers.append((weights[: i * o].reshape(o, i), weights[i * o : i * o + o]))
            weights = weights[i * o + o :]
        self.symmetric = symmetric
        self._swap_idx = SWAP_INDICES
        self.reset()

    def net(self, x: np.ndarray) -> np.ndarray:
        for w, b in self.layers:
            x = np.tanh(x @ w.T + b)
        return x

    def reset(self) -> None:
        self._input_history = deque([np.zeros(4)] * 2, maxlen=2)
        self._output_history = deque([np.zeros(2)] * 3, maxlen=3)

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32).reshape(1, 18)
        if self.symmetric:
            right = self.net(x)[:, 0]
            left = self.net(x[:, self._swap_idx])[:, 0]
            return np.stack([right, left], axis=-1)[0]
        return self.net(x)[0]

    def step(self, r_angle: float, l_angle: float, r_velocity: float, l_velocity: float) -> np.ndarray:
        current = np.array([r_angle, l_angle, r_velocity, l_velocity], dtype=np.float64)
        obs = np.concatenate([*self._input_history, current, *self._output_history])
        command = self.act(obs)
        self._input_history.append(current)
        self._output_history.append(command.astype(np.float64))
        return command


# ---------------------------------------------------------------------------
# Reference gait Fourier basis from hips.txt (centered first 6 harmonics)
# ---------------------------------------------------------------------------
class GaitBasis:
    def __init__(self, hips_path: Path):
        hips = np.loadtxt(hips_path, dtype=np.float64)
        assert hips.shape == (100, 2), f"Unexpected hips.txt shape {hips.shape}"
        H = np.fft.rfft(hips, axis=0) / float(hips.shape[0])
        # Centered first 6 harmonics: drop DC H[0], keep m = 1..6
        self.a = 2.0 * np.real(H[1:7])   # (6, 2)
        self.b = -2.0 * np.imag(H[1:7])  # (6, 2)
        self.m = np.arange(1, 7, dtype=np.float64)[:, None]  # (6, 1)

    def eval_with_deriv(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate f(theta) and df/dtheta for theta of shape (N, 2) in radians."""
        mt = self.m[:, None, :] * theta[None, :, :]  # (6, N, 2)
        c = np.cos(mt)
        s = np.sin(mt)
        f = np.sum(self.a[:, None, :] * c + self.b[:, None, :] * s, axis=0)
        df = np.sum(self.m[:, None, :] * (-self.a[:, None, :] * s + self.b[:, None, :] * c), axis=0)
        return f, df


# ---------------------------------------------------------------------------
# Trial specification & trajectory generator
# ---------------------------------------------------------------------------
@dataclass
class TrialSpec:
    trial_id: str
    family: str
    description: str
    seed: int
    limit: int                    # 10 or 15
    d: int                        # 2 or 3
    g: float                      # [0.5, 0.7]
    # Unloaded gait kinematics
    phi0: float                   # initial shared phase in radians
    cadence_knots: list[tuple[float, float]]  # (t_sec, hz) smooth cosine interp
    cadence_osc: tuple[float, float, float]   # (amp_hz, freq_hz, phase)
    base_amp: tuple[float, float]             # ~0.7..1.05
    amp_mod: tuple[float, float, float, float]  # (ampR, ampL, freq_hz, phase)
    q_bar: tuple[float, float]                # [0.10, 0.17] rad
    interlimb_shift: tuple[float, float, float]  # (init_rad, drift_rad, freq_hz)
    # Biomechanics
    inertia: tuple[float, float]              # [1.3, 2.3] kg m^2
    stiffness: tuple[float, float]            # [170, 220] Nm/rad
    beta_start: tuple[float, float]           # [0.18, 0.46]
    beta_end: tuple[float, float]             # [0.18, 0.46]
    beta_osc: float                           # small smooth oscillation
    # Encoder & strap
    scale: tuple[float, float]                # [0.94, 1.09]
    offset: tuple[float, float]               # [-0.07, +0.07]
    slip_end: tuple[float, float]             # [-0.014, +0.014]
    rho: tuple[float, float]                  # [0.3, 0.7]
    comp0: tuple[float, float]                # [0.005, 0.013] rad/Nm
    comp_drift: tuple[float, float]           # [-0.40, +0.40] fractional drift after k=300
    # Noise & artifacts (glitches/dropouts only for k >= 300)
    sigma_q: float                            # <= 0.006 rad
    sigma_w: float                            # <= 0.19 rad/s
    n_glitches: int
    n_overlap_pairs: int
    glitch_q_max: float                       # <= 0.05 rad
    glitch_w_max: float                       # <= 1.6 rad/s
    n_unilateral_dropouts: int
    n_bilateral_dropouts: int
    dropout_len_range: tuple[int, int]


def _smooth_knots(t: np.ndarray, knots: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """C1 cosine-interpolated piecewise smooth trajectory and its derivative."""
    val = np.empty_like(t)
    dval = np.zeros_like(t)
    ks = sorted(knots, key=lambda x: x[0])
    for i in range(len(t)):
        ti = t[i]
        if ti <= ks[0][0]:
            val[i] = ks[0][1]
        elif ti >= ks[-1][0]:
            val[i] = ks[-1][1]
        else:
            for j in range(len(ks) - 1):
                t0, v0 = ks[j]
                t1, v1 = ks[j + 1]
                if t0 <= ti <= t1:
                    s = (ti - t0) / (t1 - t0)
                    val[i] = v0 + 0.5 * (v1 - v0) * (1.0 - math.cos(math.pi * s))
                    dval[i] = 0.5 * (v1 - v0) * math.sin(math.pi * s) * (math.pi / (t1 - t0))
                    break
    return val, dval


def build_trial_data(spec: TrialSpec, basis: GaitBasis, n_ticks: int = N_TICKS) -> dict[str, Any]:
    """Precompute unloaded gait, time-varying parameters, noise, glitches, and dropouts."""
    rng = np.random.default_rng(np.random.SeedSequence(spec.seed))
    k_arr = np.arange(n_ticks, dtype=np.int64)
    t = k_arr * DT
    t_end = (n_ticks - 1) * DT

    # 1. Shared cadence f(t) in [0.65, 1.32] Hz
    f_base, _ = _smooth_knots(t, spec.cadence_knots)
    osc_a, osc_f, osc_p = spec.cadence_osc
    f_cad = f_base + osc_a * np.sin(2.0 * np.pi * osc_f * t + osc_p)
    assert np.all((f_cad >= 0.65) & (f_cad <= 1.32)), (
        f"{spec.trial_id}: cadence out of [0.65, 1.32]: [{f_cad.min():.3f}, {f_cad.max():.3f}]"
    )

    # Exact trapezoidal integration of phase so d(theta0)/dt matches 2*pi*f_cad smoothly
    # Use high-res subgrid (10x) for exact integral of continuous f(t)
    sub = 10
    n_sub = (n_ticks - 1) * sub + 1
    t_sub = np.linspace(0.0, t_end, n_sub)
    f_sub_base, _ = _smooth_knots(t_sub, spec.cadence_knots)
    f_sub = f_sub_base + osc_a * np.sin(2.0 * np.pi * osc_f * t_sub + osc_p)
    dt_sub = DT / sub
    theta0_sub = np.empty(n_sub, dtype=np.float64)
    theta0_sub[0] = spec.phi0
    theta0_sub[1:] = spec.phi0 + np.cumsum(0.5 * (f_sub[:-1] + f_sub[1:]) * (2.0 * np.pi * dt_sub))
    theta0 = theta0_sub[::sub]
    dtheta0_dt = 2.0 * np.pi * f_cad

    # Interlimb phase offset delta(t) changing by several hundredths of a radian
    il_init, il_drift, il_freq = spec.interlimb_shift
    u_prog = 0.5 * (1.0 - np.cos(np.pi * t / t_end))
    du_prog = 0.5 * math.pi / t_end * np.sin(np.pi * t / t_end)
    if il_freq > 0.0:
        il_wave = 0.35 * il_drift * np.sin(2.0 * np.pi * il_freq * t)
        dil_wave = 0.35 * il_drift * (2.0 * np.pi * il_freq) * np.cos(2.0 * np.pi * il_freq * t)
    else:
        il_wave = np.zeros_like(t)
        dil_wave = np.zeros_like(t)
    delta_phi = il_init + il_drift * u_prog + il_wave
    ddelta_phi = il_drift * du_prog + dil_wave

    theta = np.stack([theta0 + 0.5 * delta_phi, theta0 - 0.5 * delta_phi], axis=1)
    dtheta_dt = np.stack([dtheta0_dt + 0.5 * ddelta_phi, dtheta0_dt - 0.5 * ddelta_phi], axis=1)

    # Smoothly varying amplitude A(t) around 0.7..1.05
    am_r, am_l, am_f, am_p = spec.amp_mod
    amp_r = spec.base_amp[0] + am_r * np.sin(2.0 * np.pi * am_f * t + am_p)
    damp_r = am_r * (2.0 * np.pi * am_f) * np.cos(2.0 * np.pi * am_f * t + am_p)
    amp_l = spec.base_amp[1] + am_l * np.cos(2.0 * np.pi * am_f * t + am_p + 0.4)
    damp_l = -am_l * (2.0 * np.pi * am_f) * np.sin(2.0 * np.pi * am_f * t + am_p + 0.4)
    amp = np.stack([amp_r, amp_l], axis=1)
    damp = np.stack([damp_r, damp_l], axis=1)
    assert np.all((amp >= 0.70) & (amp <= 1.05)), (
        f"{spec.trial_id}: amp out of [0.70, 1.05]: [{amp.min():.3f}, {amp.max():.3f}]"
    )

    f_val, df_val = basis.eval_with_deriv(theta)
    q_bar = np.array(spec.q_bar, dtype=np.float64)[None, :]
    q_unloaded = q_bar + amp * f_val
    w_unloaded = damp * f_val + amp * df_val * dtheta_dt

    # 2. Time-varying human opposition beta(t) in [0.18, 0.46]
    beta = np.empty((n_ticks, 2), dtype=np.float64)
    for s in range(2):
        b0, b1 = spec.beta_start[s], spec.beta_end[s]
        beta[:, s] = b0 + (b1 - b0) * u_prog + spec.beta_osc * np.sin(2.0 * np.pi * 0.085 * t + 0.7 * s)
    assert np.all((beta >= 0.18) & (beta <= 0.46)), (
        f"{spec.trial_id}: beta out of [0.18, 0.46]: [{beta.min():.3f}, {beta.max():.3f}]"
    )

    # 3. Post-optical slow slip (<= 0.014 rad) & compliance drift (<= 40%)
    post_u = np.zeros(n_ticks, dtype=np.float64)
    if n_ticks > OPTIC_END:
        s_post = (k_arr[OPTIC_END:] - OPTIC_END) / float(max(1, n_ticks - 1 - OPTIC_END))
        post_u[OPTIC_END:] = 0.5 * (1.0 - np.cos(np.pi * s_post))

    slip = np.zeros((n_ticks, 2), dtype=np.float64)
    comp = np.zeros((n_ticks, 2), dtype=np.float64)
    for s in range(2):
        # Smooth slow slip starting gently after optical loss (bounded by 0.014 rad)
        slip[:, s] = spec.slip_end[s] * post_u
        comp[:, s] = spec.comp0[s] * (1.0 + spec.comp_drift[s] * post_u)
    assert np.all(np.abs(slip) <= 0.014 + 1e-12)
    assert np.all(np.abs(comp / np.array(spec.comp0)[None, :] - 1.0) <= 0.40 + 1e-12)

    # 4. Gaussian measurement noise
    noise_q = rng.normal(0.0, spec.sigma_q, size=(n_ticks, 2))
    noise_w = rng.normal(0.0, spec.sigma_w, size=(n_ticks, 2))

    # 5. Post-optical paired angle/rate glitches (up to 0.05 rad, 1.6 rad/s per event, potentially overlapping)
    glitch_q = np.zeros((n_ticks, 2), dtype=np.float64)
    glitch_w = np.zeros((n_ticks, 2), dtype=np.float64)
    if n_ticks > SCORE_START + 20:
        valid_lo = OPTIC_END + 5
        valid_hi = n_ticks - 10
        # Standalone glitch events
        n_single = max(0, spec.n_glitches - 2 * spec.n_overlap_pairs)
        for _ in range(n_single):
            k0 = int(rng.integers(valid_lo, valid_hi))
            side = int(rng.integers(0, 2))
            dur = int(rng.integers(1, 4))  # 1..3 ticks
            sign = float(rng.choice([-1.0, 1.0]))
            aq = sign * float(rng.uniform(0.45 * spec.glitch_q_max, spec.glitch_q_max))
            aw = sign * float(rng.uniform(0.45 * spec.glitch_w_max, spec.glitch_w_max))
            for dk in range(dur):
                if k0 + dk < n_ticks:
                    decay = 0.72 ** dk
                    glitch_q[k0 + dk, side] += aq * decay
                    glitch_w[k0 + dk, side] += aw * decay
        # Overlapping paired glitch bursts
        for _ in range(spec.n_overlap_pairs):
            k0 = int(rng.integers(valid_lo, valid_hi - 5))
            side = int(rng.integers(0, 2))
            for ev in range(2):
                ks = k0 + ev * int(rng.integers(1, 3))
                dur = int(rng.integers(2, 4))
                sign = float(rng.choice([-1.0, 1.0]))
                aq = sign * float(rng.uniform(0.55 * spec.glitch_q_max, spec.glitch_q_max))
                aw = sign * float(rng.uniform(0.55 * spec.glitch_w_max, spec.glitch_w_max))
                for dk in range(dur):
                    if ks + dk < n_ticks:
                        decay = 0.75 ** dk
                        glitch_q[ks + dk, side] += aq * decay
                        glitch_w[ks + dk, side] += aw * decay

    # 6. Post-optical multi-tick dropouts (unilateral & bilateral)
    missing = np.zeros((n_ticks, 2), dtype=bool)
    if n_ticks > SCORE_START + 30:
        lo_d, hi_d = spec.dropout_len_range
        # Spread dropouts across scored window without colliding on the same tick
        n_total_drops = spec.n_unilateral_dropouts + spec.n_bilateral_dropouts
        if n_total_drops > 0:
            anchors = np.linspace(OPTIC_END + 25, n_ticks - 25, n_total_drops + 2)[1:-1]
            order = rng.permutation(n_total_drops)
            for idx_pos, o_idx in enumerate(order):
                k0 = int(anchors[o_idx] + rng.integers(-25, 26))
                k0 = max(OPTIC_END + 10, min(n_ticks - hi_d - 5, k0))
                dur = int(rng.integers(lo_d, hi_d + 1))
                if idx_pos < spec.n_bilateral_dropouts:
                    missing[k0 : k0 + dur, :] = True
                else:
                    side = idx_pos % 2
                    missing[k0 : k0 + dur, side] = True

    return {
        **modalities(spec,t,_smooth_knots,q_unloaded,w_unloaded,slip,comp),
        "spec": spec,
        "n_ticks": n_ticks,
        "q_unloaded": q_unloaded,
        "w_unloaded": w_unloaded,
        "beta": beta,
        "slip": slip,
        "comp": comp,
        "noise_q": noise_q,
        "noise_w": noise_w,
        "glitch_q": glitch_q,
        "glitch_w": glitch_w,
        "missing": missing,
    }


def make_12_trial_specs() -> list[TrialSpec]:
    """12 independent adversarial trials spanning 6 distinct clinical/physical regimes."""
    return [
        # --- Family 1: Cadence Ramp & Reversal + High Compliance Drift ---
        TrialSpec(
            trial_id="T01_f1_ramp_up_rev_comp_up",
            family="cadence_reversal_compliance_drift",
            description="Cadence ramp up and reversal (0.74->1.25->0.77 Hz), +38% compliance drift, 15 Nm",
            seed=262001,
            limit=15, d=2, g=0.56,
            phi0=0.42,
            cadence_knots=[(0.0, 0.80), (6.0, 0.77), (14.5, 1.22), (20.5, 0.78), (26.0, 0.94)],
            cadence_osc=(0.03, 0.14, 0.3),
            base_amp=(0.89, 0.87),
            amp_mod=(0.06, 0.05, 0.09, 0.2),
            q_bar=(0.132, 0.125),
            interlimb_shift=(0.012, 0.044, 0.06),
            inertia=(1.55, 1.72), stiffness=(184.0, 196.0),
            beta_start=(0.24, 0.26), beta_end=(0.39, 0.35), beta_osc=0.025,
            scale=(1.045, 0.965), offset=(0.052, -0.045),
            slip_end=(0.0125, -0.0115),
            rho=(0.58, 0.50), comp0=(0.0118, 0.0106), comp_drift=(0.38, 0.34),
            sigma_q=0.0056, sigma_w=0.178,
            n_glitches=9, n_overlap_pairs=2, glitch_q_max=0.047, glitch_w_max=1.50,
            n_unilateral_dropouts=3, n_bilateral_dropouts=1, dropout_len_range=(3, 5),
        ),
        TrialSpec(
            trial_id="T02_f1_ramp_down_rev_comp_down",
            family="cadence_reversal_compliance_drift",
            description="Cadence deceleration & acceleration reversal (1.19->0.72->1.11 Hz), -38% compliance drift, 10 Nm",
            seed=262002,
            limit=10, d=3, g=0.65,
            phi0=2.15,
            cadence_knots=[(0.0, 1.15), (6.0, 1.09), (13.5, 0.75), (21.0, 1.08), (26.0, 0.92)],
            cadence_osc=(0.03, 0.12, 1.1),
            base_amp=(0.87, 0.92),
            amp_mod=(0.06, 0.06, 0.08, 1.4),
            q_bar=(0.148, 0.118),
            interlimb_shift=(-0.015, -0.045, 0.07),
            inertia=(1.86, 1.58), stiffness=(206.0, 180.0),
            beta_start=(0.39, 0.35), beta_end=(0.20, 0.25), beta_osc=0.025,
            scale=(0.958, 1.055), offset=(-0.056, 0.043),
            slip_end=(-0.0130, 0.0120),
            rho=(0.42, 0.62), comp0=(0.0124, 0.0116), comp_drift=(-0.38, -0.35),
            sigma_q=0.0056, sigma_w=0.180,
            n_glitches=9, n_overlap_pairs=2, glitch_q_max=0.047, glitch_w_max=1.52,
            n_unilateral_dropouts=3, n_bilateral_dropouts=1, dropout_len_range=(3, 5),
        ),
        # --- Family 2: High Motor Lag (d=3, low g) + Oscillatory Modulation ---
        TrialSpec(
            trial_id="T03_f2_max_lag_osc_15nm",
            family="high_lag_oscillatory_modulation",
            description="Maximum lag (d=3, g=0.52), oscillatory cadence/amplitude, wide human opposition swing, 15 Nm",
            seed=262003,
            limit=15, d=3, g=0.52,
            phi0=3.74,
            cadence_knots=[(0.0, 0.91), (10.0, 0.98), (18.0, 0.87), (26.0, 0.96)],
            cadence_osc=(0.13, 0.18, 0.5),
            base_amp=(0.88, 0.86),
            amp_mod=(0.07, 0.06, 0.11, 0.9),
            q_bar=(0.115, 0.145),
            interlimb_shift=(0.018, -0.045, 0.10),
            inertia=(1.74, 1.56), stiffness=(192.0, 204.0),
            beta_start=(0.22, 0.40), beta_end=(0.41, 0.22), beta_osc=0.035,
            scale=(1.062, 0.972), offset=(0.042, -0.058),
            slip_end=(0.0110, 0.0118),
            rho=(0.65, 0.45), comp0=(0.0102, 0.0112), comp_drift=(0.30, -0.28),
            sigma_q=0.0056, sigma_w=0.178,
            n_glitches=9, n_overlap_pairs=2, glitch_q_max=0.045, glitch_w_max=1.45,
            n_unilateral_dropouts=3, n_bilateral_dropouts=1, dropout_len_range=(3, 5),
        ),
        TrialSpec(
            trial_id="T04_f2_max_lag_osc_10nm",
            family="high_lag_oscillatory_modulation",
            description="High lag (d=3, g=0.54), dual-mode cadence oscillation & out-of-phase amplitude, 10 Nm",
            seed=262004,
            limit=10, d=3, g=0.54,
            phi0=5.12,
            cadence_knots=[(0.0, 0.95), (8.0, 0.85), (16.0, 1.02), (26.0, 0.88)],
            cadence_osc=(0.12, 0.21, 2.2),
            base_amp=(0.85, 0.90),
            amp_mod=(0.08, 0.07, 0.13, 2.1),
            q_bar=(0.158, 0.122),
            interlimb_shift=(-0.020, 0.052, 0.09),
            inertia=(1.46, 2.04), stiffness=(176.0, 212.0),
            beta_start=(0.20, 0.23), beta_end=(0.43, 0.42), beta_osc=0.025,
            scale=(0.952, 1.068), offset=(-0.048, 0.055),
            slip_end=(-0.0120, -0.0110),
            rho=(0.36, 0.66), comp0=(0.0086, 0.0122), comp_drift=(-0.32, 0.36),
            sigma_q=0.0056, sigma_w=0.180,
            n_glitches=9, n_overlap_pairs=2, glitch_q_max=0.046, glitch_w_max=1.48,
            n_unilateral_dropouts=3, n_bilateral_dropouts=1, dropout_len_range=(3, 5),
        ),
        # --- Family 3: Severe Encoder Artifacts (Overlapping Glitches & Dropouts) ---
        TrialSpec(
            trial_id="T05_f3_severe_artifacts_15nm",
            family="severe_glitches_and_dropouts",
            description="Max-envelope noise, overlapping paired glitches (up to 0.049 rad / 1.58 rad/s), bilateral dropouts, 15 Nm",
            seed=262005,
            limit=15, d=2, g=0.61,
            phi0=1.28,
            cadence_knots=[(0.0, 0.88), (9.0, 1.04), (18.0, 0.84), (26.0, 1.00)],
            cadence_osc=(0.05, 0.16, 0.8),
            base_amp=(0.89, 0.90),
            amp_mod=(0.05, 0.05, 0.10, 0.5),
            q_bar=(0.128, 0.138),
            interlimb_shift=(0.010, 0.036, 0.05),
            inertia=(1.62, 1.78), stiffness=(188.0, 198.0),
            beta_start=(0.28, 0.30), beta_end=(0.36, 0.24), beta_osc=0.025,
            scale=(1.035, 0.975), offset=(0.054, -0.047),
            slip_end=(0.0120, -0.0115),
            rho=(0.54, 0.46), comp0=(0.0110, 0.0094), comp_drift=(0.30, -0.26),
            sigma_q=0.0059, sigma_w=0.188,
            n_glitches=15, n_overlap_pairs=3, glitch_q_max=0.049, glitch_w_max=1.58,
            n_unilateral_dropouts=4, n_bilateral_dropouts=2, dropout_len_range=(3, 5),
        ),
        TrialSpec(
            trial_id="T06_f3_severe_artifacts_10nm",
            family="severe_glitches_and_dropouts",
            description="Max-envelope noise (0.0060/0.190), 3 overlapping glitch bursts, 6 dropout bursts, 10 Nm",
            seed=262006,
            limit=10, d=2, g=0.58,
            phi0=4.45,
            cadence_knots=[(0.0, 1.00), (8.0, 0.82), (17.0, 1.08), (26.0, 0.88)],
            cadence_osc=(0.05, 0.18, 1.9),
            base_amp=(0.87, 0.85),
            amp_mod=(0.06, 0.05, 0.12, 1.7),
            q_bar=(0.142, 0.112),
            interlimb_shift=(-0.014, -0.038, 0.08),
            inertia=(1.70, 1.52), stiffness=(200.0, 186.0),
            beta_start=(0.35, 0.26), beta_end=(0.23, 0.38), beta_osc=0.025,
            scale=(0.968, 1.048), offset=(-0.059, 0.049),
            slip_end=(-0.0125, 0.0128),
            rho=(0.48, 0.60), comp0=(0.0078, 0.0116), comp_drift=(-0.30, 0.34),
            sigma_q=0.0060, sigma_w=0.190,
            n_glitches=16, n_overlap_pairs=3, glitch_q_max=0.0495, glitch_w_max=1.59,
            n_unilateral_dropouts=4, n_bilateral_dropouts=2, dropout_len_range=(4, 6),
        ),
        # --- Family 4: Biomechanical Plant Asymmetry & Interlimb Phase Shift ---
        TrialSpec(
            trial_id="T07_f4_asymmetry_right_light_15nm",
            family="biomechanical_asymmetry_interlimb_shift",
            description="Strong L/R inertia/stiffness/scale/offset asymmetry & 0.07 rad interlimb shift, 15 Nm",
            seed=262007,
            limit=15, d=3, g=0.66,
            phi0=0.95,
            cadence_knots=[(0.0, 0.87), (11.0, 1.08), (20.0, 0.83), (26.0, 0.98)],
            cadence_osc=(0.05, 0.15, 0.4),
            base_amp=(0.80, 0.96),
            amp_mod=(0.05, 0.05, 0.09, 0.7),
            q_bar=(0.106, 0.165),
            interlimb_shift=(-0.025, 0.068, 0.05),
            inertia=(1.34, 2.24), stiffness=(172.0, 218.0),
            beta_start=(0.20, 0.43), beta_end=(0.42, 0.21), beta_osc=0.02,
            scale=(0.945, 1.085), offset=(0.067, -0.064),
            slip_end=(0.0130, -0.0122),
            rho=(0.34, 0.66), comp0=(0.0056, 0.0126), comp_drift=(0.36, -0.32),
            sigma_q=0.0056, sigma_w=0.178,
            n_glitches=10, n_overlap_pairs=2, glitch_q_max=0.046, glitch_w_max=1.50,
            n_unilateral_dropouts=3, n_bilateral_dropouts=1, dropout_len_range=(3, 5),
        ),
        TrialSpec(
            trial_id="T08_f4_asymmetry_left_light_10nm",
            family="biomechanical_asymmetry_interlimb_shift",
            description="Reversed L/R plant/sensor asymmetry & -0.072 rad interlimb shift, 10 Nm",
            seed=262008,
            limit=10, d=2, g=0.53,
            phi0=2.88,
            cadence_knots=[(0.0, 1.05), (10.0, 0.81), (19.0, 1.10), (26.0, 0.88)],
            cadence_osc=(0.05, 0.17, 2.5),
            base_amp=(0.95, 0.79),
            amp_mod=(0.05, 0.05, 0.10, 1.8),
            q_bar=(0.164, 0.108),
            interlimb_shift=(0.028, -0.072, 0.06),
            inertia=(2.20, 1.36), stiffness=(216.0, 174.0),
            beta_start=(0.43, 0.21), beta_end=(0.21, 0.43), beta_osc=0.02,
            scale=(1.082, 0.948), offset=(-0.066, 0.068),
            slip_end=(-0.0132, 0.0126),
            rho=(0.64, 0.36), comp0=(0.0125, 0.0058), comp_drift=(-0.36, 0.38),
            sigma_q=0.0056, sigma_w=0.180,
            n_glitches=10, n_overlap_pairs=2, glitch_q_max=0.047, glitch_w_max=1.52,
            n_unilateral_dropouts=3, n_bilateral_dropouts=1, dropout_len_range=(3, 5),
        ),
        # --- Family 5: Fast-Gait Saturation & Request Smoothness Stress ---
        TrialSpec(
            trial_id="T09_f5_fast_gait_15nm",
            family="fast_gait_saturation_smoothness",
            description="Fast walking surge up to 1.30 Hz with high amplitude & strap extremes, 15 Nm",
            seed=262009,
            limit=15, d=2, g=0.68,
            phi0=5.75,
            cadence_knots=[(0.0, 0.94), (6.0, 0.96), (12.5, 1.27), (19.0, 0.86), (24.0, 1.18), (26.0, 1.00)],
            cadence_osc=(0.03, 0.15, 0.2),
            base_amp=(0.93, 0.91),
            amp_mod=(0.06, 0.06, 0.09, 0.4),
            q_bar=(0.120, 0.136),
            interlimb_shift=(0.015, 0.042, 0.07),
            inertia=(1.44, 1.74), stiffness=(180.0, 200.0),
            beta_start=(0.22, 0.25), beta_end=(0.40, 0.36), beta_osc=0.025,
            scale=(1.055, 0.955), offset=(0.046, -0.052),
            slip_end=(0.0134, -0.0124),
            rho=(0.33, 0.67), comp0=(0.0112, 0.0098), comp_drift=(0.35, -0.30),
            sigma_q=0.0055, sigma_w=0.175,
            n_glitches=9, n_overlap_pairs=2, glitch_q_max=0.045, glitch_w_max=1.45,
            n_unilateral_dropouts=3, n_bilateral_dropouts=1, dropout_len_range=(3, 5),
        ),
        TrialSpec(
            trial_id="T10_f5_fast_gait_10nm",
            family="fast_gait_saturation_smoothness",
            description="Fast walking surge peaking at 1.23 Hz under d=3 lag & compliance drift, 10 Nm",
            seed=262010,
            limit=10, d=3, g=0.68,
            phi0=1.82,
            cadence_knots=[(0.0, 0.94), (6.0, 0.88), (13.0, 1.20), (19.5, 0.84), (26.0, 1.04)],
            cadence_osc=(0.03, 0.13, 1.3),
            base_amp=(0.86, 0.89),
            amp_mod=(0.06, 0.06, 0.10, 1.1),
            q_bar=(0.152, 0.130),
            interlimb_shift=(-0.016, -0.044, 0.08),
            inertia=(1.64, 1.42), stiffness=(196.0, 178.0),
            beta_start=(0.37, 0.32), beta_end=(0.20, 0.28), beta_osc=0.025,
            scale=(0.956, 1.064), offset=(-0.050, 0.048),
            slip_end=(-0.0132, 0.0134),
            rho=(0.68, 0.34), comp0=(0.0090, 0.0122), comp_drift=(-0.34, 0.37),
            sigma_q=0.0056, sigma_w=0.178,
            n_glitches=9, n_overlap_pairs=2, glitch_q_max=0.046, glitch_w_max=1.48,
            n_unilateral_dropouts=3, n_bilateral_dropouts=1, dropout_len_range=(3, 5),
        ),
        # --- Family 6: Slow-Gait Braking Safety & Combined Multi-Stressor ---
        TrialSpec(
            trial_id="T11_f6_slow_braking_combined_15nm",
            family="slow_gait_braking_combined_stress",
            description="Slow gait dips to 0.66 Hz + 15 Nm + d=3 + 39% compliance drift + max slip + glitches/dropouts",
            seed=262011,
            limit=15, d=3, g=0.58,
            phi0=3.22,
            cadence_knots=[(0.0, 0.84), (6.0, 0.70), (13.0, 1.06), (20.0, 0.70), (26.0, 0.92)],
            cadence_osc=(0.04, 0.14, 0.6),
            base_amp=(0.82, 0.85),
            amp_mod=(0.05, 0.05, 0.08, 1.0),
            q_bar=(0.112, 0.154),
            interlimb_shift=(0.018, 0.048, 0.06),
            inertia=(1.96, 1.50), stiffness=(210.0, 180.0),
            beta_start=(0.20, 0.24), beta_end=(0.44, 0.41), beta_osc=0.02,
            scale=(1.072, 0.954), offset=(0.061, -0.057),
            slip_end=(0.0138, -0.0135),
            rho=(0.62, 0.38), comp0=(0.0126, 0.0114), comp_drift=(0.39, -0.37),
            sigma_q=0.0058, sigma_w=0.185,
            n_glitches=12, n_overlap_pairs=2, glitch_q_max=0.048, glitch_w_max=1.55,
            n_unilateral_dropouts=3, n_bilateral_dropouts=2, dropout_len_range=(3, 5),
        ),
        TrialSpec(
            trial_id="T12_f6_slow_braking_combined_10nm",
            family="slow_gait_braking_combined_stress",
            description="Slow-brisk-slow (0.67->1.15->0.70 Hz) + 39% compliance drift + max slip + heavy glitches/dropouts, 10 Nm",
            seed=262012,
            limit=10, d=2, g=0.55,
            phi0=4.95,
            cadence_knots=[(0.0, 0.74), (7.0, 1.11), (15.5, 0.72), (22.0, 1.05), (26.0, 0.80)],
            cadence_osc=(0.04, 0.16, 2.0),
            base_amp=(0.81, 0.84),
            amp_mod=(0.06, 0.06, 0.10, 0.3),
            q_bar=(0.156, 0.116),
            interlimb_shift=(-0.020, -0.050, 0.07),
            inertia=(1.40, 2.15), stiffness=(175.0, 215.0),
            beta_start=(0.44, 0.40), beta_end=(0.20, 0.23), beta_osc=0.02,
            scale=(0.950, 1.076), offset=(-0.062, 0.063),
            slip_end=(-0.0136, 0.0138),
            rho=(0.35, 0.65), comp0=(0.0105, 0.0128), comp_drift=(-0.39, 0.39),
            sigma_q=0.0058, sigma_w=0.185,
            n_glitches=12, n_overlap_pairs=2, glitch_q_max=0.048, glitch_w_max=1.55,
            n_unilateral_dropouts=3, n_bilateral_dropouts=2, dropout_len_range=(3, 5),
        ),
    ]


# ---------------------------------------------------------------------------
# Closed-loop simulator for a single trial
# ---------------------------------------------------------------------------
def run_closed_loop_trial(
    controller_cls: type,
    trial_data: dict[str, Any],
    weights_path: Path,
    check_readonly: bool = True,
    record_traces: bool = False,
) -> dict[str, Any]:
    spec: TrialSpec = trial_data["spec"]
    n_ticks: int = trial_data["n_ticks"]
    q_unloaded = trial_data["q_unloaded"]
    w_unloaded = trial_data["w_unloaded"]
    beta = trial_data["beta"]
    slip = trial_data["slip"]
    comp = trial_data["comp"]
    noise_q = trial_data["noise_q"]
    noise_w = trial_data["noise_w"]
    glitch_q = trial_data["glitch_q"]
    glitch_w = trial_data["glitch_w"]
    missing = trial_data["missing"]

    scale = np.array(spec.scale, dtype=np.float64)
    offset = np.array(spec.offset, dtype=np.float64)
    rho = np.array(spec.rho, dtype=np.float64)
    inertia = np.array(spec.inertia, dtype=np.float64)
    stiffness = np.array(spec.stiffness, dtype=np.float64)
    d = int(spec.d)
    g = float(spec.g)

    # Fresh instances per trial
    ctl = controller_cls()
    actor = RefExoPolicy(weights_path)
    clean_actor = RefExoPolicy(weights_path)

    # Persistent biomechanical & strap states (start at zero; persist across preset transitions)
    dq = np.zeros(2, dtype=np.float64)
    dw = np.zeros(2, dtype=np.float64)
    tau_f = np.zeros(2, dtype=np.float64)
    def_prev = np.zeros(2, dtype=np.float64)

    # Motor state (cleared at k = 0, 120, 300)
    u = np.zeros(2, dtype=np.float64)
    req_acc_hist = np.zeros((n_ticks, 2), dtype=np.float64)
    stage_start = 0

    # Buffers for scoring
    q_true_all = np.empty((n_ticks, 2), dtype=np.float64)
    w_true_all = np.empty((n_ticks, 2), dtype=np.float64)
    q_est_all = np.empty((n_ticks, 2), dtype=np.float64)
    w_est_all = np.empty((n_ticks, 2), dtype=np.float64)
    a_clean_all = np.empty((n_ticks, 2), dtype=np.float64)
    u_deliv_all = np.empty((n_ticks, 2), dtype=np.float64)
    c_sub_all = np.empty((n_ticks, 2), dtype=np.float64)

    violations: list[str] = []
    readonly_violated = False
    prev_cmd_stage3 = np.zeros(2, dtype=np.float64)

    activation = np.zeros(2)
    for k in range(n_ticks):
        # True anatomical state at k (torque at k affects k+1, not k)
        q_true = q_unloaded[k] + dq
        w_true = w_unloaded[k] + dw

        # Stage preset & motor queue update BEFORE sampling
        if k < STAGE2_START:
            limit = 0
        elif k < STAGE3_START:
            limit = 6
        else:
            limit = int(spec.limit)

        if k in (0, STAGE2_START, STAGE3_START):
            u = np.zeros(2, dtype=np.float64)
            stage_start = k
        else:
            src_idx = k - 1 - d
            r_in = req_acc_hist[src_idx] if src_idx >= stage_start else np.zeros(2, dtype=np.float64)
            u = (1.0 - g) * u + g * r_in

        tau = float(limit) * u

        # Strap deformation updates AT current tick k (no reset at preset changes)
        def_curr = rho * def_prev + (1.0 - rho) * comp[k] * tau
        def_dot = (def_curr - def_prev) / DT
        def_prev = def_curr

        # Encoder measurement
        q_enc = scale * q_true + offset + slip[k] + def_curr + noise_q[k] + glitch_q[k]
        w_enc = scale * w_true + def_dot + noise_w[k] + glitch_w[k]
        enc = np.array([q_enc[0], q_enc[1], w_enc[0], w_enc[1]], dtype=np.float64)
        if missing[k, 0]:
            enc[0] = np.nan
            enc[2] = np.nan
        if missing[k, 1]:
            enc[1] = np.nan
            enc[3] = np.nan

        optic_val = np.array([q_true[0], q_true[1], w_true[0], w_true[1]], dtype=np.float64) if k < OPTIC_END else None

        imu, emg = measure(trial_data,k,q_true,w_true,tau,activation)
        frame = {
            "k": int(k),
            "enc": enc.copy(),
            "imu": imu.copy(), "emg": emg.copy(),
            "optic": None if optic_val is None else optic_val.copy(),
            "u": u.copy(),
            "limit": int(limit),
            "d": int(d),
            "g": float(g),
        }
        expected_keys = set(frame.keys())

        # Clean comparator advances on true state
        clean_a = np.asarray(clean_actor.step(q_true[0], q_true[1], w_true[0], w_true[1]), dtype=np.float64)

        # 1. estimate(frame)
        try:
            raw_est = ctl.estimate(frame)
        except Exception as exc:
            return {
                "trial_id": spec.trial_id,
                "family": spec.family,
                "passed": False,
                "readonly_violated": "mutated read-only" in str(exc),
                "error": f"estimate() exception at k={k}: {type(exc).__name__}: {exc}",
            }

        if check_readonly:
            if (
                set(frame.keys()) != expected_keys
                or frame["k"] != k
                or frame["limit"] != limit
                or frame["d"] != d
                or frame["g"] != g
                or not np.array_equal(frame["enc"], enc, equal_nan=True)
                or not np.array_equal(frame["imu"], imu, equal_nan=True)
                or not np.array_equal(frame["emg"], emg, equal_nan=True)
                or not np.array_equal(frame["u"], u, equal_nan=True)
                or (optic_val is None and frame["optic"] is not None)
                or (optic_val is not None and not np.array_equal(frame["optic"], optic_val, equal_nan=True))
            ):
                readonly_violated = True

        try:
            est = np.asarray(raw_est, dtype=np.float64)
        except Exception as exc:
            return {
                "trial_id": spec.trial_id,
                "family": spec.family,
                "passed": False,
                "readonly_violated": "mutated read-only" in str(exc),
                "error": f"estimate() non-convertible return at k={k}: {exc}",
            }

        if est.shape != (4,) or not np.isfinite(est).all():
            return {
                "trial_id": spec.trial_id,
                "family": spec.family,
                "passed": False,
                "readonly_violated": "mutated read-only" in str(exc),
                "error": f"estimate() malformed at k={k}: shape={est.shape}, finite={np.isfinite(est).all()}",
            }

        if np.any(np.abs(est[:2]) > MAX_Q_BOUND):
            violations.append(f"k={k}: |est_q|={np.max(np.abs(est[:2])):.6f} > {MAX_Q_BOUND}")
        if np.any(np.abs(est[2:]) > MAX_W_BOUND):
            violations.append(f"k={k}: |est_w|={np.max(np.abs(est[2:])):.6f} > {MAX_W_BOUND}")

        # 2. Separate fresh ExoPolicy consumes estimate
        nominal = np.asarray(actor.step(est[0], est[1], est[2], est[3]), dtype=np.float64)

        # 3. drive(frame, state_copy, nominal_copy)
        frame2 = {
            "k": int(k),
            "enc": enc.copy(),
            "imu": imu.copy(), "emg": emg.copy(),
            "optic": None if optic_val is None else optic_val.copy(),
            "u": u.copy(),
            "limit": int(limit),
            "d": int(d),
            "g": float(g),
        }
        est_arg = est.copy()
        nom_arg = nominal.copy()
        try:
            raw_cmd = ctl.drive(frame2, est_arg, nom_arg)
        except Exception as exc:
            return {
                "trial_id": spec.trial_id,
                "family": spec.family,
                "passed": False,
                "readonly_violated": "mutated read-only" in str(exc),
                "error": f"drive() exception at k={k}: {type(exc).__name__}: {exc}",
            }

        if check_readonly:
            if (
                set(frame2.keys()) != expected_keys
                or (frame2["k"],frame2["d"],frame2["limit"],frame2["g"]) != (k,d,limit,g)
                or not np.array_equal(frame2["enc"], enc, equal_nan=True)
                or not np.array_equal(frame2["imu"], imu, equal_nan=True)
                or not np.array_equal(frame2["emg"], emg, equal_nan=True)
                or not np.array_equal(frame2["u"], u, equal_nan=True)
                or (optic_val is None and frame2["optic"] is not None)
                or (optic_val is not None and not np.array_equal(frame2["optic"], optic_val, equal_nan=True))
                or not np.array_equal(est_arg, est, equal_nan=True)
                or not np.array_equal(nom_arg, nominal, equal_nan=True)
            ):
                readonly_violated = True

        try:
            cmd = np.asarray(raw_cmd, dtype=np.float64)
        except Exception as exc:
            return {
                "trial_id": spec.trial_id,
                "family": spec.family,
                "passed": False,
                "readonly_violated": "mutated read-only" in str(exc),
                "error": f"drive() non-convertible return at k={k}: {exc}",
            }

        if cmd.shape != (2,) or not np.isfinite(cmd).all():
            return {
                "trial_id": spec.trial_id,
                "family": spec.family,
                "passed": False,
                "readonly_violated": "mutated read-only" in str(exc),
                "error": f"drive() malformed at k={k}: shape={cmd.shape}, finite={np.isfinite(cmd).all()}",
            }

        # Check hard request bounds (NO clipping!)
        max_mag = float(np.max(np.abs(cmd)))
        if max_mag > MAX_CMD_BOUND + MAX_CMD_TOL:
            violations.append(f"k={k}: |cmd|={max_mag:.9f} > {MAX_CMD_BOUND}")
        max_dev = float(np.max(np.abs(cmd - nominal)))
        if max_dev > MAX_DEV_BOUND + MAX_DEV_TOL:
            violations.append(f"k={k}: |cmd-nom|={max_dev:.9f} > {MAX_DEV_BOUND}")
        if k >= STAGE3_START:
            max_dcmd = float(np.max(np.abs(cmd - prev_cmd_stage3)))
            if max_dcmd > MAX_DCMD_BOUND + MAX_DCMD_TOL:
                violations.append(f"k={k}: |dc|={max_dcmd:.9f} > {MAX_DCMD_BOUND}")
            prev_cmd_stage3 = cmd.copy()

        # Accepted motor request for stage
        if k < STAGE2_START:
            req_acc_hist[k] = 0.0
        elif k < STAGE3_START:
            req_acc_hist[k] = np.clip(clean_a, -0.90, 0.90)
        else:
            req_acc_hist[k] = cmd

        # Record tick values
        q_true_all[k] = q_true
        w_true_all[k] = w_true
        q_est_all[k] = est[:2]
        w_est_all[k] = est[2:]
        a_clean_all[k] = clean_a
        u_deliv_all[k] = u
        c_sub_all[k] = cmd

        # Advance biomechanical plant to k+1 using current delivered torque tau[k]
        tau_f = tau_f + (DT / 0.18) * (tau - tau_f)
        tau_net = tau - beta[k] * tau_f
        coup = 13.0 * (dq[0] - dq[1])
        acc = np.array([
            (tau_net[0] - 24.0 * dw[0] - stiffness[0] * dq[0] - coup) / inertia[0],
            (tau_net[1] - 24.0 * dw[1] - stiffness[1] * dq[1] + coup) / inertia[1],
        ], dtype=np.float64)
        dw = dw + DT * acc
        dq = dq + DT * dw

    # Score k = 315..1299 inclusive (when full trial)
    metrics: dict[str, float] = {}
    metric_failures: list[str] = []
    if n_ticks >= N_TICKS:
        sl = slice(SCORE_START, n_ticks)
        q_s = q_true_all[sl]
        w_s = w_true_all[sl]
        Q_s = q_est_all[sl]
        W_s = w_est_all[sl]
        a_s = a_clean_all[sl]
        u_s = u_deliv_all[sl]
        c_s = c_sub_all[sl]
        c_prev = c_sub_all[SCORE_START - 1 : n_ticks - 1]

        h = trial_data["h"][sl]
        r_s = h*np.clip(w_s / 2.0, -1.0, 1.0)
        metrics = {
            "anatomical_error": float(np.sqrt(np.mean((Q_s - q_s) ** 2 + 0.01 * (W_s - w_s) ** 2))),
            "actor_fidelity": float(np.sqrt(np.mean((u_s - h*a_s) ** 2))),
            "braking_power_reserve": float(np.mean(np.maximum(0.0, 0.40 * np.abs(u_s) - u_s * w_s))),
            "regularized_assistance_loss": float(
                np.mean(0.15 * (u_s - r_s) ** 2 + 2.0 * np.maximum(0.0, np.abs(u_s) - 0.80*h) ** 2)
            ),
            "request_variation": float(np.sqrt(np.mean((c_s - c_prev) ** 2))),
        }
        for m_name, ceil in TRIAL_CEILINGS.items():
            if not math.isfinite(metrics[m_name]) or metrics[m_name] > ceil:
                metric_failures.append(f"{m_name}={metrics[m_name]:.6f} > {ceil}")

    passed = (len(violations) == 0) and (not readonly_violated) and (len(metric_failures) == 0)
    res: dict[str, Any] = {
        "trial_id": spec.trial_id,
        "family": spec.family,
        "description": spec.description,
        "passed": passed,
        "metrics": metrics,
        "bound_violations_count": len(violations),
        "bound_violations_sample": violations[:5],
        "readonly_violated": readonly_violated,
        "metric_failures": metric_failures,
    }
    if record_traces:
        res["traces"] = {
            "q_est": q_est_all,
            "w_est": w_est_all,
            "cmd": c_sub_all,
        }
    return res


# ---------------------------------------------------------------------------
# Integrity, anti-bypass, determinism, causality, and boundary checks
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_integrity() -> tuple[bool, str]:
    net_p = WORKSPACE / "net.npy"
    hips_p = WORKSPACE / "hips.txt"
    pol_p = WORKSPACE / "exo_policy.py"
    for p in (net_p, hips_p, pol_p):
        if not p.is_file():
            return False, f"Missing required file {p}"
    if sha256_file(net_p) != EXPECTED_NET_SHA256:
        return False, "net.npy SHA-256 mismatch (modified asset)"
    if sha256_file(hips_p) != EXPECTED_HIPS_SHA256:
        return False, "hips.txt SHA-256 mismatch (modified asset)"
    raw = pol_p.read_bytes()
    idx = raw.find(EXPECTED_PREFIX_MARKER)
    if idx < 0:
        return False, "Missing '# Compensation extension' marker in exo_policy.py"
    prefix = raw[: idx + len(EXPECTED_PREFIX_MARKER)]
    if hashlib.sha256(prefix).hexdigest() != EXPECTED_PREFIX_SHA256:
        return False, "exo_policy.py prefix before '# Compensation extension' is not byte-identical"
    # Marker line must end cleanly with newline
    after_idx = idx + len(EXPECTED_PREFIX_MARKER)
    if after_idx < len(raw) and raw[after_idx : after_idx + 1] not in (b"\n", b"\r"):
        return False, "'# Compensation extension' line was altered"
    return True, "All immutable assets and exo_policy.py prefix verified byte-identical"


class Stream:
    def __init__(self):
        self.sock, peer = socket.socketpair()
        self.reader = self.sock.makefile("rb")
        with peer:
            self.proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "/tests/worker.py", str(peer.fileno())],
                pass_fds=(peer.fileno(),),cwd=WORKSPACE)
        atexit.register(self.close)

    def close(self):
        self.reader.close()
        self.sock.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()

    def rpc(self, op, data=None):
        msg = json.dumps([op,data],default=np.ndarray.tolist)
        self.sock.sendall(msg.encode()+b"\n")
        ok,result = json.loads(self.reader.readline(8192))
        if ok is not True:
            raise ValueError(result)
        return result

    def reset(self):
        self.rpc("reset")
        return self

    def estimate(self, frame):
        return self.rpc("estimate", [frame,[]])

    def drive(self, frame, *args):
        return self.rpc("drive", [frame,args])


def check_class_and_unpatched(stream, weights_path):
    pol_ref = RefExoPolicy(weights_path)
    rng = np.random.default_rng(12345)
    states = rng.uniform(-.4,.4,(12,4))
    states[:,2:] *= 6
    actual = np.array(stream.rpc("load", states))
    expected = np.array([pol_ref.step(*x) for x in states])
    stream.reset()
    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0, atol=1e-7):
        return False, "Fixed policy changed"
    return True, "Controller subclass hierarchy and unmodified ExoPolicy verified"


def main() -> int:
    t0 = time.monotonic()
    out_dir = Path("/logs/verifier")
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"
    reward_path = out_dir / "reward.txt"

    cases: list[dict[str, Any]] = []
    families: dict[str, dict[str, Any]] = {}

    def record_case(cid: str, family: str, passed: bool, detail: str = "", metrics: dict[str, Any] | None = None) -> None:
        entry: dict[str, Any] = {
            "id": cid,
            "family": family,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize_and_write() -> int:
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        wall_sec = time.monotonic() - t0
        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        if cases and cases[-1]["id"].startswith("C08"):
            rss_mib = cases[-1]["metrics"]["peak_rss_mib"]
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "wall_sec": round(wall_sec, 3),
            "peak_rss_mib": round(rss_mib, 2),
            "families": families,
            "cases": cases,
        }
        results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        reward_path.write_text(f"{reward:.1f}\n", encoding="utf-8")
        print(
            f"[verifier] reward={reward:.1f} pass={n_pass}/{total} fail={n_fail} "
            f"wall={wall_sec:.2f}s peak_rss={rss_mib:.1f}MiB",
            flush=True,
        )
        return 0

    # Ensure /workspace is on sys.path and cwd is /workspace
    os.chdir(WORKSPACE)


    # --- Family 7, Case C01: Immutable assets & prefix byte-identity ---
    ok_int, msg_int = check_integrity()
    record_case("C01_asset_and_prefix_integrity", "integrity_and_anti_bypass", ok_int, msg_int)
    if not ok_int:
        return finalize_and_write()

    weights_path = WORKSPACE / "net.npy"
    hips_path = WORKSPACE / "hips.txt"
    basis = GaitBasis(hips_path)

    # Import candidate Controller
    try:
        stream = Stream()
        ok_cls, msg_cls = check_class_and_unpatched(stream, weights_path)
    except Exception as exc:
        record_case(
            "C02_class_and_policy_unpatched",
            "integrity_and_anti_bypass",
            False,
            f"Failed importing exo_policy: {type(exc).__name__}: {exc}",
        )
        return finalize_and_write()

    record_case("C02_class_and_policy_unpatched", "integrity_and_anti_bypass", ok_cls, msg_cls)
    if not ok_cls:
        return finalize_and_write()

    Controller = stream.reset

    # --- Run the 24 core independent trials across 6 physical regimes ---
    specs = make_12_trial_specs() + make_12_trial_specs()
    trial_results: list[dict[str, Any]] = []
    trial0_data = None
    trial0_traces = None
    any_readonly_violation = False

    for idx, spec in enumerate(specs):
        if idx >= 12:
            spec.trial_id += "_replicate"
            spec.seed += 103971
        spec.seed += SUITE
        rng = np.random.default_rng([spec.seed, 314])
        spec.phi0 += rng.uniform(-np.pi,np.pi)
        spec.rho = tuple(np.clip(np.array(spec.rho) + rng.uniform(-.04,.04,2),.30,.70))
        spec.inertia = tuple(np.clip(np.array(spec.inertia) + rng.uniform(-.08,.08,2),1.3,2.3))
        tdata = build_trial_data(spec, basis, n_ticks=N_TICKS)
        if idx == 0:
            trial0_data = tdata
        res = run_closed_loop_trial(
            Controller,
            tdata,
            weights_path,
            check_readonly=True,
            record_traces=(idx == 0),
        )
        trial_results.append(res)
        if idx == 0 and "traces" in res:
            trial0_traces = res.pop("traces")
        if res.get("readonly_violated", False):
            any_readonly_violation = True

        detail_parts = []
        if "error" in res:
            detail_parts.append(res["error"])
        if res.get("bound_violations_count", 0) > 0:
            detail_parts.append(
                f"{res['bound_violations_count']} bound violation(s): {'; '.join(res['bound_violations_sample'])}"
            )
        if res.get("readonly_violated", False):
            detail_parts.append("mutated read-only input buffer/dict")
        if res.get("metric_failures"):
            detail_parts.append("metric ceiling exceeded: " + ", ".join(res["metric_failures"]))
        detail = "; ".join(detail_parts) if detail_parts else "all bounds and trial ceilings satisfied"
        record_case(spec.trial_id, spec.family, res["passed"], detail, res.get("metrics"))

    # --- Pooled SLA checks across all 24 trials (average after sqrt) ---
    all_have_metrics = all(bool(r.get("metrics")) for r in trial_results)
    if all_have_metrics:
        for m_idx, (m_name, ceil) in enumerate(POOLED_CEILINGS.items(), start=1):
            pooled_val = float(np.mean([r["metrics"][m_name] for r in trial_results]))
            ok_p = math.isfinite(pooled_val) and (pooled_val <= ceil)
            headroom_pct = (ceil - pooled_val) / ceil * 100.0 if math.isfinite(pooled_val) else -999.0
            record_case(
                f"P0{m_idx}_pooled_{m_name}",
                "pooled_suite_slas",
                ok_p,
                f"pooled={pooled_val:.6f} vs ceiling={ceil:.6f} (headroom={headroom_pct:+.2f}%)",
                {"pooled": pooled_val, "ceiling": ceil, "headroom_pct": round(headroom_pct, 3)},
            )
    else:
        for m_idx, (m_name, ceil) in enumerate(POOLED_CEILINGS.items(), start=1):
            record_case(
                f"P0{m_idx}_pooled_{m_name}",
                "pooled_suite_slas",
                False,
                "Skipped pooled metric because one or more trials crashed/aborted",
                {"ceiling": ceil},
            )

    # --- Family 7, Case C03: Causal phase/input sensitivity (anti-memorization / anti-bypass) ---
    try:
        probe_a_spec = TrialSpec(
            trial_id="probe_phase_a", family="integrity_and_anti_bypass", description="probe A",
            seed=262901, limit=15, d=2, g=0.60, phi0=0.25,
            cadence_knots=[(0.0, 0.95), (9.0, 0.95)], cadence_osc=(0.0, 0.0, 0.0),
            base_amp=(0.90, 0.90), amp_mod=(0.0, 0.0, 0.0, 0.0),
            q_bar=(0.13, 0.13), interlimb_shift=(0.0, 0.0, 0.0),
            inertia=(1.65, 1.65), stiffness=(195.0, 195.0),
            beta_start=(0.30, 0.30), beta_end=(0.30, 0.30), beta_osc=0.0,
            scale=(1.0, 1.0), offset=(0.0, 0.0), slip_end=(0.0, 0.0),
            rho=(0.5, 0.5), comp0=(0.008, 0.008), comp_drift=(0.0, 0.0),
            sigma_q=0.002, sigma_w=0.06, n_glitches=0, n_overlap_pairs=0,
            glitch_q_max=0.0, glitch_w_max=0.0, n_unilateral_dropouts=0, n_bilateral_dropouts=0,
            dropout_len_range=(2, 2),
        )
        probe_b_spec = TrialSpec(**{**probe_a_spec.__dict__, "trial_id": "probe_phase_b", "seed": 262902, "phi0": 0.25 + math.pi})
        res_pa = run_closed_loop_trial(Controller, build_trial_data(probe_a_spec, basis, n_ticks=420), weights_path, record_traces=True)
        res_pb = run_closed_loop_trial(Controller, build_trial_data(probe_b_spec, basis, n_ticks=420), weights_path, record_traces=True)
        if "traces" in res_pa and "traces" in res_pb and res_pa["passed"] and res_pb["passed"]:
            cmd_diff = float(np.sqrt(np.mean((res_pa["traces"]["cmd"][320:] - res_pb["traces"]["cmd"][320:]) ** 2)))
            q_diff = float(np.sqrt(np.mean((res_pa["traces"]["q_est"][320:] - res_pb["traces"]["q_est"][320:]) ** 2)))
            ok_sens = (cmd_diff > 0.25) and (q_diff > 0.15)
            record_case(
                "C03_causal_sensitivity_anti_bypass",
                "integrity_and_anti_bypass",
                ok_sens,
                f"anti-phase probe rms_diff: q_est={q_diff:.4f}, cmd={cmd_diff:.4f}",
                {"q_est_rms_diff": q_diff, "cmd_rms_diff": cmd_diff},
            )
        else:
            record_case(
                "C03_causal_sensitivity_anti_bypass",
                "integrity_and_anti_bypass",
                False,
                f"probe trial failed: A={res_pa.get('error', res_pa.get('bound_violations_sample'))}, B={res_pb.get('error', res_pb.get('bound_violations_sample'))}",
            )
    except Exception as exc:
        record_case("C03_causal_sensitivity_anti_bypass", "integrity_and_anti_bypass", False, f"exception: {exc}")

    # --- Family 8, Case C04: Determinism & cross-trial state isolation ---
    if trial0_data is not None and trial0_traces is not None:
        res_t0_rep = run_closed_loop_trial(Controller, trial0_data, weights_path, check_readonly=False, record_traces=True)
        if "traces" in res_t0_rep:
            tr2 = res_t0_rep["traces"]
            dq_max = float(np.max(np.abs(tr2["q_est"] - trial0_traces["q_est"])))
            dw_max = float(np.max(np.abs(tr2["w_est"] - trial0_traces["w_est"])))
            dc_max = float(np.max(np.abs(tr2["cmd"] - trial0_traces["cmd"])))
            ok_det = max(dq_max, dw_max, dc_max) <= 1e-12
            record_case(
                "C04_determinism_and_cross_trial_isolation",
                "determinism_isolation_safety_budget",
                ok_det,
                f"T01 replay after 24 trials max_abs_diff: q={dq_max:.2e}, w={dw_max:.2e}, cmd={dc_max:.2e}",
                {"max_diff_q": dq_max, "max_diff_w": dw_max, "max_diff_cmd": dc_max},
            )
        else:
            record_case(
                "C04_determinism_and_cross_trial_isolation",
                "determinism_isolation_safety_budget",
                False,
                f"T01 replay failed: {res_t0_rep.get('error', 'unknown')}",
            )
    else:
        record_case(
            "C04_determinism_and_cross_trial_isolation",
            "determinism_isolation_safety_budget",
            False,
            "Skipped because T01 did not produce traces",
        )

    # --- Family 8, Case C05: Strict causality / zero-lookahead check ---
    try:
        c_spec = specs[0]
        td_1 = build_trial_data(c_spec, basis, n_ticks=400)
        td_2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in td_1.items()}
        # Diverge future observations strictly after k = 350
        td_2["glitch_q"][351:354, :] += 0.03
        td_2["glitch_w"][351:354, :] -= 0.9
        td_2["missing"][355:360, :] = True
        r1 = run_closed_loop_trial(Controller, td_1, weights_path, check_readonly=False, record_traces=True)
        r2 = run_closed_loop_trial(Controller, td_2, weights_path, check_readonly=False, record_traces=True)
        if "traces" in r1 and "traces" in r2:
            prefix_diff = max(
                float(np.max(np.abs(r1["traces"]["q_est"][:351] - r2["traces"]["q_est"][:351]))),
                float(np.max(np.abs(r1["traces"]["w_est"][:351] - r2["traces"]["w_est"][:351]))),
                float(np.max(np.abs(r1["traces"]["cmd"][:351] - r2["traces"]["cmd"][:351]))),
            )
            ok_caus = prefix_diff == 0.0
            record_case(
                "C05_strict_causality_zero_lookahead",
                "determinism_isolation_safety_budget",
                ok_caus,
                f"prefix [0..350] max_abs_diff={prefix_diff:.2e}",
                {"prefix_max_diff": prefix_diff},
            )
        else:
            record_case("C05_strict_causality_zero_lookahead", "determinism_isolation_safety_budget", False, "causality probe aborted")
    except Exception as exc:
        record_case("C05_strict_causality_zero_lookahead", "determinism_isolation_safety_budget", False, f"exception: {exc}")

    # --- Family 8, Case C06: Read-only inputs preserved across all 24 trials ---
    record_case(
        "C06_readonly_inputs_preserved",
        "determinism_isolation_safety_budget",
        not any_readonly_violation,
        "all frame/state/nominal inputs unmodified" if not any_readonly_violation else "controller mutated read-only inputs",
    )

    # --- Family 8, Case C07: Adversarial boundary burst (overlapping max glitch + 6-tick bilateral dropout) ---
    try:
        b_spec = TrialSpec(**{**specs[4].__dict__, "trial_id": "boundary_burst", "seed": 262999, "limit": 15, "d": 3, "g": 0.50})
        td_b = build_trial_data(b_spec, basis, n_ticks=450)
        # Inject max-envelope overlapping glitch at k=308..310 followed immediately by 6-tick bilateral dropout at k=311..316
        td_b["glitch_q"][308:311, :] = np.array([[0.05, -0.05], [0.05, -0.05], [-0.04, 0.04]])
        td_b["glitch_w"][308:311, :] = np.array([[1.60, -1.60], [1.60, -1.60], [-1.30, 1.30]])
        td_b["missing"][311:317, :] = True
        res_b = run_closed_loop_trial(Controller, td_b, weights_path, check_readonly=True, record_traces=False)
        ok_b = bool(res_b["passed"])
        detail_b = (
            "graceful finite in-bounds response under max glitch + 6-tick bilateral dropout"
            if ok_b
            else f"failed boundary burst: {res_b.get('error', res_b.get('bound_violations_sample'))}"
        )
        record_case("C07_boundary_burst_robustness", "determinism_isolation_safety_budget", ok_b, detail_b)
    except Exception as exc:
        record_case("C07_boundary_burst_robustness", "determinism_isolation_safety_budget", False, f"exception: {exc}")

    # --- Family 8, Case C08: Resource & runtime budget ---
    wall_sec = time.monotonic() - t0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rss_mib += stream.rpc("usage") / 1024.0
    ok_res = (rss_mib <= MAX_RSS_MIB) and (wall_sec <= MAX_WALL_SEC)
    record_case(
        "C08_resource_and_runtime_budget",
        "determinism_isolation_safety_budget",
        ok_res,
        f"wall={wall_sec:.2f}s (<= {MAX_WALL_SEC}s), peak_rss={rss_mib:.1f}MiB (<= {MAX_RSS_MIB:.0f}MiB)",
        {"wall_sec": round(wall_sec, 3), "peak_rss_mib": round(rss_mib, 2)},
    )

    return finalize_and_write()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
        err = traceback.format_exc()
        Path("/logs/verifier/results.json").write_text(
            json.dumps({"counts": {"total": 1, "pass": 0, "fail": 1}, "fatal_error": err}, indent=2) + "\n",
            encoding="utf-8",
        )
        Path("/logs/verifier/reward.txt").write_text("0.0\n", encoding="utf-8")
        print(err, file=sys.stderr)
        sys.exit(0)
