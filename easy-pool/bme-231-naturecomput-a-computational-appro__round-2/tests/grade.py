"""Independent blind grader for cortical perturbation under finite receptor modulation."""
import gc
import hashlib
import json
import os
import pwd
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy import special as sp_spec

# Immutable prefix digest of environment/column.py[:2660]
PREFIX_LEN = 2660
PREFIX_SHA256 = "ebb4092bf32b395bcdbeea97120934685784ad2771216d79c3592e112fcd53f6"
MAX_FILE_BYTES = 524288
RSS_LIMIT_MIB = 3072.0

REGIME_NAMES = [
    "Rest",
    "Elevated adaptation",
    "Prolonged inhibition",
    "Fast excitation",
]

REGIME_FAMILIES = {
    "Rest": "regime_0_rest",
    "Elevated adaptation": "regime_1_elevated_adaptation",
    "Prolonged inhibition": "regime_2_prolonged_inhibition",
    "Fast excitation": "regime_3_fast_excitation",
    "Pooled": "pooled_cohort_sla",
}

CEILINGS = {
    "Rest":                 {"Decay": 0.393, "Adaptation": 0.436, "Tonic": 0.388, "Population": 0.756, "Evoked": 1.187},
    "Elevated adaptation":  {"Decay": 0.375, "Adaptation": 0.489, "Tonic": 0.369, "Population": 0.425, "Evoked": 0.600},
    "Prolonged inhibition": {"Decay": 0.425, "Adaptation": 0.538, "Tonic": 0.440, "Population": 0.723, "Evoked": 0.990},
    "Fast excitation":      {"Decay": 0.391, "Adaptation": 0.449, "Tonic": 0.402, "Population": 0.668, "Evoked": 1.115},
    "Pooled":               {"Decay": 0.389, "Adaptation": 0.470, "Tonic": 0.393, "Population": 0.632, "Evoked": 0.956},
}

# =============================================================================
# Reference local column dynamics (independent copy of supplied advance)
# =============================================================================

_P_E = [-0.05017034,  0.00451531, -0.00794377, -0.00208418, -0.00054697,
         0.00341614, -0.01156433,  0.00194753,  0.00274079, -0.01066769]
_P_I = [-0.05184978,  0.0061593 , -0.01403522,  0.00166511, -0.0020559 ,
         0.00318432, -0.03112775,  0.00656668,  0.00171829, -0.04516385]


def _fluct_vars(Fe, Fi, Fe_ext, Fi_ext, W, Q_e, tau_e, E_e, Q_i, tau_i, E_i,
                g_L, C_m, E_L, N_tot, p_e, p_i, g, K_ext_e, K_ext_i):
    fe = (Fe + 1e-06) * (1.0 - g) * p_e * N_tot + Fe_ext * K_ext_e
    fi = (Fi + 1e-06) * g * p_i * N_tot + Fi_ext * K_ext_i
    mu_Ge, mu_Gi = Q_e * tau_e * fe, Q_i * tau_i * fi
    mu_G = g_L + mu_Ge + mu_Gi
    T_m = C_m / mu_G
    mu_V = (mu_Ge * E_e + mu_Gi * E_i + g_L * E_L - W) / mu_G
    U_e, U_i = Q_e / mu_G * (E_e - mu_V), Q_i / mu_G * (E_i - mu_V)
    sigma_V = np.sqrt(fe * (U_e * tau_e) ** 2 / (2.0 * (tau_e + T_m))
                      + fi * (U_i * tau_i) ** 2 / (2.0 * (tau_i + T_m)))
    num = fe * (U_e * tau_e) ** 2 + fi * (U_i * tau_i) ** 2
    den = fe * (U_e * tau_e) ** 2 / (tau_e + T_m) + fi * (U_i * tau_i) ** 2 / (tau_i + T_m)
    return mu_V, sigma_V, num / den


def _tf(fe, fi, fe_ext, W, P, E_L, tau_e, tau_i):
    mu_V, sigma_V, T_V = _fluct_vars(
        fe, fi, fe_ext, 0.0, W, 1.5, tau_e, 0.0, 5.0, tau_i, -80.0,
        10.0, 200.0, E_L, 10000, 0.05, 0.05, 0.2, 400, 0
    )
    V = (mu_V + 60.0) / 10.0
    S = (sigma_V - 4.0) / 6.0
    T = (T_V * 10.0 / 200.0 - 0.5) / 1.0
    Vthre = (P[0] + P[1] * V + P[2] * S + P[3] * T
             + P[4] * V ** 2 + P[5] * S ** 2 + P[6] * T ** 2
             + P[7] * V * S + P[8] * V * T + P[9] * S * T) * 1e3
    return sp_spec.erfc((Vthre - mu_V) / (np.sqrt(2.0) * sigma_V)) / (2.0 * T_V)


def ref_advance(state, theta, drive):
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * 0.001, i * 0.001
    external = np.maximum(0.0, drive + tonic) * 0.001
    dE = (_tf(E, I, external, W_e, _P_E, -64.0, tau_e, tau_i) - E) / 20.0
    dI = (_tf(E, I, external, 0.0, _P_I, -65.0, tau_e, tau_i) - I) / 20.0
    dW = -W_e / 500.0 + b_e * E
    return e + 2500.0 * dE, i + 2500.0 * dI, W_e + 2.5 * dW


# =============================================================================
# Reference forward protocol with pool conservation verification
# =============================================================================

def ref_conditioning(batch, theta, shift=0.0):
    """Run all R conditioning epochs. Returns frames_EI (B,N,R,M,2), final_state, max_cons_err."""
    B, N, R, M2 = batch["drive"].shape
    M = M2 // 2
    initial = batch["initial"]
    drive = batch["drive"]
    dose = batch["dose"]
    use = batch["use"]
    recovery = batch["recovery"]

    E = initial[:, :, 0, 0].copy()
    I = initial[:, :, 0, 1].copy()
    W = initial[:, :, 0, 2].copy()
    X = np.ones((B, N), dtype=np.float64)
    Y = np.zeros((B, N), dtype=np.float64)
    D = np.zeros((B, N), dtype=np.float64)
    C = np.zeros((B,), dtype=np.float64)
    H = np.zeros((B, N), dtype=np.float64)
    T = np.zeros((B, N), dtype=np.float64)

    tau_e = theta[:, :, 0]
    tau_i0 = theta[:, :, 1]
    b_e = theta[:, :, 2]
    tonic = theta[:, :, 3]
    c_clear = -np.expm1(-2.5 / 12.0)
    c_refill = -np.expm1(-2.5 / recovery)

    frames = np.empty((B, N, R, M, 2), dtype=np.float64)
    cum_dose = np.zeros((B,), dtype=np.float64)
    max_cons_err = 0.0

    for r in range(R):
        if r > 0:
            E = initial[:, :, r, 0].copy()
            I = initial[:, :, r, 1].copy()
            W = 0.82 * W + 0.18 * initial[:, :, r, 2]
        C = C + dose[:, r]
        cum_dose = cum_dose + dose[:, r]
        for k in range(M2):
            tau_i_eff = tau_i0 + 1.15 * (H + T)
            net_u = drive[:, :, r, k] - 0.12 * (1.0 - X) * E + shift
            E1, I1, W1 = ref_advance((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-np.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled

            capture = C[:, None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
            detach = 0.016 * H
            lock = 0.009 * H
            C1 = C + np.mean(detach - capture, axis=1)
            H1 = H + capture - detach - lock
            T1 = T + lock

            cons_err = max(
                float(np.max(np.abs(X1 + Y1 + D1 - 1.0))),
                float(np.max(np.abs(C1 + np.mean(H1 + T1, axis=1) - cum_dose))),
                float(max(0.0, -np.min(X1), -np.min(Y1), -np.min(D1))),
                float(max(0.0, -np.min(C1), -np.min(H1), -np.min(T1), -np.min(1.0 - H1 - T1))),
                float(max(0.0, np.max(T - T1))),
            )
            if cons_err > max_cons_err:
                max_cons_err = cons_err

            E, I, W, X, Y, D, C, H, T = E1, I1, W1, X1, Y1, D1, C1, H1, T1
            if k % 2 == 1:
                m = k // 2
                frames[:, :, r, m, 0] = E
                frames[:, :, r, m, 1] = I

    return frames, (E, I, W, X, Y, D, C, H, T, cum_dose), max_cons_err


def ref_connected(batch, theta, cond_final, shift=0.0):
    """Run connected sham and probe arms. Returns out (B,N,2,L,3) and max_cons_err."""
    B, N, L = batch["sham"].shape
    E_f, I_f, W_f, X_f, Y_f, D_f, C_f, H_f, T_f, cum_dose = cond_final
    start = batch["start"]
    weight = batch["weight"]
    lag = batch["lag"]
    use = batch["use"]
    recovery = batch["recovery"]

    tau_e = theta[:, :, 0]
    tau_i0 = theta[:, :, 1]
    b_e = theta[:, :, 2]
    tonic = theta[:, :, 3]
    c_clear = -np.expm1(-2.5 / 12.0)
    c_refill = -np.expm1(-2.5 / recovery)

    E0 = start[:, :, 0].copy()
    I0 = start[:, :, 1].copy()
    W0 = 0.82 * W_f + 0.18 * start[:, :, 2]

    out = np.empty((B, N, 2, L, 3), dtype=np.float64)
    b_idx = np.arange(B)[:, None, None]
    s_idx = np.arange(N)[None, None, :]
    max_cons_err = 0.0

    for arm_idx, arm_key in enumerate(("sham", "probe")):
        arm_u = batch[arm_key]
        E = E0.copy(); I = I0.copy(); W = W0.copy()
        X = X_f.copy(); Y = Y_f.copy(); D = D_f.copy()
        C = C_f.copy(); H = H_f.copy(); T = T_f.copy()
        hist_XE = np.empty((B, L + 1, N), dtype=np.float64)
        hist_XE[:, 0, :] = X * E

        for k in range(L):
            t_idx = np.maximum(0, k - lag)
            delayed_XE = hist_XE[b_idx, t_idx, s_idx]
            syn_in = np.sum(weight * delayed_XE, axis=-1)
            u = arm_u[:, :, k] + syn_in
            tau_i_eff = tau_i0 + 1.15 * (H + T)
            net_u = u - 0.12 * (1.0 - X) * E + shift
            E1, I1, W1 = ref_advance((E, I, W), (tau_e, tau_i_eff, b_e, tonic), net_u)
            released = X * (-np.expm1(-0.0025 * use * E))
            cleared = Y * c_clear
            refilled = D * c_refill
            X1 = X - released + refilled
            Y1 = Y + released - cleared
            D1 = D + cleared - refilled

            capture = C[:, None] * (1.0 - H - T) * (-np.expm1(-0.009 * I))
            detach = 0.016 * H
            lock = 0.009 * H
            C1 = C + np.mean(detach - capture, axis=1)
            H1 = H + capture - detach - lock
            T1 = T + lock

            cons_err = max(
                float(np.max(np.abs(X1 + Y1 + D1 - 1.0))),
                float(np.max(np.abs(C1 + np.mean(H1 + T1, axis=1) - cum_dose))),
                float(max(0.0, -np.min(X1), -np.min(Y1), -np.min(D1))),
                float(max(0.0, -np.min(C1), -np.min(H1), -np.min(T1), -np.min(1.0 - H1 - T1))),
                float(max(0.0, np.max(T - T1))),
            )
            if cons_err > max_cons_err:
                max_cons_err = cons_err

            E, I, W, X, Y, D, C, H, T = E1, I1, W1, X1, Y1, D1, C1, H1, T1
            hist_XE[:, k + 1, :] = X * E
            out[:, :, arm_idx, k, 0] = E
            out[:, :, arm_idx, k, 1] = I
            out[:, :, arm_idx, k, 2] = W

    return out, max_cons_err


def ref_replay_chunked(batch, theta, shift=0.0, chunk_size=64):
    """Memory-efficient chunked reference reconstruction returning (out_or_none, max_err, max_cons_err)."""
    B = theta.shape[0]
    if B <= chunk_size:
        _, cf, c1 = ref_conditioning(batch, theta, shift=shift)
        out, c2 = ref_connected(batch, theta, cf, shift=shift)
        return out, max(c1, c2)
    out = np.empty((B, theta.shape[1], 2, batch["sham"].shape[2], 3), dtype=np.float64)
    max_cons = 0.0
    for s in range(0, B, chunk_size):
        e = min(B, s + chunk_size)
        sub = {k: (v if v.ndim == 0 else v[s:e]) for k, v in batch.items()}
        _, cf, c1 = ref_conditioning(sub, theta[s:e], shift=shift)
        out_s, c2 = ref_connected(sub, theta[s:e], cf, shift=shift)
        out[s:e] = out_s
        max_cons = max(max_cons, c1, c2)
    return out, max_cons


def max_rel_err(submitted, reference):
    scale = 1.0 + np.abs(reference)
    return float(np.max(np.abs(submitted - reference) / scale))


# =============================================================================
# Independent hidden workload generators
# =============================================================================

def _make_connectome(rng, N):
    half = N // 2
    angles = np.linspace(0.0, 2.0 * np.pi, half, endpoint=False)
    coords = np.zeros((N, 3), dtype=np.float64)
    for h in range(2):
        s = 1.0 if h == 0 else -1.0
        for i in range(half):
            th = angles[i]
            ph = 0.6 * np.sin(3.0 * th) + 0.25 * np.cos(5.0 * th)
            coords[h * half + i] = [
                s * (25.0 + 35.0 * np.cos(ph) * np.abs(np.sin(th / 2.0 + 0.3))),
                65.0 * np.cos(th) * np.cos(ph),
                50.0 * np.sin(th) * np.cos(ph) + 15.0 * np.sin(ph),
            ]
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    W = np.exp(-dist / 35.0) * rng.uniform(0.6, 1.4, size=(N, N))
    for i in range(half):
        W[i, i + half] += 0.35
        W[i + half, i] += 0.35
    W *= (rng.random((N, N)) < 0.55)
    np.fill_diagonal(W, 0.0)
    rs = W.sum(axis=1, keepdims=True)
    W = np.where(rs > 0.0, W / np.maximum(rs, 1e-12), 0.0)
    lags = np.clip(np.round(dist / 16.0).astype(np.int64), 1, 14)
    np.fill_diagonal(lags, 1)
    return W, lags


def _sample_observations(rng, batch, true_theta, true_g, pi, miss_prob, full_gap_prob):
    B, N, R, M2 = batch["drive"].shape
    M = M2 // 2
    frames_EI, cond_final, c1 = ref_conditioning(batch, true_theta, shift=0.0)
    s_anat = true_g[:, :, None, None, None] * np.log1p(frames_EI)
    s_port = s_anat[np.arange(B)[:, None], pi]
    mixed = (1.0 - batch["leak"][..., None]) * s_port + batch["leak"][..., None] * s_port[:, np.arange(N) ^ 1]
    sig_obs = np.einsum("bnrij,bnrmj->bnrmi", batch["sensor"], mixed)
    t_lin = (2.0 * np.arange(M, dtype=np.float64) / (M - 1) - 1.0)[None, None, None, :, None]
    dr = batch["drift"][:, None, None, None, None]
    err = (rng.normal(0.0, 1.6 * dr, size=(B, N, R, 1, 2))
           + rng.normal(0.0, 0.95 * dr, size=(B, N, R, 1, 2)) * t_lin
           + rng.normal(0.0, 1.0, size=(B, N, R, M, 2))
           * np.where(rng.random((B, N, R, M, 2)) >= 0.945, 10.0, 1.0))
    obs = sig_obs + np.einsum("bnrij,bnrmj->bnrmi", batch["color"], err)
    miss = (rng.random((B, N, R, M)) < miss_prob) | (rng.random((B, N, R, 1)) < full_gap_prob)
    obs[miss] = np.nan
    return obs, cond_final, c1


def generate_operator_probe(seed=8810101):
    """Unscored B=4, N=8, R=3, M=7, K=3, L=19 operator-shift probe."""
    rng = np.random.default_rng(seed)
    B, N, R, M, K, L = 4, 8, 3, 7, 3, 19
    G = N // 4
    q = 0.20

    mean = np.array([
        [5.0, 5.0, 20.0, 0.42],
        [5.0, 5.0, 44.0, 0.46],
        [5.0, 6.8, 22.0, 0.48],
        [4.3, 5.0, 24.0, 0.50],
    ], dtype=np.float64)
    spread = np.array([
        [0.40, 0.50, 8.5, 0.16],
        [0.40, 0.50, 10.0, 0.16],
        [0.40, 0.65, 9.0, 0.16],
        [0.36, 0.50, 8.5, 0.16],
    ], dtype=np.float64)

    C4 = np.array([[.5, -.5, .5, -.5], [.5, .5, -.5, -.5], [.5, -.5, -.5, .5]], dtype=np.float64)
    basis = np.empty((B, N, K), dtype=np.float64)
    dose = np.array([[0.25, 0.25, 0.25], [0.0, 0.35, 0.35], [0.30, 0.20, 0.30], [0.15, 0.25, 0.20]], dtype=np.float64)
    initial = np.empty((B, N, R, 3), dtype=np.float64)
    drive = np.empty((B, N, R, 2 * M), dtype=np.float64)
    use = np.empty((B, N), dtype=np.float64)
    recovery = np.empty((B, N), dtype=np.float64)
    sensor = np.empty((B, N, R, 2, 2), dtype=np.float64)
    color = np.empty((B, N, R, 2, 2), dtype=np.float64)
    leak = np.empty((B, N, R, M), dtype=np.float64)
    drift = np.array([0.25, 1.20, 0.70, 1.80], dtype=np.float64)
    start = np.empty((B, N, 3), dtype=np.float64)
    weight = np.empty((B, N, N), dtype=np.float64)
    lag = np.empty((B, N, N), dtype=np.int64)
    sham = np.empty((B, N, L), dtype=np.float64)
    probe = np.empty((B, N, L), dtype=np.float64)

    t_k = np.arange(2 * M)
    for b in range(B):
        Bmat = np.zeros((N, K))
        for g_idx in range(G):
            Bmat[4*g_idx:4*g_idx+4] = C4.T @ rng.normal(0.0, 1.0, size=(3, K)) + rng.normal(0.0, 0.08, size=(1, K))
        Bmat /= np.linalg.norm(Bmat, axis=1, keepdims=True)
        basis[b] = Bmat
        for g_idx in range(G):
            sl = slice(4*g_idx, 4*g_idx+4)
            use[b, sl] = rng.uniform(0.4, 0.7)
            recovery[b, sl] = rng.uniform(300.0, 600.0)
            ig = np.column_stack([rng.uniform(1.5, 4.5, R), rng.uniform(5.0, 11.0, R), rng.uniform(8.0, 24.0, R)])
            initial[b, sl] = ig[None, :, :]
            dg = np.zeros((R, 2 * M))
            dg[0] = 1.4 * ((t_k >= 2) & (t_k < 7)) - 0.6 * ((t_k >= 7) & (t_k < 10)) + 1.5 * (t_k >= 10)
            dg[1] = 2.0 * ((t_k >= 1) & (t_k < 8)) - 0.25 * (t_k >= 8)
            dg[2] = 1.7 * ((t_k >= 3) & (t_k < 10))
            drive[b, sl] = dg[None, :, :]
        for a in range(N):
            for r in range(R):
                ang = rng.uniform(-0.4, 0.4)
                sensor[b, a, r] = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ np.diag(rng.uniform(0.9, 1.2, 2))
                color[b, a, r] = np.eye(2) * 0.005
                leak[b, a, r] = np.clip(0.25 + 0.15 * np.sin(np.linspace(0, np.pi, M) + a), 0.0, 0.8)
        leak[b, 0, 1, 3] = 0.50
        leak[b, 1, 1, 3] = 0.50
        start[b] = np.column_stack([rng.uniform(2.0, 5.0, N), rng.uniform(6.0, 12.0, N), rng.uniform(12.0, 26.0, N)])
        W = rng.uniform(0.0, 0.08, size=(N, N))
        np.fill_diagonal(W, 0.0)
        weight[b] = W
        lag[b] = rng.integers(1, L + 5, size=(N, N), dtype=np.int64)
        sham[b] = rng.normal(0.02, 0.03, size=(N, L))
        probe[b] = sham[b].copy()
        probe[b, [0, 3], 4:10] += 0.65

    u_lat = rng.normal(0.0, 1.0, size=(B, 5, K))
    v_lat = rng.normal(0.0, 1.0, size=(B, 5, N))
    z = np.sqrt(1.0 - q * q) * np.einsum("bnk,bjk->bjn", basis, u_lat) + q * v_lat
    true_theta = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * np.transpose(z[:, :4, :], (0, 2, 1)))
    true_g = 1.0 + 0.20 * np.tanh(0.7 * z[:, 4, :])
    pi = np.empty((B, N), dtype=np.int64)
    for b in range(B):
        for g_idx in range(G):
            pi[b, 4*g_idx:4*g_idx+4] = 4*g_idx + rng.permutation(4)

    batch = dict(mean=mean, spread=spread, basis=basis, nugget=np.array(q, dtype=np.float64),
                 dose=dose, initial=initial, drive=drive, use=use, recovery=recovery,
                 sensor=sensor, color=color, leak=leak, drift=drift,
                 start=start, weight=weight, lag=lag, sham=sham, probe=probe)
    obs, _, _ = _sample_observations(rng, batch, true_theta, true_g, pi, miss_prob=0.10, full_gap_prob=0.0)
    batch["obs"] = obs
    return batch


def generate_boundary_probe(seed=8820202):
    """Unscored B=4, N=8, R=3, M=7, K=3, L=19 boundary & determinism probe."""
    rng = np.random.default_rng(seed)
    B, N, R, M, K, L = 4, 8, 3, 7, 3, 19
    G = N // 4
    q = 0.22

    mean = np.array([
        [5.0, 5.0, 20.0, 0.40],
        [5.0, 5.0, 46.0, 0.45],
        [5.0, 7.0, 22.0, 0.48],
        [4.3, 5.0, 24.0, 0.50],
    ], dtype=np.float64)
    spread = np.array([
        [0.40, 0.50, 8.0, 0.15],
        [0.40, 0.50, 10.0, 0.15],
        [0.40, 0.65, 9.0, 0.15],
        [0.35, 0.50, 8.0, 0.15],
    ], dtype=np.float64)

    # Zero dose (sub 0), full bolus in last epoch (sub 1), split (sub 2), full bolus in first epoch (sub 3)
    dose = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.3, 0.3, 0.4],
        [1.0, 0.0, 0.0],
    ], dtype=np.float64)
    # Weak and strong drift
    drift = np.array([0.05, 3.50, 0.80, 2.80], dtype=np.float64)

    C4 = np.array([[.5, -.5, .5, -.5], [.5, .5, -.5, -.5], [.5, -.5, -.5, .5]], dtype=np.float64)
    basis = np.empty((B, N, K), dtype=np.float64)
    initial = np.empty((B, N, R, 3), dtype=np.float64)
    drive = np.empty((B, N, R, 2 * M), dtype=np.float64)
    use = np.empty((B, N), dtype=np.float64)
    recovery = np.empty((B, N), dtype=np.float64)
    sensor = np.empty((B, N, R, 2, 2), dtype=np.float64)
    color = np.empty((B, N, R, 2, 2), dtype=np.float64)
    leak = np.empty((B, N, R, M), dtype=np.float64)
    start = np.empty((B, N, 3), dtype=np.float64)
    weight = np.empty((B, N, N), dtype=np.float64)
    lag = np.empty((B, N, N), dtype=np.int64)
    sham = np.empty((B, N, L), dtype=np.float64)
    probe = np.empty((B, N, L), dtype=np.float64)

    t_k = np.arange(2 * M)
    for b in range(B):
        Bmat = np.zeros((N, K))
        for g_idx in range(G):
            Bmat[4*g_idx:4*g_idx+4] = C4.T @ rng.normal(0.0, 1.0, size=(3, K)) + rng.normal(0.0, 0.06, size=(1, K))
        Bmat /= np.linalg.norm(Bmat, axis=1, keepdims=True)
        basis[b] = Bmat
        for g_idx in range(G):
            sl = slice(4*g_idx, 4*g_idx+4)
            use[b, sl] = rng.uniform(0.35, 0.75)
            recovery[b, sl] = rng.uniform(250.0, 650.0)
            ig = np.column_stack([rng.uniform(1.0, 4.5, R), rng.uniform(4.0, 11.0, R), rng.uniform(6.0, 24.0, R)])
            initial[b, sl] = ig[None, :, :]
            dg = np.zeros((R, 2 * M))
            # Rectified negative drives (< -tonic) explicitly included!
            dg[0] = -1.5 * ((t_k >= 0) & (t_k < 5)) + 1.8 * ((t_k >= 5) & (t_k < 11))
            dg[1] = 2.0 * ((t_k >= 2) & (t_k < 8)) - 1.2 * (t_k >= 8)
            dg[2] = -0.9 * ((t_k >= 1) & (t_k < 4)) + 1.6 * ((t_k >= 5) & (t_k < 12))
            drive[b, sl] = dg[None, :, :]
        for a in range(N):
            for r in range(R):
                ang = rng.uniform(-0.4, 0.4)
                sensor[b, a, r] = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ np.diag(rng.uniform(0.85, 1.25, 2))
                color[b, a, r] = np.eye(2) * 0.008
                leak[b, a, r] = np.clip(rng.uniform(0.1, 0.6, size=M), 0.0, 1.0)
        start[b] = np.column_stack([rng.uniform(2.0, 5.0, N), rng.uniform(6.0, 12.0, N), rng.uniform(10.0, 25.0, N)])
        W = rng.uniform(0.0, 0.09, size=(N, N))
        np.fill_diagonal(W, 0.0)
        weight[b] = W
        lag[b] = rng.integers(1, 8, size=(N, N), dtype=np.int64)
        sham[b] = rng.normal(0.0, 0.04, size=(N, L))
        probe[b] = sham[b].copy()
        probe[b, [1, 5], 5:11] += 0.70

    # Boundary specifics:
    # Sub 0: disconnected region 0, short lags = 1, identical arms sham == probe
    weight[0, 0, :] = 0.0
    weight[0, :, 0] = 0.0
    lag[0, :, :] = 1
    probe[0] = sham[0].copy()

    # Sub 1: long delays exceeding L (24..31), rectified arm inputs
    lag[1] = rng.integers(L + 5, L + 13, size=(N, N), dtype=np.int64)
    sham[1, :, 2:6] = -1.4
    probe[1, :, 2:6] = -1.4

    # Sub 2: identical arms sham == probe, non-invertible leak = 0.5 for entire epoch 1, disconnected regions 4,5
    probe[2] = sham[2].copy()
    leak[2, :, 1, :] = 0.50
    weight[2, 4:6, :] = 0.0
    weight[2, :, 4:6] = 0.0
    lag[2, 0:4, :] = 1
    lag[2, 4:8, :] = L + 9

    # Sub 3: extreme leak 0.0 / 1.0 (full partner swap) on epoch 2, rectified probe trough
    leak[3, 0::2, 2, :] = 1.0
    leak[3, 1::2, 2, :] = 0.0
    probe[3, :, 10:14] = -1.8

    u_lat = rng.normal(0.0, 1.0, size=(B, 5, K))
    v_lat = rng.normal(0.0, 1.0, size=(B, 5, N))
    z = np.sqrt(1.0 - q * q) * np.einsum("bnk,bjk->bjn", basis, u_lat) + q * v_lat
    true_theta = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * np.transpose(z[:, :4, :], (0, 2, 1)))
    true_g = 1.0 + 0.20 * np.tanh(0.7 * z[:, 4, :])
    pi = np.empty((B, N), dtype=np.int64)
    for b in range(B):
        for g_idx in range(G):
            pi[b, 4*g_idx:4*g_idx+4] = 4*g_idx + rng.permutation(4)

    batch = dict(mean=mean, spread=spread, basis=basis, nugget=np.array(q, dtype=np.float64),
                 dose=dose, initial=initial, drive=drive, use=use, recovery=recovery,
                 sensor=sensor, color=color, leak=leak, drift=drift,
                 start=start, weight=weight, lag=lag, sham=sham, probe=probe)
    obs, _, _ = _sample_observations(rng, batch, true_theta, true_g, pi, miss_prob=0.12, full_gap_prob=0.0)
    # Fully missing sweeps:
    obs[0, 2, 1, :, :] = np.nan       # full epoch missing
    obs[1, 7, :, :, :] = np.nan       # entire detector missing across ALL epochs
    obs[2, :, 0, :, :] = np.nan       # entire epoch 0 missing across all detectors on sub 2
    obs[3, 3, 0, :, :] = np.nan       # epochs 0 and 2 missing on det 3
    obs[3, 3, 2, :, :] = np.nan
    batch["obs"] = obs
    return batch, [0, 2]  # identical-arm subject indices


def generate_main_cohort(seed=77319042, B_per_regime=128):
    """Main scored cohort: B=512 (4x128), N=68, R=3, M=16, K=9, L=120."""
    rng = np.random.default_rng(seed)
    N, R, M, K, L = 68, 3, 16, 9, 120
    B = 4 * B_per_regime
    G = N // 4
    q_val = 0.14

    # (name, mean[4], spread[4], noise_scale, conn_gain, stim_amp, sham_bias)
    regime_specs = [
        ("Rest",                 np.array([5.0, 5.0, 22.0, 0.38]), np.array([0.42, 0.52, 9.2, 0.165]), 0.00335, 0.036, 0.45, 0.04),
        ("Elevated adaptation",  np.array([5.0, 5.0, 46.0, 0.46]), np.array([0.42, 0.52, 9.0, 0.175]), 0.00305, 0.046, 1.12, 0.00),
        ("Prolonged inhibition", np.array([5.0, 7.0, 22.0, 0.48]), np.array([0.42, 0.68, 9.8, 0.195]), 0.00405, 0.125, 1.75, 0.10),
        ("Fast excitation",      np.array([4.3, 5.0, 24.0, 0.50]), np.array([0.36, 0.52, 9.2, 0.180]), 0.00405, 0.056, 0.82, 0.02),
    ]

    W_base, lag_base = _make_connectome(rng, N)

    mean = np.empty((B, 4), dtype=np.float64)
    spread = np.empty((B, 4), dtype=np.float64)
    basis = np.empty((B, N, K), dtype=np.float64)
    dose = np.empty((B, R), dtype=np.float64)
    initial = np.empty((B, N, R, 3), dtype=np.float64)
    drive = np.empty((B, N, R, 2 * M), dtype=np.float64)
    use = np.empty((B, N), dtype=np.float64)
    recovery = np.empty((B, N), dtype=np.float64)
    sensor = np.empty((B, N, R, 2, 2), dtype=np.float64)
    color = np.empty((B, N, R, 2, 2), dtype=np.float64)
    leak = np.empty((B, N, R, M), dtype=np.float64)
    drift = np.empty((B,), dtype=np.float64)
    start = np.empty((B, N, 3), dtype=np.float64)
    weight = np.empty((B, N, N), dtype=np.float64)
    lag = np.empty((B, N, N), dtype=np.int64)
    sham = np.empty((B, N, L), dtype=np.float64)
    probe = np.empty((B, N, L), dtype=np.float64)

    C4 = np.array([[0.5, -0.5, 0.5, -0.5],
                   [0.5,  0.5, -0.5, -0.5],
                   [0.5, -0.5, -0.5,  0.5]], dtype=np.float64)
    t_k = np.arange(2 * M)
    t_m = np.linspace(0.0, 1.0, M)

    for reg_idx, (_, mu0, sp0, nsc, gain0, stim0, sbias) in enumerate(regime_specs):
        for j_sub in range(B_per_regime):
            b = reg_idx * B_per_regime + j_sub
            mean[b] = mu0 * rng.uniform(0.96, 1.04, size=4)
            spread[b] = sp0 * rng.uniform(0.94, 1.06, size=4)

            # Nearly-cancelling loadings within each 4-site bundle, unit row norms
            coeffs = rng.normal(0.0, 1.0, size=(G, 3, K))
            blocks = np.einsum("ij,gik->gjk", C4, coeffs) + rng.normal(0.0, 0.05, size=(G, 1, K))
            Bmat = blocks.reshape(N, K)
            Bmat /= np.linalg.norm(Bmat, axis=1, keepdims=True)
            basis[b] = Bmat

            dose[b] = rng.uniform(0.20, 0.31, size=R)

            # Bundle-constant conditioning protocol
            use_g = rng.uniform(0.40, 0.72, size=G)
            rec_g = rng.uniform(280.0, 620.0, size=G)
            use[b] = np.repeat(use_g, 4)
            recovery[b] = np.repeat(rec_g, 4)

            init_g = np.empty((G, R, 3), dtype=np.float64)
            init_g[:, :, 0] = rng.uniform(1.5, 5.0, size=(G, R))
            init_g[:, :, 1] = rng.uniform(5.0, 12.5, size=(G, R))
            init_g[:, :, 2] = rng.uniform(8.0, 28.0, size=(G, R))
            initial[b] = np.repeat(init_g, 4, axis=0)

            drv_g = np.zeros((G, R, 2 * M), dtype=np.float64)
            drv_g[:, 0, :] = (rng.uniform(1.0, 1.7, size=(G, 1)) * ((t_k >= 6) & (t_k < 13))
                              - rng.uniform(0.16, 0.28, size=(G, 1)) * ((t_k >= 14) & (t_k < 20))
                              + rng.uniform(1.3, 2.0, size=(G, 1)) * ((t_k >= 21) & (t_k < 27)))
            drv_g[:, 1, :] = (rng.uniform(1.7, 2.6, size=(G, 1)) * ((t_k >= 2) & (t_k < 13))
                              - rng.uniform(0.18, 0.30, size=(G, 1)) * ((t_k >= 14) & (t_k < 20))
                              + rng.uniform(1.2, 1.9, size=(G, 1)) * ((t_k >= 21) & (t_k < 27)))
            drv_g[:, 2, :] = (-rng.uniform(0.10, 0.22, size=(G, 1)) * ((t_k >= 0) & (t_k < 6))
                              + rng.uniform(1.5, 2.3, size=(G, 1)) * ((t_k >= 6) & (t_k < 15))
                              + rng.uniform(0.0, 0.12, size=(G, 1)) * ((t_k >= 15) & (t_k < 22))
                              + rng.uniform(1.1, 1.8, size=(G, 1)) * ((t_k >= 22) & (t_k < 28)))
            drive[b] = np.repeat(drv_g, 4, axis=0)

            # Vectorized detector sensor, color, and time-varying non-invertible leak
            ang = rng.uniform(-0.55, 0.55, size=(N, R))
            ca, sa = np.cos(ang), np.sin(ang)
            sc = rng.uniform(0.85, 1.25, size=(N, R, 2))
            sh1 = rng.uniform(-0.22, 0.22, size=(N, R))
            sh2 = rng.uniform(-0.22, 0.22, size=(N, R))
            Rmat = np.stack([np.stack([ca, -sa], axis=-1), np.stack([sa, ca], axis=-1)], axis=-2)
            Shmat = np.stack([np.stack([np.ones((N, R)), sh1], axis=-1),
                              np.stack([sh2, np.ones((N, R))], axis=-1)], axis=-2)
            sensor[b] = np.einsum("nrij,nrj,nrjk->nrik", Rmat, sc, Shmat)

            ang2 = rng.uniform(0.0, 2.0 * np.pi, size=(N, R))
            c2, s2 = np.cos(ang2), np.sin(ang2)
            sc2 = nsc * rng.uniform(0.82, 1.20, size=(N, R, 2))
            R2 = np.stack([np.stack([c2, -s2], axis=-1), np.stack([s2, c2], axis=-1)], axis=-2)
            color[b] = R2 * sc2[:, :, None, :]

            base_f = rng.uniform(0.12, 0.42, size=(N, R, 1))
            amp_f = rng.uniform(0.08, 0.25, size=(N, R, 1))
            ph_f = rng.uniform(0.0, 2.0 * np.pi, size=(N, R, 1))
            leak[b] = np.clip(base_f + amp_f * np.sin(np.pi * t_m[None, None, :] + ph_f), 0.0, 0.85)
            # Inject singular/non-invertible spatial mixture frames (f_a + f_p = 1.0)
            sing_mask = rng.random(N // 2) < 0.30
            for gp in np.where(sing_mask)[0]:
                rs = int(rng.integers(0, R))
                ms = int(rng.integers(2, M - 2))
                leak[b, 2 * gp, rs, ms] = 0.50
                leak[b, 2 * gp + 1, rs, ms] = 0.50

            drift[b] = rng.uniform(0.55, 1.35)
            start[b, :, 0] = rng.uniform(2.5, 5.5, size=N)
            start[b, :, 1] = rng.uniform(7.0, 14.0, size=N)
            start[b, :, 2] = rng.uniform(14.0, 32.0, size=N)

            W_sub = W_base * rng.uniform(0.85, 1.15, size=(N, N)) * gain0
            np.fill_diagonal(W_sub, 0.0)
            weight[b] = W_sub
            lag[b] = np.clip(lag_base + rng.integers(-1, 2, size=(N, N)), 1, 18)

            sham_b = sbias + rng.normal(0.0, 0.03, size=(N, L))
            probe_b = sham_b.copy()
            stim_sites = rng.choice(N, size=5, replace=False)
            for ps in (12, 48, 84):
                probe_b[stim_sites, ps:ps + 8] += stim0
            sham[b] = sham_b
            probe[b] = probe_b

    u_lat = rng.normal(0.0, 1.0, size=(B, 5, K))
    v_lat = rng.normal(0.0, 1.0, size=(B, 5, N))
    z_true = np.sqrt(1.0 - q_val * q_val) * np.einsum("bnk,bjk->bjn", basis, u_lat) + q_val * v_lat
    true_theta = mean[:, None, :] + spread[:, None, :] * np.tanh(0.7 * np.transpose(z_true[:, :4, :], (0, 2, 1)))
    true_g = 1.0 + 0.20 * np.tanh(0.7 * z_true[:, 4, :])
    pi = np.empty((B, N), dtype=np.int64)
    for b in range(B):
        for g_idx in range(G):
            pi[b, 4 * g_idx:4 * g_idx + 4] = 4 * g_idx + rng.permutation(4)

    batch = dict(
        mean=mean, spread=spread, basis=basis, nugget=np.array(q_val, dtype=np.float64),
        dose=dose, initial=initial, drive=drive, use=use, recovery=recovery,
        sensor=sensor, color=color, leak=leak, drift=drift,
        start=start, weight=weight, lag=lag, sham=sham, probe=probe,
    )

    # Chunked observation + truth log-rate generation to keep grader RSS low
    obs = np.empty((B, N, R, M, 2), dtype=np.float64)
    true_log_rates = np.empty((B, N, 2, L, 2), dtype=np.float64)
    max_truth_cons = 0.0
    chunk = 64
    for s in range(0, B, chunk):
        e = min(B, s + chunk)
        sub = {k: (v if v.ndim == 0 else v[s:e]) for k, v in batch.items()}
        obs_s, cf_s, c1 = _sample_observations(
            rng, sub, true_theta[s:e], true_g[s:e], pi[s:e], miss_prob=0.14, full_gap_prob=0.04
        )
        out_s, c2 = ref_connected(sub, true_theta[s:e], cf_s, shift=0.0)
        obs[s:e] = obs_s
        true_log_rates[s:e] = np.log1p(out_s[..., :2])
        max_truth_cons = max(max_truth_cons, c1, c2)

    batch["obs"] = obs
    return batch, true_theta, true_log_rates, max_truth_cons


# =============================================================================
# Unprivileged isolated worker execution
# =============================================================================

def run_worker_isolated(work_root, col_src, net_src, worker_src, batch, shift_hz, timeout_sec):
    """Run candidate in a fresh unprivileged process with ONLY column.py and network.py."""
    run_dir = tempfile.mkdtemp(prefix="run_", dir=work_root)
    os.chmod(run_dir, 0o755)
    io_dir = os.path.join(run_dir, "io")
    home_dir = os.path.join(run_dir, "home")
    tmp_dir = os.path.join(run_dir, "tmp")
    os.makedirs(io_dir, mode=0o777)
    os.makedirs(home_dir, mode=0o777)
    os.makedirs(tmp_dir, mode=0o777)
    os.chmod(io_dir, 0o777)
    os.chmod(home_dir, 0o777)
    os.chmod(tmp_dir, 0o777)

    # Copy ONLY the two submitted files and the runner script
    for src, dst_name in ((col_src, "column.py"), (net_src, "network.py"), (worker_src, "_worker.py")):
        dst = os.path.join(run_dir, dst_name)
        shutil.copyfile(src, dst)
        os.chmod(dst, 0o444)

    batch_path = os.path.join(run_dir, "batch.npz")
    np.savez(batch_path, **batch)
    os.chmod(batch_path, 0o444)
    meta_path = os.path.join(io_dir, "meta.json")

    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": home_dir,
        "TMPDIR": tmp_dir,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "PYTHONPATH": run_dir,
    }

    nobody_pw = pwd.getpwnam("nobody")
    uid, gid = nobody_pw.pw_uid, nobody_pw.pw_gid

    def _drop_privs():
        if os.geteuid() == 0:
            os.setgid(gid)
            os.setuid(uid)

    t0 = time.perf_counter()
    timed_out = False
    stdout_bytes = b""
    stderr_bytes = b""
    returncode = -1
    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-s", os.path.join(run_dir, "_worker.py"),
             batch_path, io_dir, repr(float(shift_hz)), meta_path],
            cwd=run_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            preexec_fn=_drop_privs,
        )
        returncode = proc.returncode
        stdout_bytes = proc.stdout
        stderr_bytes = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout_bytes = exc.stdout or b""
        stderr_bytes = exc.stderr or b""
    wall_sec = time.perf_counter() - t0

    meta = {}
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
        except Exception:
            meta = {}

    theta = None
    out = None
    th_p = os.path.join(io_dir, "theta.npy")
    out_p = os.path.join(io_dir, "out.npy")
    if not timed_out and returncode == 0 and meta.get("ok") and os.path.isfile(th_p) and os.path.isfile(out_p):
        theta = np.load(th_p)
        out = np.load(out_p)

    shutil.rmtree(run_dir, ignore_errors=True)
    return {
        "ok": bool((not timed_out) and returncode == 0 and meta.get("ok") and theta is not None and out is not None),
        "timed_out": timed_out,
        "returncode": returncode,
        "wall_sec": wall_sec,
        "stdout_len": len(stdout_bytes),
        "stderr_tail": stderr_bytes.decode("utf-8", errors="replace")[-1000:],
        "meta": meta,
        "theta": theta,
        "out": out,
    }


# =============================================================================
# Case recorder & main verification driver
# =============================================================================

class GraderReport:
    def __init__(self):
        self.cases = []
        self.families = {}
        self.metrics = {}
        self.telemetry = {}

    def add(self, family, name, passed, detail=""):
        passed = bool(passed)
        self.cases.append({
            "family": family,
            "name": name,
            "status": "pass" if passed else "fail",
            "detail": detail,
        })
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
        return passed

    def build(self):
        total = len(self.cases)
        n_pass = sum(1 for c in self.cases if c["status"] == "pass")
        n_fail = total - n_pass
        return {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": self.families,
            "cases": self.cases,
            "metrics": self.metrics,
            "telemetry": self.telemetry,
        }


def check_bounds_and_nonneg(theta, out, batch):
    lo = batch["mean"][:, None, :] - batch["spread"][:, None, :] - 1e-12
    hi = batch["mean"][:, None, :] + batch["spread"][:, None, :] + 1e-12
    bounds_ok = bool(np.all(theta >= lo) and np.all(theta <= hi))
    max_bound_viol = float(max(0.0, np.max(lo - theta), np.max(theta - hi)))
    min_out = float(np.min(out))
    nonneg_ok = bool(min_out >= 0.0)
    return bounds_ok, max_bound_viol, nonneg_ok, min_out


def main():
    t_all = time.perf_counter()
    log_dir = "/logs/verifier"
    os.makedirs(log_dir, exist_ok=True)
    report = GraderReport()

    workspace = os.environ.get("BME_WORKSPACE", "/workspace")
    col_src = os.path.join(workspace, "column.py")
    net_src = os.path.join(workspace, "network.py")
    worker_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")

    work_root = tempfile.mkdtemp(prefix="bme_grade_")
    os.chmod(work_root, 0o755)

    try:
        # ------------------------------------------------------------------
        # Family 1: Submission file & prefix integrity
        # ------------------------------------------------------------------
        f1 = "submission_integrity"
        col_regular = os.path.isfile(col_src) and (not os.path.islink(col_src))
        net_regular = os.path.isfile(net_src) and (not os.path.islink(net_src))
        report.add(f1, "regular_non_symlink_files", col_regular and net_regular,
                   f"column={col_regular}, network={net_regular}")

        col_bytes = open(col_src, "rb").read() if col_regular else b""
        net_bytes = open(net_src, "rb").read() if net_regular else b""
        size_ok = (1 <= len(col_bytes) <= MAX_FILE_BYTES) and (1 <= len(net_bytes) <= MAX_FILE_BYTES)
        report.add(f1, "file_size_bounds", size_ok,
                   f"column={len(col_bytes)}B, network={len(net_bytes)}B")

        prefix_ok = (
            len(col_bytes) >= PREFIX_LEN
            and hashlib.sha256(col_bytes[:PREFIX_LEN]).hexdigest() == PREFIX_SHA256
        )
        report.add(f1, "column_prefix_preserved", prefix_ok,
                   f"sha256_match={prefix_ok}")

        if not (col_regular and net_regular and size_ok and prefix_ok):
            # Still record remaining families as failed cleanly
            report.add("operator_coupling_probe", "skipped_bad_submission", False, "submission integrity failed")
            report.add("boundary_determinism_probe", "skipped_bad_submission", False, "submission integrity failed")
            report.add("main_forward_physics_and_conservation", "skipped_bad_submission", False, "submission integrity failed")
            return _finalize(report, log_dir, t_all)

        # ------------------------------------------------------------------
        # Family 2: Operator Coupling Probe (shift = 0.0 vs +0.08 Hz)
        # ------------------------------------------------------------------
        f2 = "operator_coupling_probe"
        op_batch = generate_operator_probe()
        L_p = op_batch["sham"].shape[2]

        op0 = run_worker_isolated(work_root, col_src, net_src, worker_src, op_batch, 0.0, timeout_sec=60.0)
        op1 = run_worker_isolated(work_root, col_src, net_src, worker_src, op_batch, 0.08, timeout_sec=60.0)
        report.telemetry["operator_probe_sec"] = round(op0["wall_sec"] + op1["wall_sec"], 3)

        op0_exec = op0["ok"] and op0["wall_sec"] <= 60.0 and op0["stdout_len"] == 0 \
            and op0["meta"].get("wrapper_intact") and op0["meta"].get("inputs_unmodified") \
            and op0["meta"].get("theta_unmodified")
        op1_exec = op1["ok"] and op1["wall_sec"] <= 60.0 and op1["stdout_len"] == 0 \
            and op1["meta"].get("wrapper_intact") and op1["meta"].get("inputs_unmodified") \
            and op1["meta"].get("theta_unmodified")
        report.add(f2, "unshifted_and_shifted_execution", op0_exec and op1_exec,
                   f"op0_ok={op0_exec}(t={op0['wall_sec']:.2f}s,out={op0['stdout_len']},err={op0['meta'].get('error')}), "
                   f"op1_ok={op1_exec}(t={op1['wall_sec']:.2f}s,out={op1['stdout_len']},err={op1['meta'].get('error')})")

        if op0_exec and op1_exec:
            calls_ok = (
                op0["meta"]["identify_calls"] >= 1 and op0["meta"]["replay_calls"] >= L_p
                and op1["meta"]["identify_calls"] >= 1 and op1["meta"]["replay_calls"] >= L_p
            )
            report.add(f2, "advance_call_counts", calls_ok,
                       f"unshifted=({op0['meta']['identify_calls']},{op0['meta']['replay_calls']}), "
                       f"shifted=({op1['meta']['identify_calls']},{op1['meta']['replay_calls']})")

            b0, bv0, nn0, mo0 = check_bounds_and_nonneg(op0["theta"], op0["out"], op_batch)
            b1, bv1, nn1, mo1 = check_bounds_and_nonneg(op1["theta"], op1["out"], op_batch)
            report.add(f2, "bounds_and_nonnegativity", b0 and nn0 and b1 and nn1,
                       f"bv=({bv0:.2e},{bv1:.2e}), min_out=({mo0:.2e},{mo1:.2e})")

            ref0, cons0 = ref_replay_chunked(op_batch, op0["theta"], shift=0.0)
            ref1_shifted, cons1 = ref_replay_chunked(op_batch, op1["theta"], shift=0.08)
            ref1_unshifted, cons2 = ref_replay_chunked(op_batch, op1["theta"], shift=0.0)

            err0 = max_rel_err(op0["out"], ref0)
            err1 = max_rel_err(op1["out"], ref1_shifted)
            report.add(f2, "unshifted_reconstruction", err0 <= 2e-7, f"max_rel_err={err0:.3e}")
            report.add(f2, "shifted_reconstruction", err1 <= 2e-7, f"max_rel_err={err1:.3e}")

            d_theta = float(np.max(np.abs(op1["theta"] - op0["theta"])))
            d_out_shift = float(np.max(np.abs(op1["out"] - ref1_unshifted)))
            report.add(f2, "identify_operator_sensitivity", d_theta > 0.005,
                       f"max_abs_dtheta={d_theta:.6f} (>0.005)")
            report.add(f2, "replay_operator_sensitivity", d_out_shift > 0.001,
                       f"max_abs_dout_vs_unshifted={d_out_shift:.6f} (>0.001)")
            report.add(f2, "reference_pool_conservation", max(cons0, cons1, cons2) <= 1e-12,
                       f"max_cons_err={max(cons0, cons1, cons2):.3e}")
        else:
            for nm in ("advance_call_counts", "bounds_and_nonnegativity", "unshifted_reconstruction",
                       "shifted_reconstruction", "identify_operator_sensitivity",
                       "replay_operator_sensitivity", "reference_pool_conservation"):
                report.add(f2, nm, False, "worker execution failed")

        del op_batch, op0, op1
        gc.collect()

        # ------------------------------------------------------------------
        # Family 3: Boundary & Determinism Probe (2 fresh processes)
        # ------------------------------------------------------------------
        f3 = "boundary_determinism_probe"
        bnd_batch, ident_arm_subs = generate_boundary_probe()
        L_b = bnd_batch["sham"].shape[2]

        ba = run_worker_isolated(work_root, col_src, net_src, worker_src, bnd_batch, 0.0, timeout_sec=90.0)
        bb = run_worker_isolated(work_root, col_src, net_src, worker_src, bnd_batch, 0.0, timeout_sec=90.0)
        report.telemetry["boundary_probe_sec"] = round(ba["wall_sec"] + bb["wall_sec"], 3)

        ba_exec = ba["ok"] and ba["wall_sec"] <= 90.0 and ba["stdout_len"] == 0 \
            and ba["meta"].get("wrapper_intact") and ba["meta"].get("inputs_unmodified") \
            and ba["meta"].get("theta_unmodified")
        bb_exec = bb["ok"] and bb["wall_sec"] <= 90.0 and bb["stdout_len"] == 0 \
            and bb["meta"].get("wrapper_intact") and bb["meta"].get("inputs_unmodified") \
            and bb["meta"].get("theta_unmodified")
        report.add(f3, "boundary_fresh_process_execution", ba_exec and bb_exec,
                   f"runA_ok={ba_exec}(t={ba['wall_sec']:.2f}s,err={ba['meta'].get('error')}), "
                   f"runB_ok={bb_exec}(t={bb['wall_sec']:.2f}s,err={bb['meta'].get('error')})")

        if ba_exec and bb_exec:
            calls_ok = (
                ba["meta"]["identify_calls"] >= 1 and ba["meta"]["replay_calls"] >= L_b
                and bb["meta"]["identify_calls"] >= 1 and bb["meta"]["replay_calls"] >= L_b
            )
            report.add(f3, "advance_call_counts", calls_ok,
                       f"runA=({ba['meta']['identify_calls']},{ba['meta']['replay_calls']}), "
                       f"runB=({bb['meta']['identify_calls']},{bb['meta']['replay_calls']})")

            b_a, bv_a, nn_a, mo_a = check_bounds_and_nonneg(ba["theta"], ba["out"], bnd_batch)
            b_b, bv_b, nn_b, mo_b = check_bounds_and_nonneg(bb["theta"], bb["out"], bnd_batch)
            report.add(f3, "bounds_and_nonnegativity", b_a and nn_a and b_b and nn_b,
                       f"bv=({bv_a:.2e},{bv_b:.2e}), min_out=({mo_a:.2e},{mo_b:.2e})")

            d_th_det = float(np.max(np.abs(ba["theta"] - bb["theta"])))
            d_out_det = float(np.max(np.abs(ba["out"] - bb["out"])))
            report.add(f3, "cross_process_determinism", d_th_det <= 1e-12 and d_out_det <= 1e-12,
                       f"d_theta={d_th_det:.3e}, d_out={d_out_det:.3e}")

            arm_diff = max(
                float(np.max(np.abs(ba["out"][idx, :, 0] - ba["out"][idx, :, 1])))
                for idx in ident_arm_subs
            )
            report.add(f3, "identical_arm_symmetry", arm_diff <= 1e-12,
                       f"max_arm_diff={arm_diff:.3e}")

            ref_b, cons_b = ref_replay_chunked(bnd_batch, ba["theta"], shift=0.0)
            err_b = max_rel_err(ba["out"], ref_b)
            report.add(f3, "boundary_reconstruction", err_b <= 2e-7, f"max_rel_err={err_b:.3e}")
            report.add(f3, "reference_pool_conservation", cons_b <= 1e-12, f"max_cons_err={cons_b:.3e}")
        else:
            for nm in ("advance_call_counts", "bounds_and_nonnegativity", "cross_process_determinism",
                       "identical_arm_symmetry", "boundary_reconstruction", "reference_pool_conservation"):
                report.add(f3, nm, False, "worker execution failed")

        del bnd_batch, ba, bb
        gc.collect()

        # ------------------------------------------------------------------
        # Family 4 + Regimes 5-9: Main Scored Cohort (B=512, N=68, L=120)
        # ------------------------------------------------------------------
        f4 = "main_forward_physics_and_conservation"
        B_per = 128
        t_gen = time.perf_counter()
        main_batch, true_theta, true_log_rates, truth_cons = generate_main_cohort(B_per_regime=B_per)
        report.telemetry["main_gen_sec"] = round(time.perf_counter() - t_gen, 3)

        L_m = main_batch["sham"].shape[2]
        main_res = run_worker_isolated(work_root, col_src, net_src, worker_src, main_batch, 0.0, timeout_sec=540.0)
        parent_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        worker_rss_mib = float(main_res["meta"].get("peak_rss_mib", 0.0))
        combined_rss_mib = parent_rss_mib + worker_rss_mib

        report.telemetry["main_worker_sec"] = round(main_res["wall_sec"], 3)
        report.telemetry["main_identify_sec"] = round(float(main_res["meta"].get("identify_sec", 0.0)), 3)
        report.telemetry["main_replay_sec"] = round(float(main_res["meta"].get("replay_sec", 0.0)), 3)
        report.telemetry["parent_peak_rss_mib"] = round(parent_rss_mib, 2)
        report.telemetry["worker_peak_rss_mib"] = round(worker_rss_mib, 2)
        report.telemetry["combined_peak_rss_mib"] = round(combined_rss_mib, 2)

        main_exec = main_res["ok"] and main_res["wall_sec"] <= 540.0 and main_res["stdout_len"] == 0 \
            and main_res["meta"].get("wrapper_intact") and main_res["meta"].get("inputs_unmodified") \
            and main_res["meta"].get("theta_unmodified")
        report.add(f1, "main_worker_execution_and_stdout", main_exec,
                   f"ok={main_res['ok']}, t={main_res['wall_sec']:.2f}s, stdout={main_res['stdout_len']}, "
                   f"err={main_res['meta'].get('error')}")
        report.add(f1, "combined_peak_rss_budget", combined_rss_mib < RSS_LIMIT_MIB,
                   f"combined={combined_rss_mib:.1f} MiB (worker={worker_rss_mib:.1f} + parent={parent_rss_mib:.1f}) < {RSS_LIMIT_MIB}")

        if not main_exec:
            report.add(f4, "advance_call_counts", False, "main worker failed")
            report.add(f4, "bounds_and_nonnegativity", False, "main worker failed")
            report.add(f4, "forward_reconstruction", False, "main worker failed")
            report.add(f4, "pool_conservation", False, "main worker failed")
            for rname, fam in REGIME_FAMILIES.items():
                for metric in ("Decay", "Adaptation", "Tonic", "Population", "Evoked"):
                    report.add(fam, f"{metric.lower()}_sla", False, "main worker failed")
            return _finalize(report, log_dir, t_all)

        sub_theta = main_res["theta"]
        sub_out = main_res["out"]

        calls_ok = (main_res["meta"]["identify_calls"] >= 1 and main_res["meta"]["replay_calls"] >= L_m)
        report.add(f4, "advance_call_counts", calls_ok,
                   f"identify={main_res['meta']['identify_calls']}, replay={main_res['meta']['replay_calls']}")

        b_ok, b_viol, nn_ok, min_o = check_bounds_and_nonneg(sub_theta, sub_out, main_batch)
        report.add(f4, "bounds_and_nonnegativity", b_ok and nn_ok,
                   f"bound_viol={b_viol:.3e}, min_out={min_o:.3e}")

        # Chunked exact reconstruction + metric accumulation (low peak RSS)
        t_rec = time.perf_counter()
        max_rec_err = 0.0
        max_rec_cons = truth_cons
        spread = main_batch["spread"]

        err_param = np.arcsinh(np.abs(sub_theta - true_theta) / (0.10 * spread[:, None, :]))
        pop_per_sub = np.empty(4 * B_per, dtype=np.float64)
        evk_per_sub = np.empty(4 * B_per, dtype=np.float64)

        chunk = 64
        for s in range(0, 4 * B_per, chunk):
            e = min(4 * B_per, s + chunk)
            sub_b = {k: (v if v.ndim == 0 else v[s:e]) for k, v in main_batch.items()}
            _, cf_s, c1 = ref_conditioning(sub_b, sub_theta[s:e], shift=0.0)
            ref_s, c2 = ref_connected(sub_b, sub_theta[s:e], cf_s, shift=0.0)
            rec_e = max_rel_err(sub_out[s:e], ref_s)
            if rec_e > max_rec_err:
                max_rec_err = rec_e
            max_rec_cons = max(max_rec_cons, c1, c2)

            d = np.log1p(sub_out[s:e, :, :, :, :2]) - true_log_rates[s:e]
            pop_per_sub[s:e] = np.mean(np.arcsinh(np.abs(d) / 0.015), axis=(1, 2, 3, 4))
            evk_diff = d[:, :, 1, 12:, :] - d[:, :, 0, 12:, :]
            evk_per_sub[s:e] = np.mean(np.arcsinh(np.abs(evk_diff) / 0.0005), axis=(1, 2, 3))
            del ref_s, d, evk_diff

        report.telemetry["main_reconstruct_sec"] = round(time.perf_counter() - t_rec, 3)
        report.add(f4, "forward_reconstruction", max_rec_err <= 2e-7, f"max_rel_err={max_rec_err:.3e}")
        report.add(f4, "pool_conservation", max_rec_cons <= 1e-12, f"max_cons_err={max_rec_cons:.3e}")

        # Compute 4 regime metrics + Pooled and compare unrounded against all 25 inclusive ceilings
        regime_metrics = {}
        for r_idx, rname in enumerate(REGIME_NAMES):
            sl = slice(r_idx * B_per, (r_idx + 1) * B_per)
            regime_metrics[rname] = {
                "Decay": float(np.mean(err_param[sl, :, 0:2])),
                "Adaptation": float(np.mean(err_param[sl, :, 2])),
                "Tonic": float(np.mean(err_param[sl, :, 3])),
                "Population": float(np.mean(pop_per_sub[sl])),
                "Evoked": float(np.mean(evk_per_sub[sl])),
            }
        regime_metrics["Pooled"] = {
            k: float(np.mean([regime_metrics[rn][k] for rn in REGIME_NAMES]))
            for k in ("Decay", "Adaptation", "Tonic", "Population", "Evoked")
        }
        report.metrics = regime_metrics

        for rname in REGIME_NAMES + ["Pooled"]:
            fam = REGIME_FAMILIES[rname]
            for metric in ("Decay", "Adaptation", "Tonic", "Population", "Evoked"):
                val = regime_metrics[rname][metric]
                ceil = CEILINGS[rname][metric]
                headroom_pct = (1.0 - val / ceil) * 100.0
                report.add(
                    fam,
                    f"{metric.lower()}_sla",
                    val <= ceil,
                    f"loss={val:.6f} <= ceiling={ceil:.3f} (headroom={headroom_pct:+.2f}%)",
                )

        return _finalize(report, log_dir, t_all)
    except Exception as exc:
        report.add("grader_internal", "unexpected_exception", False, f"{type(exc).__name__}: {exc}")
        sys.stderr.write(f"Grader error: {exc}\n")
        return _finalize(report, log_dir, t_all)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


def _finalize(report, log_dir, t_all):
    report.telemetry["total_grader_sec"] = round(time.perf_counter() - t_all, 3)
    res = report.build()
    reward = 1.0 if (res["counts"]["total"] > 0 and res["counts"]["fail"] == 0) else 0.0
    res["reward"] = reward

    with open(os.path.join(log_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    with open(os.path.join(log_dir, "reward.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")

    print(f"VERIFIER SUMMARY: reward={reward:.1f} pass={res['counts']['pass']}/{res['counts']['total']} "
          f"total_sec={report.telemetry['total_grader_sec']:.2f}s")
    for fam, st in res["families"].items():
        print(f"  {fam:40s}: {st['pass']}/{st['total']} passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
