"""Deterministic 50-receiver streaming displacement phantom."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d

FAMILIES = ("Recovery", "Alternans", "Reflection", "Reposition")
BANK_OF_RX = np.arange(50, dtype=np.int64) // 10
BANK_X = (np.arange(5, dtype=np.float64) - 2.0) / 2.0
BANK_Q = BANK_X ** 2 - 0.5
assert abs(BANK_X.sum()) < 1e-12 and abs(BANK_Q.sum()) < 1e-12 and abs((BANK_X * BANK_Q).sum()) < 1e-12

_G_IDX = np.arange(-6, 7, dtype=np.float64)
_G_KERN_SHARED = np.exp(-0.5 * (_G_IDX / 1.5) ** 2)
_G_KERN_SHARED /= _G_KERN_SHARED.sum()
_G_KERN_EXTRA = np.exp(-0.5 * (_G_IDX / 1.25) ** 2)
_G_KERN_EXTRA /= _G_KERN_EXTRA.sum()

_TAU = np.arange(-32, 33, dtype=np.float64)
_FFT_N = 128
_OMEGA = 2.0 * math.pi * np.arange(_FFT_N // 2 + 1, dtype=np.float64) / _FFT_N

ALL_BANK_PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]


@dataclass(frozen=True)
class SessionSpec:
    session_id: int
    family: str
    pacing: str
    interference: str
    seed: int


def build_specs(master_seed: int, n_per_stratum=(8, 8, 12, 12)) -> list[SessionSpec]:
    rng = np.random.default_rng(master_seed)
    strata = (
        ("Fast", "Sparse", n_per_stratum[0]),
        ("Fast", "Dense", n_per_stratum[1]),
        ("Long", "Sparse", n_per_stratum[2]),
        ("Long", "Dense", n_per_stratum[3]),
    )
    specs = []
    sid = 0
    for fam in FAMILIES:
        for pac, interf, rep in strata:
            for _ in range(rep):
                specs.append(SessionSpec(sid, fam, pac, interf, int(rng.integers(1, 2**31 - 1))))
                sid += 1
    return specs


def _make_unit_mode(rng: np.random.Generator) -> np.ndarray:
    freq = rng.uniform(0.43, 0.86, size=(50, 1))
    width = rng.uniform(5.0, 9.0, size=(50, 1))
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(50, 1))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(50, 1))
    amp = signs * rng.uniform(0.45, 1.55, size=(50, 1))
    mode = amp * np.exp(-0.5 * (_TAU[None, :] / width) ** 2) * np.cos(freq * _TAU[None, :] + phase)
    mode[:, 0] = 0.0
    mode[:, -1] = 0.0
    mode /= float(np.linalg.norm(mode))
    return mode


def _make_kernel(rng: np.random.Generator) -> np.ndarray:
    K = np.zeros((2, 2, 50, 65), dtype=np.float64)
    common = _make_unit_mode(rng)
    norms = np.empty(2, dtype=np.float64)
    for b in range(2):
        raw = _make_unit_mode(rng) + 0.55 * common
        norm_b = float(rng.uniform(71.0, 76.0))
        norms[b] = norm_b
        K[b, 0] = raw * (norm_b / float(np.linalg.norm(raw)))
    s0 = float(rng.choice(np.array([-1.0, 1.0])))
    signs = (s0, -s0)
    for b in range(2):
        alpha_b = float(rng.uniform(0.33, 0.52))
        extra = _make_unit_mode(rng)
        K[b, 1] = signs[b] * alpha_b * K[b, 0] + (0.46 * norms[b]) * extra
    K[..., 0] = 0.0
    K[..., -1] = 0.0
    return K


def kernel_fft(K: np.ndarray) -> np.ndarray:
    return np.fft.rfft(K, n=_FFT_N, axis=-1)


def active_response_single_vib(
    K_fft_b: np.ndarray, G_b: np.ndarray, tau_b: np.ndarray, phi_b: np.ndarray
) -> np.ndarray:
    """Single vibration b: K_fft_b (2, 50, 65), G_b/tau_b/phi_b (5,). Returns (2, 50, 65)."""
    tau_rx = tau_b[BANK_OF_RX][None, :, None]
    phi_rx = phi_b[BANK_OF_RX][None, :, None]
    G_rx = G_b[BANK_OF_RX][None, :, None]
    mult = np.exp(1j * (phi_rx - _OMEGA[None, None, :] * tau_rx))
    mult[..., 0] = np.cos(phi_rx[..., 0])
    mult[..., -1] = np.cos(phi_rx[..., 0] - math.pi * tau_rx[..., 0])
    H = np.fft.irfft(K_fft_b * mult, n=_FFT_N, axis=-1)[..., :65]
    H *= G_rx
    H[..., 0] = 0.0
    H[..., -1] = 0.0
    return H


def _add_packet(sig: np.ndarray, pkt: np.ndarray, center: float) -> None:
    n = sig.shape[1]
    j = int(math.floor(center))
    f = center - j
    for idx, w in ((j, 1.0 - f), (j + 1, f)):
        if w == 0.0:
            continue
        start = idx - 32
        end = start + 65
        s0 = max(0, start)
        s1 = min(n, end)
        if s0 < s1:
            sig[:, s0:s1] += w * pkt[:, (s0 - start):(s1 - start)]


def _make_motion_block(length: int, W: np.ndarray, kern: np.ndarray, env_lo_hi: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    n_modes = W.shape[1]
    t = np.arange(length, dtype=np.float64)
    z_white = rng.normal(size=(n_modes, length))
    z_smooth = convolve1d(z_white, kern, axis=1, mode="reflect")
    env = np.empty((n_modes, length), dtype=np.float64)
    emin, emax = env_lo_hi
    for m in range(n_modes):
        lo = float(rng.uniform(emin, emin + 0.45 * (emax - emin)))
        hi = float(rng.uniform(max(lo + 0.35, emin + 0.25 * (emax - emin)), emax))
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        w_env = float(rng.uniform(0.002, 0.011))
        phi_env = float(rng.uniform(0.0, 2.0 * math.pi))
        env[m] = np.clip(mid + half * np.sin(w_env * t + phi_env), emin, emax)
    return W @ (env * z_smooth)


def _make_background(
    length: int,
    sigma_rx: np.ndarray,
    W_shared: np.ndarray,
    W_extra: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    bg = sigma_rx * rng.normal(size=(50, length))
    bg += _make_motion_block(length, W_shared, _G_KERN_SHARED, (0.55, 5.2), rng)
    if W_extra is not None:
        bg += _make_motion_block(length, W_extra, _G_KERN_EXTRA, (1.4, 5.8), rng)
    sin_freq = float(rng.uniform(0.005, 0.014))
    sin_std = float(rng.uniform(0.25, 2.0))
    sin_amp = rng.normal(0.0, sin_std, size=(50, 1))
    sin_phi = float(rng.uniform(0.0, 2.0 * math.pi))
    bg += sin_amp * np.cos(sin_freq * t[None, :] + sin_phi)
    return bg


def _sample_epoch_pacing_and_controls(spec: SessionSpec, epoch: int, rng: np.random.Generator, session_state: dict):
    count = 12
    lo_rr, hi_rr = (108.0, 148.0) if spec.pacing == "Fast" else (157.0, 235.0)
    r0 = float(rng.uniform(90.0, 135.0))
    k_idx = np.arange(count, dtype=np.float64)

    if spec.family == "Recovery":
        rr_start = float(rng.uniform(lo_rr, lo_rr + 0.22 * (hi_rr - lo_rr)))
        rr_end = float(rng.uniform(lo_rr + 0.65 * (hi_rr - lo_rr), hi_rr))
        tau = float(rng.uniform(2.2, 5.5))
        u = (1.0 - np.exp(-np.arange(count - 1, dtype=np.float64) / tau)) / (1.0 - math.exp(-10.0 / tau))
        rr = np.maximum.accumulate(np.clip(rr_start + (rr_end - rr_start) * u, lo_rr, hi_rr))
        base_s = float(rng.uniform(-0.22, 0.22))
        base_d = float(rng.uniform(-0.22, 0.22))
        amp_s = float(rng.uniform(0.35, 0.68)) * (0.78 ** epoch)
        amp_d = float(rng.uniform(0.30, 0.62)) * (0.78 ** epoch)
        s = base_s + session_state["rec_sign_s"] * amp_s * np.exp(-k_idx / tau) + rng.normal(0.0, 0.08, size=count)
        d = base_d + session_state["rec_sign_d"] * amp_d * np.exp(-k_idx / tau) + rng.normal(0.0, 0.08, size=count)
    elif spec.family == "Alternans":
        low_bound = 108.0 if spec.pacing == "Fast" else 158.0
        hi_lo = 124.0 if spec.pacing == "Fast" else 186.0
        hi_hi = 148.0 if spec.pacing == "Fast" else 235.0
        phase = int(rng.integers(0, 2))
        rr = np.empty(count - 1, dtype=np.float64)
        for m in range(count - 1):
            rr[m] = (low_bound + float(rng.uniform(0.0, 1.5))) if (m + phase) % 2 == 0 else float(rng.uniform(hi_lo, hi_hi))
        rr = np.clip(rr, lo_rr, hi_rr)
        slow_s = float(rng.uniform(-0.25, 0.25)) + 0.14 * np.sin(0.32 * k_idx + float(rng.uniform(0, 6.28)))
        slow_d = float(rng.uniform(-0.25, 0.25)) + 0.14 * np.cos(0.28 * k_idx + float(rng.uniform(0, 6.28)))
        parity = np.where((np.arange(count) % 2) == 0, 1.0, -1.0)
        s = slow_s + session_state["alt_sign_s"] * float(rng.uniform(0.38, 0.62)) * parity + rng.normal(0.0, 0.06, size=count)
        d = slow_d + session_state["alt_sign_d"] * float(rng.uniform(0.28, 0.54)) * parity + rng.normal(0.0, 0.06, size=count)
    else:
        mid_rr = float(rng.uniform(lo_rr + 0.18 * (hi_rr - lo_rr), hi_rr - 0.18 * (hi_rr - lo_rr)))
        swing_rr = float(rng.uniform(0.08, 0.24)) * (hi_rr - lo_rr)
        rr = mid_rr + swing_rr * np.sin(float(rng.uniform(0.22, 0.65)) * np.arange(count - 1) + float(rng.uniform(0, 6.28)))
        rr += rng.normal(0.0, 0.06 * (hi_rr - lo_rr), size=count - 1)
        rr = np.clip(rr, lo_rr, hi_rr)
        s = float(rng.uniform(-0.30, 0.30)) + float(rng.uniform(0.20, 0.48)) * np.sin(float(rng.uniform(0.20, 0.55)) * k_idx + float(rng.uniform(0, 6.28))) + rng.normal(0.0, 0.16, size=count)
        d = float(rng.uniform(-0.30, 0.30)) + float(rng.uniform(0.20, 0.48)) * np.cos(float(rng.uniform(0.20, 0.55)) * k_idx + float(rng.uniform(0, 6.28))) + rng.normal(0.0, 0.16, size=count)

    s = np.clip(s, -0.96, 0.96)
    d = np.clip(d, -0.96, 0.96)
    r = np.empty(count, dtype=np.float64)
    r[0] = r0
    r[1:] = r0 + np.cumsum(rr)
    N = int(math.floor(r[-1] + float(rng.uniform(126.0, 160.0))))
    assert 125.0 <= (N - r[-1]) <= 160.0
    return r, s, d, N


def generate_session(spec: SessionSpec) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(spec.seed)
    K = _make_kernel(rng)
    K_fft = kernel_fft(K)

    G = np.ones((2, 5), dtype=np.float64)
    tau = np.zeros((2, 5), dtype=np.float64)
    phi = np.zeros((2, 5), dtype=np.float64)
    L_post = 0.0
    U_post = 0.0
    prev_r_global = None
    global_offset = 0

    session_state = {
        "rec_sign_s": float(rng.choice(np.array([-1.0, 1.0]))),
        "rec_sign_d": float(rng.choice(np.array([-1.0, 1.0]))),
        "alt_sign_s": float(rng.choice(np.array([-1.0, 1.0]))),
        "alt_sign_d": float(rng.choice(np.array([-1.0, 1.0]))),
        "rep_sign": float(rng.choice(np.array([-1.0, 1.0]))),
        "ref_prob": float(rng.uniform(0.80, 0.90)) if spec.family == "Reflection" else float(rng.uniform(0.20, 0.35)),
    }

    epochs_out = []

    for e in range(4):
        if e == 0:
            switched = (0, 1, 2, 3, 4)
        else:
            switched = ALL_BANK_PAIRS[int(rng.integers(0, len(ALL_BANK_PAIRS)))]

        for j in switched:
            for b in range(2):
                if spec.family == "Reposition":
                    G[b, j] = float(rng.uniform(0.68, 0.74)) if rng.random() < 0.5 else float(rng.uniform(1.26, 1.32))
                    tau[b, j] = float(rng.uniform(-2.20, -1.55)) if rng.random() < 0.5 else float(rng.uniform(1.55, 2.20))
                    phi[b, j] = float(rng.uniform(-1.10, -0.70)) if rng.random() < 0.5 else float(rng.uniform(0.70, 1.10))
                else:
                    G[b, j] = float(rng.uniform(0.68, 1.32))
                    tau[b, j] = float(rng.uniform(-2.20, 2.20))
                    phi[b, j] = float(rng.uniform(-1.10, 1.10))

        H0 = np.stack([active_response_single_vib(K_fft[b], G[b], tau[b], phi[b]) for b in range(2)])

        sigma_rx = rng.uniform(0.38, 2.59, size=(50, 1))
        W_shared = rng.normal(0.0, 1.0, size=(50, 4))
        W_extra = rng.normal(0.0, 1.0, size=(50, 2))

        quiet = _make_background(1600, sigma_rx, W_shared, None, rng)
        sw_mask = np.isin(BANK_OF_RX, switched)
        quiet[sw_mask, 1248:1313] += 1.2 * (H0[0, 0, sw_mask, :] + H0[1, 0, sw_mask, :])
        quiet[sw_mask, 1448:1513] += 1.2 * (H0[0, 0, sw_mask, :] - H0[1, 0, sw_mask, :])

        # Pilot window interference (50% broadband, 50% in-band modulated cosine)
        t_win = np.arange(65, dtype=np.float64)
        for win_start in (1248, 1448):
            k_int = int(rng.integers(0, 4)) if spec.interference == "Sparse" else int(rng.integers(6, 10))
            if k_int > 0:
                rxs = rng.choice(50, size=k_int, replace=False)
                for rx in rxs:
                    if rng.random() < 0.5:
                        p_std = float(rng.uniform(4.0, 8.0))
                        quiet[rx, win_start:win_start + 65] += rng.normal(0.0, p_std, size=65)
                    else:
                        tc = float(rng.uniform(18.0, 46.0))
                        w = float(rng.uniform(6.0, 10.0))
                        om = float(rng.uniform(0.43, 0.86))
                        amp = float(rng.choice(np.array([-1.0, 1.0])) * rng.uniform(6.0, 12.0))
                        psi = float(rng.uniform(0.0, 2.0 * math.pi))
                        quiet[rx, win_start:win_start + 65] += amp * np.exp(-0.5 * ((t_win - tc) / w) ** 2) * np.cos(om * (t_win - tc) + psi)

        # Intra-epoch chest-tilt drift (6-DOF zero-mean across 5 banks)
        if spec.family == "Reposition":
            dtau1 = float(rng.choice(np.array([-1.0, 1.0])) * rng.uniform(0.45, 0.80))
            dtau2 = float(rng.choice(np.array([-1.0, 1.0])) * rng.uniform(0.35, 0.60))
            dG1 = float(rng.choice(np.array([-1.0, 1.0])) * rng.uniform(0.14, 0.22))
            dG2 = float(rng.choice(np.array([-1.0, 1.0])) * rng.uniform(0.10, 0.18))
            dphi1 = float(rng.choice(np.array([-1.0, 1.0])) * rng.uniform(0.28, 0.50))
            dphi2 = float(rng.choice(np.array([-1.0, 1.0])) * rng.uniform(0.20, 0.38))
        else:
            dtau1 = float(rng.uniform(-0.55, 0.55))
            dtau2 = float(rng.uniform(-0.45, 0.45))
            dG1 = float(rng.uniform(-0.18, 0.18))
            dG2 = float(rng.uniform(-0.14, 0.14))
            dphi1 = float(rng.uniform(-0.38, 0.38))
            dphi2 = float(rng.uniform(-0.30, 0.30))

        dtau_bank = dtau1 * BANK_X + dtau2 * BANK_Q
        dG_bank = dG1 * BANK_X + dG2 * BANK_Q
        dphi_bank = dphi1 * BANK_X + dphi2 * BANK_Q

        r, s, d, N = _sample_epoch_pacing_and_controls(spec, e, rng, session_state)
        radar = _make_background(N, sigma_rx, W_shared, W_extra, rng)

        p_traj = np.empty(12, dtype=np.float64)
        if spec.family == "Reposition":
            sgn = session_state["rep_sign"] * (1.0 if (e % 2 == 0) else -1.0)
            p_traj[0] = sgn * float(rng.uniform(0.84, 1.0))
        else:
            p_traj[0] = float(rng.uniform(-1.0, 1.0))
        for k in range(1, 12):
            p_traj[k] = float(np.clip(p_traj[k - 1] + rng.uniform(-0.29, 0.29), -1.0, 1.0))

        for k in range(12):
            r_glob = global_offset + float(r[k])
            if prev_r_global is None:
                L_k, U_k, rho_k = 0.0, 0.0, 0.0
            else:
                dr = r_glob - prev_r_global
                L_k = math.exp(-dr / 580.0) * L_post
                U_k = math.exp(-dr / 310.0) * U_post
                rho_k = float(np.clip((160.0 - dr) / 55.0, -1.5, 1.5))


            g_k = float(rng.uniform(0.85, 1.22))
            p_k = float(p_traj[k])
            s_k = float(s[k])
            d_k = float(d[k])
            r_k = float(r[k])

            A = 0.56 * s_k + 0.28 * L_k + 0.11 * U_k - 0.09 * s_k * L_k + 0.06 * rho_k
            B = 0.60 * d_k + 0.24 * U_k - 0.14 * L_k + 0.08 * d_k * U_k - 0.11 * rho_k
            c0 = r_k + 16.0 - 5.2 * s_k + 2.4 * d_k + 4.5 * L_k - 3.2 * U_k - 1.8 * rho_k + 1.2 * s_k * L_k
            c1 = c0 + 55.0 + 12.5 * B - 5.2 * A + 1.8 * A * B
            a0 = g_k * (1.0 + 0.35 * A + 0.06 * A * A)
            a1 = 0.70 * g_k * (1.0 - 0.35 * A + 0.05 * B)


            u0 = float(np.clip(c0 / N, 0.0, 1.0))
            u1 = float(np.clip(c1 / N, 0.0, 1.0))
            H_c0 = active_response_single_vib(K_fft[0], G[0] * np.exp(u0 * dG_bank), tau[0] + u0 * dtau_bank, phi[0] + u0 * dphi_bank)
            H_c1 = active_response_single_vib(K_fft[1], G[1] * np.exp(u1 * dG_bank), tau[1] + u1 * dtau_bank, phi[1] + u1 * dphi_bank)
            _add_packet(radar, a0 * (H_c0[0] + p_k * H_c0[1]), c0)
            _add_packet(radar, a1 * (H_c1[0] + p_k * H_c1[1]), c1)

            if rng.random() < session_state["ref_prob"]:
                d_ref = float(rng.uniform(40.0, 68.0))
                gam = float(rng.uniform(0.38, 0.72))
                p_ref = float(rng.uniform(-1.0, 1.0))
                cr0 = c0 + d_ref
                cr1 = c1 + d_ref
                ur0 = float(np.clip(cr0 / N, 0.0, 1.0))
                ur1 = float(np.clip(cr1 / N, 0.0, 1.0))
                Hr0 = active_response_single_vib(K_fft[0], G[0] * np.exp(ur0 * dG_bank), tau[0] + ur0 * dtau_bank, phi[0] + ur0 * dphi_bank)
                Hr1 = active_response_single_vib(K_fft[1], G[1] * np.exp(ur1 * dG_bank), tau[1] + ur1 * dtau_bank, phi[1] + ur1 * dphi_bank)
                _add_packet(radar, (gam * a0) * (Hr0[0] + p_ref * Hr0[1]), cr0)
                _add_packet(radar, (gam * a1) * (Hr1[0] + p_ref * Hr1[1]), cr1)

            L_post = L_k + 0.44 * s_k + 0.09 * s_k * U_k - 0.12 * (L_k ** 3)
            U_post = U_k + 0.56 * d_k - 0.10 * s_k * L_k - 0.14 * (U_k ** 3)
            prev_r_global = r_glob

        # Advance bank state to end of epoch (u = 1.0)
        G = G * np.exp(dG_bank)[None, :]
        tau = tau + dtau_bank[None, :]
        phi = phi + dphi_bank[None, :]

        # Broadband driven bursts
        n_bb = int(rng.integers(1, 3)) if spec.interference == "Sparse" else int(rng.integers(4, 7))
        for _ in range(n_bb):
            t0 = int(rng.integers(0, N - 41 + 1))
            rxs = rng.choice(50, size=4, replace=False)
            b_std = float(rng.uniform(3.0, 6.0))
            radar[rxs, t0:t0 + 41] += rng.normal(0.0, b_std, size=(4, 41))

        # In-band coherent bursts (55 samples on 6 receivers, cardiac freq 0.43..0.86)
        n_ib = int(rng.integers(1, 4)) if spec.interference == "Sparse" else int(rng.integers(5, 9))
        t_ib = np.arange(-27, 28, dtype=np.float64)
        for _ in range(n_ib):
            tc = int(rng.integers(27, N - 27))
            rxs = rng.choice(50, size=6, replace=False)
            w = float(rng.uniform(6.0, 10.0))
            om = float(rng.uniform(0.43, 0.86))
            s_ib = float(rng.uniform(5.5, 10.5))
            amps = rng.normal(0.0, s_ib, size=(6, 1))
            psis = rng.uniform(0.0, 2.0 * math.pi, size=(6, 1))
            env = np.exp(-0.5 * (t_ib[None, :] / w) ** 2)
            radar[rxs, tc - 27:tc + 28] += amps * env * np.cos(om * t_ib[None, :] + psis)

        global_offset += N
        epochs_out.append({
            "radar": np.ascontiguousarray(radar, dtype=np.float64),
            "quiet": np.ascontiguousarray(quiet, dtype=np.float64),
            "count": 12,
            "truth": np.column_stack([r, s, d]).astype(np.float64),
            "N": N,
        })

    return K, epochs_out
