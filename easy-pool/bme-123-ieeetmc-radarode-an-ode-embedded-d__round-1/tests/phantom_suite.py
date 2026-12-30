"""Independent synthetic cardiac phantom workload generator.

Strictly follows the physical, statistical, and factorial specification in CONTRACT.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import convolve1d

FAMILIES: Tuple[str, ...] = ("Recovery", "Alternans", "Reflection", "Reposition")
SWITCHED_BANKS: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),
    (0, 2),
    (1, 3),
    (0, 4),
)
BANK_OF_RX = np.arange(50, dtype=np.int64) // 10

_G_IDX = np.arange(-6, 7, dtype=np.float64)
_G_KERN = np.exp(-0.5 * (_G_IDX / 1.5) ** 2)
_G_KERN /= _G_KERN.sum()

_TAU = np.arange(-32, 33, dtype=np.float64)

AXES: Tuple[str, ...] = ("R", "RR", "T", "Wave", "Cycle", "Peak")

REGIME_ORDER: Tuple[str, ...] = (
    "Recovery",
    "Alternans",
    "Reflection",
    "Reposition",
    "Sparse",
    "Dense",
    "Fast",
    "Long",
    "Fast sparse",
    "Fast dense",
    "Long sparse",
    "Long dense",
    "Pooled",
)

# Inclusive upper limits on unrounded regime means (78 checks total).
LIMITS: Dict[str, Dict[str, float]] = {
    "Recovery": {"R": 1.796, "RR": 2.687, "T": 2.112, "Wave": 0.02495, "Cycle": 0.005304, "Peak": 0.04878},
    "Alternans": {"R": 1.818, "RR": 2.723, "T": 2.104, "Wave": 0.02734, "Cycle": 0.005352, "Peak": 0.04925},
    "Reflection": {"R": 1.825, "RR": 2.737, "T": 2.147, "Wave": 0.02515, "Cycle": 0.005398, "Peak": 0.0497},
    "Reposition": {"R": 1.725, "RR": 2.605, "T": 2.019, "Wave": 0.02375, "Cycle": 0.005082, "Peak": 0.04665},
    "Sparse": {"R": 1.79, "RR": 2.689, "T": 2.094, "Wave": 0.02527, "Cycle": 0.005261, "Peak": 0.04839},
    "Dense": {"R": 1.792, "RR": 2.687, "T": 2.097, "Wave": 0.02532, "Cycle": 0.005307, "Peak": 0.0488},
    "Fast": {"R": 1.792, "RR": 2.688, "T": 2.029, "Wave": 0.03089, "Cycle": 0.005298, "Peak": 0.04868},
    "Long": {"R": 1.791, "RR": 2.688, "T": 2.14, "Wave": 0.02156, "Cycle": 0.005275, "Peak": 0.04854},
    "Fast sparse": {"R": 1.794, "RR": 2.687, "T": 2.023, "Wave": 0.03094, "Cycle": 0.005282, "Peak": 0.04845},
    "Fast dense": {"R": 1.789, "RR": 2.689, "T": 2.036, "Wave": 0.03084, "Cycle": 0.005313, "Peak": 0.04891},
    "Long sparse": {"R": 1.787, "RR": 2.689, "T": 2.142, "Wave": 0.02149, "Cycle": 0.005248, "Peak": 0.04834},
    "Long dense": {"R": 1.794, "RR": 2.686, "T": 2.137, "Wave": 0.02164, "Cycle": 0.005302, "Peak": 0.04873},
    "Pooled": {"R": 1.791, "RR": 2.688, "T": 2.095, "Wave": 0.0253, "Cycle": 0.005284, "Peak": 0.04859},
}


@dataclass(frozen=True)
class SessionSpec:
    session_id: int
    family: str       # Recovery | Alternans | Reflection | Reposition
    pacing: str       # Fast | Long
    interference: str # Sparse | Dense
    seed: int

    def regimes(self) -> Tuple[str, ...]:
        combo = f"{self.pacing} {self.interference.lower()}"
        return (self.family, self.interference, self.pacing, combo, "Pooled")


def build_suite_specs(master_seed: int = 202612309) -> List[SessionSpec]:
    """Build the 160 balanced factorial session specs (40 per family)."""
    rng = np.random.default_rng(master_seed)
    specs: List[SessionSpec] = []
    strata = (
        ("Fast", "Sparse", 8),
        ("Fast", "Dense", 8),
        ("Long", "Sparse", 12),
        ("Long", "Dense", 12),
    )
    sid = 0
    for family in FAMILIES:
        for pacing, interference, n_rep in strata:
            for _ in range(n_rep):
                seed = int(rng.integers(1, 2**31 - 1))
                specs.append(SessionSpec(sid, family, pacing, interference, seed))
                sid += 1
    assert len(specs) == 160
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


def _active_response(K: np.ndarray, G: np.ndarray, F: np.ndarray) -> np.ndarray:
    K_pad = np.pad(K, ((0, 0), (0, 0), (0, 0), (1, 1)), mode="constant", constant_values=0.0)
    dK = 0.5 * (K_pad[..., :-2] - K_pad[..., 2:])
    G_rx = G[:, BANK_OF_RX][:, None, :, None]
    F_rx = F[:, BANK_OF_RX][:, None, :, None]
    return G_rx * (K + F_rx * dK)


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


def _make_background(
    length: int,
    sigma_rx: np.ndarray,
    W_motion: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    bg = sigma_rx * rng.normal(size=(50, length))

    z_white = rng.normal(size=(4, length))
    z_smooth = convolve1d(z_white, _G_KERN, axis=1, mode="reflect")
    env = np.empty((4, length), dtype=np.float64)
    for m in range(4):
        lo = float(rng.uniform(0.55, 2.6))
        hi = float(rng.uniform(max(lo + 0.35, 1.6), 5.2))
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        w_env = float(rng.uniform(0.002, 0.011))
        phi_env = float(rng.uniform(0.0, 2.0 * math.pi))
        env[m] = np.clip(mid + half * np.sin(w_env * t + phi_env), 0.55, 5.2)
    bg += W_motion @ (env * z_smooth)

    sin_freq = float(rng.uniform(0.005, 0.014))
    sin_std = float(rng.uniform(0.25, 2.0))
    sin_amp = rng.normal(0.0, sin_std, size=(50, 1))
    sin_phi = float(rng.uniform(0.0, 2.0 * math.pi))
    bg += sin_amp * np.cos(sin_freq * t[None, :] + sin_phi)
    return bg


def _sample_epoch_pacing_and_controls(
    spec: SessionSpec,
    epoch: int,
    rng: np.random.Generator,
    session_state: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return local (r, s, d, N) for 12 beats in one epoch."""
    count = 12
    lo_rr, hi_rr = (108.0, 148.0) if spec.pacing == "Fast" else (157.0, 235.0)
    r0 = float(rng.uniform(90.0, 135.0))
    k_idx = np.arange(count, dtype=np.float64)

    if spec.family == "Recovery":
        rr_start = float(rng.uniform(lo_rr, lo_rr + 0.22 * (hi_rr - lo_rr)))
        rr_end = float(rng.uniform(lo_rr + 0.65 * (hi_rr - lo_rr), hi_rr))
        tau = float(rng.uniform(2.2, 5.5))
        u = (1.0 - np.exp(-np.arange(count - 1, dtype=np.float64) / tau)) / (1.0 - math.exp(-10.0 / tau))
        rr = rr_start + (rr_end - rr_start) * u
        # Strictly monotonic within-epoch ramp
        rr = np.maximum.accumulate(np.clip(rr, lo_rr, hi_rr))

        tr_sign_s = session_state["rec_sign_s"]
        tr_sign_d = session_state["rec_sign_d"]
        base_s = float(rng.uniform(-0.22, 0.22))
        base_d = float(rng.uniform(-0.22, 0.22))
        amp_s = float(rng.uniform(0.35, 0.68)) * (0.78 ** epoch)
        amp_d = float(rng.uniform(0.30, 0.62)) * (0.78 ** epoch)
        s = base_s + tr_sign_s * amp_s * np.exp(-k_idx / tau) + rng.normal(0.0, 0.08, size=count)
        d = base_d + tr_sign_d * amp_d * np.exp(-k_idx / tau) + rng.normal(0.0, 0.08, size=count)

    elif spec.family == "Alternans":
        low_bound = 108.0 if spec.pacing == "Fast" else 158.0
        hi_lo = 124.0 if spec.pacing == "Fast" else 186.0
        hi_hi = 148.0 if spec.pacing == "Fast" else 235.0
        phase = int(rng.integers(0, 2))
        rr = np.empty(count - 1, dtype=np.float64)
        for m in range(count - 1):
            if (m + phase) % 2 == 0:
                rr[m] = low_bound + float(rng.uniform(0.0, 1.5))
            else:
                rr[m] = float(rng.uniform(hi_lo, hi_hi))
        rr = np.clip(rr, lo_rr, hi_rr)

        alt_sign_s = session_state["alt_sign_s"]
        alt_sign_d = session_state["alt_sign_d"]
        slow_s = float(rng.uniform(-0.25, 0.25)) + 0.14 * np.sin(0.32 * k_idx + float(rng.uniform(0, 6.28)))
        slow_d = float(rng.uniform(-0.25, 0.25)) + 0.14 * np.cos(0.28 * k_idx + float(rng.uniform(0, 6.28)))
        alt_s = float(rng.uniform(0.38, 0.62))
        alt_d = float(rng.uniform(0.28, 0.54))
        parity = np.where((np.arange(count) % 2) == 0, 1.0, -1.0)
        s = slow_s + alt_sign_s * alt_s * parity + rng.normal(0.0, 0.06, size=count)
        d = slow_d + alt_sign_d * alt_d * parity + rng.normal(0.0, 0.06, size=count)

    else:
        # Reflection and Reposition: smooth + beat-to-beat pacing and controls
        mid_rr = float(rng.uniform(lo_rr + 0.18 * (hi_rr - lo_rr), hi_rr - 0.18 * (hi_rr - lo_rr)))
        swing_rr = float(rng.uniform(0.08, 0.24)) * (hi_rr - lo_rr)
        w_rr = float(rng.uniform(0.22, 0.65))
        phi_rr = float(rng.uniform(0.0, 2.0 * math.pi))
        rr = mid_rr + swing_rr * np.sin(w_rr * np.arange(count - 1) + phi_rr) + rng.normal(
            0.0, 0.06 * (hi_rr - lo_rr), size=count - 1
        )
        rr = np.clip(rr, lo_rr, hi_rr)

        w_s = float(rng.uniform(0.20, 0.55))
        w_d = float(rng.uniform(0.20, 0.55))
        s = (
            float(rng.uniform(-0.30, 0.30))
            + float(rng.uniform(0.20, 0.48)) * np.sin(w_s * k_idx + float(rng.uniform(0, 6.28)))
            + rng.normal(0.0, 0.16, size=count)
        )
        d = (
            float(rng.uniform(-0.30, 0.30))
            + float(rng.uniform(0.20, 0.48)) * np.cos(w_d * k_idx + float(rng.uniform(0, 6.28)))
            + rng.normal(0.0, 0.16, size=count)
        )

    s = np.clip(s, -0.96, 0.96)
    d = np.clip(d, -0.96, 0.96)
    r = np.empty(count, dtype=np.float64)
    r[0] = r0
    r[1:] = r0 + np.cumsum(rr)

    # Guarantee N - r[-1] strictly in [125, 160]
    margin_target = float(rng.uniform(126.0, 160.0))
    N = int(math.floor(r[-1] + margin_target))
    assert 125.0 <= (N - r[-1]) <= 160.0
    return r, s, d, N


def generate_session(spec: SessionSpec) -> dict:
    """Generate all 4 epochs and ground truth for one session."""
    rng = np.random.default_rng(spec.seed)
    K = _make_kernel(rng)

    G = np.zeros((2, 5), dtype=np.float64)
    F = np.zeros((2, 5), dtype=np.float64)
    L_mem = 0.0
    U_mem = 0.0

    session_state = {
        "rec_sign_s": float(rng.choice(np.array([-1.0, 1.0]))),
        "rec_sign_d": float(rng.choice(np.array([-1.0, 1.0]))),
        "alt_sign_s": float(rng.choice(np.array([-1.0, 1.0]))),
        "alt_sign_d": float(rng.choice(np.array([-1.0, 1.0]))),
        "rep_sign": float(rng.choice(np.array([-1.0, 1.0]))),
        "ref_prob": float(rng.uniform(0.80, 0.90)) if spec.family == "Reflection" else float(rng.uniform(0.15, 0.30)),
    }

    epochs_out: List[dict] = []
    for e in range(4):
        switched = SWITCHED_BANKS[e]
        for j in switched:
            for b in range(2):
                if spec.family == "Reposition":
                    if rng.random() < 0.5:
                        G[b, j] = float(rng.uniform(0.68, 0.74))
                    else:
                        G[b, j] = float(rng.uniform(1.26, 1.32))
                    if rng.random() < 0.5:
                        F[b, j] = float(rng.uniform(-0.72, -0.62))
                    else:
                        F[b, j] = float(rng.uniform(0.62, 0.72))
                else:
                    G[b, j] = float(rng.uniform(0.68, 1.32))
                    F[b, j] = float(rng.uniform(-0.72, 0.72))

        H = _active_response(K, G, F)

        sigma_rx = rng.uniform(0.38, 2.59, size=(50, 1))
        W_motion = rng.normal(0.0, 1.0, size=(50, 4))

        # Calibration recording (quiet)
        quiet = _make_background(1600, sigma_rx, W_motion, rng)
        sw_mask = np.isin(BANK_OF_RX, switched)
        quiet[sw_mask, 1248:1313] += 1.2 * (H[0, 0, sw_mask, :] + H[1, 0, sw_mask, :])
        quiet[sw_mask, 1448:1513] += 1.2 * (H[0, 0, sw_mask, :] - H[1, 0, sw_mask, :])

        # Pilot window interference
        for win_start in (1248, 1448):
            if spec.interference == "Sparse":
                k_int = int(rng.integers(0, 4))
            else:
                k_int = int(rng.integers(6, 10))
            if k_int > 0:
                rxs = rng.choice(50, size=k_int, replace=False)
                for rx in rxs:
                    p_std = float(rng.uniform(4.0, 8.0))
                    quiet[rx, win_start:win_start + 65] += rng.normal(0.0, p_std, size=65)

        # Driven beats
        r, s, d, N = _sample_epoch_pacing_and_controls(spec, e, rng, session_state)
        radar = _make_background(N, sigma_rx, W_motion, rng)

        # Orientation trajectory within epoch
        p_traj = np.empty(12, dtype=np.float64)
        if spec.family == "Reposition":
            sgn = session_state["rep_sign"] * (1.0 if (e % 2 == 0) else -1.0)
            p_traj[0] = sgn * float(rng.uniform(0.84, 1.0))
        else:
            p_traj[0] = float(rng.uniform(-1.0, 1.0))
        for k in range(1, 12):
            p_traj[k] = float(np.clip(p_traj[k - 1] + rng.uniform(-0.29, 0.29), -1.0, 1.0))

        for k in range(12):
            g_k = float(rng.uniform(0.85, 1.22))
            p_k = float(p_traj[k])
            s_k = float(s[k])
            d_k = float(d[k])
            r_k = float(r[k])

            A = 0.60 * s_k + 0.30 * L_mem + 0.10 * U_mem
            B = 0.65 * d_k + 0.23 * U_mem - 0.12 * L_mem
            c0 = r_k + 15.0 - 5.0 * s_k + 2.0 * d_k + 4.0 * L_mem - 3.0 * U_mem
            c1 = c0 + 56.0 + 12.0 * B - 5.0 * A
            a0 = g_k * (1.0 + 0.36 * A)
            a1 = 0.70 * g_k * (1.0 - 0.36 * A)

            pkt0 = a0 * (H[0, 0] + p_k * H[0, 1])
            pkt1 = a1 * (H[1, 0] + p_k * H[1, 1])
            _add_packet(radar, pkt0, c0)
            _add_packet(radar, pkt1, c1)

            if rng.random() < session_state["ref_prob"]:
                c_ref = c0 + float(rng.uniform(43.0, 68.0))
                a_ref = float(rng.uniform(0.32, 0.82))
                p_ref = float(rng.uniform(-1.0, 1.0))
                pkt_ref = a_ref * (H[0, 0] + p_ref * H[0, 1])
                _add_packet(radar, pkt_ref, c_ref)

            L_mem = 0.78 * L_mem + 0.22 * s_k
            U_mem = 0.61 * U_mem + 0.39 * d_k

        # Additive driven bursts
        if spec.interference == "Sparse":
            n_bursts = int(rng.integers(1, 5))
        else:
            n_bursts = int(rng.integers(8, 12))
        for _ in range(n_bursts):
            t0 = int(rng.integers(0, N - 41 + 1))
            rxs = rng.choice(50, size=4, replace=False)
            b_std = float(rng.uniform(3.0, 6.0))
            radar[rxs, t0:t0 + 41] += rng.normal(0.0, b_std, size=(4, 41))

        truth = np.column_stack([r, s, d]).astype(np.float64)
        epochs_out.append({
            "radar": np.ascontiguousarray(radar, dtype=np.float64),
            "quiet": np.ascontiguousarray(quiet, dtype=np.float64),
            "count": 12,
            "truth": truth,
            "N": N,
        })

    return {
        "spec": spec,
        "kernel": np.ascontiguousarray(K, dtype=np.float64),
        "epochs": epochs_out,
    }


def _self_check() -> None:
    specs = build_suite_specs()
    counts = {reg: 0 for reg in REGIME_ORDER}
    for sp in specs:
        for reg in sp.regimes():
            counts[reg] += 1
    expected = {
        "Recovery": 40, "Alternans": 40, "Reflection": 40, "Reposition": 40,
        "Sparse": 80, "Dense": 80, "Fast": 64, "Long": 96,
        "Fast sparse": 32, "Fast dense": 32, "Long sparse": 48, "Long dense": 48,
        "Pooled": 160,
    }
    assert counts == expected, f"Regime count mismatch: {counts} != {expected}"
    for sp in specs[:16]:
        sess = generate_session(sp)
        K = sess["kernel"]
        assert K.shape == (2, 2, 50, 65) and K.dtype == np.float64
        assert np.all(K[..., 0] == 0.0) and np.all(K[..., -1] == 0.0)
        for b in range(2):
            nrm = float(np.linalg.norm(K[b, 0]))
            assert 71.0 <= nrm <= 76.0, f"Bad kernel norm {nrm}"
        for ep in sess["epochs"]:
            tr = ep["truth"]
            N = ep["N"]
            assert ep["radar"].shape == (50, N) and ep["quiet"].shape == (50, 1600)
            assert np.isfinite(ep["radar"]).all() and np.isfinite(ep["quiet"]).all()
            assert 90.0 <= tr[0, 0] <= 135.0
            assert 125.0 <= N - tr[-1, 0] <= 160.0
            rr = np.diff(tr[:, 0])
            lo, hi = (108.0, 148.0) if sp.pacing == "Fast" else (157.0, 235.0)
            assert np.all(rr >= lo - 1e-9) and np.all(rr <= hi + 1e-9)
            assert np.all(np.abs(tr[:, 1]) <= 1.0) and np.all(np.abs(tr[:, 2]) <= 1.0)
    print("phantom_suite self-check OK (160 specs, 16 full sessions validated)")


if __name__ == "__main__":
    _self_check()
