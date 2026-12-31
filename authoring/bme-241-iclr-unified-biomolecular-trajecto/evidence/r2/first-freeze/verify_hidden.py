#!/usr/bin/env python3
"""Independent hidden verifier for conditional trajectory decoder."""

import ast
import contextlib
import hashlib
from functools import lru_cache
import io
import json
import math
import os
import pathlib
import resource
import sys
import time
import traceback

import numpy as np

# ---------------------------------------------------------------------------
# Contract constants (strictly from CONTRACT.md and starter workspace)
# ---------------------------------------------------------------------------
WORKSPACE = pathlib.Path("/workspace")
DECODER_SHA256 = "550742a92ec55a9b7f02fefd5b74b4613405dceed83b4b25066086992877e330"
GEOMETRY_SHA256 = "695534bee39978d300d2c82f2f8e60b52055e2d8a7c039bcff8f0a8c8a239a6e"
MATCHER_PREFIX_LEN = 4037
MATCHER_PREFIX_SHA256 = "bc6cecacf25d2612ba17bc616a4038637e061f3bc8380245c500898f7db97db7"

EXPECTED_MATCHER_METHODS = [
    "__init__",
    "gamma_",
    "gamma_deriv",
    "velocity",
    "drift",
    "diffusion",
    "expectation_on_x0",
    "expectation_on_x1",
    "expectation_on_vel",
    "expectation_on_den",
    "likelihood",
    "conditional_score",
    "denoiser_to_score",
    "sample_xt",
    "sample_conditional_flow",
    "recover",
]
IMMUTABLE_MATCHER_METHODS = [m for m in EXPECTED_MATCHER_METHODS if m != "recover"]

F_FRAMES = 144
N_SITES = 52
N_CHAINS = 4
RES_PER_CHAIN = 13
B_BANK = 256
CASES_PER_REGIME = 32
MAX_MEM_MIB = 3072.0

POOLED_CEILINGS = {
    "obs_frame": 0.405,
    "fast_motion": 0.323,
    "quiet_motion": 0.185,
    "contact_distance": 0.244,
    "chain_gaps": 0.291,
}
REGIME_CEILINGS = {
    "obs_frame": 0.422,
    "fast_motion": [0.322, 0.330, 0.333, 0.350, 0.318, 0.369],
    "quiet_motion": 0.191,
    "contact_distance": 0.253,
    "chain_gaps": 0.303,
}

MASTER_SEED = 92381297

REGIME_SPECS = [
    {
        "name": "R0_coupled_nominal",
        "sigma_range": (0.68, 0.88),
        "t_mode": "uniform",
        "g_blocks": 3,
        "g_range": (0.83, 1.17),
        "exc_len": (7, 13),
        "n_pfault": (2, 3),
        "pfault_len": (6, 12),
        "p_reg1": 0.11,
        "p_out_a": 0.022,
        "p_out_t": 0.022,
        "out_mag": (4.5, 12.5),
        "n_gaps": (3, 3),
        "gap_len": (7, 11),
        "p_drop": 0.015,
        "kinetics": "nominal",
        "bank_skew": False,
        "force_overlap": True,
    },
    {
        "name": "R1_multiaxial_recalibration",
        "sigma_range": (0.68, 0.88),
        "t_mode": "uniform",
        "g_blocks": 5,
        "g_range": (0.82, 1.18),
        "exc_len": (7, 12),
        "n_pfault": (2, 3),
        "pfault_len": (6, 11),
        "p_reg1": 0.11,
        "p_out_a": 0.022,
        "p_out_t": 0.022,
        "out_mag": (4.5, 12.5),
        "n_gaps": (3, 3),
        "gap_len": (7, 11),
        "p_drop": 0.015,
        "kinetics": "nominal",
        "bank_skew": False,
        "force_overlap": False,
    },
    {
        "name": "R2_counterfeit_screw",
        "sigma_range": (0.68, 0.88),
        "t_mode": "uniform",
        "g_blocks": 3,
        "g_range": (0.83, 1.17),
        "exc_len": (7, 13),
        "n_pfault": (3, 4),
        "pfault_len": (7, 13),
        "p_reg1": 0.14,
        "p_out_a": 0.022,
        "p_out_t": 0.022,
        "out_mag": (4.5, 12.8),
        "n_gaps": (3, 3),
        "gap_len": (6, 10),
        "p_drop": 0.015,
        "kinetics": "nominal",
        "bank_skew": False,
        "force_overlap": True,
    },
    {
        "name": "R3_low_t_heavy_outliers",
        "sigma_range": (0.69, 0.89),
        "t_mode": "low_skew",
        "g_blocks": 3,
        "g_range": (0.83, 1.17),
        "exc_len": (7, 12),
        "n_pfault": (2, 2),
        "pfault_len": (6, 11),
        "p_reg1": 0.15,
        "p_out_a": 0.036,
        "p_out_t": 0.036,
        "out_mag": (5.0, 12.9),
        "n_gaps": (3, 3),
        "gap_len": (6, 10),
        "p_drop": 0.020,
        "kinetics": "nominal",
        "bank_skew": False,
        "force_overlap": False,
    },
    {
        "name": "R4_long_chain_gaps_collective",
        "sigma_range": (0.68, 0.88),
        "t_mode": "uniform",
        "g_blocks": 3,
        "g_range": (0.83, 1.17),
        "exc_len": (7, 12),
        "n_pfault": (2, 2),
        "pfault_len": (6, 11),
        "p_reg1": 0.10,
        "p_out_a": 0.020,
        "p_out_t": 0.020,
        "out_mag": (4.5, 12.5),
        "n_gaps": (4, 4),
        "gap_len": (10, 16),
        "p_drop": 0.022,
        "kinetics": "strong_collective",
        "bank_skew": True,
        "force_overlap": False,
    },
    {
        "name": "R5_nonstationary_kinetics",
        "sigma_range": (0.70, 0.90),
        "t_mode": "wide",
        "g_blocks": 4,
        "g_range": (0.82, 1.18),
        "exc_len": (6, 12),
        "n_pfault": (2, 3),
        "pfault_len": (6, 11),
        "p_reg1": 0.12,
        "p_out_a": 0.025,
        "p_out_t": 0.025,
        "out_mag": (4.5, 12.8),
        "n_gaps": (3, 3),
        "gap_len": (7, 11),
        "p_drop": 0.015,
        "kinetics": "nonstationary",
        "bank_skew": True,
        "force_overlap": True,
    },
]

# Precompute pairwise index masks for N=52
_IDX_I, _IDX_J = np.triu_indices(N_SITES, k=1)
_CHAIN_ID = np.arange(N_SITES) // RES_PER_CHAIN
_INTER_MASK = _CHAIN_ID[_IDX_I] != _CHAIN_ID[_IDX_J]
_INTER_I = _IDX_I[_INTER_MASK]
_INTER_J = _IDX_J[_INTER_MASK]
_RES_WEIGHTS = (np.arange(RES_PER_CHAIN, dtype=np.float64) - 6.0)[:, None]
_BOND_I = np.concatenate([np.arange(13 * c, 13 * c + 12) for c in range(N_CHAINS)])
_BOND_J = _BOND_I + 1


# ---------------------------------------------------------------------------
# Independent reference stochastic interpolant operators (exact mirror)
# ---------------------------------------------------------------------------
def ref_gamma_stable(t: np.ndarray, sigma: float) -> np.ndarray:
    return sigma * np.sqrt(t * (1.0 - t)).clip(min=0.1)


def ref_expectation_on_den(
    xt: np.ndarray, x0: np.ndarray, x1: np.ndarray, t: np.ndarray, sigma: float
) -> np.ndarray:
    return (xt - t * x1 - (1.0 - t) * x0) / ref_gamma_stable(t, sigma)


def ref_drift(
    vel: np.ndarray, den: np.ndarray, t: np.ndarray, sigma: float
) -> np.ndarray:
    gamma = ref_gamma_stable(t, sigma)
    gamma_deriv = (0.5 - t) * (sigma ** 2) / gamma
    eps = 0.5 * (sigma ** 2)
    score = -den / gamma
    return vel + gamma_deriv * den + eps * score


# ---------------------------------------------------------------------------
# Rigid geometry utilities (row-vector convention x @ R + b)
# ---------------------------------------------------------------------------
def rodrigues_row(omega: np.ndarray) -> np.ndarray:
    """Exact right-handed rotation matrix R for row vectors (v @ R).

    omega: (..., 3) rotation vector (axis * angle in radians).
    """
    theta = np.linalg.norm(omega, axis=-1, keepdims=True)
    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)
    u = omega / safe_theta
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    z = np.zeros_like(ux)
    # K(u) satisfies K(u) @ v = u x v; row-vector rotation uses R_row = R_col^T
    # R_col = I + sin(t) K + (1 - cos(t)) K^2 => R_row = I - sin(t) K + (1 - cos(t)) K^2
    K = np.stack(
        [
            np.stack([z, -uz, uy], axis=-1),
            np.stack([uz, z, -ux], axis=-1),
            np.stack([-uy, ux, z], axis=-1),
        ],
        axis=-2,
    )
    K2 = K @ K
    s = np.sin(theta)[..., None]
    c = (1.0 - np.cos(theta))[..., None]
    I = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    R = I - s * K + c * K2
    if np.any(small):
        # First-order fallback for tiny angles
        K_raw = np.stack(
            [
                np.stack([z, -omega[..., 2], omega[..., 1]], axis=-1),
                np.stack([omega[..., 2], z, -omega[..., 0]], axis=-1),
                np.stack([-omega[..., 1], omega[..., 0], z], axis=-1),
            ],
            axis=-2,
        )
        R_small = I - K_raw + 0.5 * (K_raw @ K_raw)
        R = np.where(small[..., None], R_small, R)
    return R


def random_so3_batch(rng: np.random.Generator, count: int) -> np.ndarray:
    """Uniform Haar-distributed proper rotations in SO(3), shape (count, 3, 3)."""
    M = rng.normal(size=(count, 3, 3))
    Q, R = np.linalg.qr(M)
    diag_sign = np.sign(np.diagonal(R, axis1=-2, axis2=-1))
    diag_sign[diag_sign == 0] = 1.0
    Q = Q * diag_sign[:, None, :]
    det = np.linalg.det(Q)
    flip = det < 0
    if np.any(flip):
        Q[flip, :, 0] *= -1.0
    return Q


def kabsch_align_float64(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Align P (..., N, 3) onto Q (N, 3) in float64 with proper rotation."""
    PC = P.mean(axis=-2, keepdims=True)
    QC = Q.mean(axis=-2, keepdims=True)
    UP = P - PC
    UQ = Q - QC
    C = np.einsum("...ni,...nj->...ij", UP, UQ)
    U, _, Vt = np.linalg.svd(C)
    det = np.linalg.det(U) * np.linalg.det(Vt)
    neg = det < 0
    if np.any(neg):
        U[neg, :, -1] *= -1.0
    R = U @ Vt
    return UP @ R + QC


def helix_axis(chain_coords: np.ndarray) -> np.ndarray:
    """Unit helix axis along increasing residue index, shape (..., 3)."""
    w = np.sum(_RES_WEIGHTS * chain_coords, axis=-2)
    return w / np.linalg.norm(w, axis=-1, keepdims=True)


def min_pairwise_dist_frames(X: np.ndarray) -> float:
    """Minimum Euclidean distance between any distinct pair across frames (K, 52, 3)."""
    diff = X[:, _IDX_I, :] - X[:, _IDX_J, :]
    d2 = np.sum(diff * diff, axis=-1)
    return float(np.sqrt(np.min(d2)))


def apply_q_to_ref(ref_centered_chains: np.ndarray, ref_means: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Build (K, 52, 3) conformations from q of shape (K, 24) = (K, 4, 6)."""
    K = q.shape[0]
    q4 = q.reshape(K, N_CHAINS, 6)
    tau = q4[..., :3]  # (K, 4, 3)
    omega = q4[..., 3:]  # (K, 4, 3)
    R = rodrigues_row(omega)  # (K, 4, 3, 3)
    # ref_centered_chains: (4, 13, 3)
    rot = np.einsum("crj,kcjl->kcrl", ref_centered_chains, R)
    out = rot + ref_means[None, :, None, :] + tau[:, :, None, :]
    return out.reshape(K, N_SITES, 3)


# ---------------------------------------------------------------------------
# Hidden case generator (strictly faithful to CONTRACT.md)
# ---------------------------------------------------------------------------
def build_bundle_ref(rng: np.random.Generator) -> np.ndarray:
    """Generate a physically valid 4-chain rigid alpha-helix bundle ref (52, 3)."""
    a = np.arange(RES_PER_CHAIN, dtype=np.float64)
    for _ in range(50):
        sx = rng.uniform(5.85, 6.65)
        sy = rng.uniform(5.85, 6.65)
        base_pos = [(-sx, -sy), (-sx, sy), (sx, -sy), (sx, sy)]
        antiparallel = rng.random() < 0.38
        chains = []
        for c in range(N_CHAINS):
            r = rng.uniform(2.24, 2.32)
            dphi = rng.uniform(1.72, 1.77)
            dz = rng.uniform(1.48, 1.54)
            phi0 = rng.uniform(0.0, 2.0 * math.pi)
            h = np.stack(
                [r * np.cos(a * dphi + phi0), r * np.sin(a * dphi + phi0), dz * a],
                axis=-1,
            )
            h -= h.mean(axis=0, keepdims=True)
            if antiparallel and (c in (1, 2)):
                # Flip helix orientation by 180 deg around x-axis
                h = h @ rodrigues_row(np.array([math.pi, 0.0, 0.0]))
            # Mild realistic bundle crossing tilt
            tilt = rng.normal(0.0, 0.08, size=3)
            tilt[2] *= 0.2
            h = h @ rodrigues_row(tilt)
            bx, by = base_pos[c]
            center = np.array(
                [
                    bx + rng.uniform(-0.35, 0.35),
                    by + rng.uniform(-0.35, 0.35),
                    rng.uniform(-1.4, 1.4),
                ]
            )
            chains.append(h + center)
        ref = np.concatenate(chains, axis=0)
        ref -= ref.mean(axis=0, keepdims=True)
        dmin = min_pairwise_dist_frames(ref[None, ...])
        bonds = np.linalg.norm(ref[_BOND_J] - ref[_BOND_I], axis=-1)
        if dmin >= 3.6 and bonds.min() >= 3.55 and bonds.max() <= 4.05:
            return ref
    raise RuntimeError("Failed to generate valid helical bundle reference")


def build_collective_modes(
    rng: np.random.Generator, ref_chains: np.ndarray, strong: bool
) -> np.ndarray:
    """Build 3 well-conditioned collective modes M of shape (3, 24).

    Guarantees strong cross-chain coupling so any 3 chains determine z in R^3.
    """
    # Compute per-chain local orthonormal bases (e1, e2, u)
    bases = []
    for c in range(N_CHAINS):
        u = helix_axis(ref_chains[c])
        tmp = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(u, tmp)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        bases.append(np.stack([e1, e2, u], axis=0))  # rows are e1, e2, u

    scale = 1.25 if strong else 1.0
    for _ in range(100):
        M = np.zeros((3, N_CHAINS, 6), dtype=np.float64)
        for m in range(3):
            for c in range(N_CHAINS):
                B_loc = bases[c]  # (3, 3)
                # Correlated translations (transverse + axial), tilts, axial spin
                t_loc = np.array(
                    [
                        rng.normal(0.0, 0.72 * scale),
                        rng.normal(0.0, 0.72 * scale),
                        rng.normal(0.0, 0.55 * scale),
                    ]
                )
                r_loc = np.array(
                    [
                        rng.normal(0.0, 0.085 * scale),
                        rng.normal(0.0, 0.085 * scale),
                        rng.normal(0.0, 0.12 * scale),
                    ]
                )
                M[m, c, :3] = t_loc @ B_loc
                M[m, c, 3:] = r_loc @ B_loc
        # Remove global rigid-like mean translation across chains from each mode
        M[:, :, :3] -= M[:, :, :3].mean(axis=1, keepdims=True)
        # Normalize each mode to comparable Å-weighted norm (rot scaled by ~5 Å lever arm)
        W = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 2.3])
        M_w = (M * W[None, None, :]).reshape(3, 24)
        # Gram-Schmidt orthogonalize in Å-weighted space
        Q_w, _ = np.linalg.qr(M_w.T)
        target_rms = np.array([1.25, 1.05, 0.85]) * scale
        M_orth_w = (Q_w * (target_rms * math.sqrt(4.0))).T
        M_out = (M_orth_w.reshape(3, N_CHAINS, 6) / W[None, None, :]).reshape(3, 24)

        # Check every 3-chain subset is well-conditioned
        good = True
        for drop_c in range(N_CHAINS):
            keep = [c for c in range(N_CHAINS) if c != drop_c]
            sub = (M_out.reshape(3, N_CHAINS, 6)[:, keep, :] * W[None, None, :]).reshape(3, 18)
            sv = np.linalg.svd(sub, compute_uv=False)
            if sv[-1] < 0.35 * sv[0] or sv[-1] < 0.9 * scale:
                good = False
                break
        if good:
            return M_out
    raise RuntimeError("Failed to generate well-conditioned collective modes")


def simulate_kinetics(
    rng: np.random.Generator, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate collective z (145, 3) and thermal eta (145, 24) with inertia & damping."""
    T_len = F_FRAMES + 1
    z = np.zeros((T_len, 3), dtype=np.float64)
    v = np.zeros(3, dtype=np.float64)

    # Piecewise equilibrium shifts & stiffness changes
    z_eq = np.zeros((T_len, 3), dtype=np.float64)
    stiff = np.zeros(T_len, dtype=np.float64)
    damp = np.zeros(T_len, dtype=np.float64)
    drive = np.zeros(T_len, dtype=np.float64)

    if mode == "nonstationary":
        # 5 distinct kinetic segments: alternating stiff quiet plateaus & fast shifts
        cuts = sorted(rng.choice(np.arange(18, 128), size=4, replace=False).tolist())
        bounds = [0] + cuts + [T_len]
        cur_eq = rng.uniform(-1.1, 1.1, size=3)
        for seg_idx, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            if seg_idx > 0:
                step = rng.normal(size=3)
                step = step / np.linalg.norm(step) * rng.uniform(1.6, 2.35)
                cur_eq = np.clip(cur_eq + step, -1.90, 1.90)
            z_eq[a:b] = cur_eq
            if seg_idx % 2 == 0:
                # Quiet stiff plateau
                stiff[a:b] = rng.uniform(0.10, 0.16)
                damp[a:b] = rng.uniform(0.55, 0.72)
                drive[a:b] = rng.uniform(0.018, 0.030)
            else:
                # Fast underdamped active interval
                stiff[a:b] = rng.uniform(0.30, 0.48)
                damp[a:b] = rng.uniform(0.15, 0.26)
                drive[a:b] = rng.uniform(0.080, 0.120)
    elif mode == "strong_collective":
        cuts = sorted(rng.choice(np.arange(20, 124), size=3, replace=False).tolist())
        bounds = [0] + cuts + [T_len]
        cur_eq = rng.uniform(-1.2, 1.2, size=3)
        for seg_idx, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            if seg_idx > 0:
                step = rng.normal(size=3)
                step = step / np.linalg.norm(step) * rng.uniform(1.5, 2.2)
                cur_eq = np.clip(cur_eq + step, -1.90, 1.90)
            z_eq[a:b] = cur_eq
            stiff[a:b] = rng.uniform(0.16, 0.30)
            damp[a:b] = rng.uniform(0.28, 0.48)
            drive[a:b] = rng.uniform(0.036, 0.062)
    else:
        cuts = sorted(rng.choice(np.arange(22, 122), size=3, replace=False).tolist())
        bounds = [0] + cuts + [T_len]
        cur_eq = rng.uniform(-1.1, 1.1, size=3)
        for seg_idx, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            if seg_idx > 0:
                step = rng.normal(size=3)
                step = step / np.linalg.norm(step) * rng.uniform(1.4, 2.1)
                cur_eq = np.clip(cur_eq + step, -1.85, 1.85)
            z_eq[a:b] = cur_eq
            if seg_idx % 2 == 1:
                stiff[a:b] = rng.uniform(0.24, 0.40)
                damp[a:b] = rng.uniform(0.18, 0.34)
                drive[a:b] = rng.uniform(0.065, 0.105)
            else:
                stiff[a:b] = rng.uniform(0.11, 0.20)
                damp[a:b] = rng.uniform(0.48, 0.68)
                drive[a:b] = rng.uniform(0.022, 0.040)

    z[0] = z_eq[0] + rng.normal(0.0, 0.30, size=3)
    for k in range(T_len - 1):
        v = (1.0 - damp[k]) * v - stiff[k] * (z[k] - z_eq[k]) + drive[k] * rng.normal(size=3)
        z[k + 1] = np.clip(z[k] + v, -2.40, 2.40)

    # Small independent damped inertial thermal motions per chain DOF
    eta = np.zeros((T_len, 24), dtype=np.float64)
    ve = np.zeros(24, dtype=np.float64)
    # Stationary std roughly ~0.112 A trans, ~0.0145 rad rot with smooth inertial evolution
    scales = np.tile(np.array([0.0425, 0.0425, 0.0425, 0.0055, 0.0055, 0.0065]), N_CHAINS)
    gamma_e = 0.52
    omega2_e = 0.14
    # Burn-in 20 steps
    cur = np.zeros(24, dtype=np.float64)
    for _ in range(20):
        ve = (1.0 - gamma_e) * ve - omega2_e * cur + scales * rng.normal(size=24)
        cur = cur + ve
    eta[0] = cur
    for k in range(T_len - 1):
        ve = (1.0 - gamma_e) * ve - omega2_e * eta[k] + scales * rng.normal(size=24)
        eta[k + 1] = eta[k] + ve

    return z, eta


def schedule_disjoint_intervals(
    rng: np.random.Generator,
    n_episodes: int,
    len_range: tuple[int, int],
    t_min: int,
    t_max: int,
    min_gap: int = 4,
) -> list[tuple[int, int]]:
    """Schedule non-overlapping [start, end) intervals within [t_min, t_max]."""
    intervals = []
    for _ in range(n_episodes):
        for _attempt in range(120):
            length = int(rng.integers(len_range[0], len_range[1] + 1))
            if t_max - length <= t_min:
                break
            start = int(rng.integers(t_min, t_max - length + 1))
            end = start + length
            if all(end + min_gap <= s or start >= e + min_gap for s, e in intervals):
                intervals.append((start, end))
                break
    intervals.sort()
    return intervals


@lru_cache(maxsize=1)
def sampling_operator():
    # Use an independent instance of the immutable upstream implementation.
    prefix = (WORKSPACE / "interpolant_matcher.py").read_bytes()[:MATCHER_PREFIX_LEN]
    assert hashlib.sha256(prefix).hexdigest() == MATCHER_PREFIX_SHA256
    scope = {}
    exec(compile(prefix, "<bridge>", "exec"), scope)
    return scope["StochasticInterpolantMatcher"]()


def generate_case(regime_idx: int, case_idx: int) -> dict:
    """Generate one completely self-contained hidden test case strictly from CONTRACT.md."""
    spec = REGIME_SPECS[regime_idx]
    ss = np.random.SeedSequence([MASTER_SEED, regime_idx, case_idx])
    rng = np.random.default_rng(ss)

    for _outer in range(100):
        ref = build_bundle_ref(rng)
        ref_chains = ref.reshape(N_CHAINS, RES_PER_CHAIN, 3)
        ref_means = ref_chains.mean(axis=1)  # (4, 3)
        ref_centered = ref_chains - ref_means[:, None, :]  # (4, 13, 3)

        M = build_collective_modes(
            rng, ref_chains, strong=(spec["kinetics"] == "strong_collective")
        )
        # Resting offset so ref need not be visited
        q0 = np.tile(np.array([0.28, 0.28, 0.28, 0.035, 0.035, 0.04]), N_CHAINS) * rng.normal(
            size=24
        )

        # Simulate resting trajectory (145 conformations)
        z_traj, eta_traj = simulate_kinetics(rng, spec["kinetics"])
        q_rest = q0[None, :] + z_traj @ M + eta_traj
        X_rest = apply_q_to_ref(ref_centered, ref_means, q_rest)
        if min_pairwise_dist_frames(X_rest) < 3.25:
            continue

        # Generate static bank (B=256) covering resting collective modes with non-trajectory density
        bank_list = []
        n_mix = 3
        mix_centers = rng.uniform(-1.35, 1.35, size=(n_mix, 3))
        if spec.get("bank_skew"):
            # Heavily skewed density across the resting domain (still covering all modes)
            mix_weights = np.array([0.70, 0.20, 0.10])
            rng.shuffle(mix_weights)
        else:
            mix_weights = rng.dirichlet(np.ones(n_mix) * 1.5)
        thermal_std = np.tile(
            np.array([0.112, 0.112, 0.112, 0.0145, 0.0145, 0.017]), N_CHAINS
        )
        while len(bank_list) < B_BANK:
            need = B_BANK - len(bank_list)
            batch_n = max(need + 32, 64)
            comp = rng.choice(n_mix, size=batch_n, p=mix_weights)
            z_b = mix_centers[comp] + rng.normal(0.0, 0.95, size=(batch_n, 3))
            # Ensure broad coverage exceeding trajectory range
            z_b = np.clip(z_b, -2.6, 2.6)
            eta_b = rng.normal(size=(batch_n, 24)) * thermal_std[None, :]
            q_b = q0[None, :] + z_b @ M + eta_b
            X_b = apply_q_to_ref(ref_centered, ref_means, q_b)
            # Filter non-clashing samples
            diff = X_b[:, _IDX_I, :] - X_b[:, _IDX_J, :]
            dmin_each = np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=-1))
            valid = X_b[dmin_each >= 3.2]
            for frame in valid:
                bank_list.append(frame)
                if len(bank_list) == B_BANK:
                    break
        bank_raw = np.stack(bank_list, axis=0)
        perm = rng.permutation(B_BANK)
        bank = kabsch_align_float64(bank_raw[perm], ref)

        # Schedule whole-chain missing gaps FIRST so we don't hide an unobservable
        # screw excursion completely inside a chain's own gap.
        n_gaps = int(rng.integers(spec["n_gaps"][0], spec["n_gaps"][1] + 1))
        gap_intervals = schedule_disjoint_intervals(
            rng, n_gaps, spec["gap_len"], t_min=6, t_max=F_FRAMES - 6, min_gap=4
        )
        gap_chains = [int(c) for c in rng.permutation(N_CHAINS)]
        gap_episodes = []
        chain_missing = np.zeros((F_FRAMES, N_CHAINS), dtype=bool)
        for idx, (gs, ge) in enumerate(gap_intervals):
            gc = gap_chains[idx % N_CHAINS]
            gap_episodes.append((gs, ge, gc))
            chain_missing[gs:ge, gc] = True

        # At least one private switch and one concerted response per case.
        X_phys = X_rest.copy()
        exc_intervals = schedule_disjoint_intervals(
            rng, 4, spec["exc_len"], t_min=8, t_max=F_FRAMES - 8, min_gap=5
        )
        exc_episodes = []
        paired = rng.permutation([True, True, False, False])
        for (es, ee), coupled in zip(exc_intervals, paired):
            available = np.flatnonzero(~chain_missing[es-1:ee+1].any(0))
            if len(available) < 1 + int(coupled):
                break
            for _ in range(16):
                chains = rng.choice(available, size=1+int(coupled), replace=False)
                sign = rng.choice([-1., 1.])
                trial = X_rest[es:ee].copy()
                for c in chains:
                    d = sign * rng.uniform(2.15, 3.4)
                    pitch = rng.uniform(.11, .175)
                    sub = trial[:, 13*c:13*c+13]
                    mu = sub.mean(axis=1, keepdims=True)
                    u = helix_axis(sub)
                    sub[:] = (sub-mu) @ rodrigues_row(pitch*d*u) + mu + (d*u)[:,None]
                    sign *= -1
                if min_pairwise_dist_frames(trial) >= 3.20:
                    X_phys[es:ee] = trial
                    exc_episodes.append((es, ee, chains))
                    break
        if len(exc_episodes) != 4:
            continue

        # Build record-level clean start S[k] and endpoint G[k] in record k's own frame
        R_rec = random_so3_batch(rng, F_FRAMES)
        b_rec = rng.uniform(-75.0, 75.0, size=(F_FRAMES, 3))
        X_centered = X_phys - X_phys.mean(axis=1, keepdims=True)
        S = np.einsum("knj,kjl->knl", X_centered[:-1], R_rec) + b_rec[:, None, :]
        G = np.einsum("knj,kjl->knl", X_centered[1:], R_rec) + b_rec[:, None, :]

        # Interpolation times t in (0.09, 0.91) strictly, sigma <= 1.0
        sigma = float(rng.uniform(spec["sigma_range"][0], spec["sigma_range"][1]))
        if spec["t_mode"] == "low_skew":
            low_mask = rng.random(F_FRAMES) < 0.38
            t_vals = np.where(
                low_mask,
                rng.uniform(0.11, 0.34, size=F_FRAMES),
                rng.uniform(0.34, 0.86, size=F_FRAMES),
            )
        elif spec["t_mode"] == "wide":
            t_vals = rng.uniform(0.12, 0.88, size=F_FRAMES)
        else:
            t_vals = rng.uniform(0.18, 0.82, size=F_FRAMES)
        t_arr = t_vals.reshape(F_FRAMES, 1, 1).astype(np.float64)

        # Acquisition Step 1: Encoder Gaussian noise (var = 0.5) + sparse outliers on A
        A = S + rng.normal(0.0, math.sqrt(0.5), size=S.shape)
        out_a_mask = rng.random((F_FRAMES, N_SITES)) < spec["p_out_a"]
        if np.any(out_a_mask):
            n_oa = int(np.sum(out_a_mask))
            dirs = rng.normal(size=(n_oa, 3))
            dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
            mags = rng.uniform(spec["out_mag"][0], spec["out_mag"][1], size=(n_oa, 1))
            A[out_a_mask] += dirs * mags

        # Acquisition Step 2: Bridge draw + sparse outliers on intermediate alone
        import torch
        bridge = sampling_operator()
        # Local RNG scope so generation does not alter the caller's torch state.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(rng.integers(2**62)))
            sample, _ = bridge.sample_xt(
                torch.from_numpy(A.reshape(-1,3)), torch.from_numpy(G.reshape(-1,3)),
                torch.from_numpy(t_vals.repeat(N_SITES)), sigma)
            A_t = sample.numpy().reshape(G.shape)
        out_t_mask = rng.random((F_FRAMES, N_SITES)) < spec["p_out_t"]
        if np.any(out_t_mask):
            n_ot = int(np.sum(out_t_mask))
            dirs = rng.normal(size=(n_ot, 3))
            dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
            mags = rng.uniform(spec["out_mag"][0], spec["out_mag"][1], size=(n_ot, 1))
            A_t[out_t_mask] += dirs * mags

        # Acquisition Step 3a: Single-record whole-chain translation fault in BOTH draws
        for k in range(F_FRAMES):
            if rng.random() < spec["p_reg1"]:
                obs_chains = [c for c in range(N_CHAINS) if not chain_missing[k, c]]
                c_f = int(rng.choice(obs_chains))
                vec = rng.normal(size=3)
                vec = vec / np.linalg.norm(vec) * rng.uniform(2.5, 6.2)
                sl = slice(13 * c_f, 13 * (c_f + 1))
                A[k, sl] += vec
                A_t[k, sl] += vec

        # Acquisition Step 3b: Persistent screw-like registration fault in BOTH draws
        n_pf = int(rng.integers(spec["n_pfault"][0], spec["n_pfault"][1] + 1))
        pf_intervals = schedule_disjoint_intervals(
            rng, n_pf, spec["pfault_len"], t_min=4, t_max=F_FRAMES - 4, min_gap=4
        )
        # Optionally align one persistent fault to overlap a real excursion on another chain
        if spec.get("force_overlap") and exc_episodes and pf_intervals:
            es0, ee0, _ = exc_episodes[0]
            pf_len0 = pf_intervals[0][1] - pf_intervals[0][0]
            ov_start = max(2, min(F_FRAMES - pf_len0 - 2, es0 - 2))
            pf_intervals[0] = (ov_start, ov_start + pf_len0)

        for p_idx, (ps, pe) in enumerate(pf_intervals):
            if spec.get("force_overlap") and p_idx == 0 and exc_episodes:
                others = [c for c in range(N_CHAINS) if c not in exc_episodes[0][2]]
                c_pf = int(rng.choice(others))
            else:
                c_pf = int(rng.integers(0, N_CHAINS))
            sign = float(rng.choice([-1.0, 1.0]))
            d_pf = sign * float(rng.uniform(2.15, 3.40))
            sl = slice(13 * c_pf, 13 * (c_pf + 1))
            # Local coordinate registration is wrong in both views.
            # The same affine map applies even on a transition boundary.
            u = helix_axis(G[ps:pe, sl])
            pitch = rng.uniform(.105, .18) if rng.random() < (.95 if regime_idx == 2 else .70) else 0.
            rot = rodrigues_row(pitch*d_pf*u)
            pivot = G[ps:pe,sl].mean(1,keepdims=True)
            for view in (A, A_t):
                sub = view[ps:pe,sl]
                sub[:] = (sub-pivot) @ rot + pivot + (d_pf*u)[:,None]

        # Two independently changing detector calibrations.
        def blocks(count):
            rest = F_FRAMES - 18*count
            lengths = 18 + rng.multinomial(rest, np.full(count,1/count))
            return np.repeat(np.arange(count), lengths)

        count = spec["g_blocks"]
        idx = blocks(count)
        bases = random_so3_batch(rng,count)
        scales = rng.uniform(*spec["g_range"],size=(count,3))
        scales[:,0] = rng.uniform(.82,.90,count)
        scales[:,1] = rng.uniform(1.10,1.18,count)
        H = (bases * scales[:,None,:]) @ bases.transpose(0,2,1)
        H = H[idx]
        count = [4, 4, 3, 3, 4, 5][regime_idx]
        idx = blocks(count)
        basis = random_so3_batch(rng,count)
        stretches = rng.uniform(.89,1.11,(count,3))
        W = (basis * stretches[:,None,:]) @ basis.transpose(0,2,1)
        axes = random_so3_batch(rng,count)[:,0]
        D = (W @ rodrigues_row(axes*rng.uniform(.07,.23,(count,1))))[idx]
        offsets = random_so3_batch(rng,count)[:,0]*rng.uniform(.6,2.6,(count,1))
        b = b_rec[:,None,:]
        y0 = b + (A-b) @ H
        yt = b + (A_t-b) @ H @ D + offsets[idx,None,:]

        # Acquisition Step 5: Missingness mask (whole-chain gaps + optional sparse site drops)
        mask = np.ones((F_FRAMES, N_SITES), dtype=bool)
        for gs, ge, gc in gap_episodes:
            mask[gs:ge, 13 * gc : 13 * (gc + 1)] = False
        if spec["p_drop"] > 0:
            site_drop = rng.random((F_FRAMES, N_SITES)) < spec["p_drop"]
            for k in range(F_FRAMES):
                for c in range(N_CHAINS):
                    if not chain_missing[k, c]:
                        sl = slice(13 * c, 13 * (c + 1))
                        keep_c = ~site_drop[k, sl]
                        if np.sum(keep_c) >= 9:
                            mask[k, sl] = keep_c

        # Verify contract invariant: at least 3 chains retain observations in every record
        chain_obs_counts = mask.reshape(F_FRAMES, N_CHAINS, RES_PER_CHAIN).any(axis=-1).sum(axis=-1)
        if np.min(chain_obs_counts) < 3:
            continue
        # Verify at least one fully missing chain exists in the case
        full_missing = (~mask.reshape(F_FRAMES, N_CHAINS, RES_PER_CHAIN)).all(axis=-1)
        if not np.any(full_missing):
            continue

        y0 = np.where(mask[:, :, None], y0, 0.0)
        yt = np.where(mask[:, :, None], yt, 0.0)

        return {
            "ref": ref.astype(np.float64),
            "bank": bank.astype(np.float64),
            "y0": y0.astype(np.float64),
            "yt": yt.astype(np.float64),
            "t": t_arr.astype(np.float64),
            "sigma": float(sigma),
            "mask": mask.astype(bool),
            "G": G.astype(np.float64),
        }

    raise RuntimeError(f"Could not generate valid case for regime {regime_idx}, case {case_idx}")


# ---------------------------------------------------------------------------
# Integrity, geometry, and scoring verification
# ---------------------------------------------------------------------------
def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_workspace_integrity() -> tuple[bool, list[dict]]:
    checks = []

    def add(name: str, ok: bool, detail: str):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    dec_path = WORKSPACE / "decoder.py"
    geo_path = WORKSPACE / "geometry.py"
    mat_path = WORKSPACE / "interpolant_matcher.py"

    dec_hash = sha256_file(dec_path) if dec_path.exists() else "MISSING"
    add("decoder_py_unchanged", dec_hash == DECODER_SHA256, f"sha256={dec_hash}")

    geo_hash = sha256_file(geo_path) if geo_path.exists() else "MISSING"
    add("geometry_py_unchanged", geo_hash == GEOMETRY_SHA256, f"sha256={geo_hash}")

    if not mat_path.exists():
        add("matcher_prefix_unchanged", False, "interpolant_matcher.py missing")
        return False, checks

    raw = mat_path.read_bytes()
    marker = b"    def recover"
    idx = raw.find(marker)
    if idx != MATCHER_PREFIX_LEN:
        add(
            "matcher_prefix_unchanged",
            False,
            f"marker index {idx} != expected {MATCHER_PREFIX_LEN}",
        )
    else:
        p_hash = hashlib.sha256(raw[:idx]).hexdigest()
        add(
            "matcher_prefix_unchanged",
            p_hash == MATCHER_PREFIX_SHA256,
            f"prefix_sha256={p_hash}",
        )

    # AST check: StochasticInterpolantMatcher must have exact expected methods, no shadowing
    try:
        tree = ast.parse(raw.decode("utf-8"))
        cls_nodes = [
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "StochasticInterpolantMatcher"
        ]
        if len(cls_nodes) != 1:
            add("matcher_class_ast", False, f"found {len(cls_nodes)} StochasticInterpolantMatcher defs")
        else:
            cls = cls_nodes[0]
            methods = [n.name for n in cls.body if isinstance(n, ast.FunctionDef)]
            non_func = [
                type(n).__name__
                for n in cls.body
                if not isinstance(n, (ast.FunctionDef, ast.Expr))
            ]
            ok_ast = (methods == EXPECTED_MATCHER_METHODS) and (len(non_func) == 0)
            add(
                "matcher_class_ast",
                ok_ast,
                f"methods={methods}, extra_nodes={non_func}",
            )
    except Exception as exc:
        add("matcher_class_ast", False, f"AST parse failed: {exc}")

    return all(c["passed"] for c in checks), checks


def check_runtime_matcher_binding(mod, orig_funcs: dict | None = None) -> tuple[bool, str, dict]:
    cls = getattr(mod, "StochasticInterpolantMatcher", None)
    inst = getattr(mod, "INTERP_MATCHER", None)
    if cls is None or inst is None:
        return False, "Missing StochasticInterpolantMatcher or INTERP_MATCHER", {}
    if type(inst) is not cls:
        return False, f"INTERP_MATCHER type is {type(inst)}, expected StochasticInterpolantMatcher", {}
    for m in IMMUTABLE_MATCHER_METHODS:
        if m in inst.__dict__:
            return False, f"INTERP_MATCHER shadows immutable operator {m} on instance", {}
        fn = getattr(cls, m, None)
        if fn is None:
            return False, f"Missing operator {m} on class", {}
        if orig_funcs is not None and fn is not orig_funcs[m]:
            return False, f"Operator {m} was mutated/replaced during execution", {}
    if orig_funcs is None:
        orig_funcs = {m: getattr(cls, m) for m in IMMUTABLE_MATCHER_METHODS}
    return True, "ok", orig_funcs


def check_geometry_and_consistency(
    ref: np.ndarray,
    y0: np.ndarray,
    yt: np.ndarray,
    t: np.ndarray,
    sigma: float,
    v: np.ndarray,
    den: np.ndarray,
    matcher,
) -> tuple[bool, str, np.ndarray | None]:
    # 1. Field consistency against provided matcher AND independent reference operator
    exp_den_cand = matcher.expectation_on_den(yt, y0, y0 + v, t, sigma)
    exp_den_ref = ref_expectation_on_den(yt, y0, y0 + v, t, sigma)
    if not np.allclose(den, exp_den_cand, atol=1e-7, rtol=0.0):
        max_d = float(np.max(np.abs(den - exp_den_cand)))
        return False, f"den disagrees with INTERP_MATCHER.expectation_on_den (max={max_d:.3e})", None
    if not np.allclose(den, exp_den_ref, atol=1e-7, rtol=0.0):
        max_d = float(np.max(np.abs(den - exp_den_ref)))
        return False, f"den disagrees with reference expectation_on_den (max={max_d:.3e})", None

    # 2. Fixed drift update via provided matcher AND independent reference operator
    P_cand = yt + (1.0 - t) * matcher.drift(v, den, t, sigma)
    P_ref = yt + (1.0 - t) * ref_drift(v, den, t, sigma)
    if not np.allclose(P_cand, P_ref, atol=1e-7, rtol=0.0):
        max_d = float(np.max(np.abs(P_cand - P_ref)))
        return False, f"drift update P disagrees with reference operator (max={max_d:.3e})", None

    P = P_cand.astype(np.float64, copy=False)
    if not np.isfinite(P).all():
        return False, "P contains non-finite values", None
    max_abs = float(np.max(np.abs(P)))
    if max_abs > 10000.0:
        return False, f"max |P| = {max_abs:.3f} exceeds 10000.0", None

    # 3. Steric clash check: all distinct pairs >= 3.0 A
    diff_all = P[:, _IDX_I, :] - P[:, _IDX_J, :]
    d2_all = np.sum(diff_all * diff_all, axis=-1)
    min_d = float(np.sqrt(np.min(d2_all)))
    if min_d < 3.0:
        return False, f"steric clash: min pairwise distance {min_d:.6f} < 3.0", None

    # 4. Consecutive intra-chain bond length <= 4.19 A
    bond_diff = P[:, _BOND_J, :] - P[:, _BOND_I, :]
    max_bond = float(np.sqrt(np.max(np.sum(bond_diff * bond_diff, axis=-1))))
    if max_bond > 4.19:
        return False, f"stretched bond: max consecutive distance {max_bond:.6f} > 4.19", None

    # 5. Exact proper rigid chain geometry <= 1e-5 A (contract SVD formula)
    ref_c = ref.reshape(N_CHAINS, RES_PER_CHAIN, 3)
    ref_c = ref_c - ref_c.mean(axis=1, keepdims=True)  # (4, 13, 3)
    pred_c = P.reshape(F_FRAMES, N_CHAINS, RES_PER_CHAIN, 3)
    pred_c = pred_c - pred_c.mean(axis=2, keepdims=True)  # (F, 4, 13, 3)
    # C = ref_c^T @ pred_c for every (k, c): shape (F, 4, 3, 3)
    C = np.einsum("cri,kcrj->kcij", ref_c, pred_c)
    U, _, Vt = np.linalg.svd(C)
    UVt = U @ Vt
    sgn = np.sign(np.linalg.det(UVt))
    sgn[sgn == 0.0] = 1.0
    # R = U diag(1, 1, sgn) Vt
    U_scaled = U.copy()
    U_scaled[..., :, 2] *= sgn[..., None]
    R = U_scaled @ Vt
    fitted = np.einsum("cri,kcij->kcrj", ref_c, R)
    max_rigid_err = float(np.max(np.linalg.norm(fitted - pred_c, axis=-1)))
    if max_rigid_err > 1e-5:
        return False, f"rigid chain geometry error {max_rigid_err:.3e} > 1e-5", None

    return True, "ok", P


def score_case(
    ref: np.ndarray,
    mask: np.ndarray,
    G: np.ndarray,
    P: np.ndarray,
    kabsch_fn,
) -> dict[str, float]:
    """Compute the 5 exact contract error metrics for one case."""
    # 1. Observation frame (unaligned float64)
    obs_frame = float(np.mean(np.linalg.norm(P - G, axis=-1)))

    # 2 & 3. Aligned frames via geometry.kabsch_numpy (including float32 rounding -> float64)
    T = np.empty((F_FRAMES, N_SITES, 3), dtype=np.float64)
    P_al = np.empty((F_FRAMES, N_SITES, 3), dtype=np.float64)
    for k in range(F_FRAMES):
        T[k] = kabsch_fn(G[k], ref)[0].astype(np.float64)
        P_al[k] = kabsch_fn(P[k], ref)[0].astype(np.float64)
    E = P_al - T

    # L(X, k, c) for k = 0..141, c = 0..3 (568 pairs)
    dT = T[2:] - T[:-2]  # (142, 52, 3)
    dE = E[2:] - E[:-2]  # (142, 52, 3)
    LT = np.linalg.norm(dT, axis=-1).reshape(F_FRAMES - 2, N_CHAINS, RES_PER_CHAIN).mean(axis=-1)
    LE = np.linalg.norm(dE, axis=-1).reshape(F_FRAMES - 2, N_CHAINS, RES_PER_CHAIN).mean(axis=-1)

    LT_flat = LT.reshape(-1)
    LE_flat = LE.reshape(-1)
    # Lexicographical sort by (L(T,k,c), k, c): since flat index is 4*k + c, mergesort/stable preserves (k, c)
    order = np.argsort(LT_flat, kind="mergesort")
    quiet_motion = float(np.mean(LE_flat[order[:284]]))
    fast_motion = float(np.mean(LE_flat[order[-64:]]))

    # Symmetric union penalizes spurious as well as lost contacts.
    dG = np.linalg.norm(G[:, _INTER_I] - G[:, _INTER_J],axis=-1)
    dP = np.linalg.norm(P[:, _INTER_I] - P[:, _INTER_J],axis=-1)
    contact = (dG < 10.) | (dP < 10.)
    contact_distance = float(np.abs(dP-dG)[contact].mean()) if contact.any() else 0.

    # 5. Chain gaps: transverse error over all sites of all fully missing chains & records
    full_missing = (~mask.reshape(F_FRAMES, N_CHAINS, RES_PER_CHAIN)).all(axis=-1)
    ks, cs = np.nonzero(full_missing)
    trans_norms = []
    for k, c in zip(ks, cs):
        sl = slice(13 * c, 13 * (c + 1))
        u = helix_axis(T[k, sl])  # (3,)
        ek = E[k, sl]  # (13, 3)
        proj = (ek @ u)[:, None] * u[None, :]
        e_perp = ek - proj
        trans_norms.append(np.linalg.norm(e_perp, axis=-1))
    chain_gaps = float(np.mean(np.concatenate(trans_norms)))

    return {
        "obs_frame": obs_frame,
        "fast_motion": fast_motion,
        "quiet_motion": quiet_motion,
        "contact_distance": contact_distance,
        "chain_gaps": chain_gaps,
    }


def get_peak_rss_mib() -> float:
    # ru_maxrss on Linux is in KiB
    rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    vmhwm = 0.0
    try:
        for line in pathlib.Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                vmhwm = float(line.split()[1]) / 1024.0
                break
    except Exception:
        pass
    return max(rss_self, vmhwm, rss_self + rss_child)


def main() -> int:
    t_start = time.monotonic()
    log_dir = pathlib.Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    log_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "counts": {"total": 0, "pass": 0, "fail": 0},
        "families": {},
        "cases": [],
        "integrity_checks": [],
        "pooled": {},
        "regimes": {},
        "ceilings": {"pooled": POOLED_CEILINGS, "regime": REGIME_CEILINGS},
        "determinism": {"passed": False, "detail": "not run"},
        "memory": {"peak_mib": 0.0, "limit_mib": MAX_MEM_MIB, "passed": False},
        "elapsed_sec": 0.0,
        "reward": 0.0,
    }

    def finalize(all_ok: bool) -> int:
        results["elapsed_sec"] = round(time.monotonic() - t_start, 3)
        peak_mib = get_peak_rss_mib()
        mem_ok = peak_mib <= MAX_MEM_MIB
        results["memory"] = {
            "peak_mib": round(peak_mib, 2),
            "limit_mib": MAX_MEM_MIB,
            "passed": mem_ok,
        }
        # Summarize mandatory checks into counts/families/cases
        # Mandatory check list:
        # - integrity checks
        # - 6 regime families (geometry/interface + 5 ceilings each)
        # - pooled ceilings (5 metrics)
        # - determinism check
        # - memory check
        final_ok = bool(all_ok and mem_ok)
        results["reward"] = 1.0 if final_ok else 0.0
        (log_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        (log_dir / "reward.txt").write_text("1.0\n" if final_ok else "0.0\n")
        return 0

    # 1. Static workspace integrity checks
    integ_ok, integ_checks = check_workspace_integrity()
    results["integrity_checks"] = integ_checks
    results["families"]["integrity"] = {
        "total": len(integ_checks),
        "pass": sum(1 for c in integ_checks if c["passed"]),
        "fail": sum(1 for c in integ_checks if not c["passed"]),
        "passed": integ_ok,
    }
    for c in integ_checks:
        results["cases"].append(
            {"id": f"integrity/{c['name']}", "family": "integrity", "passed": c["passed"], "detail": c["detail"]}
        )

    if not integ_ok:
        results["counts"]["total"] = len(results["cases"])
        results["counts"]["pass"] = sum(1 for c in results["cases"] if c["passed"])
        results["counts"]["fail"] = results["counts"]["total"] - results["counts"]["pass"]
        return finalize(False)

    # 2. Import candidate matcher and geometry in this persistent Python 3 process
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))
    try:
        import geometry
        import interpolant_matcher
    except Exception as exc:
        results["cases"].append(
            {
                "id": "integrity/import",
                "family": "integrity",
                "passed": False,
                "detail": f"Import failed: {exc}\n{traceback.format_exc()}",
            }
        )
        results["families"]["integrity"]["total"] += 1
        results["families"]["integrity"]["fail"] += 1
        results["families"]["integrity"]["passed"] = False
        results["counts"]["total"] = len(results["cases"])
        results["counts"]["pass"] = sum(1 for c in results["cases"] if c["passed"])
        results["counts"]["fail"] = results["counts"]["total"] - results["counts"]["pass"]
        return finalize(False)

    bind_ok, bind_detail, orig_funcs = check_runtime_matcher_binding(interpolant_matcher)
    results["cases"].append(
        {"id": "integrity/runtime_binding", "family": "integrity", "passed": bind_ok, "detail": bind_detail}
    )
    results["families"]["integrity"]["total"] += 1
    if bind_ok:
        results["families"]["integrity"]["pass"] += 1
    else:
        results["families"]["integrity"]["fail"] += 1
        results["families"]["integrity"]["passed"] = False
        results["counts"]["total"] = len(results["cases"])
        results["counts"]["pass"] = sum(1 for c in results["cases"] if c["passed"])
        results["counts"]["fail"] = results["counts"]["total"] - results["counts"]["pass"]
        return finalize(False)

    matcher = interpolant_matcher.INTERP_MATCHER
    kabsch_fn = geometry.kabsch_numpy

    # 3. Evaluate all 6 regimes x 32 cases = 192 scored cases
    all_regimes_ok = True
    repeat_case_data = None
    repeat_orig_out = None
    consecutive_crashes = 0
    aborted_reason = None

    regime_means_list = []

    for r_idx, r_spec in enumerate(REGIME_SPECS):
        r_name = r_spec["name"]
        metrics_accum = {m: [] for m in POOLED_CEILINGS}
        case_pass = 0
        case_fail = 0
        first_errors = []

        for c_idx in range(CASES_PER_REGIME):
            case_id = f"{r_name}/case_{c_idx:02d}"
            if aborted_reason is not None:
                case_fail += 1
                results["cases"].append(
                    {"id": case_id, "family": r_name, "passed": False, "detail": aborted_reason}
                )
                continue

            data = generate_case(r_idx, c_idx)
            # Snapshot input bytes to verify read-only contract
            ref_in = data["ref"].copy()
            bank_in = data["bank"].copy()
            y0_in = data["y0"].copy()
            yt_in = data["yt"].copy()
            t_in = data["t"].copy()
            mask_in = data["mask"].copy()
            orig_bytes = (
                ref_in.tobytes(),
                bank_in.tobytes(),
                y0_in.tobytes(),
                yt_in.tobytes(),
                t_in.tobytes(),
                mask_in.tobytes(),
            )

            stdout_buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(stdout_buf):
                    out = matcher.recover(
                        ref_in, bank_in, y0_in, yt_in, t_in, data["sigma"], mask_in
                    )
                consecutive_crashes = 0
            except Exception as exc:
                consecutive_crashes += 1
                case_fail += 1
                detail = f"Exception in recover: {type(exc).__name__}: {exc}"
                if len(first_errors) < 5:
                    first_errors.append(f"{case_id}: {detail}")
                results["cases"].append(
                    {"id": case_id, "family": r_name, "passed": False, "detail": detail}
                )
                if consecutive_crashes >= 3:
                    aborted_reason = f"Aborted after {consecutive_crashes} consecutive crashes (last: {detail})"
                continue

            # Check stdout isolation
            stdout_text = stdout_buf.getvalue()
            if stdout_text:
                case_fail += 1
                detail = f"Candidate wrote {len(stdout_text)} chars to stdout"
                if len(first_errors) < 5:
                    first_errors.append(f"{case_id}: {detail}")
                results["cases"].append(
                    {"id": case_id, "family": r_name, "passed": False, "detail": detail}
                )
                continue

            # Check inputs not mutated
            after_bytes = (
                ref_in.tobytes(),
                bank_in.tobytes(),
                y0_in.tobytes(),
                yt_in.tobytes(),
                t_in.tobytes(),
                mask_in.tobytes(),
            )
            if after_bytes != orig_bytes:
                case_fail += 1
                detail = "Candidate mutated read-only input array(s)"
                if len(first_errors) < 5:
                    first_errors.append(f"{case_id}: {detail}")
                results["cases"].append(
                    {"id": case_id, "family": r_name, "passed": False, "detail": detail}
                )
                continue

            # Check return contract
            if not isinstance(out, tuple) or len(out) != 2:
                case_fail += 1
                detail = f"Expected tuple of length 2, got {type(out).__name__}"
                if len(first_errors) < 5:
                    first_errors.append(f"{case_id}: {detail}")
                results["cases"].append(
                    {"id": case_id, "family": r_name, "passed": False, "detail": detail}
                )
                continue
            v_out, den_out = out
            bad_fmt = None
            for label, arr in (("v", v_out), ("den", den_out)):
                if not isinstance(arr, np.ndarray):
                    bad_fmt = f"{label} is {type(arr).__name__}, expected np.ndarray"
                    break
                if arr.dtype != np.float64:
                    bad_fmt = f"{label}.dtype is {arr.dtype}, expected float64"
                    break
                if arr.shape != data["yt"].shape:
                    bad_fmt = f"{label}.shape is {arr.shape}, expected {data['yt'].shape}"
                    break
                if not np.isfinite(arr).all():
                    bad_fmt = f"{label} contains non-finite values"
                    break
            if bad_fmt is not None:
                case_fail += 1
                if len(first_errors) < 5:
                    first_errors.append(f"{case_id}: {bad_fmt}")
                results["cases"].append(
                    {"id": case_id, "family": r_name, "passed": False, "detail": bad_fmt}
                )
                continue

            # Save case (0, 0) for determinism repeat after all intervening calls
            if r_idx == 0 and c_idx == 0:
                repeat_case_data = data
                repeat_orig_out = (v_out.copy(), den_out.copy())

            # Check field consistency, drift operator agreement, and rigid/steric/bond geometry
            geom_ok, geom_detail, P = check_geometry_and_consistency(
                data["ref"],
                data["y0"],
                data["yt"],
                data["t"],
                data["sigma"],
                v_out,
                den_out,
                matcher,
            )
            if not geom_ok or P is None:
                case_fail += 1
                if len(first_errors) < 5:
                    first_errors.append(f"{case_id}: {geom_detail}")
                results["cases"].append(
                    {"id": case_id, "family": r_name, "passed": False, "detail": geom_detail}
                )
                continue

            # Score all 5 metrics
            scores = score_case(data["ref"], data["mask"], data["G"], P, kabsch_fn)
            for m, val in scores.items():
                metrics_accum[m].append(val)
            case_pass += 1
            results["cases"].append(
                {
                    "id": case_id,
                    "family": r_name,
                    "passed": True,
                    "metrics": {m: val for m, val in scores.items()},
                }
            )

        # Compute regime means and check regime ceilings
        if case_fail == 0 and len(metrics_accum["obs_frame"]) == CASES_PER_REGIME:
            r_means = {m: float(np.mean(metrics_accum[m])) for m in POOLED_CEILINGS}
            regime_means_list.append(r_means)
            r_ceiling_checks = {}
            for m, ceiling in REGIME_CEILINGS.items():
                limit = ceiling[r_idx] if isinstance(ceiling,list) else ceiling
                r_ceiling_checks[m] = r_means[m] <= limit
            r_passed = all(r_ceiling_checks.values())
        else:
            r_means = {
                m: (float(np.mean(metrics_accum[m])) if metrics_accum[m] else None)
                for m in POOLED_CEILINGS
            }
            r_ceiling_checks = {m: False for m in POOLED_CEILINGS}
            r_passed = False

        if not r_passed:
            all_regimes_ok = False

        results["regimes"][r_name] = {
            "means": {m: (v if v is not None else None) for m, v in r_means.items()},
            "ceiling_pass": r_ceiling_checks,
            "geometry_pass": case_pass,
            "geometry_fail": case_fail,
            "first_errors": first_errors,
            "passed": r_passed,
        }
        results["families"][r_name] = {
            "total": CASES_PER_REGIME,
            "pass": case_pass,
            "fail": case_fail,
            "passed": case_fail == 0,
        }

    # 4. Pooled ceilings across all 6 regimes
    pooled_ok = False
    if len(regime_means_list) == len(REGIME_SPECS):
        pooled_means = {
            m: float(np.mean([rm[m] for rm in regime_means_list])) for m in POOLED_CEILINGS
        }
        pooled_checks = {
            m: (pooled_means[m] <= POOLED_CEILINGS[m]) for m in POOLED_CEILINGS
        }
        pooled_ok = all(pooled_checks.values())
        results["pooled"] = {
            "means": {m: v for m, v in pooled_means.items()},
            "ceiling_pass": pooled_checks,
            "headroom_pct": {
                m: round(100.0 * (POOLED_CEILINGS[m] - pooled_means[m]) / POOLED_CEILINGS[m], 2)
                for m in POOLED_CEILINGS
            },
            "passed": pooled_ok,
        }
    else:
        results["pooled"] = {"means": {}, "ceiling_pass": {}, "passed": False}

    # 5. Determinism repeat after all intervening calls
    det_ok = False
    if repeat_case_data is not None and repeat_orig_out is not None and aborted_reason is None:
        try:
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rep_out = matcher.recover(
                    repeat_case_data["ref"].copy(),
                    repeat_case_data["bank"].copy(),
                    repeat_case_data["y0"].copy(),
                    repeat_case_data["yt"].copy(),
                    repeat_case_data["t"].copy(),
                    repeat_case_data["sigma"],
                    repeat_case_data["mask"].copy(),
                )
            if isinstance(rep_out, tuple) and len(rep_out) == 2 and not stdout_buf.getvalue():
                dv = float(np.max(np.abs(rep_out[0] - repeat_orig_out[0])))
                dd = float(np.max(np.abs(rep_out[1] - repeat_orig_out[1])))
                det_ok = (dv <= 1e-9) and (dd <= 1e-9)
                results["determinism"] = {
                    "passed": det_ok,
                    "max_abs_diff_v": dv,
                    "max_abs_diff_den": dd,
                    "detail": "ok" if det_ok else f"dv={dv:.3e}, dd={dd:.3e} (> 1e-9)",
                }
            else:
                results["determinism"] = {"passed": False, "detail": "invalid repeat output or stdout"}
        except Exception as exc:
            results["determinism"] = {"passed": False, "detail": f"repeat crashed: {exc}"}
    results["families"]["determinism"] = {
        "total": 1,
        "pass": 1 if det_ok else 0,
        "fail": 0 if det_ok else 1,
        "passed": det_ok,
    }
    results["cases"].append(
        {
            "id": "determinism/repeat_r0_c0",
            "family": "determinism",
            "passed": det_ok,
            "detail": results["determinism"].get("detail", ""),
        }
    )

    # 6. Post-run runtime binding check (ensure no monkey-patching occurred during calls)
    post_bind_ok, post_bind_detail, _ = check_runtime_matcher_binding(interpolant_matcher, orig_funcs)
    results["cases"].append(
        {
            "id": "integrity/post_runtime_binding",
            "family": "integrity",
            "passed": post_bind_ok,
            "detail": post_bind_detail,
        }
    )
    results["families"]["integrity"]["total"] += 1
    if post_bind_ok:
        results["families"]["integrity"]["pass"] += 1
    else:
        results["families"]["integrity"]["fail"] += 1
        results["families"]["integrity"]["passed"] = False

    # Aggregate gates are separate checks from valid returned fields.
    gates = []
    for family,record in [*results["regimes"].items(), ("pooled", results["pooled"])]:
        for key in POOLED_CEILINGS:
            gates.append({"id": f"{family}/{key}", "family": "ceilings",
                          "passed": bool(record["ceiling_pass"].get(key,False)),
                          "value": record["means"].get(key)})
    results["cases"].extend(gates)
    passed = sum(gate["passed"] for gate in gates)
    results["families"]["ceilings"] = {"total": len(gates), "pass": passed,
        "fail": len(gates)-passed, "passed": passed == len(gates)}
    # Totals
    results["counts"]["total"] = len(results["cases"])
    results["counts"]["pass"] = sum(1 for c in results["cases"] if c["passed"])
    results["counts"]["fail"] = results["counts"]["total"] - results["counts"]["pass"]

    all_ok = bool(integ_ok and bind_ok and post_bind_ok and all_regimes_ok and pooled_ok and det_ok)
    return finalize(all_ok)


if __name__ == "__main__":
    sys.exit(main())
