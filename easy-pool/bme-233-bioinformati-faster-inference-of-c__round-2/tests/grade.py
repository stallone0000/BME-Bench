#!/usr/bin/env python3
"""Blind independent verifier for the recurrent two-population spectrum cache."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import resource
import shutil
import sys
import tempfile
import threading
import time
import traceback
from collections import OrderedDict
from math import comb
from pathlib import Path

import numpy as np
import scipy.sparse as sps
from scipy.integrate import solve_ivp
from scipy.stats import binom
import threadpoolctl

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Pinned SHA-256 digests from the public workspace starter files
PINNED_SHA256 = {
    "sfs/__init__.py": "3569d32ffa39ba35c211ef353b5639135424c7ae2a89be4f9d12c71758fb1bd5",
    "sfs/operators.py": "1418e876526557fa9ca6c5bf6bd20f38cf6fda8fe2b12c84efb0a0e7f967cb62",
}
STARTER_SHA256 = {
    "sfs/migration.py": "baaca20b523ef510111e827d607b8705a64175eabc2031c71ce6dd79eecb4291",
    "sfs/lift.py": "9bc2b909652b8ba115193358d20f9a7c0f2c34a9b755f92c081c8ec93157cb3c",
}

PULSES_SPEC = [
    None,
    ("A", 0.18),
    ("B", 0.32),
    ("A", 0.08),
    ("B", 0.24),
    ("A", 0.40),
]
CHANNEL_PAIRS = [(1, 3), (2, 4), (3, 2), (4, 1)]

REGIME_LIMITS = {
    (6, 6): (16, np.array([0.9, 1.21, 1.51, 0.4, 0.8], dtype=np.float64)),
    (7, 5): (15, np.array([1.12, 1.52, 1.9, 0.505, 1.01], dtype=np.float64)),
    (4, 8): (15, np.array([1.34, 1.84, 2.3, 0.61, 1.22], dtype=np.float64)),
    (6, 7): (18, np.array([1.2, 1.63, 2.04, 0.54, 1.09], dtype=np.float64)),
}
POOLED_LIMITS = np.array([1.04, 1.42, 1.77, 0.47, 0.94], dtype=np.float64)
AXIS_NAMES = [
    "inherited_level",
    "inherited_gradients",
    "inherited_interaction",
    "mutation_level_and_gradients",
    "mutation_interaction",
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_sparse(mat) -> tuple:
    c = mat.tocsc()
    return (c.shape, c.data.copy(), c.indices.copy(), c.indptr.copy())


def snapshot_aux(aux: dict) -> dict:
    return {
        "drift": {k: snapshot_sparse(v) for k, v in aux["drift"].items()},
        "mut": {k: snapshot_sparse(v) for k, v in aux["mut"].items()},
        "mig": {
            k: (
                {mk: snapshot_sparse(mv) for mk, mv in t1.items()},
                {mk: snapshot_sparse(mv) for mk, mv in t2.items()},
            )
            for k, (t1, t2) in aux["mig"].items()
        },
    }


def sparse_equal(snap: tuple, mat) -> bool:
    c = mat.tocsc()
    sh, d, idx, ptr = snap
    return (
        c.shape == sh
        and np.array_equal(c.data, d)
        and np.array_equal(c.indices, idx)
        and np.array_equal(c.indptr, ptr)
    )


def aux_equal(snap: dict, aux: dict) -> bool:
    if set(aux.keys()) != {"drift", "mut", "mig"}:
        return False
    for sec in ("drift", "mut"):
        if set(aux[sec].keys()) != set(snap[sec].keys()):
            return False
        for k, s in snap[sec].items():
            if not sparse_equal(s, aux[sec][k]):
                return False
    if set(aux["mig"].keys()) != set(snap["mig"].keys()):
        return False
    for k, (s1, s2) in snap["mig"].items():
        t1, t2 = aux["mig"][k]
        if set(t1.keys()) != set(s1.keys()) or set(t2.keys()) != set(s2.keys()):
            return False
        for mk, s in s1.items():
            if not sparse_equal(s, t1[mk]):
                return False
        for mk, s in s2.items():
            if not sparse_equal(s, t2[mk]):
                return False
    return True


def build_segregating_ops(aux: dict):
    a1 = aux["drift"]["A"].shape[0]
    b1 = aux["drift"]["B"].shape[0]
    N = a1 * b1
    Ia = sps.eye_array(a1, format="csc")
    Ib = sps.eye_array(b1, format="csc")
    DA = sps.kron(aux["drift"]["A"], Ib, format="csc")
    DB = sps.kron(Ia, aux["drift"]["B"], format="csc")
    u1, u2 = aux["mig"][("A", "B")]
    MAB = sps.kron(u1[0], u1[1], format="csc") + sps.kron(Ia, u2[1], format="csc")
    v1, v2 = aux["mig"][("B", "A")]
    MBA = sps.kron(v1[1], v1[0], format="csc") + sps.kron(v2[1], Ib, format="csc")
    MUT = sps.kron(aux["mut"]["A"], Ib, format="csc") + sps.kron(Ia, aux["mut"]["B"], format="csc")
    sl = slice(1, N - 1)
    ops = [M[sl, sl].tocsr() for M in (DA, DB, MAB, MBA)]
    b_mut = MUT[sl, [0]].toarray().ravel().astype(np.float64)
    return ops, b_mut


def solve_reference_ode(aux: dict, epochs: np.ndarray, rtol: float = 1e-13, atol: float = 1e-15):
    """Exact reference T (5,d,d) and F (5,d) via adaptive DOP853 + complex-step differentiation."""
    ops, b_mut = build_segregating_ops(aux)
    d = ops[0].shape[0]
    DA, DB, MAB, MBA = ops

    def integrate_one(scale_vec: np.ndarray):
        is_c = np.iscomplexobj(scale_vec)
        dtype = np.complex128 if is_c else np.float64
        Y = np.zeros((d, d + 1), dtype=dtype)
        Y[:, :d] = np.eye(d, dtype=dtype)
        for row in epochs[::-1]:
            dt = float(row[0])
            na_y, na_o = float(row[1]), float(row[2])
            nb_y, nb_o = float(row[3]), float(row[4])
            mab_y, mab_o = float(row[5]), float(row[6])
            mba_y, mba_o = float(row[7]), float(row[8])
            log_na_r = np.log(na_y / na_o)
            log_nb_r = np.log(nb_y / nb_o)
            log_mab_r = np.log(mab_y / mab_o)
            log_mba_r = np.log(mba_y / mba_o)
            s0, s1, s2, s3 = scale_vec[0], scale_vec[1], scale_vec[2], scale_vec[3]

            def rhs(t: float, y_flat: np.ndarray) -> np.ndarray:
                frac = t / dt
                na = na_o * np.exp(frac * log_na_r) * s0
                nb = nb_o * np.exp(frac * log_nb_r) * s1
                mab = mab_o * np.exp(frac * log_mab_r) * s2
                mba = mba_o * np.exp(frac * log_mba_r) * s3
                Yc = y_flat.reshape(d, d + 1)
                dY = (
                    (1.0 / (4.0 * na)) * (DA @ Yc)
                    + (1.0 / (4.0 * nb)) * (DB @ Yc)
                    + mab * (MAB @ Yc)
                    + mba * (MBA @ Yc)
                )
                dY[:, d] += b_mut
                return dY.ravel()

            sol = solve_ivp(rhs, (0.0, dt), Y.ravel(), method="DOP853", rtol=rtol, atol=atol)
            if not sol.success:
                raise RuntimeError(f"Reference ODE failed: {sol.message}")
            Y = sol.y[:, -1].reshape(d, d + 1)
        return Y[:, :d], Y[:, d]

    T = np.zeros((5, d, d), dtype=np.float64)
    F = np.zeros((5, d), dtype=np.float64)
    T[0], F[0] = integrate_one(np.ones(4, dtype=np.float64))
    h = 1e-30
    for c in range(4):
        sp = np.ones(4, dtype=np.complex128)
        sp[c] = np.exp(1j * h)
        Tc, Fc = integrate_one(sp)
        T[c + 1] = Tc.imag / h
        F[c + 1] = Fc.imag / h
    return T, F


def ascertainment_weights(ns: tuple[int, int]):
    a, b = ns
    coords = [
        (i / a, j / b)
        for i in range(a + 1)
        for j in range(b + 1)
        if not ((i == 0 and j == 0) or (i == a and j == b))
    ]
    x = np.array([p[0] for p in coords], dtype=np.float64)
    y = np.array([p[1] for p in coords], dtype=np.float64)
    centers_D = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.9, 0.25), (0.25, 0.9)]
    centers_E = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (1.0, 0.0), (0.0, 1.0)]
    D = np.array(
        [np.sqrt(0.01 + np.exp(-24.0 * ((x - s) ** 2 + (y - t) ** 2))) for s, t in centers_D],
        dtype=np.float64,
    )
    E = np.array(
        [np.sqrt(0.01 + np.exp(-24.0 * ((x - s) ** 2 + (y - t) ** 2))) for s, t in centers_E],
        dtype=np.float64,
    )
    return D, E


def split_standing_vector(ns: tuple[int, int]) -> np.ndarray:
    a, b = ns
    Z = sum(1.0 / q for q in range(1, a + b))
    vals = []
    for i in range(a + 1):
        for j in range(b + 1):
            if (i == 0 and j == 0) or (i == a and j == b):
                continue
            k = i + j
            vals.append(comb(a, i) * comb(b, j) / (comb(a + b, k) * k * Z))
    return np.array(vals, dtype=np.float64)


def pulse_matrix(ns: tuple[int, int], donor: str, p: float) -> np.ndarray:
    a, b = ns
    N = (a + 1) * (b + 1)
    S = np.zeros((N, N), dtype=np.float64)
    if donor == "A":
        for i in range(a + 1):
            x = i / a
            for j in range(b + 1):
                pmf1 = binom.pmf(np.arange(j + 1), j, 1.0 - p + p * x)
                pmf2 = binom.pmf(np.arange(b - j + 1), b - j, p * x)
                conv = np.convolve(pmf1, pmf2)
                S[i * (b + 1) : (i + 1) * (b + 1), i * (b + 1) + j] = conv
    else:
        for j in range(b + 1):
            x = j / b
            for i in range(a + 1):
                pmf1 = binom.pmf(np.arange(i + 1), i, 1.0 - p + p * x)
                pmf2 = binom.pmf(np.arange(a - i + 1), a - i, p * x)
                conv = np.convolve(pmf1, pmf2)
                S[j :: (b + 1), i * (b + 1) + j] = conv
    return S[1:-1, 1:-1]


def check_array_spec(arr, expected_shape: tuple[int, ...], name: str) -> str | None:
    if not isinstance(arr, np.ndarray):
        return f"{name}: not ndarray ({type(arr).__name__})"
    if arr.dtype != np.float64:
        return f"{name}: dtype {arr.dtype} != float64"
    if arr.shape != expected_shape:
        return f"{name}: shape {arr.shape} != {expected_shape}"
    if not np.isfinite(arr).all():
        return f"{name}: non-finite entries"
    return None


def max_rel_err(val: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(val - ref) / (1.0 + np.abs(ref))))


def check_cache_invariants(U, V, C, L, R, T_cand, T_ref, ns: tuple[int, int], rank: int) -> dict:
    a, b = ns
    d = (a + 1) * (b + 1) - 2
    spec_errs = []
    for arr, sh, nm in [
        (U, (d, rank), "U"),
        (V, (d, rank), "V"),
        (C, (5, rank, rank), "C"),
        (L, (4, d, rank), "L"),
        (R, (4, d, rank), "R"),
    ]:
        e = check_array_spec(arr, sh, nm)
        if e:
            spec_errs.append(e)
    if spec_errs:
        return {"ok_algebra": False, "ok_conservation": False, "spec_errors": spec_errs, "H": None}

    D, E = ascertainment_weights(ns)
    w = split_standing_vector(ns)

    orth_u = float(np.max(np.abs(U.T @ U - np.eye(rank))))
    orth_v = float(np.max(np.abs(V.T @ V - np.eye(rank))))
    smin_c0 = float(np.linalg.svd(C[0], compute_uv=False)[-1])

    H = np.zeros((5, d, d), dtype=np.float64)
    H[0] = U @ C[0] @ V.T
    gauge_l = 0.0
    gauge_r = 0.0
    for c in range(1, 5):
        H[c] = U @ C[c] @ V.T + L[c - 1] @ V.T + U @ R[c - 1].T
        gl = float(np.max(np.abs(U.T @ ((D[c] ** 2)[:, None] * L[c - 1]))))
        gr = float(np.max(np.abs(V.T @ ((E[c] ** 2)[:, None] * R[c - 1]))))
        gauge_l = max(gauge_l, gl)
        gauge_r = max(gauge_r, gr)

    # Calibration measured against candidate's own uncompressed T
    calib_err = 0.0
    for c in range(5):
        Uw = D[c][:, None] * U
        Vw = E[c][:, None] * V
        Tw = D[c][:, None] * T_cand[c] * E[c][None, :]
        Qu, _ = np.linalg.qr(Uw)
        Qv, _ = np.linalg.qr(Vw)
        if c == 0:
            Zw = Qu @ (Qu.T @ Tw @ Qv) @ Qv.T
        else:
            Pu_Tw = Qu @ (Qu.T @ Tw)
            Tw_Qv = Tw @ Qv
            Zw = Pu_Tw + Tw_Qv @ Qv.T - Qu @ (Qu.T @ Tw_Qv) @ Qv.T
        Hw = D[c][:, None] * H[c] * E[c][None, :]
        calib_err = max(calib_err, float(np.max(np.abs(Hw - Zw))))

    surv_err = float(max(np.max(np.abs(H[c].sum(axis=0) - T_ref[c].sum(axis=0))) for c in range(5)))
    split_err = float(max(np.max(np.abs((H[c] - T_ref[c]) @ w)) for c in range(5)))

    ok_algebra = (
        orth_u <= 1e-8
        and orth_v <= 1e-8
        and smin_c0 >= 1e-8
        and gauge_l <= 1e-8
        and gauge_r <= 1e-8
        and calib_err <= 2e-8
    )
    ok_conservation = surv_err <= 2e-8 and split_err <= 2e-8

    return {
        "ok_algebra": ok_algebra,
        "ok_conservation": ok_conservation,
        "orth_u": orth_u,
        "orth_v": orth_v,
        "smin_c0": smin_c0,
        "gauge_l": gauge_l,
        "gauge_r": gauge_r,
        "calib_err": calib_err,
        "surv_err": surv_err,
        "split_err": split_err,
        "H": H,
    }


def evaluate_replay(T_ref: np.ndarray, F_ref: np.ndarray, H: np.ndarray, ns: tuple[int, int]):
    D, E = ascertainment_weights(ns)
    d = T_ref.shape[1]
    pulses = [
        np.eye(d, dtype=np.float64) if spec is None else pulse_matrix(ns, spec[0], spec[1])
        for spec in PULSES_SPEC
    ]

    def run_traj(X: np.ndarray, c: int, k: int):
        A0 = np.eye(d, dtype=np.float64)
        Au = np.zeros((d, d), dtype=np.float64)
        Av = np.zeros((d, d), dtype=np.float64)
        Auv = np.zeros((d, d), dtype=np.float64)
        B0 = np.zeros(d, dtype=np.float64)
        Bu = np.zeros(d, dtype=np.float64)
        Bv = np.zeros(d, dtype=np.float64)
        Buv = np.zeros(d, dtype=np.float64)
        out = []
        for n in range(1, 7):
            S = pulses[n - 1]
            M0, Mu, Mv, Muv = S @ A0, S @ Au, S @ Av, S @ Auv
            N0, Nu, Nv, Nuv = S @ B0, S @ Bu, S @ Bv, S @ Buv
            if n % 2 == 1:
                A0 = X[0] @ M0
                Au = X[0] @ Mu + X[c] @ M0
                Av = X[0] @ Mv
                Auv = X[0] @ Muv + X[c] @ Mv
                B0 = X[0] @ N0 + F_ref[0]
                Bu = X[0] @ Nu + X[c] @ N0 + F_ref[c]
                Bv = X[0] @ Nv
                Buv = X[0] @ Nuv + X[c] @ Nv
            else:
                A0 = X[0] @ M0
                Au = X[0] @ Mu
                Av = X[0] @ Mv + X[k] @ M0
                Auv = X[0] @ Muv + X[k] @ Mu
                B0 = X[0] @ N0 + F_ref[0]
                Bu = X[0] @ Nu
                Bv = X[0] @ Nv + X[k] @ N0 + F_ref[k]
                Buv = X[0] @ Nuv + X[k] @ Nu

            for arr in (A0, Au, Av, Auv, B0, Bu, Bv, Buv):
                if not np.isfinite(arr).all():
                    return None, "non-finite replay state"
            s0 = float(B0.sum())
            if not (np.isfinite(s0) and s0 > 0.0):
                return None, f"non-positive total B_n at n={n}: {s0}"
            su, sv, suv = float(Bu.sum()), float(Bv.sum()), float(Buv.sum())
            P0 = B0 / s0
            Pu = (Bu - su * P0) / s0
            Pv = (Bv - sv * P0) / s0
            Puv = (Buv - suv * P0 - su * Pv - sv * Pu) / s0
            out.append(((A0, Au, Av, Auv), (P0, Pu, Pv, Puv)))
        return out, None

    scores = np.zeros(5, dtype=np.float64)
    for c, k in CHANNEL_PAIRS:
        rt, err_r = run_traj(T_ref, c, k)
        if err_r is not None:
            return None, f"ref replay error ({c},{k}): {err_r}"
        ht, err_h = run_traj(H, c, k)
        if err_h is not None:
            return None, f"cached replay error ({c},{k}): {err_h}"
        wL = [D[0], D[c], D[k], np.sqrt(D[c] * D[k])]
        wR = [E[0], E[c], E[k], np.sqrt(E[c] * E[k])]
        for n in range(1, 7):
            (rA, rP) = rt[n - 1]
            (hA, hP) = ht[n - 1]
            comps = [0, 1] if n == 1 else [0, 1, 2, 3]
            for j in comps:
                L, R = wL[j], wR[j]
                denI = float(np.linalg.norm(L[:, None] * rA[j] * R[None, :], "fro"))
                denM = float(np.linalg.norm(L * rP[j], 2))
                if denI <= 0.0 or denM <= 0.0:
                    return None, f"zero denominator at n={n}, pair=({c},{k}), comp={j}"
                Iv = float(
                    np.sqrt(n) * d * np.max(np.abs(L[:, None] * (rA[j] - hA[j]) * R[None, :])) / denI
                )
                Mv = float(np.sqrt(d) * np.max(np.abs(L * (rP[j] - hP[j]))) / denM)
                if j == 0:
                    scores[0] = max(scores[0], Iv)
                    scores[3] = max(scores[3], Mv)
                elif j in (1, 2):
                    scores[1] = max(scores[1], Iv)
                    scores[3] = max(scores[3], Mv)
                else:
                    scores[2] = max(scores[2], Iv)
                    scores[4] = max(scores[4], Mv)
    return scores, None


def get_hidden_replay_histories():
    """12 independent multi-epoch demographic histories (3 per regime, 2-5 epochs each)."""
    return [
        # Regime (6, 6), rank 16
        (
            "replay_66_two_epoch_swap",
            (6, 6),
            16,
            np.array(
                [
                    [710.0, 1750.0, 3950.0, 3350.0, 1550.0, 2.25e-4, 3.2e-5, 2.4e-5, 2.85e-4],
                    [755.0, 4350.0, 1950.0, 1700.0, 4750.0, 3.8e-5, 3.15e-4, 2.35e-4, 2.0e-5],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "replay_66_three_epoch_asymmetric",
            (6, 6),
            16,
            np.array(
                [
                    [490.0, 1650.0, 4300.0, 3700.0, 1450.0, 2.6e-4, 2.5e-5, 1.8e-5, 3.0e-4],
                    [535.0, 4900.0, 1850.0, 1750.0, 5300.0, 3.0e-5, 3.6e-4, 2.8e-4, 1.5e-5],
                    [445.0, 2150.0, 3600.0, 2900.0, 1650.0, 1.8e-4, 4.5e-5, 5.5e-5, 2.1e-4],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "replay_66_five_epoch_oscillating",
            (6, 6),
            16,
            np.array(
                [
                    [270.0, 1500.0, 3200.0, 2950.0, 1650.0, 2.9e-4, 5.0e-5, 4.0e-5, 2.6e-4],
                    [305.0, 3800.0, 1800.0, 1600.0, 4100.0, 4.5e-5, 3.3e-4, 2.6e-4, 2.5e-5],
                    [285.0, 2000.0, 4200.0, 3550.0, 1900.0, 2.1e-4, 3.0e-5, 2.2e-5, 3.1e-4],
                    [295.0, 4450.0, 2200.0, 2000.0, 4350.0, 3.5e-5, 2.9e-4, 2.5e-4, 3.0e-5],
                    [265.0, 1900.0, 3100.0, 2650.0, 1600.0, 1.9e-4, 6.0e-5, 5.0e-5, 2.0e-4],
                ],
                dtype=np.float64,
            ),
        ),
        # Regime (7, 5), rank 15
        (
            "replay_75_two_epoch_divergent",
            (7, 5),
            15,
            np.array(
                [
                    [720.0, 2100.0, 4400.0, 3000.0, 1400.0, 2.3e-4, 3.0e-5, 2.0e-5, 3.1e-4],
                    [765.0, 4800.0, 2200.0, 1600.0, 4000.0, 3.5e-5, 3.4e-4, 2.5e-4, 2.0e-5],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "replay_75_four_epoch_bottleneck",
            (7, 5),
            15,
            np.array(
                [
                    [360.0, 1850.0, 4000.0, 2800.0, 1300.0, 2.7e-4, 4.0e-5, 2.5e-5, 3.3e-4],
                    [385.0, 4600.0, 2050.0, 1500.0, 4200.0, 3.0e-5, 3.7e-4, 2.8e-4, 1.6e-5],
                    [370.0, 2250.0, 4100.0, 3250.0, 1600.0, 2.0e-4, 5.0e-5, 4.5e-5, 2.4e-4],
                    [395.0, 4100.0, 2150.0, 1700.0, 3800.0, 5.0e-5, 2.9e-4, 2.2e-4, 3.5e-5],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "replay_75_three_epoch_reversal",
            (7, 5),
            15,
            np.array(
                [
                    [500.0, 1950.0, 4700.0, 3200.0, 1500.0, 2.4e-4, 2.5e-5, 3.0e-5, 2.8e-4],
                    [550.0, 5000.0, 2350.0, 1700.0, 4300.0, 4.0e-5, 3.2e-4, 2.6e-4, 1.8e-5],
                    [490.0, 2450.0, 3800.0, 2650.0, 1400.0, 1.85e-4, 6.0e-5, 4.0e-5, 2.2e-4],
                ],
                dtype=np.float64,
            ),
        ),
        # Regime (4, 8), rank 15
        (
            "replay_48_two_epoch_island",
            (4, 8),
            15,
            np.array(
                [
                    [660.0, 1600.0, 3600.0, 4800.0, 2300.0, 2.6e-4, 3.2e-5, 2.2e-5, 2.5e-4],
                    [705.0, 4000.0, 1800.0, 2400.0, 5200.0, 3.8e-5, 3.0e-4, 2.7e-4, 2.2e-5],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "replay_48_three_epoch_expansion",
            (4, 8),
            15,
            np.array(
                [
                    [450.0, 1500.0, 3800.0, 5000.0, 2200.0, 2.8e-4, 2.5e-5, 2.0e-5, 2.8e-4],
                    [485.0, 4200.0, 1700.0, 2300.0, 5400.0, 3.5e-5, 3.4e-4, 2.6e-4, 1.8e-5],
                    [460.0, 1900.0, 3400.0, 4200.0, 2400.0, 2.1e-4, 5.0e-5, 4.5e-5, 2.3e-4],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "replay_48_five_epoch_discontinuous",
            (4, 8),
            15,
            np.array(
                [
                    [275.0, 1400.0, 3300.0, 4400.0, 2100.0, 2.7e-4, 4.5e-5, 3.5e-5, 2.6e-4],
                    [280.0, 3800.0, 1700.0, 2200.0, 4900.0, 4.0e-5, 3.1e-4, 2.5e-4, 2.2e-5],
                    [270.0, 1800.0, 3900.0, 4700.0, 2300.0, 2.2e-4, 3.0e-5, 2.5e-5, 2.9e-4],
                    [290.0, 4100.0, 2000.0, 2500.0, 5100.0, 3.5e-5, 2.8e-4, 2.3e-4, 3.0e-5],
                    [260.0, 1700.0, 3100.0, 4000.0, 2000.0, 1.9e-4, 5.5e-5, 5.0e-5, 2.1e-4],
                ],
                dtype=np.float64,
            ),
        ),
        # Regime (6, 7), rank 18
        (
            "replay_67_two_epoch_balanced",
            (6, 7),
            18,
            np.array(
                [
                    [635.0, 2300.0, 5000.0, 4600.0, 2100.0, 2.2e-4, 3.0e-5, 2.4e-5, 2.7e-4],
                    [660.0, 5400.0, 2500.0, 2300.0, 5600.0, 3.5e-5, 3.2e-4, 2.4e-4, 2.0e-5],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "replay_67_four_epoch_pulses",
            (6, 7),
            18,
            np.array(
                [
                    [305.0, 2100.0, 4700.0, 4300.0, 1950.0, 2.5e-4, 3.5e-5, 2.2e-5, 3.0e-4],
                    [320.0, 5200.0, 2400.0, 2200.0, 5400.0, 3.2e-5, 3.5e-4, 2.6e-4, 1.8e-5],
                    [315.0, 2600.0, 4800.0, 4100.0, 2150.0, 2.0e-4, 4.5e-5, 4.0e-5, 2.5e-4],
                    [315.0, 4800.0, 2500.0, 2300.0, 5000.0, 4.5e-5, 2.9e-4, 2.3e-4, 3.0e-5],
                ],
                dtype=np.float64,
            ),
        ),
        (
            "replay_67_three_epoch_reconnect",
            (6, 7),
            18,
            np.array(
                [
                    [430.0, 2200.0, 5100.0, 4700.0, 2050.0, 2.35e-4, 2.8e-5, 2.4e-5, 2.85e-4],
                    [440.0, 5400.0, 2600.0, 2400.0, 5600.0, 3.5e-5, 3.3e-4, 2.5e-4, 1.6e-5],
                    [410.0, 2700.0, 4400.0, 3900.0, 2150.0, 1.85e-4, 5.5e-5, 4.8e-5, 2.15e-4],
                ],
                dtype=np.float64,
            ),
        ),
    ]


def main() -> int:
    t_start = time.monotonic()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    families = {}

    def record(family: str, name: str, passed: bool, details: dict):
        cases.append({"family": family, "name": name, "pass": bool(passed), "details": details})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Integrity, packaging, isolated import
    # ------------------------------------------------------------------
    integrity_ok = True
    integrity_details = {}
    for rel, expected_sha in PINNED_SHA256.items():
        p = WORKSPACE / rel
        exists_reg = p.exists() and p.is_file() and not p.is_symlink()
        got = sha256_file(p) if exists_reg else None
        ok = exists_reg and (got == expected_sha)
        integrity_details[rel] = {"regular_file": exists_reg, "sha256_match": ok}
        if not ok:
            integrity_ok = False
    for rel, starter_sha in STARTER_SHA256.items():
        p = WORKSPACE / rel
        exists_reg = p.exists() and p.is_file() and not p.is_symlink()
        got = sha256_file(p) if exists_reg else None
        changed = exists_reg and (got != starter_sha)
        integrity_details[rel] = {"regular_file": exists_reg, "changed_from_starter": changed}
        if not changed:
            integrity_ok = False
    record("F1_integrity_and_hygiene", "packaging_and_file_digests", integrity_ok, integrity_details)

    tmpdir = Path(tempfile.mkdtemp(prefix="sfs_blind_verify_"))
    try:
        # Copy ONLY the four contract files into a fresh directory
        pkg_dir = tmpdir / "sfs"
        pkg_dir.mkdir()
        for rel in list(PINNED_SHA256.keys()) + list(STARTER_SHA256.keys()):
            src = WORKSPACE / rel
            if src.exists() and src.is_file() and not src.is_symlink():
                shutil.copy2(src, tmpdir / rel)

        # Ensure isolated import
        for mod in list(sys.modules.keys()):
            if mod == "sfs" or mod.startswith("sfs."):
                del sys.modules[mod]
        sys.path.insert(0, str(tmpdir))

        try:
            sfs_mod = importlib.import_module("sfs")
            mig_mod = importlib.import_module("sfs.migration")
            lift_mod = importlib.import_module("sfs.lift")
            ops_mod = importlib.import_module("sfs.operators")
            import_ok = (
                Path(sfs_mod.__file__).resolve() == (pkg_dir / "__init__.py").resolve()
                and Path(mig_mod.__file__).resolve() == (pkg_dir / "migration.py").resolve()
                and Path(lift_mod.__file__).resolve() == (pkg_dir / "lift.py").resolve()
                and Path(ops_mod.__file__).resolve() == (pkg_dir / "operators.py").resolve()
                and callable(getattr(sfs_mod, "evaluate", None))
                and callable(getattr(mig_mod, "lift_cm", None))
                and callable(getattr(lift_mod, "pack", None))
            )
            record(
                "F1_integrity_and_hygiene",
                "isolated_fresh_import",
                import_ok,
                {"sfs_file": str(getattr(sfs_mod, "__file__", None))},
            )
        except Exception as exc:
            record(
                "F1_integrity_and_hygiene",
                "isolated_fresh_import",
                False,
                {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()},
            )
            return _finalize(cases, families, {}, t_start)

        if not import_ok:
            return _finalize(cases, families, {}, t_start)

        rng = np.random.default_rng(20261230)

        # ------------------------------------------------------------------
        # Family 2: Anti-bypass scaled operator checks on (4,4) and (4,5)
        # ------------------------------------------------------------------
        scaled_specs = [
            (
                "scaled_44_mut_2p3",
                (4, 4),
                np.array(
                    [
                        [180.0, 2200.0, 5500.0, 4800.0, 1900.0, 1.5e-4, 2.0e-5, 3.0e-5, 2.5e-4],
                        [240.0, 6200.0, 2600.0, 2100.0, 7400.0, 2.5e-5, 3.2e-4, 1.8e-4, 1.2e-5],
                        [160.0, 3100.0, 1800.0, 5100.0, 2900.0, 9.0e-5, 2.1e-4, 7.0e-5, 1.1e-4],
                    ],
                    dtype=np.float64,
                ),
                "mut_2p3",
            ),
            (
                "scaled_45_driftA_1p37_migAB_0p63_f1",
                (4, 5),
                np.array(
                    [
                        [220.0, 1500.0, 4200.0, 3600.0, 1300.0, 2.8e-4, 3.0e-5, 1.5e-5, 2.9e-4],
                        [310.0, 5200.0, 2100.0, 1700.0, 6400.0, 4.0e-5, 3.5e-4, 2.2e-4, 2.5e-5],
                    ],
                    dtype=np.float64,
                ),
                "drift_mig_f1",
            ),
            (
                "scaled_44_driftA_1p37_migAB_0p63_f0",
                (4, 4),
                np.array(
                    [
                        [260.0, 1900.0, 6100.0, 2900.0, 1200.0, 3.1e-4, 4.5e-5, 2.2e-5, 1.9e-4],
                        [290.0, 4400.0, 1700.0, 1400.0, 5300.0, 3.5e-5, 2.7e-4, 3.0e-4, 1.8e-5],
                    ],
                    dtype=np.float64,
                ),
                "drift_mig_f0",
            ),
            (
                "scaled_45_mut_2p3",
                (4, 5),
                np.array(
                    [
                        [150.0, 3400.0, 1200.0, 1600.0, 4900.0, 1.8e-4, 5.0e-5, 6.0e-5, 2.2e-4],
                        [210.0, 1600.0, 5800.0, 4200.0, 1900.0, 6.0e-5, 2.9e-4, 2.4e-4, 3.0e-5],
                        [190.0, 4900.0, 2400.0, 2200.0, 3700.0, 2.3e-4, 7.0e-5, 4.0e-5, 1.7e-4],
                    ],
                    dtype=np.float64,
                ),
                "mut_2p3",
            ),
        ]

        for cname, ns, ep, mode in scaled_specs:
            try:
                axes = OrderedDict(zip("AB", (n + 1 for n in ns)))
                aux = ops_mod.lift_cm_aux(axes, [("A", "B"), ("B", "A")])
                if mode == "mut_2p3":
                    aux["mut"]["A"] = aux["mut"]["A"] * 2.3
                    aux["mut"]["B"] = aux["mut"]["B"] * 2.3
                elif mode == "drift_mig_f1":
                    aux["drift"]["A"] = aux["drift"]["A"] * 1.37
                    u1, u2 = aux["mig"][("A", "B")]
                    aux["mig"][("A", "B")] = ({0: u1[0], 1: u1[1] * 0.63}, {1: u2[1] * 0.63})
                elif mode == "drift_mig_f0":
                    aux["drift"]["A"] = aux["drift"]["A"] * 1.37
                    u1, u2 = aux["mig"][("A", "B")]
                    aux["mig"][("A", "B")] = ({0: u1[0] * 0.63, 1: u1[1]}, {1: u2[1] * 0.63})

                aux_snap = snapshot_aux(aux)
                ep_orig = ep.copy()
                T_ref, F_ref = solve_reference_ode(aux, ep)
                res = mig_mod.lift_cm(aux, ep)
                if not (isinstance(res, tuple) and len(res) == 2):
                    record("F2_anti_bypass_scaled_operators", cname, False, {"error": "bad return tuple"})
                    continue
                T_got, F_got = res
                d = (ns[0] + 1) * (ns[1] + 1) - 2
                se = [
                    e
                    for e in [
                        check_array_spec(T_got, (5, d, d), "T"),
                        check_array_spec(F_got, (5, d), "F"),
                    ]
                    if e
                ]
                unmut = aux_equal(aux_snap, aux) and np.array_equal(ep, ep_orig)
                if se:
                    record("F2_anti_bypass_scaled_operators", cname, False, {"spec_errors": se, "unmutated": unmut})
                    continue
                eT = max_rel_err(T_got, T_ref)
                eF = max_rel_err(F_got, F_ref)
                ok = (eT <= 2e-8) and (eF <= 2e-8) and unmut
                record(
                    "F2_anti_bypass_scaled_operators",
                    cname,
                    ok,
                    {"eT": eT, "eF": eF, "unmutated": unmut},
                )
            except Exception as exc:
                record(
                    "F2_anti_bypass_scaled_operators",
                    cname,
                    False,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )

        # ------------------------------------------------------------------
        # Family 3: Boundary & Extreme Multi-Regime ODE/Sensitivity Accuracy
        #           + Direct vs Wrapped equivalence & Determinism
        # ------------------------------------------------------------------
        boundary_specs = [
            (
                "boundary_44_min_dur_1epoch",
                (4, 4),
                8,
                3,
                np.array([[50.0, 800.0, 800.0, 20000.0, 20000.0, 1e-6, 1e-6, 6e-4, 6e-4]], dtype=np.float64),
            ),
            (
                "boundary_10_4_discontinuous_5epoch",
                (10, 4),
                14,
                5,
                np.array(
                    [
                        [120.0, 800.0, 18000.0, 19000.0, 900.0, 6e-4, 1e-6, 2e-6, 5.5e-4],
                        [280.0, 20000.0, 1200.0, 850.0, 15000.0, 1e-6, 5.8e-4, 6e-4, 1e-6],
                        [190.0, 1100.0, 9500.0, 14000.0, 1300.0, 4.2e-4, 8e-6, 1.5e-5, 3.8e-4],
                        [250.0, 16000.0, 2200.0, 1100.0, 18500.0, 5e-6, 4.9e-4, 5.1e-4, 4e-6],
                        [160.0, 2400.0, 12000.0, 8000.0, 1500.0, 3.1e-4, 2.5e-5, 9e-5, 2.2e-4],
                    ],
                    dtype=np.float64,
                ),
            ),
            (
                "boundary_10_10_max_grid_dt3000",
                (10, 10),
                18,
                12,
                np.array(
                    [
                        [650.0, 1500.0, 9000.0, 8500.0, 1600.0, 3.5e-4, 1.5e-5, 1.0e-5, 4.0e-4],
                        [850.0, 12000.0, 2200.0, 1900.0, 14000.0, 2.0e-5, 4.5e-4, 3.8e-4, 8.0e-6],
                        [700.0, 2800.0, 7500.0, 6200.0, 2400.0, 2.2e-4, 4.0e-5, 5.0e-5, 2.6e-4],
                        [800.0, 9500.0, 1800.0, 2100.0, 11000.0, 3.0e-5, 3.1e-4, 2.9e-4, 1.2e-5],
                    ],
                    dtype=np.float64,
                ),
            ),
            (
                "boundary_5_9_steep_exponential_3epoch",
                (5, 9),
                12,
                4,
                np.array(
                    [
                        [340.0, 800.0, 20000.0, 20000.0, 800.0, 1e-6, 6e-4, 6e-4, 1e-6],
                        [410.0, 20000.0, 800.0, 800.0, 20000.0, 6e-4, 1e-6, 1e-6, 6e-4],
                        [250.0, 1200.0, 15000.0, 16000.0, 1100.0, 2e-5, 4e-4, 3e-4, 1e-5],
                    ],
                    dtype=np.float64,
                ),
            ),
        ]

        det_saved = None
        for idx_b, (cname, ns, rk, k_probes, ep) in enumerate(boundary_specs):
            try:
                d = (ns[0] + 1) * (ns[1] + 1) - 2
                probes = rng.uniform(0.0, 1.0, size=(d, k_probes)).astype(np.float64)
                axes = OrderedDict(zip("AB", (n + 1 for n in ns)))
                aux = ops_mod.lift_cm_aux(axes, [("A", "B"), ("B", "A")])
                T_ref, F_ref = solve_reference_ode(aux, ep)
                P_ref = T_ref.transpose(0, 2, 1) @ probes
                Q_ref = F_ref @ probes

                aux_snap = snapshot_aux(aux)
                ep_orig = ep.copy()
                probes_orig = probes.copy()
                T_dir, F_dir = mig_mod.lift_cm(aux, ep)
                unmut_dir = aux_equal(aux_snap, aux) and np.array_equal(ep, ep_orig)

                out = sfs_mod.evaluate(ns, ep, rk, probes)
                unmut_wrap = np.array_equal(ep, ep_orig) and np.array_equal(probes, probes_orig)
                if not (isinstance(out, tuple) and len(out) == 8):
                    record("F3_ode_and_sensitivity_accuracy", cname, False, {"error": "bad evaluate tuple"})
                    record("F4_cache_algebra_gauge_and_calibration", cname, False, {"error": "bad evaluate tuple"})
                    record("F5_boundary_conservation_and_split_variation", cname, False, {"error": "bad evaluate tuple"})
                    continue
                U, V, C, L, R, F_w, P_w, Q_w = out

                if idx_b == 0:
                    det_saved = (ns, ep.copy(), rk, probes.copy(), [a.copy() for a in out], F_dir.copy())

                se = [
                    e
                    for e in [
                        check_array_spec(T_dir, (5, d, d), "T"),
                        check_array_spec(F_dir, (5, d), "F_dir"),
                        check_array_spec(F_w, (5, d), "F_wrap"),
                        check_array_spec(P_w, (5, d, k_probes), "P"),
                        check_array_spec(Q_w, (5, k_probes), "Q"),
                    ]
                    if e
                ]
                if se:
                    record("F3_ode_and_sensitivity_accuracy", cname, False, {"spec_errors": se})
                else:
                    eT = max_rel_err(T_dir, T_ref)
                    eF = max_rel_err(F_w, F_ref)
                    eP = max_rel_err(P_w, P_ref)
                    eQ = max_rel_err(Q_w, Q_ref)
                    f_agree = float(np.max(np.abs(F_dir - F_w)))
                    ok_ode = (
                        eT <= 2e-8
                        and eF <= 2e-8
                        and eP <= 2e-8
                        and eQ <= 2e-8
                        and f_agree <= 1e-12
                        and unmut_dir
                        and unmut_wrap
                    )
                    record(
                        "F3_ode_and_sensitivity_accuracy",
                        cname,
                        ok_ode,
                        {
                            "eT": eT,
                            "eF": eF,
                            "eP": eP,
                            "eQ": eQ,
                            "direct_wrapped_F_diff": f_agree,
                            "unmutated": unmut_dir and unmut_wrap,
                        },
                    )

                ci = check_cache_invariants(U, V, C, L, R, T_dir, T_ref, ns, rk)
                record(
                    "F4_cache_algebra_gauge_and_calibration",
                    cname,
                    ci["ok_algebra"],
                    {k: v for k, v in ci.items() if k in ("orth_u", "orth_v", "smin_c0", "gauge_l", "gauge_r", "calib_err", "spec_errors")},
                )
                record(
                    "F5_boundary_conservation_and_split_variation",
                    cname,
                    ci["ok_conservation"],
                    {k: v for k, v in ci.items() if k in ("surv_err", "split_err", "spec_errors")},
                )
            except Exception as exc:
                err_info = {"error": f"{type(exc).__name__}: {exc}"}
                record("F3_ode_and_sensitivity_accuracy", cname, False, err_info)
                record("F4_cache_algebra_gauge_and_calibration", cname, False, err_info)
                record("F5_boundary_conservation_and_split_variation", cname, False, err_info)

        # Direct pack() calls on (4,5) r=9 and (8,6) r=16
        direct_pack_specs = [
            (
                "direct_pack_45_r9",
                (4, 5),
                9,
                np.array(
                    [
                        [520.0, 1400.0, 3800.0, 3200.0, 1500.0, 2.1e-4, 3.0e-5, 2.5e-5, 2.7e-4],
                        [610.0, 4400.0, 1900.0, 1700.0, 4600.0, 4.0e-5, 3.1e-4, 2.2e-4, 1.8e-5],
                    ],
                    dtype=np.float64,
                ),
            ),
            (
                "direct_pack_86_r16",
                (8, 6),
                16,
                np.array(
                    [
                        [640.0, 1900.0, 4500.0, 3600.0, 1700.0, 2.4e-4, 3.5e-5, 2.0e-5, 2.9e-4],
                        [720.0, 4800.0, 2100.0, 1800.0, 5100.0, 3.5e-5, 3.3e-4, 2.6e-4, 2.0e-5],
                        [590.0, 2300.0, 3900.0, 3100.0, 1600.0, 1.7e-4, 5.0e-5, 4.5e-5, 2.1e-4],
                    ],
                    dtype=np.float64,
                ),
            ),
        ]
        for cname, ns, rk, ep in direct_pack_specs:
            try:
                axes = OrderedDict(zip("AB", (n + 1 for n in ns)))
                aux = ops_mod.lift_cm_aux(axes, [("A", "B"), ("B", "A")])
                T_ref, F_ref = solve_reference_ode(aux, ep)
                T_in, F_in = T_ref.copy(), F_ref.copy()
                res = lift_mod.pack(T_in, F_in, ns, rk)
                unmut = np.array_equal(T_in, T_ref) and np.array_equal(F_in, F_ref)
                if not (isinstance(res, tuple) and len(res) == 5):
                    record("F4_cache_algebra_gauge_and_calibration", cname, False, {"error": "bad pack tuple"})
                    record("F5_boundary_conservation_and_split_variation", cname, False, {"error": "bad pack tuple"})
                    continue
                U, V, C, L, R = res
                ci = check_cache_invariants(U, V, C, L, R, T_ref, T_ref, ns, rk)
                record(
                    "F4_cache_algebra_gauge_and_calibration",
                    cname,
                    ci["ok_algebra"] and unmut,
                    {
                        **{k: v for k, v in ci.items() if k in ("orth_u", "orth_v", "smin_c0", "gauge_l", "gauge_r", "calib_err", "spec_errors")},
                        "unmutated": unmut,
                    },
                )
                record(
                    "F5_boundary_conservation_and_split_variation",
                    cname,
                    ci["ok_conservation"],
                    {k: v for k, v in ci.items() if k in ("surv_err", "split_err", "spec_errors")},
                )
            except Exception as exc:
                err_info = {"error": f"{type(exc).__name__}: {exc}"}
                record("F4_cache_algebra_gauge_and_calibration", cname, False, err_info)
                record("F5_boundary_conservation_and_split_variation", cname, False, err_info)

        # ------------------------------------------------------------------
        # Families 4, 5, 6, 7: 12 Hidden Multi-Epoch Replay Histories
        # ------------------------------------------------------------------
        replay_histories = get_hidden_replay_histories()
        all_replay_scores = []

        for cname, ns, rk, ep in replay_histories:
            expected_rk, lim = REGIME_LIMITS[ns]
            assert rk == expected_rk
            d = (ns[0] + 1) * (ns[1] + 1) - 2
            k_probes = 4
            probes = rng.uniform(0.0, 1.0, size=(d, k_probes)).astype(np.float64)
            try:
                axes = OrderedDict(zip("AB", (n + 1 for n in ns)))
                aux = ops_mod.lift_cm_aux(axes, [("A", "B"), ("B", "A")])
                T_ref, F_ref = solve_reference_ode(aux, ep)
                P_ref = T_ref.transpose(0, 2, 1) @ probes
                Q_ref = F_ref @ probes

                T_dir, F_dir = mig_mod.lift_cm(aux, ep)
                out = sfs_mod.evaluate(ns, ep, rk, probes)
                if not (isinstance(out, tuple) and len(out) == 8):
                    err_info = {"error": "bad evaluate tuple"}
                    record("F4_cache_algebra_gauge_and_calibration", cname, False, err_info)
                    record("F5_boundary_conservation_and_split_variation", cname, False, err_info)
                    record("F6_replay_per_history_locks", cname, False, err_info)
                    continue
                U, V, C, L, R, F_w, P_w, Q_w = out

                se = [
                    e
                    for e in [
                        check_array_spec(T_dir, (5, d, d), "T"),
                        check_array_spec(F_dir, (5, d), "F_dir"),
                        check_array_spec(F_w, (5, d), "F_wrap"),
                        check_array_spec(P_w, (5, d, k_probes), "P"),
                        check_array_spec(Q_w, (5, k_probes), "Q"),
                    ]
                    if e
                ]
                ci = check_cache_invariants(U, V, C, L, R, T_dir, T_ref, ns, rk)
                record(
                    "F4_cache_algebra_gauge_and_calibration",
                    cname,
                    ci["ok_algebra"],
                    {k: v for k, v in ci.items() if k in ("orth_u", "orth_v", "smin_c0", "gauge_l", "gauge_r", "calib_err", "spec_errors")},
                )
                record(
                    "F5_boundary_conservation_and_split_variation",
                    cname,
                    ci["ok_conservation"],
                    {k: v for k, v in ci.items() if k in ("surv_err", "split_err", "spec_errors")},
                )

                if se or ci["H"] is None:
                    record("F6_replay_per_history_locks", cname, False, {"spec_errors": se or ci.get("spec_errors")})
                    continue

                eT = max_rel_err(T_dir, T_ref)
                eF = max_rel_err(F_w, F_ref)
                eP = max_rel_err(P_w, P_ref)
                eQ = max_rel_err(Q_w, Q_ref)
                f_agree = float(np.max(np.abs(F_dir - F_w)))
                ode_ok = eT <= 2e-8 and eF <= 2e-8 and eP <= 2e-8 and eQ <= 2e-8 and f_agree <= 1e-12

                scores, rep_err = evaluate_replay(T_ref, F_ref, ci["H"], ns)
                if rep_err is not None or scores is None:
                    record("F6_replay_per_history_locks", cname, False, {"error": rep_err, "ode_ok": ode_ok})
                    continue

                all_replay_scores.append(scores)
                ratios = scores / lim
                locks_ok = bool(np.all(scores <= lim))
                record(
                    "F6_replay_per_history_locks",
                    cname,
                    ode_ok and locks_ok,
                    {
                        "ns": list(ns),
                        "rank": rk,
                        "ode_ok": ode_ok,
                        "eT": eT,
                        "eF": eF,
                        "eP": eP,
                        "eQ": eQ,
                        "direct_wrapped_F_diff": f_agree,
                        "scores": {AXIS_NAMES[i]: float(scores[i]) for i in range(5)},
                        "limits": {AXIS_NAMES[i]: float(lim[i]) for i in range(5)},
                        "ratios": {AXIS_NAMES[i]: float(ratios[i]) for i in range(5)},
                        "max_ratio": float(np.max(ratios)),
                    },
                )
            except Exception as exc:
                err_info = {"error": f"{type(exc).__name__}: {exc}"}
                record("F4_cache_algebra_gauge_and_calibration", cname, False, err_info)
                record("F5_boundary_conservation_and_split_variation", cname, False, err_info)
                record("F6_replay_per_history_locks", cname, False, err_info)

        # Family 7: Pooled limits across all 12 histories
        pooled_summary = {}
        if len(all_replay_scores) == 12:
            pooled = np.mean(np.stack(all_replay_scores, axis=0), axis=0)
            p_ratios = pooled / POOLED_LIMITS
            for i, ax in enumerate(AXIS_NAMES):
                ok_ax = bool(pooled[i] <= POOLED_LIMITS[i])
                pooled_summary[ax] = {
                    "score": float(pooled[i]),
                    "limit": float(POOLED_LIMITS[i]),
                    "ratio": float(p_ratios[i]),
                    "headroom_pct": float(100.0 * (1.0 - p_ratios[i])),
                }
                record("F7_replay_pooled_locks", f"pooled_{ax}", ok_ax, pooled_summary[ax])
        else:
            record(
                "F7_replay_pooled_locks",
                "pooled_incomplete",
                False,
                {"evaluated_histories": len(all_replay_scores), "expected": 12},
            )

        # Repeat first boundary call after intervening calls (Determinism & Call-Order Independence)
        if det_saved is not None:
            try:
                ns0, ep0, rk0, pr0, prev_out, _ = det_saved
                out2 = sfs_mod.evaluate(ns0, ep0, rk0, pr0)
                if isinstance(out2, tuple) and len(out2) == len(prev_out):
                    diffs = [float(np.max(np.abs(a - b))) for a, b in zip(prev_out, out2)]
                    max_d = max(diffs)
                    record(
                        "F1_integrity_and_hygiene",
                        "repeat_call_determinism",
                        max_d <= 1e-12,
                        {"max_abs_diff": max_d, "per_output_diffs": diffs},
                    )
                else:
                    record("F1_integrity_and_hygiene", "repeat_call_determinism", False, {"error": "shape/tuple mismatch"})
            except Exception as exc:
                record("F1_integrity_and_hygiene", "repeat_call_determinism", False, {"error": f"{type(exc).__name__}: {exc}"})

        # Thread pool, active thread, and peak RSS hygiene checks
        pools = threadpoolctl.threadpool_info()
        pool_threads = [int(p.get("num_threads", 0)) for p in pools]
        max_pool_threads = max(pool_threads) if pool_threads else 0
        active_py_threads = threading.active_count()
        peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_mib = peak_rss_kib / 1024.0
        elapsed_sec = time.monotonic() - t_start
        hygiene_ok = (
            max_pool_threads <= 2
            and active_py_threads <= 2
            and peak_rss_kib <= 3 * 1024 * 1024
            and elapsed_sec <= 580.0
        )
        record(
            "F1_integrity_and_hygiene",
            "thread_memory_and_time_budget",
            hygiene_ok,
            {
                "max_pool_threads": max_pool_threads,
                "active_py_threads": active_py_threads,
                "peak_rss_mib": round(peak_rss_mib, 2),
                "elapsed_sec": round(elapsed_sec, 3),
                "pools": [{"internal_api": p.get("internal_api"), "num_threads": p.get("num_threads")} for p in pools],
            },
        )

        return _finalize(cases, families, pooled_summary, t_start)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _finalize(cases: list, families: dict, pooled_summary: dict, t_start: float) -> int:
    total = len(cases)
    n_pass = sum(1 for c in cases if c["pass"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    payload = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "pooled_scores": pooled_summary,
        "timing_sec": round(time.monotonic() - t_start, 3),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "cases": cases,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: total={total} pass={n_pass} fail={n_fail} reward={reward:.1f} time={payload['timing_sec']}s rss={payload['peak_rss_mib']}MiB")
    for fname, fstat in families.items():
        print(f"  {fname}: {fstat['pass']}/{fstat['total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
