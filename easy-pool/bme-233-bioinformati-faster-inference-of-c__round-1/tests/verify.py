#!/usr/bin/env python3
"""Independent hidden verifier for the recurrent finite-sample spectrum cache."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import resource
import shutil
import sys
import tempfile
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sps
from scipy.integrate import solve_ivp
from scipy.stats import binom
import threadpoolctl

WORKSPACE = Path("/workspace")
PINNED_DIR = Path("/tests/_pinned")
LOG_DIR = Path("/logs/verifier")

STARTER_SHA256 = {
    "__init__.py": "3569d32ffa39ba35c211ef353b5639135424c7ae2a89be4f9d12c71758fb1bd5",
    "operators.py": "1418e876526557fa9ca6c5bf6bd20f38cf6fda8fe2b12c84efb0a0e7f967cb62",
    "migration.py": "baaca20b523ef510111e827d607b8705a64175eabc2031c71ce6dd79eecb4291",
    "lift.py": "9bc2b909652b8ba115193358d20f9a7c0f2c34a9b755f92c081c8ec93157cb3c",
}

CENTERS = [
    ((0.0, 0.0), (0.0, 0.0)),
    ((0.5, 0.0), (0.5, 0.0)),
    ((0.0, 0.5), (0.0, 0.5)),
    ((0.9, 0.25), (1.0, 0.0)),
    ((0.25, 0.9), (0.0, 1.0)),
]

PULSES = [
    ("A", 0.18),
    ("B", 0.32),
    ("A", 0.08),
    ("B", 0.24),
    ("A", 0.40),
]

TOL_TF = 2e-8
TOL_ORTHO = 1e-8
MIN_SMIN_C0 = 1e-8
TOL_GAUGE = 1e-8
TOL_CALIB = 2e-8
TOL_CONS = 2e-8
TOL_REPEAT = 1e-12
POOLED_MEAN_LIMIT = 0.480
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024
MAX_COMPUTE_SEC = 580.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_sparse(mat) -> tuple:
    c = mat.tocsc()
    return (
        c.shape,
        c.data.copy(),
        c.indices.copy(),
        c.indptr.copy(),
    )


def snapshot_aux(aux: dict) -> dict:
    snap = {"drift": {}, "mut": {}, "mig": {}}
    for k, v in aux["drift"].items():
        snap["drift"][k] = snapshot_sparse(v)
    for k, v in aux["mut"].items():
        snap["mut"][k] = snapshot_sparse(v)
    for k, (u1, u2) in aux["mig"].items():
        snap["mig"][k] = (
            {kk: snapshot_sparse(vv) for kk, vv in u1.items()},
            {kk: snapshot_sparse(vv) for kk, vv in u2.items()},
        )
    return snap


def aux_unchanged(aux: dict, snap: dict) -> bool:
    def eq_sp(mat, s):
        c = mat.tocsc()
        return (
            c.shape == s[0]
            and np.array_equal(c.data, s[1])
            and np.array_equal(c.indices, s[2])
            and np.array_equal(c.indptr, s[3])
        )

    if set(aux.keys()) != {"drift", "mut", "mig"}:
        return False
    for sec in ("drift", "mut"):
        if set(aux[sec].keys()) != set(snap[sec].keys()):
            return False
        for k, s in snap[sec].items():
            if not eq_sp(aux[sec][k], s):
                return False
    if set(aux["mig"].keys()) != set(snap["mig"].keys()):
        return False
    for k, (s1, s2) in snap["mig"].items():
        u1, u2 = aux["mig"][k]
        if set(u1.keys()) != set(s1.keys()) or set(u2.keys()) != set(s2.keys()):
            return False
        for kk, ss in s1.items():
            if not eq_sp(u1[kk], ss):
                return False
        for kk, ss in s2.items():
            if not eq_sp(u2[kk], ss):
                return False
    return True


def build_ops(aux: dict):
    dA = aux["drift"]["A"]
    dB = aux["drift"]["B"]
    na, nb = dA.shape[0], dB.shape[0]
    IA = sps.eye_array(na, format="csc")
    IB = sps.eye_array(nb, format="csc")
    DA = sps.kron(dA, IB, format="csc").toarray()[1:-1, 1:-1]
    DB = sps.kron(IA, dB, format="csc").toarray()[1:-1, 1:-1]
    u1, u2 = aux["mig"][("A", "B")]
    MAB = (
        sps.kron(u1[0], u1[1], format="csc") + sps.kron(IA, u2[1], format="csc")
    ).toarray()[1:-1, 1:-1]
    v1, v2 = aux["mig"][("B", "A")]
    MBA = (
        sps.kron(v1[1], v1[0], format="csc") + sps.kron(v2[1], IB, format="csc")
    ).toarray()[1:-1, 1:-1]
    Qmut = sps.kron(aux["mut"]["A"], IB, format="csc") + sps.kron(
        IA, aux["mut"]["B"], format="csc"
    )
    b_mut = Qmut.toarray()[1:-1, 0]
    return DA, DB, MAB, MBA, b_mut


def solve_ref(aux: dict, epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent high-precision DOP853 tangent-ODE reference solver (<1e-12 error)."""
    DA, DB, MAB, MBA, b_mut = build_ops(aux)
    d = DA.shape[0]
    T = np.zeros((5, d, d), dtype=np.float64)
    T[0] = np.eye(d, dtype=np.float64)
    F = np.zeros((5, d), dtype=np.float64)
    for row in epochs[::-1]:
        dt = float(row[0])
        y0 = np.zeros((5, d, d + 1), dtype=np.float64)
        y0[0, :, :d] = np.eye(d, dtype=np.float64)

        def rhs(u, y_flat, row=row, dt=dt):
            Y = y_flat.reshape(5, d, d + 1)
            frac = u / dt
            c0 = 0.25 / (row[2] * (row[1] / row[2]) ** frac)
            c1 = 0.25 / (row[4] * (row[3] / row[4]) ** frac)
            c2 = row[6] * (row[5] / row[6]) ** frac
            c3 = row[8] * (row[7] / row[8]) ** frac
            L = c0 * DA + c1 * DB + c2 * MAB + c3 * MBA
            dY = np.empty_like(Y)
            dY[0] = L @ Y[0]
            dY[0, :, d] += b_mut
            dY[1] = L @ Y[1] - (c0 * DA) @ Y[0]
            dY[2] = L @ Y[2] - (c1 * DB) @ Y[0]
            dY[3] = L @ Y[3] + (c2 * MAB) @ Y[0]
            dY[4] = L @ Y[4] + (c3 * MBA) @ Y[0]
            return dY.ravel()

        sol = solve_ivp(
            rhs, (0.0, dt), y0.ravel(), method="DOP853", rtol=1e-13, atol=1e-14
        )
        if not sol.success:
            raise RuntimeError(f"Reference solver failed: {sol.message}")
        Yf = sol.y[:, -1].reshape(5, d, d + 1)
        Te, Fe = Yf[:, :, :d], Yf[:, :, d]
        T_new = np.empty_like(T)
        F_new = np.empty_like(F)
        T_new[0] = Te[0] @ T[0]
        F_new[0] = Te[0] @ F[0] + Fe[0]
        for c in range(1, 5):
            T_new[c] = Te[c] @ T[0] + Te[0] @ T[c]
            F_new[c] = Te[c] @ F[0] + Te[0] @ F[c] + Fe[c]
        T, F = T_new, F_new
    return T, F


def ascertainment_weights(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(a + 1):
        for j in range(b + 1):
            if (i == 0 and j == 0) or (i == a and j == b):
                continue
            xs.append(i / a)
            ys.append(j / b)
    xs = np.array(xs, dtype=np.float64)
    ys = np.array(ys, dtype=np.float64)
    d = len(xs)
    D = np.empty((5, d), dtype=np.float64)
    E = np.empty((5, d), dtype=np.float64)
    for c, ((sy, ty), (so, to)) in enumerate(CENTERS):
        D[c] = np.sqrt(0.01 + np.exp(-24.0 * ((xs - sy) ** 2 + (ys - ty) ** 2)))
        E[c] = np.sqrt(0.01 + np.exp(-24.0 * ((xs - so) ** 2 + (ys - to) ** 2)))
    return D, E


def pulse_matrix(a: int, b: int, donor: str, p: float) -> np.ndarray:
    N = (a + 1) * (b + 1)
    S_full = np.zeros((N, N), dtype=np.float64)
    if donor == "A":
        for i in range(a + 1):
            x = i / a
            p1, p2 = 1.0 - p + p * x, p * x
            for j in range(b + 1):
                pmf = np.convolve(
                    binom.pmf(np.arange(j + 1), j, p1),
                    binom.pmf(np.arange(b - j + 1), b - j, p2),
                )
                S_full[i * (b + 1) + np.arange(b + 1), i * (b + 1) + j] = pmf
    else:
        for j in range(b + 1):
            x = j / b
            p1, p2 = 1.0 - p + p * x, p * x
            for i in range(a + 1):
                pmf = np.convolve(
                    binom.pmf(np.arange(i + 1), i, p1),
                    binom.pmf(np.arange(a - i + 1), a - i, p2),
                )
                S_full[np.arange(a + 1) * (b + 1) + j, i * (b + 1) + j] = pmf
    return S_full[1:-1, 1:-1]


def decode_H(U, V, C, L, R) -> np.ndarray:
    d = U.shape[0]
    H = np.empty((5, d, d), dtype=np.float64)
    H[0] = U @ C[0] @ V.T
    for c in range(1, 5):
        H[c] = U @ C[c] @ V.T + L[c - 1] @ V.T + U @ R[c - 1].T
    return H


def check_array_spec(arr, expected_shape: tuple[int, ...], name: str) -> list[str]:
    errs = []
    if not isinstance(arr, np.ndarray):
        return [f"{name}: expected numpy.ndarray, got {type(arr).__name__}"]
    if arr.dtype != np.float64:
        errs.append(f"{name}: expected float64, got {arr.dtype}")
    if arr.shape != expected_shape:
        errs.append(f"{name}: expected shape {expected_shape}, got {arr.shape}")
        return errs
    if not np.isfinite(arr).all():
        errs.append(f"{name}: contains non-finite entries")
    return errs


def rel_err_max(cand: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(cand - ref) / (1.0 + np.abs(ref))))


def check_cache_hard_invariants(
    U: np.ndarray,
    V: np.ndarray,
    C: np.ndarray,
    L: np.ndarray,
    R: np.ndarray,
    T_cand: np.ndarray,
    T_ref: np.ndarray,
    D: np.ndarray,
    E: np.ndarray,
    d: int,
    r: int,
) -> tuple[bool, dict, list[str]]:
    errs = []
    for arr, shp, nm in [
        (U, (d, r), "U"),
        (V, (d, r), "V"),
        (C, (5, r, r), "C"),
        (L, (4, d, r), "L"),
        (R, (4, d, r), "R"),
    ]:
        errs.extend(check_array_spec(arr, shp, nm))
    if errs:
        return False, {}, errs

    ortho_u = float(np.max(np.abs(U.T @ U - np.eye(r))))
    ortho_v = float(np.max(np.abs(V.T @ V - np.eye(r))))
    smin_c0 = float(la.svdvals(C[0])[-1])

    gauge_u = 0.0
    gauge_v = 0.0
    for c in range(1, 5):
        g_u = float(np.max(np.abs(U.T @ ((D[c] ** 2)[:, None] * L[c - 1]))))
        g_v = float(np.max(np.abs(V.T @ ((E[c] ** 2)[:, None] * R[c - 1]))))
        gauge_u = max(gauge_u, g_u)
        gauge_v = max(gauge_v, g_v)

    H = decode_H(U, V, C, L, R)

    # Weighted calibration against candidate's own uncompressed T_cand
    calib_max = 0.0
    for c in range(5):
        dc, ec = D[c], E[c]
        Qu, _ = la.qr(dc[:, None] * U, mode="economic")
        Qv, _ = la.qr(ec[:, None] * V, mode="economic")
        W = (dc[:, None] * T_cand[c]) * ec[None, :]
        if c == 0:
            DZE = Qu @ (Qu.T @ W @ Qv) @ Qv.T
        else:
            PuW = Qu @ (Qu.T @ W)
            WPv = (W @ Qv) @ Qv.T
            PuWPv = Qu @ ((Qu.T @ W) @ Qv) @ Qv.T
            DZE = PuW + WPv - PuWPv
        DHE = (dc[:, None] * H[c]) * ec[None, :]
        calib_max = max(calib_max, float(np.max(np.abs(DHE - DZE))))

    # Column-sum conservation against T_ref
    cons_max = float(np.max(np.abs(H.sum(axis=1) - T_ref.sum(axis=1))))

    if ortho_u > TOL_ORTHO:
        errs.append(f"ortho_u={ortho_u:.3e} > {TOL_ORTHO}")
    if ortho_v > TOL_ORTHO:
        errs.append(f"ortho_v={ortho_v:.3e} > {TOL_ORTHO}")
    if smin_c0 < MIN_SMIN_C0:
        errs.append(f"smin_c0={smin_c0:.3e} < {MIN_SMIN_C0}")
    if gauge_u > TOL_GAUGE:
        errs.append(f"gauge_u={gauge_u:.3e} > {TOL_GAUGE}")
    if gauge_v > TOL_GAUGE:
        errs.append(f"gauge_v={gauge_v:.3e} > {TOL_GAUGE}")
    if calib_max > TOL_CALIB:
        errs.append(f"calib_max={calib_max:.3e} > {TOL_CALIB}")
    if cons_max > TOL_CONS:
        errs.append(f"cons_max={cons_max:.3e} > {TOL_CONS}")

    metrics = {
        "ortho_u": ortho_u,
        "ortho_v": ortho_v,
        "smin_c0": smin_c0,
        "gauge_u": gauge_u,
        "gauge_v": gauge_v,
        "calib_max": calib_max,
        "cons_max": cons_max,
    }
    return len(errs) == 0, metrics, errs


def score_replay(
    H: np.ndarray,
    T_ref: np.ndarray,
    F_ref: np.ndarray,
    D: np.ndarray,
    E: np.ndarray,
    S_list: list[np.ndarray],
) -> tuple[np.ndarray, list[dict]]:
    d = T_ref.shape[1]
    A = T_ref.copy()
    Ah = H.copy()
    B = F_ref.copy()
    Bh = F_ref.copy()

    scores = np.zeros(5, dtype=np.float64)
    peaks = [{"horizon": 1, "term": "inh", "value": 0.0} for _ in range(5)]

    for n in range(1, 7):
        if n > 1:
            S = S_list[n - 2]
            SA0, SAh0 = S @ A[0], S @ Ah[0]
            SB0, SBh0 = S @ B[0], S @ Bh[0]
            A_n, Ah_n = np.empty_like(A), np.empty_like(Ah)
            B_n, Bh_n = np.empty_like(B), np.empty_like(Bh)
            A_n[0] = T_ref[0] @ SA0
            Ah_n[0] = H[0] @ SAh0
            B_n[0] = T_ref[0] @ SB0 + F_ref[0]
            Bh_n[0] = H[0] @ SBh0 + F_ref[0]
            for c in range(1, 5):
                A_n[c] = T_ref[c] @ SA0 + T_ref[0] @ (S @ A[c])
                Ah_n[c] = H[c] @ SAh0 + H[0] @ (S @ Ah[c])
                B_n[c] = T_ref[c] @ SB0 + T_ref[0] @ (S @ B[c]) + F_ref[c]
                Bh_n[c] = H[c] @ SBh0 + H[0] @ (S @ Bh[c]) + F_ref[c]
            A, Ah, B, Bh = A_n, Ah_n, B_n, Bh_n

        sqn = np.sqrt(float(n))
        mu = float(np.mean(B[0]))
        dm = B[0] ** 2 + (0.1 * mu) ** 2

        for c in range(5):
            dc, ec = D[c], E[c]
            X = (dc[:, None] * A[c]) * ec[None, :]
            Y = (dc[:, None] * Ah[c]) * ec[None, :]
            s_inh = float(sqn * d * np.max(np.abs(X - Y)) / la.norm(X, "fro"))

            bx = dc * B[c]
            by = dc * Bh[c]
            s_mut = float(2.0 * np.sqrt(d) * np.max(np.abs(bx - by)) / la.norm(bx))

            terms = [("inh", s_inh), ("mut", s_mut)]
            if c > 0:
                mc = B[0] * B[c] / dm
                Xc = (dc[:, None] * (A[c] - mc[:, None] * A[0])) * ec[None, :]
                Yc = (dc[:, None] * (Ah[c] - mc[:, None] * Ah[0])) * ec[None, :]
                s_bg = float(sqn * d * np.max(np.abs(Xc - Yc)) / la.norm(Xc, "fro"))
                terms.append(("bg", s_bg))

            best_term, best_val = max(terms, key=lambda kv: kv[1])
            if best_val > scores[c]:
                scores[c] = best_val
                peaks[c] = {"horizon": n, "term": best_term, "value": best_val}

    return scores, peaks


def make_probes(d: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(d, k)).astype(np.float64)


# 12 hidden panel histories (3 per panel)
PANEL_SPECS = [
    (
        "panel_6x6_r16",
        (6, 6),
        16,
        0.445,
        [
            (
                "66_a_bn_rev",
                5,
                101,
                np.array([
                    [395.0, 2600.0, 5600.0, 4800.0, 2300.0, 2.5e-4, 3.5e-5, 2.5e-5, 2.1e-4],
                    [625.0, 5200.0, 2100.0, 2400.0, 6200.0, 5.5e-5, 2.7e-4, 2.0e-4, 2.0e-5],
                    [790.0, 3100.0, 4200.0, 3700.0, 2800.0, 1.0e-4, 8.5e-5, 7.5e-5, 1.3e-4],
                ], dtype=np.float64),
            ),
            (
                "66_b_4ep_exp",
                7,
                102,
                np.array([
                    [265.0, 7200.0, 2400.0, 6400.0, 2600.0, 3.8e-4, 6.0e-5, 1.8e-5, 9.0e-5],
                    [440.0, 2300.0, 4600.0, 3100.0, 5400.0, 1.2e-4, 3.2e-4, 1.6e-4, 4.0e-5],
                    [500.0, 4700.0, 2800.0, 5800.0, 2500.0, 4.5e-5, 1.9e-4, 2.8e-4, 7.0e-5],
                    [560.0, 3600.0, 3900.0, 3300.0, 4500.0, 9.0e-5, 1.1e-4, 8.0e-5, 1.4e-4],
                ], dtype=np.float64),
            ),
            (
                "66_c_2ep_jump",
                4,
                103,
                np.array([
                    [770.0, 3800.0, 2100.0, 2900.0, 5200.0, 3.1e-4, 4.5e-5, 4.0e-5, 2.6e-4],
                    [930.0, 5000.0, 3300.0, 4200.0, 2700.0, 6.0e-5, 2.4e-4, 2.2e-4, 5.0e-5],
                ], dtype=np.float64),
            ),
        ],
    ),
    (
        "panel_7x5_r15",
        (7, 5),
        15,
        0.485,
        [
            (
                "75_a_3ep_ba",
                6,
                201,
                np.array([
                    [420.0, 2800.0, 5800.0, 4600.0, 2200.0, 1.8e-4, 3.0e-5, 3.2e-4, 6.0e-5],
                    [640.0, 5200.0, 2200.0, 2400.0, 5800.0, 5.0e-5, 2.5e-4, 8.0e-5, 2.8e-4],
                    [730.0, 3300.0, 4300.0, 3600.0, 2900.0, 9.5e-5, 1.1e-4, 1.4e-4, 9.0e-5],
                ], dtype=np.float64),
            ),
            (
                "75_b_5ep_osc",
                8,
                202,
                np.array([
                    [255.0, 6400.0, 2300.0, 5200.0, 2100.0, 3.2e-4, 7.0e-5, 4.0e-5, 2.2e-4],
                    [320.0, 2200.0, 5000.0, 2500.0, 5800.0, 6.0e-5, 3.0e-4, 2.4e-4, 3.5e-5],
                    [380.0, 5400.0, 2600.0, 4900.0, 2400.0, 1.9e-4, 5.0e-5, 9.0e-5, 2.6e-4],
                    [380.0, 2900.0, 4500.0, 2800.0, 4700.0, 8.0e-5, 2.1e-4, 1.8e-4, 6.0e-5],
                    [395.0, 4100.0, 3300.0, 3900.0, 3000.0, 1.2e-4, 1.2e-4, 1.1e-4, 1.3e-4],
                ], dtype=np.float64),
            ),
            (
                "75_c_3ep_ab",
                3,
                203,
                np.array([
                    [435.0, 3700.0, 2100.0, 2900.0, 6100.0, 4.2e-4, 8.0e-5, 2.5e-5, 1.5e-4],
                    [555.0, 2400.0, 5800.0, 5200.0, 2200.0, 9.0e-5, 3.6e-4, 1.9e-4, 3.0e-5],
                    [650.0, 4100.0, 3200.0, 3300.0, 4000.0, 1.3e-4, 1.0e-4, 9.0e-5, 1.6e-4],
                ], dtype=np.float64),
            ),
        ],
    ),
    (
        "panel_4x8_r15",
        (4, 8),
        15,
        0.780,
        [
            (
                "48_a_3ep_asym",
                6,
                301,
                np.array([
                    [270.0, 2100.0, 4800.0, 5100.0, 2400.0, 3.4e-4, 3.5e-5, 2.0e-5, 2.1e-4],
                    [400.0, 4200.0, 1800.0, 2200.0, 6300.0, 5.5e-5, 3.2e-4, 2.2e-4, 2.5e-5],
                    [500.0, 2500.0, 3600.0, 3700.0, 2700.0, 1.1e-4, 8.0e-5, 8.5e-5, 1.5e-4],
                ], dtype=np.float64),
            ),
            (
                "48_b_4ep_bexp",
                9,
                302,
                np.array([
                    [250.0, 3200.0, 1900.0, 9000.0, 2800.0, 4.5e-4, 5.0e-5, 1.5e-5, 1.6e-4],
                    [390.0, 2100.0, 5000.0, 2900.0, 5900.0, 7.0e-5, 3.8e-4, 2.6e-4, 3.0e-5],
                    [440.0, 4500.0, 2400.0, 5300.0, 2200.0, 2.2e-4, 6.0e-5, 9.0e-5, 2.4e-4],
                    [510.0, 2900.0, 3800.0, 3200.0, 4100.0, 1.0e-4, 1.3e-4, 1.1e-4, 9.0e-5],
                ], dtype=np.float64),
            ),
            (
                "48_c_2ep_unev",
                5,
                303,
                np.array([
                    [620.0, 2700.0, 5400.0, 4200.0, 2100.0, 2.8e-4, 4.0e-5, 3.0e-4, 5.0e-5],
                    [770.0, 4800.0, 2250.0, 2550.0, 5250.0, 5.0e-5, 2.6e-4, 6.0e-5, 2.5e-4],
                ], dtype=np.float64),
            ),
        ],
    ),
    (
        "panel_6x7_r18",
        (6, 7),
        18,
        0.625,
        [
            (
                "67_a_3ep_stiff",
                10,
                401,
                np.array([
                    [285.0, 2700.0, 6200.0, 5400.0, 2500.0, 3.0e-4, 3.5e-5, 2.5e-5, 2.4e-4],
                    [445.0, 5200.0, 2100.0, 2400.0, 6600.0, 5.0e-5, 3.1e-4, 2.3e-4, 2.0e-5],
                    [540.0, 3100.0, 4300.0, 3700.0, 3000.0, 1.1e-4, 9.0e-5, 8.0e-5, 1.4e-4],
                ], dtype=np.float64),
            ),
            (
                "67_b_4ep_grow",
                6,
                402,
                np.array([
                    [225.0, 8800.0, 2600.0, 8000.0, 2400.0, 4.2e-4, 6.0e-5, 3.0e-5, 2.8e-4],
                    [350.0, 2500.0, 5600.0, 2800.0, 6200.0, 6.0e-5, 3.6e-4, 2.5e-4, 3.0e-5],
                    [400.0, 5300.0, 2400.0, 5000.0, 2200.0, 2.4e-4, 5.0e-5, 8.0e-5, 2.7e-4],
                    [400.0, 3300.0, 4100.0, 3500.0, 3800.0, 1.0e-4, 1.2e-4, 1.1e-4, 1.0e-4],
                ], dtype=np.float64),
            ),
            (
                "67_c_5ep_jump",
                11,
                403,
                np.array([
                    [200.0, 3000.0, 7400.0, 7000.0, 2800.0, 3.8e-4, 4.0e-5, 2.0e-5, 3.2e-4],
                    [270.0, 6800.0, 2400.0, 2700.0, 7600.0, 4.5e-5, 3.4e-4, 2.9e-4, 2.5e-5],
                    [310.0, 2800.0, 5000.0, 4700.0, 2500.0, 2.6e-4, 7.0e-5, 6.0e-5, 2.2e-4],
                    [325.0, 4900.0, 2700.0, 3000.0, 5300.0, 7.5e-5, 2.5e-4, 2.1e-4, 5.5e-5],
                    [345.0, 3600.0, 3600.0, 3800.0, 3300.0, 1.3e-4, 1.1e-4, 1.2e-4, 1.4e-4],
                ], dtype=np.float64),
            ),
        ],
    ),
]


EDGE_SPECS = [
    (
        "edge_4x4_1ep_constant_r8",
        (4, 4),
        8,
        1,
        501,
        np.array([[260.0, 4000.0, 4000.0, 6000.0, 6000.0, 1.0e-6, 1.0e-6, 1.0e-6, 1.0e-6]], dtype=np.float64),
    ),
    (
        "edge_5x9_5ep_extremes_r14",
        (5, 9),
        14,
        7,
        502,
        np.array([
            [50.0, 800.0, 20000.0, 20000.0, 800.0, 6.0e-4, 1.0e-6, 1.0e-6, 6.0e-4],
            [400.0, 15000.0, 900.0, 1200.0, 18000.0, 2.0e-6, 5.5e-4, 5.0e-4, 3.0e-6],
            [600.0, 1100.0, 8000.0, 9500.0, 1000.0, 3.0e-4, 2.0e-5, 4.0e-5, 4.0e-4],
            [800.0, 5000.0, 1800.0, 2200.0, 6500.0, 5.0e-5, 2.5e-4, 1.8e-4, 1.5e-5],
            [1100.0, 3000.0, 3000.0, 3500.0, 2500.0, 8.0e-5, 8.0e-5, 7.0e-5, 9.0e-5],
        ], dtype=np.float64),
    ),
    (
        "edge_9x4_3ep_reverse_asym_r13",
        (9, 4),
        13,
        5,
        503,
        np.array([
            [350.0, 900.0, 6000.0, 12000.0, 1500.0, 2.0e-6, 5.0e-6, 6.0e-4, 1.5e-4],
            [700.0, 5000.0, 1200.0, 1800.0, 9000.0, 4.0e-6, 3.0e-5, 2.0e-4, 5.5e-4],
            [950.0, 2200.0, 2800.0, 4000.0, 3000.0, 1.0e-5, 2.0e-6, 3.0e-4, 1.0e-4],
        ], dtype=np.float64),
    ),
    (
        "scale_10x10_4ep_maxgrid_r18",
        (10, 10),
        18,
        12,
        504,
        np.array([
            [400.0, 1600.0, 4200.0, 3800.0, 1400.0, 3.2e-4, 4.0e-5, 3.0e-5, 2.5e-4],
            [600.0, 3900.0, 1300.0, 1500.0, 4600.0, 5.0e-5, 3.0e-4, 2.4e-4, 2.0e-5],
            [750.0, 2000.0, 3000.0, 2700.0, 1900.0, 1.4e-4, 9.0e-5, 8.0e-5, 1.6e-4],
            [850.0, 2600.0, 2200.0, 2400.0, 2800.0, 9.0e-5, 1.2e-4, 1.1e-4, 1.0e-4],
        ], dtype=np.float64),
    ),
]


def main() -> int:
    t_start = time.perf_counter()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases: list[dict] = []
    tmpdir = Path(tempfile.mkdtemp(prefix="sfs_isolated_"))

    def record(family: str, name: str, passed: bool, details: dict):
        cases.append({
            "family": family,
            "name": name,
            "pass": bool(passed),
            "details": details,
        })

    sfs = None
    orig_evaluate = None
    orig_aux_fn = None

    try:
        # ------------------------------------------------------------------
        # Family 1: Integrity & Anti-Bypass
        # ------------------------------------------------------------------
        integ_errs = []
        ws_sfs = WORKSPACE / "sfs"
        for fname in ("__init__.py", "operators.py"):
            p = ws_sfs / fname
            if not p.exists() or p.is_symlink() or not p.is_file():
                integ_errs.append(f"{fname}: missing or not regular file")
            else:
                got = sha256_file(p)
                if got != STARTER_SHA256[fname]:
                    integ_errs.append(f"{fname}: modified (sha256={got[:12]})")

        for fname in ("migration.py", "lift.py"):
            p = ws_sfs / fname
            if not p.exists() or p.is_symlink() or not p.is_file():
                integ_errs.append(f"{fname}: missing or not regular file")
            else:
                got = sha256_file(p)
                if got == STARTER_SHA256[fname]:
                    integ_errs.append(f"{fname}: unchanged from starter")

        # Build fresh isolated package directory with pinned __init__.py & operators.py
        iso_pkg = tmpdir / "sfs"
        iso_pkg.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PINNED_DIR / "__init__.py", iso_pkg / "__init__.py")
        shutil.copy2(PINNED_DIR / "operators.py", iso_pkg / "operators.py")
        if (ws_sfs / "migration.py").is_file():
            shutil.copy2(ws_sfs / "migration.py", iso_pkg / "migration.py")
        if (ws_sfs / "lift.py").is_file():
            shutil.copy2(ws_sfs / "lift.py", iso_pkg / "lift.py")

        # Remove /workspace from sys.path and load isolated sfs
        sys.path = [p for p in sys.path if os.path.abspath(p or ".") != str(WORKSPACE)]
        sys.path.insert(0, str(tmpdir))
        for mod in list(sys.modules):
            if mod == "sfs" or mod.startswith("sfs."):
                del sys.modules[mod]

        try:
            sfs = importlib.import_module("sfs")
            orig_evaluate = sfs.evaluate
            orig_aux_fn = sfs.operators.lift_cm_aux
            if not callable(getattr(sfs.migration, "lift_cm", None)):
                integ_errs.append("sfs.migration.lift_cm not callable")
            if not callable(getattr(sfs.lift, "pack", None)):
                integ_errs.append("sfs.lift.pack not callable")
        except Exception as exc:
            integ_errs.append(f"isolated import failed: {exc}")

        record(
            "integrity_and_antibypass",
            "pkg_files_integrity",
            len(integ_errs) == 0,
            {"errors": integ_errs},
        )

        # Helper to run direct scaled-factor anti-bypass tests
        def run_scaled_lift_case(case_name: str, ns: tuple[int, int], epochs: np.ndarray, mode: str):
            if sfs is None:
                record("integrity_and_antibypass", case_name, False, {"error": "import failed"})
                return
            try:
                a, b = ns
                d = (a + 1) * (b + 1) - 2
                axes = OrderedDict(zip("AB", (a + 1, b + 1)))
                aux = orig_aux_fn(axes, [("A", "B"), ("B", "A")])
                if mode == "mut_2p3":
                    aux["mut"]["A"] = aux["mut"]["A"] * 2.3
                    aux["mut"]["B"] = aux["mut"]["B"] * 2.3
                elif mode == "driftA_1p37_migAB_0p63_k0":
                    aux["drift"]["A"] = aux["drift"]["A"] * 1.37
                    u1, u2 = aux["mig"][("A", "B")]
                    aux["mig"][("A", "B")] = (
                        {0: u1[0] * 0.63, 1: u1[1].copy()},
                        {1: u2[1] * 0.63},
                    )
                elif mode == "driftA_1p37_migAB_0p63_k1":
                    aux["drift"]["A"] = aux["drift"]["A"] * 1.37
                    u1, u2 = aux["mig"][("A", "B")]
                    aux["mig"][("A", "B")] = (
                        {0: u1[0].copy(), 1: u1[1] * 0.63},
                        {1: u2[1] * 0.63},
                    )
                else:
                    raise ValueError(mode)

                T_ref, F_ref = solve_ref(aux, epochs)
                snap = snapshot_aux(aux)
                ep_copy = epochs.copy()

                out = sfs.migration.lift_cm(aux, epochs)
                errs = []
                if not isinstance(out, tuple) or len(out) != 2:
                    errs.append("lift_cm must return a 2-tuple (T, F)")
                    record("integrity_and_antibypass", case_name, False, {"errors": errs})
                    return
                T_c, F_c = out
                errs.extend(check_array_spec(T_c, (5, d, d), "T"))
                errs.extend(check_array_spec(F_c, (5, d), "F"))
                if not aux_unchanged(aux, snap):
                    errs.append("aux mutated by lift_cm")
                if not np.array_equal(epochs, ep_copy):
                    errs.append("epochs mutated by lift_cm")
                err_T = rel_err_max(T_c, T_ref) if not errs else float("inf")
                err_F = rel_err_max(F_c, F_ref) if not errs else float("inf")
                if err_T > TOL_TF:
                    errs.append(f"err_T={err_T:.3e} > {TOL_TF}")
                if err_F > TOL_TF:
                    errs.append(f"err_F={err_F:.3e} > {TOL_TF}")
                record(
                    "integrity_and_antibypass",
                    case_name,
                    len(errs) == 0,
                    {"err_T": err_T, "err_F": err_F, "errors": errs},
                )
            except Exception as exc:
                record(
                    "integrity_and_antibypass",
                    case_name,
                    False,
                    {"error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-600:]},
                )

        ep_ab1 = np.array([
            [180.0, 2200.0, 5400.0, 4800.0, 1900.0, 2.5e-4, 3.0e-5, 2.0e-5, 1.8e-4],
            [420.0, 4100.0, 1500.0, 1700.0, 5200.0, 6.0e-5, 2.9e-4, 2.1e-4, 2.5e-5],
        ], dtype=np.float64)
        ep_ab2 = np.array([
            [140.0, 3100.0, 1400.0, 2100.0, 4500.0, 3.9e-4, 7.0e-5, 1.5e-5, 2.2e-4],
            [290.0, 1600.0, 3900.0, 3600.0, 1200.0, 8.0e-5, 3.4e-4, 2.6e-4, 4.0e-5],
            [370.0, 2400.0, 2400.0, 2700.0, 2300.0, 1.2e-4, 1.0e-4, 9.0e-5, 1.1e-4],
        ], dtype=np.float64)

        run_scaled_lift_case("antibypass_scaled_mut_4x4", (4, 4), ep_ab1, "mut_2p3")
        run_scaled_lift_case("antibypass_scaled_drift_mig_4x5", (4, 5), ep_ab2, "driftA_1p37_migAB_0p63_k0")
        run_scaled_lift_case("antibypass_scaled_mut_4x5", (4, 5), ep_ab2, "mut_2p3")
        run_scaled_lift_case("antibypass_scaled_drift_mig_4x4", (4, 4), ep_ab1, "driftA_1p37_migAB_0p63_k1")

        # Direct pack() call on verifier-computed exact T_ref, F_ref
        if sfs is None:
            record("integrity_and_antibypass", "direct_pack_contract_check", False, {"error": "import failed"})
        else:
            try:
                ns_dp = (5, 6)
                r_dp = 12
                d_dp = (ns_dp[0] + 1) * (ns_dp[1] + 1) - 2
                aux_dp = orig_aux_fn(OrderedDict(zip("AB", (ns_dp[0] + 1, ns_dp[1] + 1))), [("A", "B"), ("B", "A")])
                T_dp, F_dp = solve_ref(aux_dp, ep_ab2)
                T_dp_orig, F_dp_orig = T_dp.copy(), F_dp.copy()
                D_dp, E_dp = ascertainment_weights(*ns_dp)
                out_dp = sfs.lift.pack(T_dp, F_dp, ns_dp, r_dp)
                errs = []
                if not isinstance(out_dp, tuple) or len(out_dp) != 5:
                    errs.append("pack must return 5-tuple (U, V, C, L, R)")
                    metrics = {}
                else:
                    ok_c, metrics, c_errs = check_cache_hard_invariants(
                        *out_dp, T_dp_orig, T_dp_orig, D_dp, E_dp, d_dp, r_dp
                    )
                    errs.extend(c_errs)
                if not np.array_equal(T_dp, T_dp_orig):
                    errs.append("T mutated by pack")
                if not np.array_equal(F_dp, F_dp_orig):
                    errs.append("F mutated by pack")
                record(
                    "integrity_and_antibypass",
                    "direct_pack_contract_check",
                    len(errs) == 0,
                    {"metrics": metrics, "errors": errs},
                )
            except Exception as exc:
                record(
                    "integrity_and_antibypass",
                    "direct_pack_contract_check",
                    False,
                    {"error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-600:]},
                )

        # Helper to run full evaluate + lift_cm hard invariant check (and optional replay scoring)
        def eval_full_case(
            family: str,
            name: str,
            ns: tuple[int, int],
            rank: int,
            k_probes: int,
            seed: int,
            epochs: np.ndarray,
            ceiling: float | None = None,
        ):
            if sfs is None:
                record(family, name, False, {"error": "import failed"})
                return None, None
            try:
                a, b = ns
                d = (a + 1) * (b + 1) - 2
                axes = OrderedDict(zip("AB", (a + 1, b + 1)))
                aux = orig_aux_fn(axes, [("A", "B"), ("B", "A")])
                T_ref, F_ref = solve_ref(aux, epochs)
                D, E = ascertainment_weights(a, b)
                probes = make_probes(d, k_probes, seed)
                P_ref = T_ref.transpose(0, 2, 1) @ probes
                Q_ref = F_ref @ probes

                # Direct lift_cm call
                snap = snapshot_aux(aux)
                ep_c1 = epochs.copy()
                T_cand, F_cand = sfs.migration.lift_cm(aux, epochs)
                errs = []
                errs.extend(check_array_spec(T_cand, (5, d, d), "T"))
                errs.extend(check_array_spec(F_cand, (5, d), "F_direct"))
                if not aux_unchanged(aux, snap):
                    errs.append("aux mutated by lift_cm")
                if not np.array_equal(epochs, ep_c1):
                    errs.append("epochs mutated by lift_cm")

                # Wrapper evaluate call
                ep_c2 = epochs.copy()
                pr_c = probes.copy()
                out = sfs.evaluate(ns, epochs, rank, probes)
                if not np.array_equal(epochs, ep_c2):
                    errs.append("epochs mutated by evaluate")
                if not np.array_equal(probes, pr_c):
                    errs.append("probes mutated by evaluate")

                if not isinstance(out, tuple) or len(out) != 8:
                    errs.append("evaluate must return 8-tuple")
                    record(family, name, False, {"errors": errs})
                    return None, None

                U, V, C, L, R, F_w, P_w, Q_w = out
                errs.extend(check_array_spec(F_w, (5, d), "F"))
                errs.extend(check_array_spec(P_w, (5, d, k_probes), "P"))
                errs.extend(check_array_spec(Q_w, (5, k_probes), "Q"))

                if errs:
                    record(family, name, False, {"errors": errs})
                    return None, out

                err_T = rel_err_max(T_cand, T_ref)
                err_F = max(rel_err_max(F_cand, F_ref), rel_err_max(F_w, F_ref))
                err_F_consist = float(np.max(np.abs(F_cand - F_w)))
                err_P = rel_err_max(P_w, P_ref)
                err_Q = rel_err_max(Q_w, Q_ref)

                if err_T > TOL_TF:
                    errs.append(f"err_T={err_T:.3e} > {TOL_TF}")
                if err_F > TOL_TF:
                    errs.append(f"err_F={err_F:.3e} > {TOL_TF}")
                if err_F_consist > TOL_REPEAT:
                    errs.append(f"F_direct_vs_wrap={err_F_consist:.3e} > {TOL_REPEAT}")
                if err_P > TOL_TF:
                    errs.append(f"err_P={err_P:.3e} > {TOL_TF}")
                if err_Q > TOL_TF:
                    errs.append(f"err_Q={err_Q:.3e} > {TOL_TF}")

                ok_c, c_metrics, c_errs = check_cache_hard_invariants(
                    U, V, C, L, R, T_cand, T_ref, D, E, d, rank
                )
                errs.extend(c_errs)

                details = {
                    "ns": list(ns),
                    "rank": rank,
                    "err_T": err_T,
                    "err_F": err_F,
                    "err_P": err_P,
                    "err_Q": err_Q,
                    **c_metrics,
                }

                ch_scores = None
                if ceiling is not None:
                    S_list = [pulse_matrix(a, b, donor, p) for donor, p in PULSES]
                    H = decode_H(U, V, C, L, R)
                    ch_scores, peaks = score_replay(H, T_ref, F_ref, D, E, S_list)
                    details["ceiling"] = ceiling
                    details["channel_scores"] = [float(x) for x in ch_scores]
                    details["max_score"] = float(np.max(ch_scores))
                    details["headroom_pct"] = float((ceiling - np.max(ch_scores)) / ceiling * 100.0)
                    details["peaks"] = peaks
                    for ci, val in enumerate(ch_scores):
                        if val > ceiling:
                            errs.append(f"ch{ci}={val:.6f} > {ceiling}")

                details["errors"] = errs
                record(family, name, len(errs) == 0, details)
                return ch_scores, out
            except Exception as exc:
                record(
                    family,
                    name,
                    False,
                    {"error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()[-600:]},
                )
                return None, None

        # ------------------------------------------------------------------
        # Family 2: Exact Dynamics Boundary & Scale
        # ------------------------------------------------------------------
        for name, ns, r, k_p, seed, ep in EDGE_SPECS:
            eval_full_case("exact_dynamics_boundary_and_scale", name, ns, r, k_p, seed, ep, ceiling=None)

        # ------------------------------------------------------------------
        # Family 3 (Part A): Capture initial call for determinism test
        # ------------------------------------------------------------------
        det1_ns = (5, 5)
        det1_r = 11
        det1_d = (det1_ns[0] + 1) * (det1_ns[1] + 1) - 2
        det1_ep = np.array([
            [240.0, 2100.0, 4800.0, 3900.0, 1700.0, 2.9e-4, 4.0e-5, 3.0e-5, 2.1e-4],
            [560.0, 3500.0, 1500.0, 1800.0, 4200.0, 6.5e-5, 2.6e-4, 1.9e-4, 3.5e-5],
        ], dtype=np.float64)
        det1_probes = make_probes(det1_d, 4, 601)
        det1_first = None
        det1_first_err = None
        if sfs is not None:
            try:
                det1_first = sfs.evaluate(det1_ns, det1_ep.copy(), det1_r, det1_probes.copy())
            except Exception as exc:
                det1_first_err = f"{type(exc).__name__}: {exc}"

        # ------------------------------------------------------------------
        # Families 4, 5, 6, 7: Four Scoring Panels (12 histories total)
        # ------------------------------------------------------------------
        all_panel_scores: list[np.ndarray] = []
        det2_saved = None
        det2_args = None

        for fam_name, ns, rank, ceiling, hlist in PANEL_SPECS:
            for name, k_p, seed, ep in hlist:
                sc, out = eval_full_case(fam_name, name, ns, rank, k_p, seed, ep, ceiling=ceiling)
                if sc is not None:
                    all_panel_scores.append(sc)
                if name == "66_a_bn_rev" and out is not None:
                    d_66 = (ns[0] + 1) * (ns[1] + 1) - 2
                    det2_saved = [np.array(x, copy=True) for x in out]
                    det2_args = (ns, ep.copy(), rank, make_probes(d_66, k_p, seed))

        # ------------------------------------------------------------------
        # Family 3: Determinism & Repeatability (after intervening calls)
        # ------------------------------------------------------------------
        if sfs is None or det1_first is None:
            record(
                "determinism_and_repeatability",
                "repeat_after_intervening_5x5",
                False,
                {"error": det1_first_err or "initial call failed"},
            )
        else:
            try:
                det1_second = sfs.evaluate(det1_ns, det1_ep.copy(), det1_r, det1_probes.copy())
                max_diff = max(
                    float(np.max(np.abs(x - y))) for x, y in zip(det1_first, det1_second)
                )
                ok = max_diff <= TOL_REPEAT
                record(
                    "determinism_and_repeatability",
                    "repeat_after_intervening_5x5",
                    ok,
                    {"max_abs_diff": max_diff, "tol": TOL_REPEAT},
                )
            except Exception as exc:
                record(
                    "determinism_and_repeatability",
                    "repeat_after_intervening_5x5",
                    False,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )

        if sfs is None or det2_saved is None or det2_args is None:
            record(
                "determinism_and_repeatability",
                "repeat_after_intervening_6x6",
                False,
                {"error": "initial 66_a_bn_rev call unavailable"},
            )
        else:
            try:
                ns2, ep2, r2, pr2 = det2_args
                det2_second = sfs.evaluate(ns2, ep2.copy(), r2, pr2.copy())
                max_diff = max(
                    float(np.max(np.abs(x - y))) for x, y in zip(det2_saved, det2_second)
                )
                ok = max_diff <= TOL_REPEAT
                record(
                    "determinism_and_repeatability",
                    "repeat_after_intervening_6x6",
                    ok,
                    {"max_abs_diff": max_diff, "tol": TOL_REPEAT},
                )
            except Exception as exc:
                record(
                    "determinism_and_repeatability",
                    "repeat_after_intervening_6x6",
                    False,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )

        # Post-call entrypoint integrity check
        post_errs = []
        if sfs is None:
            post_errs.append("sfs not imported")
        else:
            if sfs.evaluate is not orig_evaluate:
                post_errs.append("sfs.evaluate replaced at runtime")
            if sfs.operators.lift_cm_aux is not orig_aux_fn:
                post_errs.append("sfs.operators.lift_cm_aux replaced at runtime")
        record(
            "integrity_and_antibypass",
            "entrypoint_not_mutated_post_calls",
            len(post_errs) == 0,
            {"errors": post_errs},
        )

        # ------------------------------------------------------------------
        # Family 8: Pooled Replay Mean & Resource Hygiene
        # ------------------------------------------------------------------
        if len(all_panel_scores) != 12:
            record(
                "pooled_replay_and_resources",
                "pooled_12_history_channel_means",
                False,
                {"error": f"only {len(all_panel_scores)}/12 panel histories scored"},
            )
        else:
            pooled = np.mean(np.vstack(all_panel_scores), axis=0)
            p_errs = [
                f"ch{ci}_mean={float(v):.6f} > {POOLED_MEAN_LIMIT}"
                for ci, v in enumerate(pooled)
                if float(v) > POOLED_MEAN_LIMIT
            ]
            record(
                "pooled_replay_and_resources",
                "pooled_12_history_channel_means",
                len(p_errs) == 0,
                {
                    "pooled_means": [float(v) for v in pooled],
                    "max_pooled_mean": float(np.max(pooled)),
                    "limit": POOLED_MEAN_LIMIT,
                    "headroom_pct": float(
                        (POOLED_MEAN_LIMIT - np.max(pooled)) / POOLED_MEAN_LIMIT * 100.0
                    ),
                    "errors": p_errs,
                },
            )

        elapsed = time.perf_counter() - t_start
        rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        tp_info = threadpoolctl.threadpool_info()
        max_threads = max((int(d.get("num_threads", 1)) for d in tp_info), default=1)
        res_errs = []
        if rss_bytes > MAX_RSS_BYTES:
            res_errs.append(f"peak_rss_gib={rss_bytes / (1024**3):.3f} > 3.0")
        if max_threads > 2:
            res_errs.append(f"max_pool_threads={max_threads} > 2")
        if elapsed > MAX_COMPUTE_SEC:
            res_errs.append(f"elapsed_sec={elapsed:.2f} > {MAX_COMPUTE_SEC}")
        record(
            "pooled_replay_and_resources",
            "resource_memory_and_threads",
            len(res_errs) == 0,
            {
                "peak_rss_mib": round(rss_bytes / (1024 ** 2), 2),
                "max_pool_threads": max_threads,
                "elapsed_sec": round(elapsed, 3),
                "errors": res_errs,
            },
        )

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # Summarize results by family
    families: dict[str, dict] = {}
    for c in cases:
        fam = families.setdefault(c["family"], {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if c["pass"]:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["pass"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n")
    print(f"VERIFIER SUMMARY: pass={n_pass}/{total} fail={n_fail} reward={reward}")
    for fam_name, st in families.items():
        print(f"  {fam_name:36s} {st['pass']}/{st['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
