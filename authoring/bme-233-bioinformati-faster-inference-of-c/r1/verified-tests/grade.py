#!/usr/bin/env python3
"""Independent hidden verifier for the two-population continuous-exchange spectrum cache."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import resource
import shutil
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sps

STARTER_MIGRATION_SHA = (
    "baaca20b523ef510111e827d607b8705a64175eabc2031c71ce6dd79eecb4291"
)
STARTER_LIFT_SHA = "9bc2b909652b8ba115193358d20f9a7c0f2c34a9b755f92c081c8ec93157cb3c"
PINNED_INIT_SHA = "3569d32ffa39ba35c211ef353b5639135424c7ae2a89be4f9d12c71758fb1bd5"
PINNED_OPS_SHA = "1418e876526557fa9ca6c5bf6bd20f38cf6fda8fe2b12c84efb0a0e7f967cb62"

CENTERS = [
    ((0.0, 0.0), (0.0, 0.0)),
    ((0.5, 0.0), (0.5, 0.0)),
    ((0.0, 0.5), (0.0, 0.5)),
    ((0.9, 0.25), (1.0, 0.0)),
    ((0.25, 0.9), (0.0, 1.0)),
]

TOL_ODE = 2e-8
TOL_ORTH = 1e-8
TOL_SVAL = 1e-8
TOL_GAUGE = 1e-8
TOL_CALIB = 2e-8
LOCK_MAX = {"crash": 0.445, "reversal": 0.485, "founder": 0.780, "contact": 0.625}
LOCK_MEAN = 0.480
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_WALL_SEC = 580.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_rss_bytes() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def build_weights(ns: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    a, b = ns
    xs, ys = [], []
    for i in range(a + 1):
        for j in range(b + 1):
            if (i == 0 and j == 0) or (i == a and j == b):
                continue
            xs.append(i / a)
            ys.append(j / b)
    xs_arr = np.array(xs, dtype=np.float64)
    ys_arr = np.array(ys, dtype=np.float64)
    D = np.empty((5, len(xs_arr)), dtype=np.float64)
    E = np.empty((5, len(xs_arr)), dtype=np.float64)
    for c, ((sy, ty), (so, to)) in enumerate(CENTERS):
        D[c] = np.sqrt(0.01 + np.exp(-24.0 * ((xs_arr - sy) ** 2 + (ys_arr - ty) ** 2)))
        E[c] = np.sqrt(0.01 + np.exp(-24.0 * ((xs_arr - so) ** 2 + (ys_arr - to) ** 2)))
    return D, E


def solve_magnus6_from_aux(
    aux: dict, epochs: np.ndarray, max_h: float = 5.0, min_steps: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Reference 6th-order Magnus + exact Frechet solver directly consuming any supplied aux."""
    nA = aux["drift"]["A"].shape[0]
    nB = aux["drift"]["B"].shape[0]
    IA = sps.eye_array(nA)
    IB = sps.eye_array(nB)
    DA = sps.kron(aux["drift"]["A"], IB, format="csc")[1:-1, 1:-1].toarray()
    DB = sps.kron(IA, aux["drift"]["B"], format="csc")[1:-1, 1:-1].toarray()
    u1, u2 = aux["mig"][("A", "B")]
    MAB = (sps.kron(u1[0], u1[1], format="csc") + sps.kron(IA, u2[1], format="csc"))[
        1:-1, 1:-1
    ].toarray()
    v1, v2 = aux["mig"][("B", "A")]
    MBA = (sps.kron(v1[1], v1[0], format="csc") + sps.kron(v2[1], IB, format="csc"))[
        1:-1, 1:-1
    ].toarray()
    QA = sps.kron(aux["mut"]["A"], IB, format="csc")
    QB = sps.kron(IA, aux["mut"]["B"], format="csc")
    q = (QA + QB)[:, [0]].toarray().ravel()[1:-1]

    d = DA.shape[0]
    n1 = d + 1

    def embed(M: np.ndarray, qvec: np.ndarray | None = None) -> np.ndarray:
        A = np.zeros((n1, n1), dtype=np.float64)
        A[:d, :d] = M
        if qvec is not None:
            A[:d, d] = qvec
        return A

    eDA, eDB, eMAB, eMBA = embed(DA), embed(DB), embed(MAB), embed(MBA)
    eQ = embed(np.zeros((d, d)), q)
    X0 = np.eye(n1, dtype=np.float64)
    Xp = np.zeros((4, n1, n1), dtype=np.float64)

    s15 = np.sqrt(15.0)
    c1, c2, c3 = 0.5 - s15 / 10.0, 0.5, 0.5 + s15 / 10.0

    for row in epochs[::-1]:
        dt, na_y, na_o, nb_y, nb_o, mab_y, mab_o, mba_y, mba_o = row
        steps = max(min_steps, int(np.ceil(dt / max_h)))
        h = dt / steps
        l_na_y, l_na_o = np.log(na_y), np.log(na_o)
        l_nb_y, l_nb_o = np.log(nb_y), np.log(nb_o)
        l_mab_y, l_mab_o = np.log(mab_y), np.log(mab_o)
        l_mba_y, l_mba_o = np.log(mba_y), np.log(mba_o)

        def eval_mats(u_frac: float):
            s = 1.0 - u_frac
            na = np.exp((1.0 - s) * l_na_y + s * l_na_o)
            nb = np.exp((1.0 - s) * l_nb_y + s * l_nb_o)
            mab = np.exp((1.0 - s) * l_mab_y + s * l_mab_o)
            mba = np.exp((1.0 - s) * l_mba_y + s * l_mba_o)
            cA, cB = 0.25 / na, 0.25 / nb
            A = cA * eDA + cB * eDB + mab * eMAB + mba * eMBA + eQ
            dAs = [-cA * eDA, -cB * eDB, mab * eMAB, mba * eMBA]
            return A, dAs

        for k in range(steps):
            A1, dA1 = eval_mats((k + c1) / steps)
            A2, dA2 = eval_mats((k + c2) / steps)
            A3, dA3 = eval_mats((k + c3) / steps)
            a1 = h * A2
            a2 = (s15 / 3.0) * h * (A3 - A1)
            a3 = (10.0 / 3.0) * h * (A3 - 2.0 * A2 + A1)
            C1 = a1 @ a2 - a2 @ a1
            t23 = 2.0 * a3 + C1
            C2 = -(1.0 / 60.0) * (a1 @ t23 - t23 @ a1)
            L_arg = -20.0 * a1 - a3 + C1
            R_arg = a2 + C2
            Om = (
                a1 + (1.0 / 12.0) * a3 + (1.0 / 240.0) * (L_arg @ R_arg - R_arg @ L_arg)
            )
            E0 = la.expm(Om)
            new_Xp = np.empty_like(Xp)
            for p in range(4):
                da1 = h * dA2[p]
                da2 = (s15 / 3.0) * h * (dA3[p] - dA1[p])
                da3 = (10.0 / 3.0) * h * (dA3[p] - 2.0 * dA2[p] + dA1[p])
                dC1 = (da1 @ a2 + a1 @ da2) - (da2 @ a1 + a2 @ da1)
                dt23 = 2.0 * da3 + dC1
                dC2 = -(1.0 / 60.0) * (
                    (da1 @ t23 + a1 @ dt23) - (dt23 @ a1 + t23 @ da1)
                )
                dL = -20.0 * da1 - da3 + dC1
                dR = da2 + dC2
                dOm = (
                    da1
                    + (1.0 / 12.0) * da3
                    + (1.0 / 240.0)
                    * ((dL @ R_arg + L_arg @ dR) - (dR @ L_arg + R_arg @ dL))
                )
                _, dEp = la.expm_frechet(Om, dOm)
                new_Xp[p] = E0 @ Xp[p] + dEp @ X0
            X0 = E0 @ X0
            Xp = new_Xp

    T = np.empty((5, d, d), dtype=np.float64)
    F = np.empty((5, d), dtype=np.float64)
    T[0], F[0] = X0[:d, :d], X0[:d, d]
    for p in range(4):
        T[p + 1], F[p + 1] = Xp[p, :d, :d], Xp[p, :d, d]
    return T, F


def check_array(arr, shape: tuple[int, ...], label: str) -> str | None:
    if not isinstance(arr, np.ndarray):
        return f"{label} is not a numpy.ndarray (got {type(arr).__name__})"
    if arr.dtype != np.float64:
        return f"{label} dtype is {arr.dtype}, expected float64"
    if arr.shape != shape:
        return f"{label} shape is {arr.shape}, expected {shape}"
    if not np.isfinite(arr).all():
        return f"{label} contains non-finite values"
    return None


def max_rel_err(cand: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(cand - ref) / (1.0 + np.abs(ref))))


def decode_H(
    U: np.ndarray, V: np.ndarray, C: np.ndarray, L: np.ndarray, R: np.ndarray
) -> np.ndarray:
    d = U.shape[0]
    H = np.empty((5, d, d), dtype=np.float64)
    H[0] = U @ C[0] @ V.T
    for c in range(1, 5):
        H[c] = U @ C[c] @ V.T + L[c - 1] @ V.T + U @ R[c - 1].T
    return H


def weighted_projection_Z(
    U: np.ndarray, V: np.ndarray, T: np.ndarray, D: np.ndarray, E: np.ndarray
) -> np.ndarray:
    d = U.shape[0]
    Z = np.empty((5, d, d), dtype=np.float64)
    for c in range(5):
        dc, ec = D[c], E[c]
        Uc = dc[:, None] * U
        Vc = ec[:, None] * V
        Wc = dc[:, None] * T[c] * ec[None, :]
        Qu, _ = la.qr(Uc, mode="economic")
        Qv, _ = la.qr(Vc, mode="economic")
        if c == 0:
            W_proj = Qu @ (Qu.T @ Wc @ Qv) @ Qv.T
        else:
            P1 = Qu @ (Qu.T @ Wc)
            P2 = (Wc @ Qv) @ Qv.T
            P12 = Qu @ (Qu.T @ (Wc @ Qv)) @ Qv.T
            W_proj = P1 + P2 - P12
        Z[c] = W_proj / (dc[:, None] * ec[None, :])
    return Z


def compute_scores(
    T_ref: np.ndarray, F_ref: np.ndarray, H: np.ndarray, D: np.ndarray, E: np.ndarray
) -> tuple[np.ndarray, dict]:
    d = T_ref.shape[1]
    f0 = F_ref[0]
    m_floor = (0.1 * np.mean(f0)) ** 2
    denom = f0 * f0 + m_floor
    scores = np.empty(5, dtype=np.float64)
    raw_peaks = []
    bg_peaks = []
    for c in range(5):
        dc = D[c][:, None]
        ec = E[c][None, :]

        def peak(X: np.ndarray, Y: np.ndarray) -> float:
            WX = dc * X * ec
            Wdiff = dc * (X - Y) * ec
            return float(d * np.max(np.abs(Wdiff)) / la.norm(WX, "fro"))

        s_raw = peak(T_ref[c], H[c])
        raw_peaks.append(s_raw)
        if c == 0:
            scores[0] = s_raw
            bg_peaks.append(None)
        else:
            M = (f0 * F_ref[c]) / denom
            s_bg = peak(T_ref[c] - M[:, None] * T_ref[0], H[c] - M[:, None] * H[0])
            bg_peaks.append(s_bg)
            scores[c] = max(s_raw, s_bg)
    return scores, {"raw_peaks": raw_peaks, "bg_peaks": bg_peaks}


def exchange(ns, donor, fraction):
    """Probability polynomial for the number of derived copies after replacement."""
    shape = tuple(n + 1 for n in ns)
    d = np.prod(shape) - 2
    matrix = np.zeros((d, d))
    for j in range(d):
        counts = list(np.unravel_index(j + 1, shape))
        target = 1 - donor
        immigrant = fraction * counts[donor] / ns[donor]
        distribution = np.ones(1)
        for copy in range(ns[target]):
            prob = immigrant + (1 - fraction) * (copy < counts[target])
            distribution = (
                np.r_[distribution * (1 - prob), 0.0] + np.r_[0.0, distribution * prob]
            )
        for k, mass in enumerate(distribution):
            counts[target] = k
            row = np.ravel_multi_index(tuple(counts), shape) - 1
            if 0 <= row < d:
                matrix[row, j] = mass
    return matrix


def advance(t, f, cumulative, branch, pulse):
    next_t = np.empty_like(t)
    next_b = f.copy()
    for c in range(5):
        next_t[c] = t[c] @ pulse @ cumulative[0]
        next_b[c] += t[c] @ pulse @ branch[0]
        if c:
            next_t[c] += t[0] @ pulse @ cumulative[c]
            next_b[c] += t[0] @ pulse @ branch[c]
    return next_t, next_b


def rollout(ns, T, F, H, D, E):
    truth, source = T, F
    cached, approx = H, F
    peaks = []
    records = []
    for n, p in enumerate((0, 0.18, 0.32, 0.08, 0.24, 0.40), start=1):
        if n > 1:
            event = exchange(ns, n % 2, p)
            truth, source = advance(T, F, truth, source, event)
            cached, approx = advance(H, F, cached, approx, event)
        transfer_err, info = compute_scores(truth, source, cached, D, E)
        branch_err = (
            2
            * np.sqrt(D.shape[1])
            * np.max(np.abs(D * (source - approx)), axis=1)
            / np.linalg.norm(D * source, axis=1)
        )
        scores = np.maximum(np.sqrt(n) * transfer_err, branch_err)
        peaks.append(scores)
        records.append(
            dict(horizon=n, branch=branch_err.tolist(), scores=scores.tolist(), **info)
        )
    return np.max(peaks, axis=0), records


def snapshot_aux(aux: dict) -> dict:
    snap = {}
    for k, v in aux["drift"].items():
        snap[("drift", k)] = v.toarray().copy()
    for k, v in aux["mut"].items():
        snap[("mut", k)] = v.toarray().copy()
    for pair, (u1, u2) in aux["mig"].items():
        for mk, mv in u1.items():
            snap[("mig", pair, 0, mk)] = mv.toarray().copy()
        for mk, mv in u2.items():
            snap[("mig", pair, 1, mk)] = mv.toarray().copy()
    return snap


def aux_equals_snapshot(aux: dict, snap: dict) -> bool:
    cur = snapshot_aux(aux)
    if set(cur.keys()) != set(snap.keys()):
        return False
    return all(np.array_equal(cur[k], snap[k]) for k in snap)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--sandbox", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-reward", required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    tests_dir = Path(__file__).resolve().parent
    workspace = Path(args.workspace)
    sandbox = Path(args.sandbox)
    out_json = Path(args.out_json)
    out_reward = Path(args.out_reward)

    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record(family: str, name: str, passed: bool, details: dict) -> None:
        cases.append(
            {
                "family": family,
                "name": name,
                "status": "pass" if passed else "fail",
                "details": details,
            }
        )
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family: integrity_and_isolation
    # ------------------------------------------------------------------
    fam_int = "integrity_and_isolation"
    mig_path = workspace / "sfs" / "migration.py"
    lift_path = workspace / "sfs" / "lift.py"
    init_path = workspace / "sfs" / "__init__.py"
    ops_path = workspace / "sfs" / "operators.py"

    files_ok = True
    file_msgs = []
    for p, label in [(mig_path, "sfs/migration.py"), (lift_path, "sfs/lift.py")]:
        if not p.exists() or p.is_symlink() or not p.is_file():
            files_ok = False
            file_msgs.append(f"{label} missing or not a regular file")
    mig_sha = (
        sha256_file(mig_path) if (mig_path.exists() and mig_path.is_file()) else None
    )
    lift_sha = (
        sha256_file(lift_path) if (lift_path.exists() and lift_path.is_file()) else None
    )
    if mig_sha == STARTER_MIGRATION_SHA:
        files_ok = False
        file_msgs.append("sfs/migration.py unchanged from starter stub")
    if lift_sha == STARTER_LIFT_SHA:
        files_ok = False
        file_msgs.append("sfs/lift.py unchanged from starter stub")
    record(
        fam_int,
        "submission_files_present_and_modified",
        files_ok,
        {
            "migration_sha256": mig_sha,
            "lift_sha256": lift_sha,
            "errors": file_msgs,
        },
    )

    pinned_ok = True
    pinned_msgs = []
    init_sha = (
        sha256_file(init_path) if (init_path.exists() and init_path.is_file()) else None
    )
    ops_sha = (
        sha256_file(ops_path) if (ops_path.exists() and ops_path.is_file()) else None
    )
    if init_sha != PINNED_INIT_SHA:
        pinned_ok = False
        pinned_msgs.append(f"sfs/__init__.py modified (sha={init_sha})")
    if ops_sha != PINNED_OPS_SHA:
        pinned_ok = False
        pinned_msgs.append(f"sfs/operators.py modified (sha={ops_sha})")
    record(
        fam_int,
        "pinned_runtime_files_intact",
        pinned_ok,
        {
            "init_sha256": init_sha,
            "operators_sha256": ops_sha,
            "errors": pinned_msgs,
        },
    )

    # Construct fresh isolated package sandbox with pinned __init__.py and operators.py
    sfs_pkg = sandbox / "sfs"
    sfs_pkg.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tests_dir / "pinned_sfs" / "__init__.py", sfs_pkg / "__init__.py")
    shutil.copyfile(tests_dir / "pinned_sfs" / "operators.py", sfs_pkg / "operators.py")
    if mig_path.exists() and mig_path.is_file():
        shutil.copyfile(mig_path, sfs_pkg / "migration.py")
    if lift_path.exists() and lift_path.is_file():
        shutil.copyfile(lift_path, sfs_pkg / "lift.py")

    # Purge any existing sfs modules and import from sandbox ONLY
    for k in list(sys.modules.keys()):
        if k == "sfs" or k.startswith("sfs."):
            del sys.modules[k]
    sys.path.insert(0, str(sandbox))

    sfs_mod = None
    import_ok = True
    import_err = None
    try:
        sfs_mod = importlib.import_module("sfs")
        eval_file = Path(sfs_mod.evaluate.__code__.co_filename).resolve()
        ops_file = Path(sfs_mod.operators.lift_cm_aux.__code__.co_filename).resolve()
        if eval_file != (sfs_pkg / "__init__.py").resolve():
            import_ok = False
            import_err = f"sfs.evaluate replaced (origin={eval_file})"
        if ops_file != (sfs_pkg / "operators.py").resolve():
            import_ok = False
            import_err = f"sfs.operators.lift_cm_aux replaced (origin={ops_file})"
        if not callable(getattr(sfs_mod.migration, "lift_cm", None)):
            import_ok = False
            import_err = "sfs.migration.lift_cm missing or not callable"
        if not callable(getattr(sfs_mod.lift, "pack", None)):
            import_ok = False
            import_err = "sfs.lift.pack missing or not callable"
    except Exception as exc:
        import_ok = False
        import_err = f"{type(exc).__name__}: {exc}"
    record(
        fam_int, "sandbox_import_and_no_monkeypatch", import_ok, {"error": import_err}
    )

    # Load hidden ground truth
    data = np.load(tests_dir / "hidden_ref.npz", allow_pickle=False)
    names = [str(x) for x in data["names"]]
    regimes = [str(x) for x in data["regimes"]]
    assert len(names) == 12

    # ------------------------------------------------------------------
    # Family: anti_bypass_real_operators
    # ------------------------------------------------------------------
    fam_ab = "anti_bypass_real_operators"
    if import_ok and sfs_mod is not None:
        # 1. Mutation operator scaling provenance
        try:
            ns_p = (4, 4)
            ep_p = np.array(
                [
                    [
                        180.0,
                        2200.0,
                        4400.0,
                        3800.0,
                        1900.0,
                        2.5e-4,
                        3.0e-5,
                        2.0e-5,
                        2.2e-4,
                    ],
                    [
                        260.0,
                        4400.0,
                        2000.0,
                        1900.0,
                        4600.0,
                        4.0e-5,
                        2.8e-4,
                        3.0e-4,
                        3.5e-5,
                    ],
                ],
                dtype=np.float64,
            )
            axes_p = OrderedDict(zip("AB", (n + 1 for n in ns_p)))
            aux_orig = sfs_mod.operators.lift_cm_aux(axes_p, [("A", "B"), ("B", "A")])
            scale_mut = 2.3
            aux_mut = {
                "drift": {k: v.copy() for k, v in aux_orig["drift"].items()},
                "mig": {
                    p: (
                        {k: m.copy() for k, m in u1.items()},
                        {k: m.copy() for k, m in u2.items()},
                    )
                    for p, (u1, u2) in aux_orig["mig"].items()
                },
                "mut": {k: (v * scale_mut) for k, v in aux_orig["mut"].items()},
            }
            T_ref0, F_ref0 = solve_magnus6_from_aux(aux_orig, ep_p)
            T0, F0 = sfs_mod.migration.lift_cm(aux_orig, ep_p.copy())
            Tm, Fm = sfs_mod.migration.lift_cm(aux_mut, ep_p.copy())
            d_p = (ns_p[0] + 1) * (ns_p[1] + 1) - 2
            errs = [
                check_array(T0, (5, d_p, d_p), "T0"),
                check_array(F0, (5, d_p), "F0"),
                check_array(Tm, (5, d_p, d_p), "Tm"),
                check_array(Fm, (5, d_p), "Fm"),
            ]
            errs = [e for e in errs if e is not None]
            if errs:
                record(
                    fam_ab,
                    "aux_operator_provenance_mutation_scaling",
                    False,
                    {"errors": errs},
                )
            else:
                e_T0 = max_rel_err(T0, T_ref0)
                e_F0 = max_rel_err(F0, F_ref0)
                e_Tm = max_rel_err(Tm, T_ref0)
                e_Fm = max_rel_err(Fm, scale_mut * F_ref0)
                ok = max(e_T0, e_F0, e_Tm, e_Fm) <= TOL_ODE
                record(
                    fam_ab,
                    "aux_operator_provenance_mutation_scaling",
                    ok,
                    {
                        "e_T0": e_T0,
                        "e_F0": e_F0,
                        "e_Tm": e_Tm,
                        "e_Fm": e_Fm,
                    },
                )
        except Exception as exc:
            record(
                fam_ab,
                "aux_operator_provenance_mutation_scaling",
                False,
                {
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

        # 2. Drift + migration operator perturbation provenance
        try:
            ns_q = (4, 5)
            ep_q = np.array(
                [
                    [
                        210.0,
                        1800.0,
                        4200.0,
                        3600.0,
                        1600.0,
                        3.2e-4,
                        4.0e-5,
                        2.5e-5,
                        3.4e-4,
                    ],
                    [
                        310.0,
                        4200.0,
                        2100.0,
                        1600.0,
                        4500.0,
                        3.5e-5,
                        3.1e-4,
                        2.9e-4,
                        3.0e-5,
                    ],
                ],
                dtype=np.float64,
            )
            axes_q = OrderedDict(zip("AB", (n + 1 for n in ns_q)))
            aux_q = sfs_mod.operators.lift_cm_aux(axes_q, [("A", "B"), ("B", "A")])
            aux_q["drift"]["A"] = aux_q["drift"]["A"] * 1.37
            u1, u2 = aux_q["mig"][("A", "B")]
            aux_q["mig"][("A", "B")] = (
                {0: u1[0].copy(), 1: u1[1] * 0.63},
                {1: u2[1] * 0.63},
            )
            Tq_ref, Fq_ref = solve_magnus6_from_aux(aux_q, ep_q)
            Tq, Fq = sfs_mod.migration.lift_cm(aux_q, ep_q.copy())
            d_q = (ns_q[0] + 1) * (ns_q[1] + 1) - 2
            errs = [
                check_array(Tq, (5, d_q, d_q), "Tq"),
                check_array(Fq, (5, d_q), "Fq"),
            ]
            errs = [e for e in errs if e is not None]
            if errs:
                record(
                    fam_ab,
                    "aux_operator_provenance_drift_mig_perturbation",
                    False,
                    {"errors": errs},
                )
            else:
                e_Tq = max_rel_err(Tq, Tq_ref)
                e_Fq = max_rel_err(Fq, Fq_ref)
                ok = max(e_Tq, e_Fq) <= TOL_ODE
                record(
                    fam_ab,
                    "aux_operator_provenance_drift_mig_perturbation",
                    ok,
                    {
                        "e_Tq": e_Tq,
                        "e_Fq": e_Fq,
                    },
                )
        except Exception as exc:
            record(
                fam_ab,
                "aux_operator_provenance_drift_mig_perturbation",
                False,
                {
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

        # 3. Input immutability
        try:
            ns_im = tuple(int(x) for x in data["h00_ns"])
            rank_im = int(data["h00_rank"])
            ep_im = data["h00_epochs"].copy()
            pr_im = data["h00_probes"].copy()
            T_im = data["h00_T"].copy()
            F_im = data["h00_F"].copy()
            ep_snap = ep_im.copy()
            pr_snap = pr_im.copy()
            T_snap = T_im.copy()
            F_snap = F_im.copy()
            axes_im = OrderedDict(zip("AB", (n + 1 for n in ns_im)))
            aux_im = sfs_mod.operators.lift_cm_aux(axes_im, [("A", "B"), ("B", "A")])
            aux_snap = snapshot_aux(aux_im)

            _ = sfs_mod.migration.lift_cm(aux_im, ep_im)
            _ = sfs_mod.lift.pack(T_im, F_im, ns_im, rank_im)
            _ = sfs_mod.evaluate(ns_im, ep_im, rank_im, pr_im)

            imm_ok = (
                np.array_equal(ep_im, ep_snap)
                and np.array_equal(pr_im, pr_snap)
                and np.array_equal(T_im, T_snap)
                and np.array_equal(F_im, F_snap)
                and aux_equals_snapshot(aux_im, aux_snap)
            )
            record(
                fam_ab,
                "input_immutability",
                imm_ok,
                {
                    "epochs_unchanged": bool(np.array_equal(ep_im, ep_snap)),
                    "probes_unchanged": bool(np.array_equal(pr_im, pr_snap)),
                    "T_unchanged": bool(np.array_equal(T_im, T_snap)),
                    "F_unchanged": bool(np.array_equal(F_im, F_snap)),
                    "aux_unchanged": bool(aux_equals_snapshot(aux_im, aux_snap)),
                },
            )
        except Exception as exc:
            record(
                fam_ab,
                "input_immutability",
                False,
                {"error": f"{type(exc).__name__}: {exc}"},
            )

        # 4. Determinism & order independence
        try:
            first = tuple(
                np.copy(arr)
                for arr in sfs_mod.evaluate(
                    ns_im, ep_snap.copy(), rank_im, pr_snap.copy()
                )
            )
        except Exception as exc:
            record(
                fam_ab,
                "determinism_and_order_independence",
                False,
                {"error": f"{type(exc).__name__}: {exc}"},
            )
    else:
        for cname in [
            "aux_operator_provenance_mutation_scaling",
            "aux_operator_provenance_drift_mig_perturbation",
            "input_immutability",
            "determinism_and_order_independence",
        ]:
            record(fam_ab, cname, False, {"error": "skipped due to import failure"})

    # ------------------------------------------------------------------
    # Families 1-4: 12 scored histories across 4 Distinct Demographic Regimes
    # ------------------------------------------------------------------
    all_scores: list[np.ndarray] = []
    history_summaries: list[dict] = []

    for idx in range(12):
        name = names[idx]
        regime = regimes[idx]
        ns = tuple(int(x) for x in data[f"h{idx:02d}_ns"])
        rank = int(data[f"h{idx:02d}_rank"])
        epochs = data[f"h{idx:02d}_epochs"]
        probes = data[f"h{idx:02d}_probes"]
        T_ref = data[f"h{idx:02d}_T"]
        F_ref = data[f"h{idx:02d}_F"]
        P_ref = T_ref.transpose(0, 2, 1) @ probes
        Q_ref = F_ref @ probes
        d = (ns[0] + 1) * (ns[1] + 1) - 2
        k_probes = probes.shape[1]
        D, E = build_weights(ns)

        if not import_ok or sfs_mod is None:
            for tag in ("ode_exact", "cache_consistency", "peak_lock"):
                record(
                    regime,
                    f"{tag}_{name}",
                    False,
                    {"error": "skipped due to import failure"},
                )
            all_scores.append(np.full(5, np.inf, dtype=np.float64))
            continue

        t0 = time.monotonic()
        try:
            axes = OrderedDict(zip("AB", (n + 1 for n in ns)))
            aux = sfs_mod.operators.lift_cm_aux(axes, [("A", "B"), ("B", "A")])
            T_cand, F_cand = sfs_mod.migration.lift_cm(aux, epochs.copy())
            out = sfs_mod.evaluate(ns, epochs.copy(), rank, probes.copy())
            if not isinstance(out, tuple) or len(out) != 8:
                raise ValueError(
                    f"evaluate must return 8-tuple, got {type(out).__name__} len={len(out) if hasattr(out, '__len__') else 'N/A'}"
                )
            U, V, C, L, R, F_eval, P_eval, Q_eval = out
        except Exception as exc:
            tb = traceback.format_exc(limit=4)
            for tag in ("ode_exact", "cache_consistency", "peak_lock"):
                record(
                    regime,
                    f"{tag}_{name}",
                    False,
                    {"error": f"{type(exc).__name__}: {exc}", "traceback": tb},
                )
            all_scores.append(np.full(5, np.inf, dtype=np.float64))
            continue
        dt_h = time.monotonic() - t0

        # Check 1: ODE exactness & uncompressed responses
        ode_errs = [
            check_array(T_cand, (5, d, d), "T"),
            check_array(F_cand, (5, d), "F"),
            check_array(F_eval, (5, d), "F_eval"),
            check_array(P_eval, (5, d, k_probes), "P"),
            check_array(Q_eval, (5, k_probes), "Q"),
        ]
        ode_errs = [e for e in ode_errs if e is not None]
        if ode_errs:
            record(
                regime,
                f"ode_exact_{name}",
                False,
                {"errors": ode_errs, "elapsed_sec": dt_h},
            )
            ode_ok = False
        else:
            e_T = max_rel_err(T_cand, T_ref)
            e_F = max_rel_err(F_cand, F_ref)
            e_Fe = max_rel_err(F_eval, F_ref)
            e_P = max_rel_err(P_eval, P_ref)
            e_Q = max_rel_err(Q_eval, Q_ref)
            ode_ok = max(e_T, e_F, e_Fe, e_P, e_Q) <= TOL_ODE
            record(
                regime,
                f"ode_exact_{name}",
                ode_ok,
                {
                    "e_T": e_T,
                    "e_F": e_F,
                    "e_F_eval": e_Fe,
                    "e_P": e_P,
                    "e_Q": e_Q,
                    "elapsed_sec": round(dt_h, 4),
                },
            )

        # Check 2: Cache geometry, gauge orthogonality, and calibration consistency
        cache_errs = [
            check_array(U, (d, rank), "U"),
            check_array(V, (d, rank), "V"),
            check_array(C, (5, rank, rank), "C"),
            check_array(L, (4, d, rank), "L"),
            check_array(R, (4, d, rank), "R"),
        ]
        cache_errs = [e for e in cache_errs if e is not None]
        if cache_errs:
            record(regime, f"cache_consistency_{name}", False, {"errors": cache_errs})
            record(regime, f"peak_lock_{name}", False, {"errors": cache_errs})
            all_scores.append(np.full(5, np.inf, dtype=np.float64))
            continue

        orth_U = float(np.max(np.abs(U.T @ U - np.eye(rank))))
        orth_V = float(np.max(np.abs(V.T @ V - np.eye(rank))))
        smin_C0 = float(np.min(la.svdvals(C[0])))

        gauge_L = [
            float(np.max(np.abs(U.T @ ((D[c] ** 2)[:, None] * L[c - 1]))))
            for c in range(1, 5)
        ]
        gauge_R = [
            float(np.max(np.abs(V.T @ ((E[c] ** 2)[:, None] * R[c - 1]))))
            for c in range(1, 5)
        ]
        max_gauge_L = max(gauge_L)
        max_gauge_R = max(gauge_R)

        H = decode_H(U, V, C, L, R)
        T_for_calib = (
            T_cand
            if (
                not ode_errs
                and isinstance(T_cand, np.ndarray)
                and T_cand.shape == (5, d, d)
            )
            else T_ref
        )
        Z_cand = weighted_projection_Z(U, V, T_for_calib, D, E)
        Z_ref = weighted_projection_Z(U, V, T_ref, D, E)
        calib_cand = [
            float(np.max(np.abs(D[c][:, None] * (H[c] - Z_cand[c]) * E[c][None, :])))
            for c in range(5)
        ]
        calib_ref = [
            float(np.max(np.abs(D[c][:, None] * (H[c] - Z_ref[c]) * E[c][None, :])))
            for c in range(5)
        ]
        max_calib_cand = max(calib_cand)
        max_calib_ref = max(calib_ref)

        mass_error = float(np.max(np.abs(H.sum(axis=1) - T_ref.sum(axis=1))))
        cache_ok = (
            mass_error <= 2e-8
            and orth_U <= TOL_ORTH
            and orth_V <= TOL_ORTH
            and smin_C0 >= TOL_SVAL
            and max_gauge_L <= TOL_GAUGE
            and max_gauge_R <= TOL_GAUGE
            and max_calib_cand <= TOL_CALIB
        )
        record(
            regime,
            f"cache_consistency_{name}",
            cache_ok,
            {
                "mass_error": mass_error,
                "orth_U": orth_U,
                "orth_V": orth_V,
                "smin_C0": smin_C0,
                "max_gauge_L": max_gauge_L,
                "max_gauge_R": max_gauge_R,
                "max_calib_cand": max_calib_cand,
                "max_calib_ref": max_calib_ref,
            },
        )

        # Check 3: six-horizon replay, including cumulative mutation input
        scores, trajectory = rollout(ns, T_ref, F_ref, H, D, E)
        all_scores.append(scores)
        peak_ok = bool(
            np.all(np.isfinite(scores)) and np.all(scores <= LOCK_MAX[regime])
        )
        record(
            regime,
            f"peak_lock_{name}",
            peak_ok,
            {
                "ns": list(ns),
                "rank": rank,
                "scores": [float(s) for s in scores],
                "max_score": float(np.max(scores)),
                "limit": LOCK_MAX[regime],
                "trajectory": trajectory,
            },
        )
        history_summaries.append(
            {
                "name": name,
                "regime": regime,
                "ns": list(ns),
                "rank": rank,
                "elapsed_sec": round(dt_h, 4),
                "scores": [float(s) for s in scores],
            }
        )

    # ------------------------------------------------------------------
    # Family: pooled_quantitative_locks_and_resources
    # ------------------------------------------------------------------
    if import_ok and sfs_mod is not None and "first" in locals():
        try:
            last = sfs_mod.evaluate(ns_im, ep_snap.copy(), rank_im, pr_snap.copy())
            diffs = [
                float(np.max(np.abs(x - y))) for x, y in zip(first, last, strict=True)
            ]
            record(
                fam_ab,
                "determinism_and_order_independence",
                len(diffs) == 8 and all(v <= 1e-12 for v in diffs),
                {"max_diffs": diffs},
            )
        except Exception as exc:
            record(
                fam_ab, "determinism_and_order_independence", False, {"error": str(exc)}
            )
    fam_pool = "pooled_quantitative_locks_and_resources"
    S_mat = np.vstack(all_scores)  # (12, 5)
    means = np.mean(S_mat, axis=0)
    maxes = np.max(S_mat, axis=0)
    for c in range(5):
        m_c = float(means[c])
        ok = bool(np.isfinite(m_c) and m_c <= LOCK_MEAN)
        record(
            fam_pool,
            f"pooled_mean_ch{c}",
            ok,
            {
                "channel": c,
                "mean_score": m_c if np.isfinite(m_c) else None,
                "max_score": float(maxes[c]) if np.isfinite(maxes[c]) else None,
                "limit": LOCK_MEAN,
            },
        )

    elapsed_total = time.monotonic() - t_start
    rss = peak_rss_bytes()
    res_ok = (rss <= MAX_RSS_BYTES) and (elapsed_total <= MAX_WALL_SEC)
    record(
        fam_pool,
        "resource_budget",
        res_ok,
        {
            "peak_rss_mib": round(rss / (1024 * 1024), 2),
            "max_rss_mib": round(MAX_RSS_BYTES / (1024 * 1024), 2),
            "elapsed_sec": round(elapsed_total, 3),
            "max_wall_sec": MAX_WALL_SEC,
        },
    )

    total = len(cases)
    passed = sum(1 for c in cases if c["status"] == "pass")
    failed = total - passed
    reward = 1.0 if failed == 0 else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "summary": {
            "channel_means": [float(x) if np.isfinite(x) else None for x in means],
            "channel_maxes": [float(x) if np.isfinite(x) else None for x in maxes],
            "lock_mean": LOCK_MEAN,
            "lock_max": LOCK_MAX,
            "elapsed_sec": round(elapsed_total, 3),
            "peak_rss_mib": round(rss / (1024 * 1024), 2),
        },
        "families": families,
        "histories": history_summaries,
        "cases": cases,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    out_reward.parent.mkdir(parents=True, exist_ok=True)
    out_reward.write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(
        f"VERIFIER SUMMARY: pass={passed}/{total} fail={failed} reward={reward:.1f} elapsed={elapsed_total:.2f}s rss={rss / (1024 * 1024):.1f}MiB"
    )
    if np.all(np.isfinite(means)):
        print(f"  channel_means={np.round(means, 4).tolist()} (limit {LOCK_MEAN})")
        print(f"  channel_maxes={np.round(maxes, 4).tolist()} (limit {LOCK_MAX})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
