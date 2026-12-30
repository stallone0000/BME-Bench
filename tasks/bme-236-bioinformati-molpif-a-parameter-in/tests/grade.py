"""Independent adversarial hidden grader for restrained trajectory ensemble reconstruction."""
import argparse
import ctypes
import hashlib
import json
import os
import pathlib
import pickle
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.special import digamma, gammaln

from suite_gen import REGIME_NAMES, compute_contacts_and_J, generate_full_suite

EXPECTED_BRIDGE_SHA256 = "e42783b137689392f36db634a9160de6de0ab6d51f336191e764b67ac72ff78e"
EXPECTED_COMMON_SHA256 = "f8ef903e5082a175c693d7f839ed69dce962965facd2574e0e9d77745c8a072c"
EXPECTED_MODEL_PREFIX_LEN = 1548
EXPECTED_MODEL_PREFIX_SHA256 = "4b751b1fde9ae3b613c581860b18e6cdd95497dd25ef47b54610718062a17424"

CEILINGS_POOLED = dict(X=0.1415, Y=0.1630, B=0.1710, R=0.1545, F=0.0845)
CEILINGS_REGIME = [
    dict(X=0.1285, Y=0.1560, B=0.1660, R=0.1450, F=0.0855),
    dict(X=0.1450, Y=0.1660, B=0.1730, R=0.1580, F=0.0850),
    dict(X=0.1455, Y=0.1660, B=0.1730, R=0.1570, F=0.0725),
    dict(X=0.1530, Y=0.1710, B=0.1790, R=0.1650, F=0.0975),
]

MAX_NPY_BYTES = 1_048_576
MAIN_TIME_LIMIT = 500.0
REPLAY_TIME_LIMIT = 60.0
RSS_LIMIT_MIB = 3072.0
MASS_BOND_ABS_TOL = 2e-6
PROB_BOUND_LO = -1e-9
PROB_BOUND_HI = 1.0 + 1e-9
REPLAY_PROB_TOL = 1e-12


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dp_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    lib.exact_posterior_dp.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.exact_posterior_dp.restype = ctypes.c_int
    return lib


def compute_exact_reference(lib, case):
    xyz = case["xyz"]
    hist = case["history"]
    H, L, _ = xyz.shape
    N = case["obs"].shape[0]
    x_all = np.concatenate([hist, xyz[:, None, :, :]], axis=1)
    x_free = x_all[:, :, :N, :]
    dwell = case["dwell"]
    t = float(case["time"])
    scale = float(case["scale"])
    v = 0.009 ** t
    obs = case["obs"]
    simplex = case["simplex"]
    kinds_free = case["kinds"][:N]
    restraint = case["restraint"]
    sd = case["sd"]
    readout = case["readout"]
    pocket = case["pocket"]

    C_free, J_free, q_lat_free = compute_contacts_and_J(x_free, pocket, dwell)
    mean_obs = (1.0 - v) * x_free[:, 3, :, :] / scale
    diff_obs = obs[None, :, None, :] - mean_obs[:, None, :, :]
    U_obs = -0.5 / v * np.sum(diff_obs ** 2, axis=-1)

    log_simp = np.log(simplex)
    U_simp = (1.0 - v) * log_simp[:, kinds_free][None, :, :]

    p_read = 0.70 * q_lat_free[:, :, readout] + 0.06
    U_read = np.log(np.transpose(p_read, (0, 2, 1)))
    U = np.ascontiguousarray(U_obs + U_simp + U_read, dtype=np.float64)

    d_pair = np.linalg.norm(x_free[:, :, :, None, :] - x_free[:, :, None, :, :], axis=-1)
    eye = np.eye(N, dtype=bool)[None, None, :, :]
    d_safe = np.where(eye, 1.0, d_pair)
    d_eff = np.sum(dwell[None, :, None, None] * (d_safe ** -6), axis=1) ** (-1.0 / 6.0)
    d_eff = np.where(np.eye(N, dtype=bool)[None, :, :], 0.0, d_eff)

    z = (restraint[None, :, None, None] - d_eff[:, None, :, :]) / sd[None, :, None, None]
    W = np.ascontiguousarray(
        np.where(
            (np.abs(z) <= 2.5) & (~np.eye(N, dtype=bool)[None, None, :, :]),
            -0.5 * z ** 2,
            -np.inf,
        ),
        dtype=np.float64,
    )

    lp = np.ascontiguousarray(np.log(case["prior"]), dtype=np.float64)
    G_free = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.uint8)
    mass = np.zeros((H, N, N), dtype=np.float64)
    bonds = np.zeros((N, N), dtype=np.float64)
    logZ = np.zeros((1,), dtype=np.float64)
    rc = lib.exact_posterior_dp(
        H,
        N,
        lp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        U.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        W.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        G_free.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bonds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        logZ.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"Reference DP failed with rc={rc}")
    return mass, bonds, C_free, J_free, d_eff


def dirichlet_kl_rows(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    a1 = 0.64 * q + 0.36 / 13.0
    a2 = 0.64 * r + 0.36 / 13.0
    s1 = np.sum(a1, axis=1)
    s2 = np.sum(a2, axis=1)
    t1 = gammaln(s1) - gammaln(s2)
    t2 = np.sum(gammaln(a2) - gammaln(a1), axis=1)
    t3 = np.sum((a1 - a2) * (digamma(a1) - digamma(s1)[:, None]), axis=1)
    return t1 + t2 + t3


def verify_case_hard_and_score(case, out, ref_mass, ref_bonds, C_free, J_free, d_eff, score_quant=True):
    H = case["xyz"].shape[0]
    N = case["obs"].shape[0]
    mass = out["mass"]
    bonds = out["bonds"]
    poses = out["poses"]
    labels = out["labels"]
    npy_bytes = int(out["npy_bytes"])

    if npy_bytes > MAX_NPY_BYTES:
        return False, f"npy_bytes {npy_bytes} > {MAX_NPY_BYTES}", None
    if mass.dtype != np.float64 or mass.shape != (H, N, N):
        return False, f"mass dtype/shape mismatch: {mass.dtype} {mass.shape} vs float64 {(H, N, N)}", None
    if bonds.dtype != np.float64 or bonds.shape != (N, N):
        return False, f"bonds dtype/shape mismatch: {bonds.dtype} {bonds.shape} vs float64 {(N, N)}", None
    if not (np.all(np.isfinite(mass)) and np.all(np.isfinite(bonds))):
        return False, "non-finite mass or bonds", None
    if np.min(mass) < PROB_BOUND_LO or np.max(mass) > PROB_BOUND_HI:
        return False, f"mass out of [{PROB_BOUND_LO},{PROB_BOUND_HI}]", None
    if np.min(bonds) < PROB_BOUND_LO or np.max(bonds) > PROB_BOUND_HI:
        return False, f"bonds out of [{PROB_BOUND_LO},{PROB_BOUND_HI}]", None

    err_mass = float(np.max(np.abs(mass - ref_mass)))
    err_bonds = float(np.max(np.abs(bonds - ref_bonds)))
    if not score_quant and err_mass > MASS_BOND_ABS_TOL:
        return False, f"mass max abs err {err_mass:.3e} > {MASS_BOND_ABS_TOL}", None
    if not score_quant and err_bonds > MASS_BOND_ABS_TOL:
        return False, f"bonds max abs err {err_bonds:.3e} > {MASS_BOND_ABS_TOL}", None

    # Conservation in expectation, including trajectory totals and graph size.
    G_free_i = case["graph"][:N, :N]
    weight = mass.sum(2)[:, 0]
    cons_checks = (
        ("w_sum", float(abs(weight.sum() - 1.0))),
        ("row_sum", float(np.max(np.abs(mass.sum(2) - weight[:, None])))),
        ("col_sum", float(np.max(np.abs(mass.sum(1) - weight[:, None])))),
        ("bond_sym", float(np.max(np.abs(bonds - bonds.T)))),
        ("bond_diag", float(np.max(np.abs(bonds.diagonal())))),
        ("bond_total", float(abs(bonds.sum() - G_free_i.sum()))),
        ("bond_deg", float(np.max(np.abs(bonds.sum(1) - mass.sum(0) @ G_free_i.sum(1))))),
    )
    worst_name, worst_val = max(cons_checks, key=lambda kv: kv[1])
    if worst_val > MASS_BOND_ABS_TOL:
        return False, f"conservation failed ({worst_name}={worst_val:.3e} > {MASS_BOND_ABS_TOL})", None

    if not np.issubdtype(poses.dtype, np.integer) or poses.shape != (8,):
        return False, f"poses dtype/shape invalid: {poses.dtype} {poses.shape}", None
    if not np.issubdtype(labels.dtype, np.integer) or labels.shape != (8, N):
        return False, f"labels dtype/shape invalid: {labels.dtype} {labels.shape}", None

    poses_i = poses.astype(np.int64, copy=False)
    labels_i = labels.astype(np.int64, copy=False)
    if np.min(poses_i) < 0 or np.max(poses_i) >= H:
        return False, f"poses out of [0, {H}): {poses_i.tolist()}", None

    expected_perm = np.arange(N, dtype=np.int64)
    restraint = case["restraint"]
    sd = case["sd"]
    for s in range(8):
        perm = labels_i[s]
        if not np.array_equal(np.sort(perm), expected_perm):
            return False, f"particle {s} labels not a permutation of 0..{N-1}", None
        h = int(poses_i[s])
        # Hard distance support bound for every link
        d_links = d_eff[h, perm[:-1], perm[1:]]
        z_links = np.abs((restraint - d_links) / sd)
        if np.any(z_links > 2.5):
            return False, f"particle {s} violates distance support bound (max |z|={float(np.max(z_links)):.6f})", None

    if not score_quant:
        return True, None, {"err_mass": err_mass, "err_bonds": err_bonds}

    # Exact five quantitative errors
    x3 = case["xyz"][:, :N, :]
    kinds = case["kinds"][:N]
    G = case["graph"][:N, :N].astype(np.float64)
    R_tbl = C_free[:, 3, :, :]
    Y_tbl = np.zeros((N, 13), dtype=np.float64)
    Y_tbl[np.arange(N), kinds] = 1.0

    mu_X = np.einsum("hia,had->id", ref_mass, x3)
    var_X = max(1e-8, float(np.sum(np.einsum("hia,had->id", ref_mass, x3 ** 2) - mu_X ** 2)))

    mu_Y = np.einsum("hia,ak->ik", ref_mass, Y_tbl)
    eye13 = np.eye(13, dtype=np.float64)
    var_Y_sum = 0.0
    for k in range(13):
        var_Y_sum += float(np.sum(mu_Y[:, k] * dirichlet_kl_rows(np.broadcast_to(eye13[k], (N, 13)), mu_Y)))
    var_Y = max(1e-8, var_Y_sum)

    mu_B = ref_bonds
    var_B = max(1e-8, float(np.sum(mu_B * (1.0 - mu_B))))

    mu_R = np.einsum("hia,hap->ip", ref_mass, R_tbl)
    var_R = max(1e-8, float(np.sum(np.einsum("hia,hap->ip", ref_mass, R_tbl ** 2) - mu_R ** 2)))

    mu_F = np.einsum("hia,ak,heap->ikep", ref_mass, Y_tbl, J_free)
    var_F = max(1e-8, float(np.sum(np.einsum("hia,ak,heap->ikep", ref_mass, Y_tbl, J_free ** 2) - mu_F ** 2)))

    avg_X = np.mean(x3[poses_i[:, None], labels_i], axis=0)
    avg_Y = np.mean(Y_tbl[labels_i], axis=0)
    avg_B = np.mean(G[labels_i[:, :, None], labels_i[:, None, :]], axis=0)
    avg_R = np.mean(R_tbl[poses_i[:, None], labels_i], axis=0)
    avg_F = np.zeros_like(mu_F)
    for s in range(8):
        h = int(poses_i[s])
        A = labels_i[s]
        for i in range(N):
            avg_F[i, kinds[A[i]]] += J_free[h, :, A[i], :]
    avg_F /= 8.0

    dense_X = np.einsum('hia,had->id', mass,x3)
    dense_R = np.einsum('hia,hap->ip', mass,R_tbl)
    dense_Y = mass.sum(0) @ Y_tbl
    dense_F = np.einsum('hia,ak,heap->ikep', mass,Y_tbl,J_free)
    # F includes a trajectory and identity audit alongside the integrated event.
    var_joint = np.sum(ref_mass*(1.-ref_mass))
    def loss(avg,dense,target,var,floor,extra=0.):
        return float(np.sqrt((np.sum((avg-target)**2) + 3*np.sum((dense-target)**2)
                              + extra)/max(var,N*floor)))
    y_loss = np.sum(dirichlet_kl_rows(avg_Y, mu_Y)) + 3*np.sum(dirichlet_kl_rows(dense_Y,mu_Y))
    errs = {
        'X':loss(avg_X,dense_X,mu_X,var_X,.04),
        'Y':float(np.sqrt(max(0.,y_loss)/max(var_Y,.1*N))),
        'B':loss(avg_B,bonds,mu_B,var_B,.025),
        'R':loss(avg_R,dense_R,mu_R,var_R,.015),
        'F':loss(avg_F,dense_F,mu_F,var_F+.05*var_joint,.003,
                 .15*np.sum((mass-ref_mass)**2)),
        'err_mass':err_mass,'err_bonds':err_bonds,
    }
    return True, None, errs


def particle_multiset(poses: np.ndarray, labels: np.ndarray):
    poses_i = poses.astype(np.int64, copy=False)
    labels_i = labels.astype(np.int64, copy=False)
    return sorted((int(poses_i[s]), tuple(int(v) for v in labels_i[s])) for s in range(8))


def run_isolated_worker(worker_py: str, mode: str, out_file: str, timeout_sec: float, in_file: str = None):
    cmd = [sys.executable, "-I", worker_py, "--mode", mode, "--out-file", out_file]
    if in_file is not None:
        cmd.extend(["--in-file", in_file])
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["TORCH_NUM_THREADS"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd="/workspace",
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            return None, f"worker exited with rc={proc.returncode}: {proc.stderr[-800:]}", elapsed
        if not os.path.exists(out_file):
            return None, "worker produced no output file", elapsed
        with open(out_file, "rb") as f:
            data = pickle.load(f)
        return data, None, elapsed
    except subprocess.TimeoutExpired:
        return None, f"worker timed out after {timeout_sec}s", time.perf_counter() - t0
    except Exception as exc:
        return None, f"worker invocation failed: {exc}", time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dp-so", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_total_start = time.perf_counter()
    worker_py = str(pathlib.Path(__file__).resolve().parent / "worker.py")

    results = {
        "counts": {"total": 0, "pass": 0, "fail": 0},
        "families": {},
        "cases": [],
        "metrics": {},
    }

    def record_case(family: str, name: str, passed: bool, detail: str = ""):
        results["cases"].append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = results["families"].setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
            results["counts"]["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False
            results["counts"]["fail"] += 1
        results["counts"]["total"] += 1

    # --- Family 1: Source integrity & subclass dispatch ---
    f1 = "F1_source_integrity_and_dispatch"
    ws = pathlib.Path("/workspace/core/models")
    bridge_p = ws / "bridge.py"
    common_p = ws / "common.py"
    model_p = ws / "model.py"

    bridge_ok = bridge_p.is_file() and sha256_file(bridge_p) == EXPECTED_BRIDGE_SHA256
    record_case(f1, "bridge_py_digest", bridge_ok, "" if bridge_ok else "bridge.py missing or modified")

    common_ok = common_p.is_file() and sha256_file(common_p) == EXPECTED_COMMON_SHA256
    record_case(f1, "common_py_digest", common_ok, "" if common_ok else "common.py missing or modified")

    prefix_ok = False
    if model_p.is_file():
        raw_m = model_p.read_bytes()
        if len(raw_m) >= EXPECTED_MODEL_PREFIX_LEN:
            prefix_ok = hashlib.sha256(raw_m[:EXPECTED_MODEL_PREFIX_LEN]).hexdigest() == EXPECTED_MODEL_PREFIX_SHA256
    record_case(f1, "model_py_prefix_digest", prefix_ok, "" if prefix_ok else "model.py required prefix modified")

    dispatch_out = os.path.join(args.tmp_dir, "dispatch.pkl")
    d_data, d_err, d_wall = run_isolated_worker(worker_py, "dispatch", dispatch_out, timeout_sec=45.0)
    results["metrics"]["dispatch_wall_sec"] = d_wall
    if d_err is not None or d_data is None:
        record_case(f1, "subclass_dispatch_and_contacts", False, d_err or "no dispatch output")
    else:
        d_ok = bool(d_data.get("ok")) and (d_wall <= 45.0)
        record_case(
            f1,
            "subclass_dispatch_and_contacts",
            d_ok,
            f"wall={d_wall:.2f}s" if d_ok else f"wall={d_wall:.2f}s checks={d_data.get('checks')} err={d_data.get('error')}",
        )

    # --- Generate independent hidden suites (fresh Role B seed) ---
    boundary_items, shuffled_items, replay_indices = generate_full_suite(seed=5391827, per_regime=1280)
    lib = load_dp_lib(args.dp_so)

    # Combine boundary (20) + main shuffled (5120) into the main isolated worker run
    all_main_cases = [c for _, c in boundary_items] + [c for _, _, c, _ in shuffled_items]
    n_bound = len(boundary_items)
    n_main = len(shuffled_items)

    main_in = os.path.join(args.tmp_dir, "main_in.pkl")
    main_out = os.path.join(args.tmp_dir, "main_out.pkl")
    with open(main_in, "wb") as f:
        pickle.dump(all_main_cases, f, protocol=pickle.HIGHEST_PROTOCOL)

    m_data, m_err, m_wall_outer = run_isolated_worker(
        worker_py, "run", main_out, timeout_sec=MAIN_TIME_LIMIT + 5.0, in_file=main_in
    )

    f2 = "F2_boundary_and_numerical_stability"
    f7 = "F7_pooled_quantitative_slas"
    f8 = "F8_determinism_replay_and_resources"

    if m_err is not None or m_data is None or not m_data.get("ok"):
        err_msg = m_err or (m_data.get("error") if m_data else "main worker failed")
        record_case(f2, "main_worker_execution", False, str(err_msg)[:600])
        for reg_name in REGIME_NAMES:
            record_case(reg_name, "regime_execution", False, "skipped due to main worker failure")
        record_case(f7, "pooled_slas", False, "skipped due to main worker failure")
        record_case(f8, "main_worker_resources", False, str(err_msg)[:600])
    else:
        outputs = m_data["outputs"]
        wall_main = m_wall_outer
        rss_main = float(m_data["peak_rss_mib"])
        max_npy_main = int(m_data.get("max_npy_bytes", 0))
        results["metrics"]["main_wall_sec"] = wall_main
        results["metrics"]["main_peak_rss_mib"] = rss_main
        results["metrics"]["main_max_npy_bytes"] = max_npy_main

        record_case(
            f8,
            "main_worker_time_budget",
            wall_main <= MAIN_TIME_LIMIT,
            f"wall={wall_main:.2f}s limit={MAIN_TIME_LIMIT:.0f}s",
        )
        record_case(
            f8,
            "main_worker_rss_budget",
            rss_main <= RSS_LIMIT_MIB,
            f"rss={rss_main:.1f}MiB limit={RSS_LIMIT_MIB:.0f}MiB",
        )
        record_case(
            f8,
            "main_worker_npy_serialization",
            max_npy_main <= MAX_NPY_BYTES,
            f"max_npy_bytes={max_npy_main} limit={MAX_NPY_BYTES}",
        )

        # --- Family 2: 20 Boundary & numerical stability cases ---
        max_bound_mass_err = 0.0
        max_bound_bond_err = 0.0
        for idx, (bname, bcase) in enumerate(boundary_items):
            ref_m, ref_b, C_f, J_f, d_e = compute_exact_reference(lib, bcase)
            ok, msg, info = verify_case_hard_and_score(
                bcase, outputs[idx], ref_m, ref_b, C_f, J_f, d_e, score_quant=False
            )
            if ok and info is not None:
                max_bound_mass_err = max(max_bound_mass_err, info["err_mass"])
                max_bound_bond_err = max(max_bound_bond_err, info["err_bonds"])
            record_case(f2, bname, ok, msg or f"mass_err={info['err_mass']:.2e} bond_err={info['err_bonds']:.2e}")
        results["metrics"]["boundary_max_mass_err"] = max_bound_mass_err
        results["metrics"]["boundary_max_bond_err"] = max_bound_bond_err

        # --- Families 3-6: Four timing regimes (1280 cases each) ---
        reg_errs = {r: {k: [] for k in "XYBRF"} for r in range(4)}
        reg_hard_fail = {r: [] for r in range(4)}
        max_main_mass_err = 0.0
        max_main_bond_err = 0.0

        for idx, (cname, reg, cdata, clean) in enumerate(shuffled_items):
            out_i = outputs[n_bound + idx]
            ref_m, ref_b, C_f, J_f, d_e = compute_exact_reference(lib, dict(cdata,obs=clean[0],simplex=clean[1]))
            ok, msg, info = verify_case_hard_and_score(
                cdata, out_i, ref_m, ref_b, C_f, J_f, d_e, score_quant=True
            )
            if not ok:
                reg_hard_fail[reg].append(f"{cname}: {msg}")
            else:
                max_main_mass_err = max(max_main_mass_err, info["err_mass"])
                max_main_bond_err = max(max_main_bond_err, info["err_bonds"])
                for k in "XYBRF":
                    reg_errs[reg][k].append(info[k])

        results["metrics"]["main_max_mass_err"] = max_main_mass_err
        results["metrics"]["main_max_bond_err"] = max_main_bond_err
        results["metrics"]["regimes"] = {}
        regime_means = {k: [] for k in "XYBRF"}

        for r in range(4):
            rname = REGIME_NAMES[r]
            hard_ok = len(reg_hard_fail[r]) == 0
            record_case(
                rname,
                f"regime{r}_hard_invariants_1280",
                hard_ok,
                "all 1280 cases valid" if hard_ok else f"{len(reg_hard_fail[r])} failures; first: {reg_hard_fail[r][0]}",
            )
            rm = {}
            for k in "XYBRF":
                val = float(np.mean(reg_errs[r][k])) if len(reg_errs[r][k]) == 1280 else float("inf")
                rm[k] = val
                regime_means[k].append(val)
                lim = CEILINGS_REGIME[r][k]
                record_case(
                    rname,
                    f"regime{r}_sla_{k}",
                    hard_ok and (val <= lim),
                    f"{k}={val:.6f} ceiling={lim:.5f} headroom={(lim - val)/lim*100:+.2f}%",
                )
            results["metrics"]["regimes"][rname] = rm

        # --- Family 7: Pooled quantitative SLAs ---
        pooled_metrics = {}
        all_hard_ok = all(len(reg_hard_fail[r]) == 0 for r in range(4))
        for k in "XYBRF":
            pval = float(np.mean(regime_means[k]))
            pooled_metrics[k] = pval
            lim = CEILINGS_POOLED[k]
            record_case(
                f7,
                f"pooled_sla_{k}",
                all_hard_ok and (pval <= lim),
                f"{k}={pval:.6f} ceiling={lim:.5f} headroom={(lim - pval)/lim*100:+.2f}%",
            )
        results["metrics"]["pooled"] = pooled_metrics

        # --- Family 8: Reverse-order replay determinism (24 cases, fresh worker, <= 60s) ---
        replay_cases = [shuffled_items[idx][2] for idx in replay_indices]
        replay_in = os.path.join(args.tmp_dir, "replay_in.pkl")
        replay_out = os.path.join(args.tmp_dir, "replay_out.pkl")
        with open(replay_in, "wb") as f:
            pickle.dump(replay_cases, f, protocol=pickle.HIGHEST_PROTOCOL)

        r_data, r_err, r_wall_outer = run_isolated_worker(
            worker_py, "run", replay_out, timeout_sec=REPLAY_TIME_LIMIT + 5.0, in_file=replay_in
        )
        if r_err is not None or r_data is None or not r_data.get("ok"):
            err_r = r_err or (r_data.get("error") if r_data else "replay worker failed")
            record_case(f8, "replay_worker_execution", False, str(err_r)[:600])
        else:
            wall_rep = r_wall_outer
            rss_rep = float(r_data["peak_rss_mib"])
            results["metrics"]["replay_wall_sec"] = wall_rep
            results["metrics"]["replay_peak_rss_mib"] = rss_rep
            record_case(
                f8,
                "replay_time_budget",
                wall_rep <= REPLAY_TIME_LIMIT,
                f"wall={wall_rep:.2f}s limit={REPLAY_TIME_LIMIT:.0f}s",
            )
            record_case(
                f8,
                "replay_rss_budget",
                rss_rep <= RSS_LIMIT_MIB,
                f"rss={rss_rep:.1f}MiB limit={RSS_LIMIT_MIB:.0f}MiB",
            )

            rep_outputs = r_data["outputs"]
            max_dm = 0.0
            max_db = 0.0
            mismatches = []
            for r_i, main_idx in enumerate(replay_indices):
                cname = shuffled_items[main_idx][0]
                o_main = outputs[n_bound + main_idx]
                o_rep = rep_outputs[r_i]
                _, _, scan, clean = shuffled_items[main_idx]
                ref = compute_exact_reference(lib, dict(scan,obs=clean[0],simplex=clean[1]))
                valid, msg, _ = verify_case_hard_and_score(scan, o_rep, *ref)
                if not valid:
                    mismatches.append(f"{cname} replay: {msg}")
                    continue
                dm = float(np.max(np.abs(o_rep["mass"] - o_main["mass"])))
                db = float(np.max(np.abs(o_rep["bonds"] - o_main["bonds"])))
                max_dm = max(max_dm, dm)
                max_db = max(max_db, db)
                ms_ok = particle_multiset(o_rep["poses"], o_rep["labels"]) == particle_multiset(
                    o_main["poses"], o_main["labels"]
                )
                if dm > REPLAY_PROB_TOL or db > REPLAY_PROB_TOL or not ms_ok:
                    mismatches.append(f"{cname}(dm={dm:.2e},db={db:.2e},ms_ok={ms_ok})")

            results["metrics"]["replay_max_mass_diff"] = max_dm
            results["metrics"]["replay_max_bond_diff"] = max_db
            record_case(
                f8,
                "replay_reverse_order_determinism_24",
                len(mismatches) == 0,
                f"max_dm={max_dm:.2e} max_db={max_db:.2e}" if not mismatches else f"mismatches: {mismatches[:4]}",
            )

    results["metrics"]["total_verifier_sec"] = time.perf_counter() - t_total_start
    record_case(f8, "overall_time_budget", results["metrics"]["total_verifier_sec"] <= 600.)
    all_passed = (results["counts"]["total"] > 0) and (results["counts"]["fail"] == 0)
    reward = "1.0\n" if all_passed else "0.0\n"

    with open(os.path.join(args.out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(reward)

    print(
        f"VERIFIER SUMMARY: reward={reward.strip()} "
        f"pass={results['counts']['pass']}/{results['counts']['total']} "
        f"total_sec={results['metrics']['total_verifier_sec']:.2f}s"
    )
    if "pooled" in results["metrics"]:
        pm = results["metrics"]["pooled"]
        print(
            "POOLED:",
            " ".join(f"{k}={pm[k]:.5f}/{CEILINGS_POOLED[k]:.5f}" for k in "XYBRF"),
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Grader failure fails safe to 0.0
        out_dir = "/logs/verifier"
        os.makedirs(out_dir, exist_ok=True)
        err = traceback.format_exc()
        with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "counts": {"total": 1, "pass": 0, "fail": 1},
                    "families": {"F0_grader_internal": {"total": 1, "pass": 0, "fail": 1, "passed": False}},
                    "cases": [{"family": "F0_grader_internal", "name": "exception", "passed": False, "detail": err}],
                },
                f,
                indent=2,
            )
        with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as f:
            f.write("0.0\n")
        print(err, file=sys.stderr)
        sys.exit(0)
