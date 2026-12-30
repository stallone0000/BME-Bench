"""
Role B Independent Blind Grader for bme-187-naturemethod-inferring-cancer-type.
Strictly verifies all functional, integrity, anti-bypass, recurrence, calibration,
capacity, marginal, posterior, forecast, pooled, regime, determinism, memory,
timing, and serialization requirements from CONTRACT.md.
"""
import ctypes
import gzip
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import threading
import time
import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = "/workspace"
LOGS_DIR = "/logs/verifier"

# Exact starter file SHA-256 digests from public environment/
PIPELINE_SHA256 = "a863dfd2a5de69a8191e58ba52c96e06b91b4b23d48bba03162a4e710fef9a23"
VU_PREFIX_LEN = 12345
VU_PREFIX_SHA256 = "041a846c2432d56759b7cfde322d5746c9ec64be61c4eba4bf4f93b77a9ffc50"
VO_PREFIX_LEN = 1048
VO_PREFIX_SHA256 = "601062f6da79dffa86ce115eee912d76606bd5a1b81a2a232f273c7078f38bfc"

# Contract SLA thresholds (unrounded, inclusive <=)
POOLED_NAMES = ["origin", "seeder", "route", "carrier", "panel_linkage", "forecast"]
POOLED_MAX = np.array([0.218, 0.146, 0.265, 0.178, 0.485, 0.532], dtype=np.float64)
REGIME_B = np.array([0.218, 0.146, 0.298, 0.178, 0.485, 0.532], dtype=np.float64)
REGIME_A = {
    1: 1.18,
    2: 1.14,
    3: 1.22,
    4: 1.21,
    5: 1.03,
    6: 1.19,
}
REGIME_LABELS = {
    1: "regime_1_organ_preference",
    2: "regime_2_ancestral_return",
    3: "regime_3_multifurcation",
    4: "regime_4_parallel_spread",
    5: "regime_5_scale_and_threshold",
    6: "regime_6_calibration_contrast",
}

MAIN_TIMEOUT_SEC = 480.0
REPEAT_TIMEOUT_SEC = 60.0
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB = 3,145,728 KiB
MAX_JSON_BYTES = 4 * 1024 * 1024  # 4 MiB = 4,194,304 bytes

# Universal 63 x 32 adaptive serial readout likelihood matrix
PREFIXES = []
PREFIX_TO_IDX = {}
for _t in range(6):
    for _bits in range(1 << _t):
        _y = tuple((_bits >> (_t - 1 - _j)) & 1 for _j in range(_t))
        PREFIX_TO_IDX[_y] = len(PREFIXES)
        PREFIXES.append(_y)

PREFIX_W_63 = np.array([2.0 ** (-len(y)) for y in PREFIXES], dtype=np.float64)
FORECAST_W_28 = np.array([2.0 ** (-t) for t in range(2, 5) for _ in range(1 << t)], dtype=np.float64)
FC_Z1_IDX = np.array(
    [PREFIX_TO_IDX[tuple((b >> (t - 1 - j)) & 1 for j in range(t)) + (1,)]
     for t in range(2, 5) for b in range(1 << t)],
    dtype=np.int64,
)
FC_Z0_IDX = np.array(
    [PREFIX_TO_IDX[tuple((b >> (t - 1 - j)) & 1 for j in range(t)) + (0,)]
     for t in range(2, 5) for b in range(1 << t)],
    dtype=np.int64,
)

def build_likelihood_matrix():
    R_TAB = ((0.025, 0.10), (0.97, 0.58))
    L = np.zeros((63, 32), dtype=np.float64)
    for s in range(32):
        bits = ((s >> 4) & 1, (s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1)
        def rec(y, wI, wD, f):
            L[PREFIX_TO_IDX[y], s] = wI + wD
            t = len(y)
            if t == 5:
                return
            if t == 0:
                pos = 0
            elif t == 1:
                pos = 3 if y[0] == 0 else 4
            elif t == 2:
                pos = 1 if y[1] == 0 else 2
            elif t == 3:
                pos = 4 if y[0] == 0 else 3
            else:
                pos = 2 if y[1] == 0 else 1
            x = bits[pos]
            p1_I = f * R_TAB[x][0]
            p1_D = f * R_TAB[x][1]
            for obs in (0, 1):
                eI = p1_I if obs == 1 else (1.0 - p1_I)
                eD = p1_D if obs == 1 else (1.0 - p1_D)
                wI_p = wI * eI
                wD_p = wD * eD
                deg = 0.16 if obs == 1 else 0.025
                wI_n = wI_p * (1.0 - deg)
                wD_n = wD_p + wI_p * deg
                f_n = f * (0.80 if obs == 1 else 0.98) * (0.94 if x == 1 else 1.0)
                rec(y + (obs,), wI_n, wD_n, f_n)
        rec((), 0.72, 0.28, 1.0)
    return L

LIK_MAT = build_likelihood_matrix()

def compile_enum_lib(tmpdir):
    c_path = os.path.join(TESTS_DIR, "pareto_enum.c")
    so_path = os.path.join(tmpdir, "pareto_enum.so")
    subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC", c_path, "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.enumerate_pareto_histories.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.enumerate_pareto_histories.restype = ctypes.c_int
    return lib

def extract_witnesses(a):
    U = np.asarray(a["U"], dtype=np.float64)
    K = U.shape[0]
    N = U.shape[1] - 1
    wits = []
    for i in range(N):
        for k in range(K):
            if U[k, i + 1] > 0.05:
                wits.append((i, k))
    return wits

def exact_scores_batch(parent, snv, wits, O, z_clones):
    parent = np.asarray(parent, dtype=np.int64)
    snv = np.asarray(snv, dtype=np.float64)
    O = np.asarray(O, dtype=np.float64)
    N = len(parent)
    K = len(O)
    W = len(wits)
    D = N + W
    B = z_clones.shape[0]

    z_full = np.empty((B, D), dtype=np.int64)
    z_full[:, :N] = z_clones
    for wi, (_, kw) in enumerate(wits):
        z_full[:, N + wi] = kw

    edges_u = np.empty(D - 1, dtype=np.int64)
    edges_v = np.arange(1, D, dtype=np.int64)
    edges_u[:N - 1] = parent[1:]
    for wi, (ci, _) in enumerate(wits):
        edges_u[N - 1 + wi] = ci

    branch_len = np.zeros(D - 1, dtype=np.float64)
    branch_len[:N - 1] = snv[1:] / np.sum(snv)
    neg_log_g = -np.log(0.01 + branch_len)
    neg_log_o = -np.log(0.01 + O)

    zu = z_full[:, edges_u]
    zv = z_full[:, edges_v]
    is_mig = (zu != zv)
    m = np.sum(is_mig, axis=1).astype(np.int64)

    sub_mask = np.zeros((B, D), dtype=np.uint64)
    all_routes = np.zeros(B, dtype=np.uint64)
    seeder_mask = np.zeros(B, dtype=np.uint64)
    rec = np.zeros(B, dtype=np.int64)
    one = np.uint64(1)

    for idx in range(D - 2, -1, -1):
        u = edges_u[idx]
        v = edges_v[idx]
        mig = is_mig[:, idx]
        if np.any(mig):
            r = (zu[:, idx] * K + zv[:, idx]).astype(np.uint64)
            bit = np.where(mig, one << r, np.uint64(0))
            rec += ((sub_mask[:, v] & bit) != 0).astype(np.int64)
            sub_mask[:, u] |= sub_mask[:, v] | bit
            all_routes |= bit
            seeder_mask |= np.where(mig, one << zu[:, idx].astype(np.uint64), np.uint64(0))
        else:
            sub_mask[:, u] |= sub_mask[:, v]

    def popcnt_arr(arr):
        out = np.zeros(arr.shape, dtype=np.int64)
        tmp = arr.copy()
        while np.any(tmp):
            out += (tmp & np.uint64(1)).astype(np.int64)
            tmp >>= np.uint64(1)
        return out

    c = popcnt_arr(all_routes) + rec
    s = popcnt_arr(seeder_mask)
    g = np.sum(is_mig * neg_log_g[None, :], axis=1) / m
    is_prim = is_mig & (zu == 0)
    o = np.sum(is_prim * neg_log_o[zv], axis=1) / np.sum(is_prim, axis=1)
    return m, c, s, g, o, rec

def compute_seeding_indicators(parent, wits, z_clones):
    parent = np.asarray(parent, dtype=np.int64)
    N = len(parent)
    B = z_clones.shape[0]
    S = np.zeros((B, N), dtype=np.int8)
    for v in range(1, N):
        u = parent[v]
        S[:, u] |= (z_clones[:, u] != z_clones[:, v]).astype(np.int8)
    for ci, kw in wits:
        S[:, ci] |= (z_clones[:, ci] != kw).astype(np.int8)
    return S

def compute_patient_arrays(parent, wits, N, K, z_batch, seed_markers, orig_markers):
    parent = np.asarray(parent, dtype=np.int64)
    B = z_batch.shape[0]
    S = compute_seeding_indicators(parent, wits, z_batch)

    origin = np.zeros((B, N, K), dtype=np.float64)
    origin[np.arange(B)[:, None], np.arange(N)[None, :], z_batch] = 1.0
    seeder = S.astype(np.float64)
    route = np.zeros((B, K, K), dtype=np.float64)
    carrier = np.zeros((B, N, K), dtype=np.float64)

    for v in range(1, N):
        u = parent[v]
        zu = z_batch[:, u]
        zv = z_batch[:, v]
        mig = zu != zv
        if np.any(mig):
            bidx = np.where(mig)[0]
            np.add.at(route, (bidx, zu[bidx], zv[bidx]), 1.0)
            np.add.at(carrier, (bidx, np.full(len(bidx), u), zv[bidx]), 1.0)
    for ci, kw in wits:
        zu = z_batch[:, ci]
        mig = zu != kw
        if np.any(mig):
            bidx = np.where(mig)[0]
            np.add.at(route, (bidx, zu[bidx], np.full(len(bidx), kw)), 1.0)
            np.add.at(carrier, (bidx, np.full(len(bidx), ci), np.full(len(bidx), kw)), 1.0)

    a0, b0, g0 = seed_markers
    (d_i, d_k), (e_i, e_k) = orig_markers
    jsig = (
        (S[:, a0].astype(np.int64) << 4)
        | (S[:, b0].astype(np.int64) << 3)
        | (S[:, g0].astype(np.int64) << 2)
        | ((z_batch[:, d_i] == d_k).astype(np.int64) << 1)
        | (z_batch[:, e_i] == e_k).astype(np.int64)
    )
    linkage = np.zeros((B, 32), dtype=np.float64)
    linkage[np.arange(B), jsig] = 1.0
    return {
        "origin": origin.reshape(B, N * K),
        "seeder": seeder,
        "route": route.reshape(B, K * K),
        "carrier": carrier.reshape(B, N * K),
        "linkage": linkage,
        "joint_sig": jsig,
    }

def compute_posteriors_and_forecasts(weights, arrays):
    jsig = arrays["joint_sig"]
    mass_s = np.bincount(jsig, weights=weights, minlength=32).astype(np.float64)
    Z = LIK_MAT @ mass_s
    post = {}
    for key in ("origin", "seeder", "route", "carrier", "linkage"):
        F = arrays[key]
        sum_by_s = np.zeros((32, F.shape[1]), dtype=np.float64)
        np.add.at(sum_by_s, jsig, F * weights[:, None])
        post[key] = (LIK_MAT @ sum_by_s) / Z[:, None]
    fc = np.log(Z[FC_Z1_IDX] / Z[FC_Z0_IDX])
    return post, fc, mass_s

def compute_Q_posteriors(lib, a, theta, meta):
    parent = np.asarray(a["parent"], dtype=np.int32)
    N = len(parent)
    K = len(a["O"])
    wits = extract_witnesses(a)
    wit_counts = np.zeros((N, K), dtype=np.int32)
    for ci, kw in wits:
        wit_counts[ci, kw] += 1
    max_sol = 60000
    out_z = np.empty((max_sol, N), dtype=np.uint8)
    out_m = np.empty(max_sol, dtype=np.int32)
    out_c = np.empty(max_sol, dtype=np.int32)
    out_s = np.empty(max_sol, dtype=np.int32)
    cnt = lib.enumerate_pareto_histories(
        N, K,
        parent.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        wit_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        max_sol, ctypes.c_uint64(5_000_000),
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    assert cnt == meta["H_size"], f"Verifier self-check H_size mismatch: {cnt} != {meta['H_size']}"
    z = out_z[:cnt].astype(np.int64)
    m, c, s, g, o, _ = exact_scores_batch(a["parent"], a["snv"], wits, a["O"], z)
    X = np.stack([m, c, s], axis=1).astype(np.float64)
    cost = 3.0 * (X @ theta) + 2.0 * g + o
    lq = -cost
    lq -= np.max(lq)
    Q = np.exp(lq)
    Q /= np.sum(Q)
    arrays = compute_patient_arrays(a["parent"], wits, N, K, z, meta["seed_markers"], meta["orig_markers"])
    post_Q, fc_Q, _ = compute_posteriors_and_forecasts(Q, arrays)
    # Self-consistency check against stored fc_Q
    assert np.max(np.abs(fc_Q - np.asarray(meta["fc_Q"], dtype=np.float64))) < 1e-10
    return post_Q, fc_Q

def snapshot_workspace():
    snap = {}
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in files:
            if fn.endswith(".pyc"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, WORKSPACE)
            try:
                st = os.stat(full)
                with open(full, "rb") as f:
                    h = hashlib.sha256(f.read()).hexdigest()
                snap[rel] = (st.st_size, h)
            except OSError:
                pass
    return snap

def get_tree_max_vmhwm_kib(root_pid):
    """Return max VmHWM (KiB) across root_pid and all its descendant processes."""
    max_kib = 0
    stack = [root_pid]
    seen = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            with open(f"/proc/{pid}/status", "r") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        val = int(line.split()[1])
                        if val > max_kib:
                            max_kib = val
                        break
        except OSError:
            pass
        try:
            task_dir = f"/proc/{pid}/task"
            for tid in os.listdir(task_dir):
                try:
                    with open(f"{task_dir}/{tid}/children", "r") as cf:
                        for tok in cf.read().split():
                            stack.append(int(tok))
                except OSError:
                    pass
        except OSError:
            pass
    return max_kib

def run_worker_subprocess(mode, inputs_path, out_path, timeout_sec, repeat_idx=0):
    cmd = [
        sys.executable,
        os.path.join(TESTS_DIR, "worker.py"),
        "--mode", mode,
        "--inputs", inputs_path,
        "--out", out_path,
        "--repeat-cohort-idx", str(repeat_idx),
    ]
    env = os.environ.copy()
    env.update({
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    peak_kib = [0]
    stop_ev = threading.Event()

    def monitor():
        while not stop_ev.is_set():
            v = get_tree_max_vmhwm_kib(proc.pid)
            if v > peak_kib[0]:
                peak_kib[0] = v
            stop_ev.wait(0.05)

    mon = threading.Thread(target=monitor, daemon=True)
    mon.start()
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        stdout, stderr = proc.communicate()
    finally:
        stop_ev.set()
        mon.join(timeout=1.0)
    elapsed = time.monotonic() - t0

    data = None
    if not timed_out and os.path.exists(out_path):
        try:
            with open(out_path, "rb") as f:
                data = pickle.load(f)
        except Exception as exc:
            data = {"ok": False, "error": f"pickle load failed: {exc}"}
    if data is not None:
        peak_kib[0] = max(
            peak_kib[0],
            int(data.get("ru_maxrss_self_kib", 0)),
            int(data.get("ru_maxrss_children_kib", 0)),
        )
    return {
        "timed_out": timed_out,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "peak_rss_kib": peak_kib[0],
        "stdout": stdout.decode("utf-8", errors="replace")[:2000],
        "stderr": stderr.decode("utf-8", errors="replace")[:2000],
        "data": data,
    }

def is_native_num(x):
    return type(x) in (int, float)

def is_native_int(x):
    return type(x) is int

def is_seq(x):
    return isinstance(x, (list, tuple))

def validate_cohort_result(patients, truth, raw_eval, lib=None, compute_errors=False):
    """
    Validate one cohort's pipeline.evaluate output against CONTRACT.md.
    Returns dict with ok, issues, max_theta_err, max_marg_err, max_score_err, patient_errors (optional).
    """
    issues = []
    P = len(patients)
    if not is_seq(raw_eval) or len(raw_eval) != 2:
        return {"ok": False, "issues": ["evaluate did not return 2-tuple (theta, result)"]}
    theta, result = raw_eval

    # Validate theta
    if not is_seq(theta) or len(theta) != 3:
        issues.append("theta must be a list or tuple of length 3")
        theta_arr = None
    else:
        if not all(is_native_num(x) and math.isfinite(x) for x in theta):
            issues.append("theta elements must be finite native Python int/float (no bool/numpy/torch)")
            theta_arr = None
        else:
            theta_arr = np.array([float(x) for x in theta], dtype=np.float64)
            if np.any(theta_arr < 0.0):
                issues.append(f"theta has negative entry: {theta}")
            if abs(float(np.sum(theta_arr)) - 1.0) > 1e-7:
                issues.append(f"theta sum != 1 within 1e-7: {float(np.sum(theta_arr))}")

    theta_ref = np.asarray(truth["theta"], dtype=np.float64)
    max_theta_err = float("inf")
    if theta_arr is not None:
        max_theta_err = float(np.max(np.abs(theta_arr - theta_ref)))
        if max_theta_err > 1e-4:
            issues.append(f"theta error {max_theta_err:.6g} > 1e-4 (got {theta_arr.tolist()}, ref {theta_ref.tolist()})")

    if not is_seq(result) or len(result) != P:
        issues.append(f"panels length {len(result) if is_seq(result) else 'invalid'} != {P}")
        return {"ok": False, "issues": issues, "max_theta_err": max_theta_err}

    total_pairs = 0
    max_marg_err = 0.0
    max_score_err = 0.0
    patient_errors = []

    for p_idx, (a, p_truth, entry) in enumerate(zip(patients, truth["patients"], result)):
        N = p_truth["N"]
        K = p_truth["K"]
        if not is_seq(entry) or len(entry) != 2:
            issues.append(f"p{p_idx}: malformed driver entry")
            continue
        rows, metrics = entry
        if not is_seq(rows) or not (1 <= len(rows) <= 20):
            issues.append(f"p{p_idx}: panel length must be in 1..20, got {len(rows) if is_seq(rows) else 'invalid'}")
            continue
        total_pairs += len(rows)
        if not is_seq(metrics) or len(metrics) != len(rows):
            issues.append(f"p{p_idx}: metrics length mismatch")
            continue

        seen_labels = set()
        z_list = []
        w_list = []
        panel_ok = True
        for r_idx, pair in enumerate(rows):
            if not is_seq(pair) or len(pair) != 2:
                issues.append(f"p{p_idx} r{r_idx}: item not (labels, weight)")
                panel_ok = False
                break
            labs, w = pair
            if not is_seq(labs) or len(labs) != N:
                issues.append(f"p{p_idx} r{r_idx}: labels length != {N}")
                panel_ok = False
                break
            if not all(is_native_int(v) and 0 <= v < K for v in labs):
                issues.append(f"p{p_idx} r{r_idx}: labels must be native Python ints in 0..{K-1} (no bool)")
                panel_ok = False
                break
            if labs[0] != 0:
                issues.append(f"p{p_idx} r{r_idx}: root origin != 0")
                panel_ok = False
                break
            t_labs = tuple(labs)
            if t_labs in seen_labels:
                issues.append(f"p{p_idx} r{r_idx}: duplicate labeling in panel")
                panel_ok = False
                break
            seen_labels.add(t_labs)
            if not is_native_num(w) or not math.isfinite(w) or float(w) <= 0.0:
                issues.append(f"p{p_idx} r{r_idx}: weight must be finite strictly positive native int/float")
                panel_ok = False
                break
            z_list.append(labs)
            w_list.append(float(w))

        if not panel_ok:
            continue

        w_arr = np.asarray(w_list, dtype=np.float64)
        if abs(float(np.sum(w_arr)) - 1.0) > 1e-7:
            issues.append(f"p{p_idx}: weights sum {float(np.sum(w_arr)):.9f} != 1 within 1e-7")
            continue

        z_arr = np.asarray(z_list, dtype=np.int64)
        wits = extract_witnesses(a)
        m, c, s, g, o, _ = exact_scores_batch(a["parent"], a["snv"], wits, a["O"], z_arr)

        # Eligibility check: every (m, c, s) must be in patient's exact Pareto front!
        pf_set = {tuple(x) for x in p_truth["pareto_mcs"]}
        for r_idx in range(len(rows)):
            triple = (int(m[r_idx]), int(c[r_idx]), int(s[r_idx]))
            if triple not in pf_set:
                issues.append(f"p{p_idx} r{r_idx}: ineligible (dominated) history (m,c,s)={triple}")
                panel_ok = False
                break
        if not panel_ok:
            continue

        # Driver score certificate check within 1e-7
        exact_mat = np.stack([m, c, s, g, o], axis=1).astype(np.float64)
        try:
            got_mat = np.asarray(metrics, dtype=np.float64)
            if got_mat.shape != exact_mat.shape or not np.all(np.isfinite(got_mat)):
                issues.append(f"p{p_idx}: non-finite or bad-shape driver metrics")
                continue
            sc_err = float(np.max(np.abs(got_mat - exact_mat)))
            if sc_err > max_score_err:
                max_score_err = sc_err
            if sc_err > 1e-7:
                issues.append(f"p{p_idx}: driver score mismatch {sc_err:.3e} > 1e-7")
                continue
        except Exception as exc:
            issues.append(f"p{p_idx}: metrics check error: {exc}")
            continue

        # Marker signature marginal checks (8 seeding + 4 origin within 1e-5)
        arrays_B = compute_patient_arrays(
            a["parent"], wits, N, K, z_arr, p_truth["seed_markers"], p_truth["orig_markers"]
        )
        post_B, fc_B, mass_B = compute_posteriors_and_forecasts(w_arr, arrays_B)
        row_B = mass_B.reshape(8, 4).sum(axis=1)
        col_B = mass_B.reshape(8, 4).sum(axis=0)
        row_Q = np.asarray(p_truth["row_Q"], dtype=np.float64)
        col_Q = np.asarray(p_truth["col_Q"], dtype=np.float64)
        m_err = max(float(np.max(np.abs(row_B - row_Q))), float(np.max(np.abs(col_B - col_Q))))
        if m_err > max_marg_err:
            max_marg_err = m_err
        if m_err > 1e-5:
            issues.append(f"p{p_idx}: marker marginal err {m_err:.3e} > 1e-5")
            continue

        if compute_errors:
            post_Q, fc_Q = compute_Q_posteriors(lib, a, theta_ref, p_truth)
            divs = {"origin": N, "seeder": N, "route": K, "carrier": N, "linkage": 1}
            errs = []
            for key in ("origin", "seeder", "route", "carrier", "linkage"):
                diff2 = np.sum((post_B[key] - post_Q[key]) ** 2, axis=1)
                errs.append(math.sqrt(float(np.dot(PREFIX_W_63, diff2)) / (6.0 * divs[key])))
            fc_err = math.sqrt(float(np.dot(FORECAST_W_28, (fc_B - fc_Q) ** 2)) / 3.0)
            errs.append(fc_err)
            patient_errors.append(errs)

    if total_pairs > 12 * P:
        issues.append(f"cohort total pairs {total_pairs} > 12*P ({12 * P})")

    return {
        "ok": len(issues) == 0,
        "issues": issues[:10],
        "total_issues": len(issues),
        "total_pairs": total_pairs,
        "max_theta_err": max_theta_err,
        "max_marg_err": max_marg_err,
        "max_score_err": max_score_err,
        "patient_errors": patient_errors,
    }

def main():
    tmpdir = sys.argv[1]
    os.makedirs(LOGS_DIR, exist_ok=True)

    cases = []
    families = {}
    telemetry = {}

    def record(family, name, passed, detail=""):
        cases.append({
            "family": family,
            "name": name,
            "status": "pass" if passed else "fail",
            "detail": detail,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ---------------- FAMILY 1: integrity_and_anti_bypass ----------------
    def check_file_hashes():
        p_path = os.path.join(WORKSPACE, "pipeline.py")
        vu_path = os.path.join(WORKSPACE, "vertex_labeling_util.py")
        vo_path = os.path.join(WORKSPACE, "v_optimizer.py")

        p_ok = os.path.exists(p_path) and hashlib.sha256(open(p_path, "rb").read()).hexdigest() == PIPELINE_SHA256
        record("integrity_and_anti_bypass", "pipeline_py_unchanged", p_ok,
               "exact sha256 match" if p_ok else "pipeline.py missing or modified")

        vu_bytes = open(vu_path, "rb").read() if os.path.exists(vu_path) else b""
        vu_ok = len(vu_bytes) >= VU_PREFIX_LEN and hashlib.sha256(vu_bytes[:VU_PREFIX_LEN]).hexdigest() == VU_PREFIX_SHA256
        record("integrity_and_anti_bypass", "vertex_labeling_util_prefix_unchanged", vu_ok,
               "exact prefix match" if vu_ok else "vertex_labeling_util.py prefix modified")

        vo_bytes = open(vo_path, "rb").read() if os.path.exists(vo_path) else b""
        vo_ok = len(vo_bytes) >= VO_PREFIX_LEN and hashlib.sha256(vo_bytes[:VO_PREFIX_LEN]).hexdigest() == VO_PREFIX_SHA256
        record("integrity_and_anti_bypass", "v_optimizer_prefix_unchanged", vo_ok,
               "exact prefix match" if vo_ok else "v_optimizer.py prefix modified")

        return p_ok and vu_ok and vo_ok

    hashes_ok = check_file_hashes()
    ws_before = snapshot_workspace()

    inputs_path = os.path.join(TESTS_DIR, "hidden_inputs.json.gz")
    truth_path = os.path.join(TESTS_DIR, "truth_meta.json.gz")
    with gzip.open(inputs_path, "rb") as f:
        inputs_data = json.loads(f.read().decode("utf-8"))
    with gzip.open(truth_path, "rb") as f:
        truth_data = json.loads(f.read().decode("utf-8"))

    # Run isolated worker (main run, 480s timeout)
    main_out_path = os.path.join(tmpdir, "main_out.pkl")
    main_run = run_worker_subprocess("main", inputs_path, main_out_path, MAIN_TIMEOUT_SEC)
    ws_after = snapshot_workspace()

    ws_clean = (ws_before == ws_after)
    record("integrity_and_anti_bypass", "no_workspace_mutation_or_answer_cache", ws_clean,
           "workspace unchanged" if ws_clean else f"workspace mutated: added={set(ws_after)-set(ws_before)} mod={[k for k in ws_before if ws_after.get(k)!=ws_before[k]]}")

    telemetry["main_elapsed_sec"] = round(main_run["elapsed_sec"], 3)
    telemetry["main_peak_rss_mib"] = round(main_run["peak_rss_kib"] / 1024.0, 2)
    telemetry["main_timed_out"] = main_run["timed_out"]
    telemetry["main_returncode"] = main_run["returncode"]

    wdata = main_run["data"]
    worker_ok = (not main_run["timed_out"]) and (main_run["returncode"] == 0) and (wdata is not None) and bool(wdata.get("ok"))

    if not worker_ok:
        err_msg = "timeout" if main_run["timed_out"] else (
            wdata.get("error") if isinstance(wdata, dict) and wdata.get("error") else f"rc={main_run['returncode']} stderr={main_run['stderr'][:400]}"
        )
        record("integrity_and_anti_bypass", "worker_execution_succeeded", False, err_msg)
        # Still record deterministic fail entries for downstream families so counts are explicit
        record("temporal_recurrence_audit", "recurrence_audits_skipped_on_crash", False, err_msg)
        record("interface_and_boundary_cohorts", "interface_cohorts_skipped_on_crash", False, err_msg)
        record("scored_functional_and_calibration", "scored_cohorts_skipped_on_crash", False, err_msg)
        record("pooled_sla_accuracy", "pooled_sla_skipped_on_crash", False, err_msg)
        for r in range(1, 7):
            record(REGIME_LABELS[r], f"regime_{r}_skipped_on_crash", False, err_msg)
        record("determinism_budget_and_serialization", "budget_and_repeat_skipped_on_crash", False, err_msg)
    else:
        record("integrity_and_anti_bypass", "worker_execution_succeeded", True, f"{main_run['elapsed_sec']:.2f}s")

        cc = wdata["call_counts"]
        upstream_ok = (
            bool(wdata["monkeypatch_clean"])
            and bool(wdata["infer_immut_ok"])
            and cc.get("infer", 0) >= 33
            and cc.get("temporal", 0) >= 731
            and cc.get("migration_number", 0) >= 723
            and cc.get("comigration_number_approximation", 0) >= 723
            and cc.get("seeding_site_number", 0) >= 723
            and cc.get("genetic_distance_score", 0) >= 723
            and cc.get("organotropism_score", 0) >= 723
            and cc.get("full_adj_matrix_using_inferred_observed_clones", 0) >= 731
        )
        record("integrity_and_anti_bypass", "upstream_execution_and_immutability", upstream_ok,
               f"monkeypatch_clean={wdata['monkeypatch_clean']} infer_immut={wdata['infer_immut_ok']} calls={cc}")

        # ---------------- FAMILY 2: temporal_recurrence_audit ----------------
        for rec_got, rec_exp in zip(wdata["rec_results"], truth_data["recurrence_audits"]):
            exp_arr = np.asarray(rec_exp["expected_rec"], dtype=np.float64)
            ok = (
                rec_got["is_tensor"]
                and rec_got["is_cpu"]
                and rec_got["is_real_num"]
                and rec_got["shape_ok"]
                and rec_got["finite_ok"]
                and rec_got["immut_ok"]
                and rec_got["direct_vals"] is not None
                and rec_got["pipe_vals"] is not None
            )
            max_err = float("inf")
            if ok:
                got_d = np.asarray(rec_got["direct_vals"], dtype=np.float64)
                got_p = np.asarray(rec_got["pipe_vals"], dtype=np.float64)
                max_err = max(float(np.max(np.abs(got_d - exp_arr))), float(np.max(np.abs(got_p - exp_arr))))
                ok = max_err <= 1e-7
            record("temporal_recurrence_audit", rec_exp["name"], ok,
                   f"B={len(exp_arr)} max_err={max_err:.2e} immut={rec_got['immut_ok']}")

        # ---------------- FAMILY 3: interface_and_boundary_cohorts ----------------
        for idx, (inp_c, tru_c, raw_eval) in enumerate(zip(
            inputs_data["interface"], truth_data["interface"], wdata["interface_results"]
        )):
            vr = validate_cohort_result(inp_c["patients"], tru_c["truth"], raw_eval, compute_errors=False)
            record("interface_and_boundary_cohorts", f"interface_cohort_{idx}_P{len(inp_c['patients'])}",
                   vr["ok"],
                   f"pairs={vr.get('total_pairs')} th_err={vr.get('max_theta_err', -1):.2e} marg_err={vr.get('max_marg_err', -1):.2e}"
                   if vr["ok"] else "; ".join(vr["issues"][:3]))

        # ---------------- FAMILIES 4..11: 30 scored cohorts ----------------
        lib = compile_enum_lib(tmpdir)
        errors_by_regime = {r: [] for r in range(1, 7)}
        all_errors = []
        max_th_all = 0.0
        max_mg_all = 0.0
        max_sc_all = 0.0
        all_scored_functional_ok = True

        for idx, (inp_c, tru_c, raw_eval) in enumerate(zip(
            inputs_data["scored"], truth_data["scored"], wdata["scored_results"]
        )):
            r_id = tru_c["regime"]
            vr = validate_cohort_result(inp_c["patients"], tru_c["truth"], raw_eval, lib=lib, compute_errors=True)
            if not vr["ok"]:
                all_scored_functional_ok = False
            max_th_all = max(max_th_all, vr.get("max_theta_err", float("inf")))
            max_mg_all = max(max_mg_all, vr.get("max_marg_err", float("inf")))
            max_sc_all = max(max_sc_all, vr.get("max_score_err", float("inf")))
            record("scored_functional_and_calibration", f"cohort_{idx:02d}_R{r_id}", vr["ok"],
                   f"pairs={vr.get('total_pairs')}/288 th={vr.get('max_theta_err', -1):.2e} marg={vr.get('max_marg_err', -1):.2e} sc={vr.get('max_score_err', -1):.2e}"
                   if vr["ok"] else "; ".join(vr["issues"][:3]))
            if vr["ok"] and len(vr["patient_errors"]) == len(inp_c["patients"]):
                errors_by_regime[r_id].extend(vr["patient_errors"])
                all_errors.extend(vr["patient_errors"])

        telemetry["max_theta_err"] = max_th_all if math.isfinite(max_th_all) else None
        telemetry["max_marginal_err"] = max_mg_all if math.isfinite(max_mg_all) else None
        telemetry["max_score_err"] = max_sc_all if math.isfinite(max_sc_all) else None

        # Family 5: Pooled SLA accuracy (720 patients)
        if all_scored_functional_ok and len(all_errors) == 720:
            pooled_means = np.mean(np.asarray(all_errors, dtype=np.float64), axis=0)
            telemetry["pooled_errors"] = {POOLED_NAMES[i]: float(pooled_means[i]) for i in range(6)}
            telemetry["pooled_ratios"] = {POOLED_NAMES[i]: float(pooled_means[i] / POOLED_MAX[i]) for i in range(6)}
            for i in range(6):
                val = float(pooled_means[i])
                lim = float(POOLED_MAX[i])
                headroom_pct = 100.0 * (1.0 - val / lim)
                record("pooled_sla_accuracy", f"pooled_{POOLED_NAMES[i]}", val <= lim,
                       f"val={val:.6f} <= {lim:.3f} (ratio={val/lim:.4f}, headroom={headroom_pct:.1f}%)")
        else:
            for i in range(6):
                record("pooled_sla_accuracy", f"pooled_{POOLED_NAMES[i]}", False,
                       f"scored functional checks failed (valid_patients={len(all_errors)}/720)")

        # Families 6..11: Six independent regimes (120 patients each)
        telemetry["regime_risks"] = {}
        telemetry["regime_errors"] = {}
        for r in range(1, 7):
            fam_name = REGIME_LABELS[r]
            if all_scored_functional_ok and len(errors_by_regime[r]) == 120:
                rm = np.mean(np.asarray(errors_by_regime[r], dtype=np.float64), axis=0)
                risk = float((np.sum((rm / REGIME_B) ** 12) ** (1.0 / 12.0)) / REGIME_A[r])
                telemetry["regime_risks"][f"R{r}"] = risk
                telemetry["regime_errors"][f"R{r}"] = [float(x) for x in rm]
                headroom_pct = 100.0 * (1.0 - risk)
                record(fam_name, f"regime_{r}_risk_le_1", risk <= 1.0,
                       f"risk={risk:.6f} <= 1.0 (a={REGIME_A[r]}, headroom={headroom_pct:.1f}%, means={np.round(rm, 4).tolist()})")
            else:
                record(fam_name, f"regime_{r}_risk_le_1", False,
                       f"incomplete valid patients ({len(errors_by_regime[r])}/120)")

        # ---------------- FAMILY 12: determinism_budget_and_serialization ----------------
        # 1. Compact JSON size <= 4 MiB over the 30 scored calls
        try:
            json_bytes = len(json.dumps(wdata["scored_results"], separators=(",", ":")).encode("utf-8"))
            telemetry["json_bytes"] = json_bytes
            record("determinism_budget_and_serialization", "compact_json_le_4MiB", json_bytes <= MAX_JSON_BYTES,
                   f"{json_bytes} bytes ({json_bytes/(1024*1024):.3f} MiB <= 4.000 MiB)")
        except Exception as exc:
            record("determinism_budget_and_serialization", "compact_json_le_4MiB", False, f"json.dumps failed: {exc}")

        # 2. Main runtime <= 480s
        record("determinism_budget_and_serialization", "main_runtime_le_480s",
               main_run["elapsed_sec"] <= MAIN_TIMEOUT_SEC,
               f"{main_run['elapsed_sec']:.2f}s <= {MAIN_TIMEOUT_SEC:.0f}s")

        # 3. Fresh-process repeatability check on scored cohort 0 within 60s
        rep_out_path = os.path.join(tmpdir, "repeat_out.pkl")
        rep_run = run_worker_subprocess("repeat", inputs_path, rep_out_path, REPEAT_TIMEOUT_SEC, repeat_idx=0)
        telemetry["repeat_elapsed_sec"] = round(rep_run["elapsed_sec"], 3)
        telemetry["repeat_peak_rss_mib"] = round(rep_run["peak_rss_kib"] / 1024.0, 2)
        peak_rss_kib = max(main_run["peak_rss_kib"], rep_run["peak_rss_kib"])
        telemetry["overall_peak_rss_mib"] = round(peak_rss_kib / 1024.0, 2)

        record("determinism_budget_and_serialization", "peak_rss_le_3GiB",
               peak_rss_kib <= MAX_RSS_KIB,
               f"{peak_rss_kib/1024.0:.1f} MiB <= 3072.0 MiB")

        rep_ok = (not rep_run["timed_out"]) and (rep_run["returncode"] == 0) and (rep_run["data"] is not None) and bool(rep_run["data"].get("ok"))
        if not rep_ok:
            record("determinism_budget_and_serialization", "fresh_process_repeatability_1e-7", False,
                   "timeout" if rep_run["timed_out"] else str(rep_run["data"].get("error") if isinstance(rep_run["data"], dict) else rep_run["stderr"][:300]))
        else:
            th1, res1 = wdata["scored_results"][0]
            th2, res2 = rep_run["data"]["repeat_result"]
            max_th_diff = max(abs(float(a) - float(b)) for a, b in zip(th1, th2))
            max_w_diff = 0.0
            for (rows1, _), (rows2, _) in zip(res1, res2):
                d1 = {tuple(v): float(w) for v, w in rows1}
                d2 = {tuple(v): float(w) for v, w in rows2}
                for key in set(d1) | set(d2):
                    diff = abs(d1.get(key, 0.0) - d2.get(key, 0.0))
                    if diff > max_w_diff:
                        max_w_diff = diff
            det_ok = (rep_run["elapsed_sec"] <= REPEAT_TIMEOUT_SEC) and (max_th_diff <= 1e-7) and (max_w_diff <= 1e-7)
            record("determinism_budget_and_serialization", "fresh_process_repeatability_1e-7", det_ok,
                   f"time={rep_run['elapsed_sec']:.2f}s th_diff={max_th_diff:.2e} prob_diff={max_w_diff:.2e}")

    total = len(cases)
    n_pass = sum(1 for c in cases if c["status"] == "pass")
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "telemetry": telemetry,
        "cases": cases,
    }
    with open(os.path.join(LOGS_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOGS_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")

    print(f"VERIFIER DONE: pass={n_pass}/{total} fail={n_fail} reward={reward}")
    for fam, st in families.items():
        print(f"  [{fam}] pass={st['pass']}/{st['total']} fail={st['fail']}")
    if "pooled_ratios" in telemetry:
        print("  pooled_ratios:", {k: round(v, 4) for k, v in telemetry["pooled_ratios"].items()})
    if "regime_risks" in telemetry:
        print("  regime_risks:", {k: round(v, 4) for k, v in telemetry["regime_risks"].items()})

if __name__ == "__main__":
    main()
