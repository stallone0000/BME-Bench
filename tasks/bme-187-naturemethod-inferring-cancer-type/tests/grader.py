"""Independent blind hidden grader for BME-187.
Evaluates the candidate in /workspace against hidden workloads in /tests/workloads.json.gz
using the exact C++ reference engine /tests/exact_ref.cpp.
Writes /logs/verifier/results.json and /logs/verifier/reward.txt.
"""
import ctypes
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy.optimize import minimize

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"

# Exact starter integrity hashes
PIPELINE_SHA256 = "a863dfd2a5de69a8191e58ba52c96e06b91b4b23d48bba03162a4e710fef9a23"
VU_PREFIX_SHA256 = "041a846c2432d56759b7cfde322d5746c9ec64be61c4eba4bf4f93b77a9ffc50"
VU_PREFIX_LEN = 12345
VO_PREFIX_SHA256 = "601062f6da79dffa86ce115eee912d76606bd5a1b81a2a232f273c7078f38bfc"
VO_PREFIX_LEN = 1048

# Contract thresholds & budgets
MAIN_TIMEOUT_SEC = 480.0
REPEAT_TIMEOUT_SEC = 60.0
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_JSON_BYTES = 4 * 1024 * 1024        # 4 MiB

THETA_TOL = 1e-4
SIG_TOL = 1e-5
SCORE_TOL = 1e-7
PROB_TOL = 1e-7
REPEAT_TOL = 1e-7

POOLED_MAX = np.array([0.142, 0.0915, 0.135, 0.113, 0.0915], dtype=np.float64)
METRIC_NAMES = ["Origin", "Seeder", "Route", "Carrier", "Joint seeding"]
REGIME_B = np.array([0.142, 0.0915, 0.170, 0.113, 0.0915], dtype=np.float64)
REGIME_A = {1: 1.25, 2: 1.23, 3: 1.23, 4: 1.27, 5: 1.05, 6: 1.20}
REGIME_NAMES = {
    1: "Organ preference",
    2: "Ancestral return",
    3: "Multifurcation",
    4: "Parallel spread",
    5: "Scale and observation threshold",
    6: "Calibration contrast",
}


def compile_engine(tmpdir):
    so_path = os.path.join(tmpdir, "libexact_ref.so")
    cpp_path = os.path.join(TESTS_DIR, "exact_ref.cpp")
    subprocess.check_call(
        ["g++", "-O3", "-shared", "-fPIC", "-std=c++17", cpp_path, "-o", so_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    lib = ctypes.CDLL(so_path)
    lib.exact_recurrence_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.enumerate_pareto.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.enumerate_pareto.restype = ctypes.c_int
    lib.select_markers.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.evaluate_patient_errors.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def softmax_neg(f):
    m = np.min(f)
    e = np.exp(-(f - m))
    return e / np.sum(e)


def solve_theta_exact(patients_data):
    """Exact minimizer on the 3-simplex of 0.04||theta||^2 + mean_p[-sum R_p ln P(theta.x)]."""
    P = len(patients_data)
    EX = np.mean([R @ X for X, R in patients_data], axis=0)

    def obj_and_grad(t2):
        th = np.array([t2[0], t2[1], 1.0 - t2[0] - t2[1]], dtype=np.float64)
        val = 0.04 * float(np.dot(th, th)) + float(np.dot(th, EX))
        grad3 = 0.08 * th + EX
        for X, _ in patients_data:
            s = -(X @ th)
            ms = np.max(s)
            e = np.exp(s - ms)
            Z = np.sum(e)
            val += (ms + math.log(Z)) / P
            grad3 -= ((e / Z) @ X) / P
        return val, np.array([grad3[0] - grad3[2], grad3[1] - grad3[2]], dtype=np.float64)

    cons = (
        {"type": "ineq", "fun": lambda t: t[0], "jac": lambda t: np.array([1.0, 0.0])},
        {"type": "ineq", "fun": lambda t: t[1], "jac": lambda t: np.array([0.0, 1.0])},
        {"type": "ineq", "fun": lambda t: 1.0 - t[0] - t[1], "jac": lambda t: np.array([-1.0, -1.0])},
    )
    res = minimize(
        obj_and_grad, np.array([1.0 / 3.0, 1.0 / 3.0]), method="SLSQP", jac=True,
        constraints=cons, options={"ftol": 1e-15, "maxiter": 400},
    )
    th = np.clip(np.array([res.x[0], res.x[1], 1.0 - res.x[0] - res.x[1]]), 0.0, 1.0)
    return th / th.sum()


def enum_patient_ref(lib, a):
    parent = a["parent"]
    snv = a["snv"]
    U = np.asarray(a["U"], dtype=np.float64)
    O = np.asarray(a["O"], dtype=np.float64)
    N, K = len(parent), len(O)
    s_snv = float(sum(snv))
    branch_g = [s / s_snv for s in snv]
    wits = [(u, k) for u in range(N) for k in range(K) if U[k, u + 1] > 0.05]
    W = len(wits)
    max_h = 12000
    p_arr = (ctypes.c_int * N)(*parent)
    bg_arr = (ctypes.c_double * N)(*branch_g)
    wc_arr = (ctypes.c_int * W)(*[u for u, _ in wits])
    ws_arr = (ctypes.c_int * W)(*[s for _, s in wits])
    o_arr = (ctypes.c_double * K)(*O)
    out_z = np.empty((max_h, N), dtype=np.uint8)
    out_mcs = np.empty((max_h, 3), dtype=np.int32)
    out_go = np.empty((max_h, 2), dtype=np.float64)
    out_sm = np.empty(max_h, dtype=np.uint32)
    nH = lib.enumerate_pareto(
        N, K, W, p_arr, bg_arr, wc_arr, ws_arr, o_arr, max_h, 0,
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_mcs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_go.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    assert nH > 0, f"Reference Pareto enumeration failed (nH={nH})"
    out_z = out_z[:nH].copy()
    out_mcs = out_mcs[:nH].copy()
    out_go = out_go[:nH].copy()
    out_sm = out_sm[:nH].copy()
    markers = (ctypes.c_int * 3)()
    lib.select_markers(N, nH, out_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), markers)
    m_list = list(markers)
    sigs = (((out_sm >> m_list[0]) & 1) << 2) | (((out_sm >> m_list[1]) & 1) << 1) | ((out_sm >> m_list[2]) & 1)
    z_to_idx = {bytes(out_z[i]): i for i in range(nH)}
    return {
        "N": N, "K": K, "W": W, "parent": parent, "wits": wits, "O": O,
        "nH": nH, "z": out_z, "mcs": out_mcs, "go": out_go, "sm": out_sm,
        "markers": m_list, "sigs": sigs, "z_to_idx": z_to_idx,
    }


def check_static_integrity():
    details = []
    ok = True
    pipe_p = os.path.join(WORKSPACE, "pipeline.py")
    vu_p = os.path.join(WORKSPACE, "vertex_labeling_util.py")
    vo_p = os.path.join(WORKSPACE, "v_optimizer.py")

    for name, path in [("pipeline.py", pipe_p), ("vertex_labeling_util.py", vu_p), ("v_optimizer.py", vo_p)]:
        if not os.path.isfile(path):
            return False, [f"Missing required file: {name}"]

    pipe_bytes = open(pipe_p, "rb").read()
    if hashlib.sha256(pipe_bytes).hexdigest() != PIPELINE_SHA256:
        ok = False
        details.append("pipeline.py was modified (SHA-256 mismatch)")

    vu_bytes = open(vu_p, "rb").read()
    if len(vu_bytes) < VU_PREFIX_LEN or hashlib.sha256(vu_bytes[:VU_PREFIX_LEN]).hexdigest() != VU_PREFIX_SHA256:
        ok = False
        details.append("vertex_labeling_util.py starter prefix before 'def temporal(' was modified")
    elif b"def temporal(" not in vu_bytes[VU_PREFIX_LEN:]:
        ok = False
        details.append("vertex_labeling_util.py missing 'def temporal(' after starter prefix")

    vo_bytes = open(vo_p, "rb").read()
    if len(vo_bytes) < VO_PREFIX_LEN or hashlib.sha256(vo_bytes[:VO_PREFIX_LEN]).hexdigest() != VO_PREFIX_SHA256:
        ok = False
        details.append("v_optimizer.py starter prefix before 'def infer(' was modified")
    elif b"def infer(" not in vo_bytes[VO_PREFIX_LEN:]:
        ok = False
        details.append("v_optimizer.py missing 'def infer(' after starter prefix")

    return ok, details


def run_worker_subprocess(mode, inp_path, out_path, timeout_sec):
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    cmd = [
        sys.executable,
        os.path.join(TESTS_DIR, "worker.py"),
        "--mode", mode,
        "--input", inp_path,
        "--output", out_path,
    ]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, env=env, cwd=WORKSPACE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    timed_out = False
    peak_rss_kb = 0
    try:
        # Wait with timeout using os.wait4 polling in small sleeps? Wait: wait4 blocks without timeout.
        # Use proc.wait(timeout) and read /proc/pid/status VmHWM while alive!
        deadline = t0 + timeout_sec
        while True:
            # Sample VmHWM from /proc/<pid>/status
            try:
                with open(f"/proc/{proc.pid}/status", "r", encoding="utf-8") as sf:
                    for line in sf:
                        if line.startswith("VmHWM:"):
                            kb = int(line.split()[1])
                            if kb > peak_rss_kb:
                                peak_rss_kb = kb
                            break
            except OSError:
                pass
            rc = proc.poll()
            if rc is not None:
                break
            if time.monotonic() >= deadline:
                timed_out = True
                proc.kill()
                proc.wait()
                break
            time.sleep(0.05)
    except Exception:
        proc.kill()
        proc.wait()
        raise

    elapsed = time.monotonic() - t0
    stdout_s = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
    stderr_s = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    return {
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "proc_vmhwm_kb": peak_rss_kb,
        "stdout": stdout_s[-2000:],
        "stderr": stderr_s[-2000:],
    }


def grade_cohort(lib, cohort_patients, cand_output, is_interface=False):
    """Validate one cohort's (theta, result) against exact C++ reference.
    Returns dict with functional status, details, and per-patient 5-array errors."""
    P = len(cohort_patients)
    infos = [enum_patient_ref(lib, a) for a in cohort_patients]
    pdata = []
    for info in infos:
        R = 0.5 * (softmax_neg(7.0 * info["go"][:, 0]) + softmax_neg(4.0 * info["go"][:, 1]))
        pdata.append((info["mcs"].astype(np.float64), R))
    theta_ref = solve_theta_exact(pdata)
    Qs = [softmax_neg(3.0 * (info["mcs"] @ theta_ref) + 2.0 * info["go"][:, 0] + info["go"][:, 1]) for info in infos]

    res = {
        "theta_ref": theta_ref.tolist(),
        "theta_ok": True,
        "theta_max_err": 0.0,
        "capacity_ok": True,
        "total_pairs": 0,
        "eligibility_ok": True,
        "scores_ok": True,
        "scores_max_err": 0.0,
        "weights_ok": True,
        "signatures_ok": True,
        "signatures_max_err": 0.0,
        "errors": [],
        "patient_errs": None,
    }

    if not isinstance(cand_output, list) or len(cand_output) != 2:
        res["theta_ok"] = res["capacity_ok"] = res["eligibility_ok"] = res["scores_ok"] = res["weights_ok"] = res["signatures_ok"] = False
        res["errors"].append("Malformed cohort output tuple")
        return res

    cand_theta, cand_patients = cand_output
    if not isinstance(cand_theta, list) or len(cand_theta) != 3 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in cand_theta):
        res["theta_ok"] = False
        res["errors"].append(f"Invalid theta: {cand_theta}")
    else:
        th_c = np.array(cand_theta, dtype=np.float64)
        if np.any(th_c < -PROB_TOL) or abs(float(np.sum(th_c)) - 1.0) > PROB_TOL:
            res["theta_ok"] = False
            res["errors"].append(f"theta outside simplex: {cand_theta}")
        th_err = float(np.max(np.abs(th_c - theta_ref)))
        res["theta_max_err"] = th_err
        if th_err > THETA_TOL:
            res["theta_ok"] = False
            res["errors"].append(f"theta max err {th_err:.6g} > {THETA_TOL}")

    if not isinstance(cand_patients, list) or len(cand_patients) != P:
        res["capacity_ok"] = res["eligibility_ok"] = res["scores_ok"] = res["weights_ok"] = res["signatures_ok"] = False
        res["errors"].append(f"Expected {P} patients, got {len(cand_patients) if isinstance(cand_patients, list) else type(cand_patients).__name__}")
        return res

    patient_errs = []
    total_pairs = 0
    for p_idx, (info, Q, p_entry) in enumerate(zip(infos, Qs, cand_patients)):
        if not isinstance(p_entry, list) or len(p_entry) != 2:
            res["eligibility_ok"] = res["weights_ok"] = res["scores_ok"] = res["signatures_ok"] = False
            res["errors"].append(f"p{p_idx}: malformed patient entry")
            continue
        rows, driver_metrics = p_entry
        if not isinstance(rows, list) or not isinstance(driver_metrics, list) or len(rows) != len(driver_metrics):
            res["eligibility_ok"] = res["weights_ok"] = res["scores_ok"] = res["signatures_ok"] = False
            res["errors"].append(f"p{p_idx}: rows/metrics mismatch")
            continue
        nB = len(rows)
        total_pairs += nB
        if nB < 1 or nB > 20:
            res["capacity_ok"] = False
            res["errors"].append(f"p{p_idx}: panel length {nB} not in [1, 20]")

        N, K, W, nH = info["N"], info["K"], info["W"], info["nH"]
        seen_z = set()
        w_list = []
        z_rows = []
        sig_B = np.zeros(8, dtype=np.float64)
        valid_for_err = True

        for r_idx, (pair, d_met) in enumerate(zip(rows, driver_metrics)):
            if not isinstance(pair, list) or len(pair) != 2:
                res["eligibility_ok"] = res["weights_ok"] = False
                valid_for_err = False
                continue
            lbls, w = pair
            if not isinstance(lbls, list) or len(lbls) != N or not all(isinstance(v, int) and not isinstance(v, bool) for v in lbls):
                res["eligibility_ok"] = False
                valid_for_err = False
                res["errors"].append(f"p{p_idx} r{r_idx}: invalid labels")
                continue
            if lbls[0] != 0 or any(v < 0 or v >= K for v in lbls):
                res["eligibility_ok"] = False
                valid_for_err = False
                res["errors"].append(f"p{p_idx} r{r_idx}: root!=0 or site out of range")
                continue
            if not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(w) or w <= 0.0:
                res["weights_ok"] = False
                valid_for_err = False
                res["errors"].append(f"p{p_idx} r{r_idx}: non-positive/invalid weight {w}")
                continue
            zb = bytes(lbls)
            if zb in seen_z:
                res["eligibility_ok"] = False
                valid_for_err = False
                res["errors"].append(f"p{p_idx} r{r_idx}: duplicate labeling in panel")
                continue
            seen_z.add(zb)

            h_idx = info["z_to_idx"].get(zb)
            if h_idx is None:
                res["eligibility_ok"] = False
                valid_for_err = False
                if len(res["errors"]) < 15:
                    res["errors"].append(f"p{p_idx} r{r_idx}: labeling not Pareto-eligible")
                continue

            # Check driver's 5 scores agree within 1e-7
            ref_scores = [
                float(info["mcs"][h_idx, 0]),
                float(info["mcs"][h_idx, 1]),
                float(info["mcs"][h_idx, 2]),
                float(info["go"][h_idx, 0]),
                float(info["go"][h_idx, 1]),
            ]
            if not isinstance(d_met, list) or len(d_met) != 5 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in d_met):
                res["scores_ok"] = False
                res["errors"].append(f"p{p_idx} r{r_idx}: invalid driver metrics")
            else:
                s_err = max(abs(float(d_met[j]) - ref_scores[j]) for j in range(5))
                if s_err > res["scores_max_err"]:
                    res["scores_max_err"] = s_err
                if s_err > SCORE_TOL:
                    res["scores_ok"] = False
                    if len(res["errors"]) < 15:
                        res["errors"].append(f"p{p_idx} r{r_idx}: score err {s_err:.3e} > {SCORE_TOL}")

            sig_B[info["sigs"][h_idx]] += float(w)
            w_list.append(float(w))
            z_rows.append(lbls)

        if w_list:
            w_sum = sum(w_list)
            if abs(w_sum - 1.0) > PROB_TOL:
                res["weights_ok"] = False
                if len(res["errors"]) < 15:
                    res["errors"].append(f"p{p_idx}: weights sum {w_sum:.9f} != 1")

        # Check all 8 signature probabilities against Q_p(sig) within 1e-5
        sig_Q = np.zeros(8, dtype=np.float64)
        np.add.at(sig_Q, info["sigs"], Q)
        sig_err = float(np.max(np.abs(sig_B - sig_Q)))
        if sig_err > res["signatures_max_err"]:
            res["signatures_max_err"] = sig_err
        if sig_err > SIG_TOL:
            res["signatures_ok"] = False
            if len(res["errors"]) < 15:
                res["errors"].append(f"p{p_idx}: max signature prob err {sig_err:.3e} > {SIG_TOL}")

        # Evaluate exact 5-array errors for scored cohorts
        if not is_interface:
            if valid_for_err and len(w_list) > 0:
                p_arr = (ctypes.c_int * N)(*info["parent"])
                wc_arr = (ctypes.c_int * W)(*[u for u, _ in info["wits"]])
                ws_arr = (ctypes.c_int * W)(*[s for _, s in info["wits"]])
                m_arr = (ctypes.c_int * 3)(*info["markers"])
                B_z = np.ascontiguousarray(np.array(z_rows, dtype=np.uint8))
                B_w = np.ascontiguousarray(np.array(w_list, dtype=np.float64))
                out_errs = (ctypes.c_double * 5)()
                lib.evaluate_patient_errors(
                    N, K, W, p_arr, wc_arr, ws_arr, m_arr,
                    nH, info["z"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    Q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    len(w_list), B_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    B_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    out_errs,
                )
                patient_errs.append(np.array(list(out_errs), dtype=np.float64))
            else:
                patient_errs.append(np.full(5, np.nan, dtype=np.float64))

    res["total_pairs"] = total_pairs
    if total_pairs > 12 * P:
        res["capacity_ok"] = False
        res["errors"].append(f"Cohort total pairs {total_pairs} > {12 * P}")

    if not is_interface:
        res["patient_errs"] = patient_errs
    return res


def check_repeatability(orig_out, rep_out):
    if not isinstance(orig_out, list) or not isinstance(rep_out, list) or len(orig_out) != 2 or len(rep_out) != 2:
        return False, "Malformed output structure"
    th1, p1 = orig_out
    th2, p2 = rep_out
    if len(th1) != 3 or len(th2) != 3 or len(p1) != len(p2):
        return False, "Length mismatch between original and repeat"
    max_th_diff = max(abs(float(a) - float(b)) for a, b in zip(th1, th2))
    if max_th_diff > REPEAT_TOL:
        return False, f"theta repeat diff {max_th_diff:.3e} > {REPEAT_TOL}"
    max_p_diff = 0.0
    for idx, (e1, e2) in enumerate(zip(p1, p2)):
        m1 = {tuple(v): float(w) for v, w in e1[0]}
        m2 = {tuple(v): float(w) for v, w in e2[0]}
        for k in set(m1.keys()) | set(m2.keys()):
            d = abs(m1.get(k, 0.0) - m2.get(k, 0.0))
            if d > max_p_diff:
                max_p_diff = d
    if max_p_diff > REPEAT_TOL:
        return False, f"panel probability repeat diff {max_p_diff:.3e} > {REPEAT_TOL}"
    return True, f"max_th_diff={max_th_diff:.2e}, max_prob_diff={max_p_diff:.2e}"


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="bme187_verify_")
    cases = []
    families = {}
    metrics_summary = {}

    def add_case(family, name, passed, detail=""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        if family not in families:
            families[family] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[family]["total"] += 1
        if passed:
            families[family]["pass"] += 1
        else:
            families[family]["fail"] += 1
            families[family]["passed"] = False

    try:
        t_verify_start = time.monotonic()
        lib = compile_engine(tmpdir)

        # Load hidden workload bank
        with gzip.open(os.path.join(TESTS_DIR, "workloads.json.gz"), "rb") as gz:
            bank = json.loads(gz.read().decode("utf-8"))

        # Family 1: Static integrity check
        static_ok, static_details = check_static_integrity()
        add_case("integrity_and_antibypass", "static_file_prefixes", static_ok, "; ".join(static_details))

        # Prepare worker input (ONLY raw task inputs, no ground truth!)
        worker_inp = {
            "recurrence_audits": bank["recurrence_audits"],
            "interface_cohorts": bank["interface_cohorts"],
            "scored_cohorts": [c["patients"] for c in bank["scored_cohorts"]],
        }
        inp_path = os.path.join(tmpdir, "worker_in.json")
        out_path = os.path.join(tmpdir, "worker_out.json")
        with open(inp_path, "w", encoding="utf-8") as f:
            json.dump(worker_inp, f, separators=(",", ":"))

        # Execute candidate main run
        w_proc = run_worker_subprocess("main", inp_path, out_path, MAIN_TIMEOUT_SEC)
        worker_data = None
        if not w_proc["timed_out"] and w_proc["returncode"] == 0 and os.path.isfile(out_path):
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    worker_data = json.load(f)
            except Exception as exc:
                worker_data = {"ok": False, "error": f"Failed to parse worker output: {exc}"}

        run_ok = (not w_proc["timed_out"]) and w_proc["returncode"] == 0 and worker_data is not None and worker_data.get("ok", False)
        run_err = ""
        if w_proc["timed_out"]:
            run_err = f"Main run timed out after {MAIN_TIMEOUT_SEC}s"
        elif w_proc["returncode"] != 0:
            run_err = f"Worker exited with code {w_proc['returncode']}: {w_proc['stderr'][-400:]}"
        elif worker_data is None:
            run_err = "Worker produced no output"
        elif not worker_data.get("ok", False):
            run_err = (worker_data.get("error") or "Unknown worker error")[-500:]

        if not run_ok:
            add_case("integrity_and_antibypass", "candidate_execution", False, run_err)
            # Mark downstream families failed cleanly
            for fam in [
                "recurrence_audits", "interface_cohorts", "eligibility_and_scores",
                "calibration_and_signatures", "determinism_and_resources",
                "pooled_5_array_sla",
                "regime_1_organ_preference", "regime_2_ancestral_return",
                "regime_3_multifurcation", "regime_4_parallel_spread",
                "regime_5_scale_and_threshold", "regime_6_calibration_contrast",
            ]:
                add_case(fam, "blocked_by_worker_failure", False, run_err[:200])
        else:
            add_case("integrity_and_antibypass", "candidate_execution", True, f"elapsed={worker_data['elapsed_sec']:.2f}s")
            add_case("integrity_and_antibypass", "no_monkey_patching", worker_data["monkey_patch_ok"], "; ".join(worker_data["monkey_patch_details"]))
            add_case("integrity_and_antibypass", "input_non_mutation", worker_data["non_mutation_ok"], "; ".join(worker_data["non_mutation_details"]))

            # Family 2: Recurrence audits
            rec_outs = {r["name"]: r["values"] for r in worker_data["recurrence_outputs"]}
            for audit in bank["recurrence_audits"]:
                name = audit["name"]
                a = audit["patient"]
                labelings = audit["labelings"]
                N = len(a["parent"])
                K = len(a["O"])
                U = np.asarray(a["U"], dtype=np.float64)
                wits = [(u, k) for u in range(N) for k in range(K) if U[k, u + 1] > 0.05]
                D = N + len(wits)
                B = len(labelings)
                full_parent = (ctypes.c_int * D)(*(a["parent"] + [u for u, _ in wits]))
                flat_lbls = []
                for z in labelings:
                    flat_lbls.extend(z)
                    flat_lbls.extend([s for _, s in wits])
                lbl_arr = (ctypes.c_int * (B * D))(*flat_lbls)
                ref_rec = (ctypes.c_int * B)()
                lib.exact_recurrence_batch(D, K, B, full_parent, lbl_arr, ref_rec)
                ref_list = list(ref_rec)

                got = rec_outs.get(name)
                ok_rec = (
                    isinstance(got, list)
                    and len(got) == B
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and abs(v - r) <= 1e-7 for v, r in zip(got, ref_list))
                )
                detail = f"B={B}, D={D}" if ok_rec else f"mismatch on {name}"
                add_case("recurrence_audits", f"batch_{name}", ok_rec, detail)

            for chk in worker_data["temporal_direct_checks"]:
                ok_chk = all(chk[k] for k in ("is_tensor", "is_cpu", "shape_ok", "dtype_ok", "finite_ok", "A_unmutated", "V_unmutated"))
                add_case("recurrence_audits", f"direct_api_{chk['name']}", ok_chk, json.dumps(chk))

            # Family 3: Interface cohorts (P=1 and P=2)
            for ic_idx, (group, cand_out, t_errs) in enumerate(zip(
                bank["interface_cohorts"],
                worker_data["interface_outputs"],
                worker_data["interface_type_errors"],
            )):
                g = grade_cohort(lib, group, cand_out, is_interface=True)
                ok_ic = (len(t_errs) == 0) and g["theta_ok"] and g["capacity_ok"] and g["eligibility_ok"] and g["scores_ok"] and g["weights_ok"] and g["signatures_ok"]
                detail = f"P={len(group)}, pairs={g['total_pairs']}/{12*len(group)}, th_err={g['theta_max_err']:.2e}, sig_err={g['signatures_max_err']:.2e}"
                if not ok_ic:
                    detail += " | " + "; ".join((t_errs + g["errors"])[:5])
                add_case("interface_cohorts", f"interface_cohort_{ic_idx}_P{len(group)}", ok_ic, detail)

            # Families 4, 5, 7, 8..13: Grade all 30 scored cohorts
            all_type_ok = len(worker_data["scored_type_errors"]) == 0
            add_case("eligibility_and_scores", "native_python_types_30_cohorts", all_type_ok,
                     "" if all_type_ok else json.dumps(worker_data["scored_type_errors"][:3]))

            all_elig_ok = True
            all_scores_ok = True
            all_weights_ok = True
            all_cap_ok = True
            all_theta_ok = True
            all_sig_ok = True
            max_score_err = 0.0
            max_theta_err = 0.0
            max_sig_err = 0.0
            elig_fails, score_fails, theta_fails, sig_fails = [], [], [], []

            regime_errs = {r: [] for r in range(1, 7)}
            pooled_errs = []

            for sc_idx, (cohort_meta, cand_out) in enumerate(zip(bank["scored_cohorts"], worker_data["scored_outputs"])):
                g = grade_cohort(lib, cohort_meta["patients"], cand_out, is_interface=False)
                max_score_err = max(max_score_err, g["scores_max_err"])
                max_theta_err = max(max_theta_err, g["theta_max_err"])
                max_sig_err = max(max_sig_err, g["signatures_max_err"])

                if not g["eligibility_ok"]:
                    all_elig_ok = False
                    elig_fails.append(f"c{sc_idx}: {g['errors'][:2]}")
                if not g["scores_ok"]:
                    all_scores_ok = False
                    score_fails.append(f"c{sc_idx}: err={g['scores_max_err']:.2e}")
                if not g["weights_ok"]:
                    all_weights_ok = False
                    elig_fails.append(f"c{sc_idx} weights: {g['errors'][:2]}")
                if not g["capacity_ok"]:
                    all_cap_ok = False
                    elig_fails.append(f"c{sc_idx} cap: {g['total_pairs']}")
                if not g["theta_ok"]:
                    all_theta_ok = False
                    theta_fails.append(f"c{sc_idx}: err={g['theta_max_err']:.2e}")
                if not g["signatures_ok"]:
                    all_sig_ok = False
                    sig_fails.append(f"c{sc_idx}: err={g['signatures_max_err']:.2e}")

                if g["patient_errs"] is not None:
                    regime_errs[cohort_meta["regime"]].extend(g["patient_errs"])
                    pooled_errs.extend(g["patient_errs"])

            add_case("eligibility_and_scores", "pareto_eligibility_and_uniqueness", all_elig_ok, "; ".join(elig_fails[:4]))
            add_case("eligibility_and_scores", "panel_weights_simplex", all_weights_ok, "")
            add_case("eligibility_and_scores", "cohort_capacity_12P_and_1_20", all_cap_ok, "")
            add_case("eligibility_and_scores", "driver_5_score_agreement_1e-7", all_scores_ok, f"max_err={max_score_err:.2e} " + "; ".join(score_fails[:3]))

            add_case("calibration_and_signatures", "cohort_theta_calibration_1e-4", all_theta_ok, f"max_err={max_theta_err:.2e} " + "; ".join(theta_fails[:3]))
            add_case("calibration_and_signatures", "joint_8_signature_probs_1e-5", all_sig_ok, f"max_err={max_sig_err:.2e} " + "; ".join(sig_fails[:3]))

            # Family 6: Determinism, Resource & JSON Size Budget
            scored_json_bytes = len(json.dumps(worker_data["scored_outputs"], separators=(",", ":")).encode("utf-8"))
            add_case("determinism_and_resources", "compact_json_size_4MiB", scored_json_bytes <= MAX_JSON_BYTES,
                     f"{scored_json_bytes} / {MAX_JSON_BYTES} bytes")

            peak_rss_kb = max(w_proc["proc_vmhwm_kb"], worker_data["self_maxrss_kb"], worker_data["child_maxrss_kb"])
            peak_rss_bytes = peak_rss_kb * 1024
            add_case("determinism_and_resources", "peak_rss_budget_3GiB", peak_rss_bytes <= MAX_RSS_BYTES,
                     f"{peak_rss_bytes / (1024**2):.1f} MiB / 3072.0 MiB")
            add_case("determinism_and_resources", "main_runtime_480s", worker_data["elapsed_sec"] <= MAIN_TIMEOUT_SEC,
                     f"{worker_data['elapsed_sec']:.2f}s / {MAIN_TIMEOUT_SEC:.0f}s")

            # Fresh-process repeatability check on repeat_call_index
            rep_idx = bank["repeat_call_index"]
            rep_inp_path = os.path.join(tmpdir, "rep_in.json")
            rep_out_path = os.path.join(tmpdir, "rep_out.json")
            with open(rep_inp_path, "w", encoding="utf-8") as f:
                json.dump(bank["scored_cohorts"][rep_idx]["patients"], f, separators=(",", ":"))
            r_proc = run_worker_subprocess("repeat", rep_inp_path, rep_out_path, REPEAT_TIMEOUT_SEC)
            rep_ok = False
            rep_detail = ""
            if r_proc["timed_out"]:
                rep_detail = f"Repeat run timed out after {REPEAT_TIMEOUT_SEC}s"
            elif r_proc["returncode"] != 0 or not os.path.isfile(rep_out_path):
                rep_detail = f"Repeat run failed rc={r_proc['returncode']}"
            else:
                rep_data = json.load(open(rep_out_path, "r", encoding="utf-8"))
                if not rep_data.get("ok", False):
                    rep_detail = (rep_data.get("error") or "Repeat error")[:200]
                else:
                    rep_rss_bytes = max(r_proc["proc_vmhwm_kb"], rep_data["self_maxrss_kb"], rep_data["child_maxrss_kb"]) * 1024
                    if rep_rss_bytes > MAX_RSS_BYTES:
                        rep_detail = f"Repeat RSS {rep_rss_bytes / (1024**2):.1f} MiB > 3072 MiB"
                    else:
                        rep_ok, rep_detail = check_repeatability(worker_data["scored_outputs"][rep_idx], rep_data["output"])
                        rep_detail += f" (t={rep_data['elapsed_sec']:.2f}s)"
            add_case("determinism_and_resources", "fresh_process_repeatability_1e-7", rep_ok, rep_detail)

            # Family 7: Pooled 5-Array SLAs (720 scored patients)
            pooled_arr = np.array(pooled_errs, dtype=np.float64)
            pooled_valid = pooled_arr.shape == (720, 5) and bool(np.all(np.isfinite(pooled_arr)))
            pooled_means = pooled_arr.mean(axis=0) if pooled_valid else np.full(5, np.nan)
            pooled_metrics_dict = {}
            for i, mname in enumerate(METRIC_NAMES):
                val = float(pooled_means[i])
                lim = float(POOLED_MAX[i])
                ok_m = pooled_valid and (val <= lim)
                headroom = (1.0 - val / lim) * 100.0 if pooled_valid else float("nan")
                pooled_metrics_dict[mname] = {"value": val, "limit": lim, "ratio": val / lim if pooled_valid else None, "headroom_pct": headroom}
                add_case("pooled_5_array_sla", f"pooled_{mname.lower().replace(' ', '_')}", ok_m,
                         f"{val:.6f} <= {lim:.6f} (ratio={val/lim:.4f}, headroom={headroom:.1f}%)" if pooled_valid else "invalid/missing errors")

            # Families 8..13: Six Regime Risk Ceilings
            regime_metrics_dict = {}
            fam_slugs = {
                1: "regime_1_organ_preference",
                2: "regime_2_ancestral_return",
                3: "regime_3_multifurcation",
                4: "regime_4_parallel_spread",
                5: "regime_5_scale_and_threshold",
                6: "regime_6_calibration_contrast",
            }
            for r in range(1, 7):
                rarr = np.array(regime_errs[r], dtype=np.float64)
                r_valid = rarr.shape == (120, 5) and bool(np.all(np.isfinite(rarr)))
                if r_valid:
                    em = rarr.mean(axis=0)
                    rk = float((np.sum((em / REGIME_B) ** 8) ** (1.0 / 8.0)) / REGIME_A[r])
                    ok_r = rk <= 1.0
                    hr = (1.0 - rk) * 100.0
                    regime_metrics_dict[f"regime_{r}"] = {
                        "name": REGIME_NAMES[r], "risk": rk, "a": REGIME_A[r],
                        "headroom_pct": hr, "means": em.tolist(),
                    }
                    detail = f"risk={rk:.5f} <= 1.0 (headroom={hr:.1f}%, means={np.round(em, 5).tolist()})"
                else:
                    ok_r = False
                    regime_metrics_dict[f"regime_{r}"] = {"name": REGIME_NAMES[r], "risk": None}
                    detail = "invalid/missing patient errors"
                add_case(fam_slugs[r], f"regime_{r}_risk_le_1", ok_r, detail)

            metrics_summary = {
                "pooled": pooled_metrics_dict,
                "regimes": regime_metrics_dict,
                "max_theta_err": max_theta_err,
                "max_sig_err": max_sig_err,
                "max_score_err": max_score_err,
                "compact_json_bytes": scored_json_bytes,
                "peak_rss_mib": round(peak_rss_bytes / (1024**2), 2),
                "worker_elapsed_sec": round(worker_data["elapsed_sec"], 3),
                "total_verify_sec": round(time.monotonic() - t_verify_start, 3),
            }

    except Exception as exc:
        add_case("grader_internal", "unexpected_exception", False, f"{type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "metrics": metrics_summary,
        "cases": cases,
    }
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"Verification complete: reward={reward:.1f} ({n_pass}/{n_total} cases passed, {n_fail} failed)")
    if metrics_summary:
        print(f"Worker elapsed: {metrics_summary.get('worker_elapsed_sec')}s | Total verify: {metrics_summary.get('total_verify_sec')}s | RSS: {metrics_summary.get('peak_rss_mib')} MiB | JSON: {metrics_summary.get('compact_json_bytes')} B")
        if "pooled" in metrics_summary:
            pr = {k: round(v["ratio"], 4) if v["ratio"] is not None else None for k, v in metrics_summary["pooled"].items()}
            print("Pooled ratios:", pr)
        if "regimes" in metrics_summary:
            rr = {k: round(v["risk"], 4) if v["risk"] is not None else None for k, v in metrics_summary["regimes"].items()}
            print("Regime risks: ", rr)


if __name__ == "__main__":
    main()
