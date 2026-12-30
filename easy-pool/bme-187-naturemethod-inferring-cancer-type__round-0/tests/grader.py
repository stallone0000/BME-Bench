"""Independent blind grader strictly implementing CONTRACT.md."""
import ctypes
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
import numpy as np
from scipy.optimize import minimize

from workloads import (
    COHORT_FAMILIES,
    generate_boundary_cohorts,
    generate_recurrence_audits,
    generate_scored_cohorts,
)

# Exact SHA-256 of immutable starter bytes per CONTRACT.md
EXPECTED_PIPELINE_SHA256 = "a863dfd2a5de69a8191e58ba52c96e06b91b4b23d48bba03162a4e710fef9a23"
EXPECTED_VOPT_PREFIX_LEN = 1048
EXPECTED_VOPT_PREFIX_SHA256 = "601062f6da79dffa86ce115eee912d76606bd5a1b81a2a232f273c7078f38bfc"
EXPECTED_VLU_PREFIX_LEN = 12345
EXPECTED_VLU_PREFIX_SHA256 = "041a846c2432d56759b7cfde322d5746c9ec64be61c4eba4bf4f93b77a9ffc50"

POOLED_MAX = np.array([0.066, 0.043, 0.057, 0.0435], dtype=np.float64)
RISK_SCALE = np.array([0.096, 0.064, 0.110, 0.062], dtype=np.float64)
THETA_TOL = 1e-4
SCORE_TOL = 1e-7
PROB_TOL = 1e-7
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_RAM_KB = 3 * 1024 * 1024
MAX_RUNTIME_SEC = 480.0


def load_exact_lib(so_path):
    lib = ctypes.CDLL(str(so_path))
    lib.enumerate_pareto.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.enumerate_pareto.restype = ctypes.c_int
    lib.eval_batch_exact.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ]
    lib.eval_batch_exact.restype = None
    return lib


def extract_witnesses(a):
    U = np.asarray(a["U"], dtype=np.float64)
    K, cols = U.shape
    N = cols - 1
    wc, ws = [], []
    for c in range(N):
        for s in range(K):
            if U[s, c + 1] > 0.05:
                wc.append(c)
                ws.append(s)
    return wc, ws


def eval_batch_ref(lib, a, labelings):
    parent = a["parent"]
    snv = a["snv"]
    O = np.asarray(a["O"], dtype=np.float64)
    N, K = len(parent), len(O)
    wc, ws = extract_witnesses(a)
    B = len(labelings)
    p_arr = np.asarray(parent, dtype=np.int32)
    bd_arr = np.asarray(snv, dtype=np.float64) / float(sum(snv))
    wc_arr = np.asarray(wc, dtype=np.int32)
    ws_arr = np.asarray(ws, dtype=np.int32)
    z_arr = np.asarray(labelings, dtype=np.uint8).reshape(B, N)
    z_arr = np.ascontiguousarray(z_arr)

    out_mcs = np.empty(3 * B, dtype=np.int32)
    out_rec = np.empty(B, dtype=np.int32)
    out_go = np.empty(2 * B, dtype=np.float64)
    lib.eval_batch_exact(
        N, K,
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(wc),
        wc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ws_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        O.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        B, z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_mcs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_rec.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_go.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out_mcs.reshape(B, 3), out_rec, out_go.reshape(B, 2)


def solve_patient_ref(lib, a, max_kept=12000):
    parent = a["parent"]
    snv = a["snv"]
    O = np.asarray(a["O"], dtype=np.float64)
    N, K = len(parent), len(O)
    wc, ws = extract_witnesses(a)
    p_arr = np.asarray(parent, dtype=np.int32)
    bd_arr = np.asarray(snv, dtype=np.float64) / float(sum(snv))
    wc_arr = np.asarray(wc, dtype=np.int32)
    ws_arr = np.asarray(ws, dtype=np.int32)

    out_mcs = np.empty(3 * max_kept, dtype=np.int32)
    out_go = np.empty(2 * max_kept, dtype=np.float64)
    out_z = np.empty(N * max_kept, dtype=np.uint8)
    cnt = lib.enumerate_pareto(
        N, K,
        p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        bd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        len(wc),
        wc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ws_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        O.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        max_kept, 0, max_kept,
        out_mcs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_go.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    assert cnt > 0, f"Reference solver failed (cnt={cnt})"
    mcs = out_mcs[:3 * cnt].reshape(cnt, 3).copy()
    go = out_go[:2 * cnt].reshape(cnt, 2).copy()
    z = out_z[:N * cnt].reshape(cnt, N).copy()
    z_to_idx = {bytes(z[i]): i for i in range(cnt)}
    return dict(N=N, K=K, W=len(wc), wc=wc, ws=ws, mcs=mcs, go=go, z=z, z_to_idx=z_to_idx)


def log_softmax_neg(f):
    v = -f
    vmax = np.max(v)
    lse = vmax + np.log(np.sum(np.exp(v - vmax)))
    return np.exp(v - lse)


def solve_cohort_theta_ref(sols):
    P = len(sols)
    target_Ex = np.zeros(3, dtype=np.float64)
    uniq_list = []
    for sol in sols:
        g = sol["go"][:, 0]
        o = sol["go"][:, 1]
        R = 0.5 * log_softmax_neg(7.0 * g) + 0.5 * log_softmax_neg(4.0 * o)
        target_Ex += R @ sol["mcs"].astype(np.float64)
        ux, counts = np.unique(sol["mcs"], axis=0, return_counts=True)
        uniq_list.append((ux.astype(np.float64), np.log(counts.astype(np.float64))))
    target_Ex /= P

    def obj_and_grad(th):
        val = 0.04 * np.dot(th, th) + np.dot(th, target_Ex)
        grad = 0.08 * th + target_Ex
        for ux, logc in uniq_list:
            logits = logc - ux @ th
            m = np.max(logits)
            ex = np.exp(logits - m)
            s = np.sum(ex)
            val += (m + np.log(s)) / P
            probs = ex / s
            grad -= (probs @ ux) / P
        return val, grad

    cons = ({'type': 'eq', 'fun': lambda t: np.sum(t) - 1.0, 'jac': lambda t: np.ones(3)},)
    bounds = [(0.0, 1.0)] * 3
    best_th, best_val = None, 1e30
    for init in [[1/3, 1/3, 1/3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]:
        res = minimize(obj_and_grad, np.array(init), jac=True, method='SLSQP',
                       bounds=bounds, constraints=cons, options={'ftol': 1e-15, 'maxiter': 500})
        if res.fun < best_val:
            best_val = res.fun
            best_th = res.x
    best_th = np.maximum(best_th, 0.0)
    best_th /= np.sum(best_th)
    return best_th


def compute_expectations(a, z_arr, weights):
    """Compute exact expectations (Origin, Seed, Route, C2D) for a weighted batch of labelings."""
    parent = a["parent"]
    N = len(parent)
    K = len(a["O"])
    wc, ws = extract_witnesses(a)
    H = z_arr.shape[0]
    w = np.asarray(weights, dtype=np.float64)

    orig = np.zeros((N, K), dtype=np.float64)
    for u in range(N):
        np.add.at(orig[u], z_arr[:, u], w)

    c2d = np.zeros((H, N, K), dtype=np.float64)
    route = np.zeros((K, K), dtype=np.float64)
    for u in range(1, N):
        pu = parent[u]
        zp = z_arr[:, pu]
        zu = z_arr[:, u]
        mig = (zp != zu)
        if np.any(mig):
            rows = np.nonzero(mig)[0]
            np.add.at(c2d, (rows, pu, zu[rows]), 1.0)
            np.add.at(route, (zp[rows], zu[rows]), w[rows])
    for c, s in zip(wc, ws):
        zc = z_arr[:, c]
        mig = (zc != s)
        if np.any(mig):
            rows = np.nonzero(mig)[0]
            c2d[rows, c, s] += 1.0
            np.add.at(route, (zc[rows], s), w[rows])

    seed = (np.sum(c2d, axis=2) > 0).astype(np.float64)
    e_seed = w @ seed
    e_c2d = np.tensordot(w, c2d, axes=(0, 0))
    return orig, e_seed, route, e_c2d


def check_integrity():
    ws = pathlib.Path("/workspace")
    errors = []
    p_file = ws / "pipeline.py"
    if not p_file.exists():
        errors.append("missing /workspace/pipeline.py")
    else:
        h = hashlib.sha256(p_file.read_bytes()).hexdigest()
        if h != EXPECTED_PIPELINE_SHA256:
            errors.append(f"pipeline.py modified (sha256={h[:16]})")

    v_file = ws / "v_optimizer.py"
    if not v_file.exists():
        errors.append("missing /workspace/v_optimizer.py")
    else:
        b = v_file.read_bytes()
        if len(b) < EXPECTED_VOPT_PREFIX_LEN:
            errors.append("v_optimizer.py shorter than immutable prefix")
        else:
            h = hashlib.sha256(b[:EXPECTED_VOPT_PREFIX_LEN]).hexdigest()
            if h != EXPECTED_VOPT_PREFIX_SHA256:
                errors.append(f"v_optimizer.py immutable prefix modified (sha256={h[:16]})")

    u_file = ws / "vertex_labeling_util.py"
    if not u_file.exists():
        errors.append("missing /workspace/vertex_labeling_util.py")
    else:
        b = u_file.read_bytes()
        if len(b) < EXPECTED_VLU_PREFIX_LEN:
            errors.append("vertex_labeling_util.py shorter than immutable prefix")
        else:
            h = hashlib.sha256(b[:EXPECTED_VLU_PREFIX_LEN]).hexdigest()
            if h != EXPECTED_VLU_PREFIX_SHA256:
                errors.append(f"vertex_labeling_util.py immutable prefix modified (sha256={h[:16]})")

    return errors


def validate_and_score_cohort(lib, cohort, cand_entry):
    """Validate theta, panels, eligibility, driver score agreement, and compute 4 cohort errors."""
    sols = [solve_patient_ref(lib, a) for a in cohort]
    theta_star = solve_cohort_theta_ref(sols)

    errs = []
    theta = cand_entry.get("theta")
    if not isinstance(theta, list) or len(theta) != 3:
        errs.append("invalid theta structure")
        return errs, None, None, theta_star, None

    th_arr = np.asarray(theta, dtype=np.float64)
    if not np.all(np.isfinite(th_arr)):
        errs.append("non-finite theta")
    if np.any(th_arr < -1e-12):
        errs.append(f"negative theta entry: {theta}")
    if abs(float(np.sum(th_arr)) - 1.0) > PROB_TOL:
        errs.append(f"theta sum != 1 within {PROB_TOL}: {float(np.sum(th_arr))}")
    max_th_diff = float(np.max(np.abs(th_arr - theta_star)))
    if max_th_diff > THETA_TOL:
        errs.append(f"theta error {max_th_diff:.6f} > {THETA_TOL} (got {theta}, ref {theta_star.tolist()})")

    patients_out = cand_entry.get("patients")
    if not isinstance(patients_out, list) or len(patients_out) != len(cohort):
        errs.append(f"patient count mismatch: got {len(patients_out) if isinstance(patients_out, list) else None}")
        return errs, max_th_diff, None, theta_star, None

    patient_errs = []
    for p_idx, (a, sol, p_out) in enumerate(zip(cohort, sols, patients_out)):
        N, K = sol["N"], sol["K"]
        if not isinstance(p_out, list) or len(p_out) != 2:
            errs.append(f"p{p_idx}: malformed patient entry")
            continue
        rows, drv_metrics = p_out
        if not isinstance(rows, list) or not (1 <= len(rows) <= 6) or len(rows) != len(drv_metrics):
            errs.append(f"p{p_idx}: invalid panel length {len(rows) if isinstance(rows, list) else None}")
            continue

        seen_z = set()
        weights = []
        z_list = []
        bad_panel = False
        for r_idx, (row, mvec) in enumerate(zip(rows, drv_metrics)):
            if not isinstance(row, list) or len(row) != 2:
                errs.append(f"p{p_idx} r{r_idx}: malformed row")
                bad_panel = True
                break
            labels, w = row
            if not isinstance(labels, list) or len(labels) != N:
                errs.append(f"p{p_idx} r{r_idx}: labels len != {N}")
                bad_panel = True
                break
            if any((not isinstance(v, int) or isinstance(v, bool) or v < 0 or v >= K) for v in labels):
                errs.append(f"p{p_idx} r{r_idx}: label out of range or non-int")
                bad_panel = True
                break
            if labels[0] != 0:
                errs.append(f"p{p_idx} r{r_idx}: root origin != 0")
                bad_panel = True
                break
            if not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(w) or w <= 0.0:
                errs.append(f"p{p_idx} r{r_idx}: weight must be finite and > 0")
                bad_panel = True
                break
            zb = bytes(labels)
            if zb in seen_z:
                errs.append(f"p{p_idx} r{r_idx}: duplicate labeling in panel")
                bad_panel = True
                break
            seen_z.add(zb)
            idx_h = sol["z_to_idx"].get(zb)
            if idx_h is None:
                errs.append(f"p{p_idx} r{r_idx}: reported history is INELIGIBLE (dominated)")
                bad_panel = True
                break

            # Verify all 5 driver-computed scores agree with exact reference within 1e-7
            if not isinstance(mvec, list) or len(mvec) != 5 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in mvec):
                errs.append(f"p{p_idx} r{r_idx}: malformed driver metrics")
                bad_panel = True
                break
            ref5 = [
                float(sol["mcs"][idx_h, 0]),
                float(sol["mcs"][idx_h, 1]),
                float(sol["mcs"][idx_h, 2]),
                float(sol["go"][idx_h, 0]),
                float(sol["go"][idx_h, 1]),
            ]
            max_m_diff = max(abs(float(mvec[k]) - ref5[k]) for k in range(5))
            if max_m_diff > SCORE_TOL:
                errs.append(f"p{p_idx} r{r_idx}: driver score mismatch {max_m_diff:.3e} > {SCORE_TOL}")
                bad_panel = True
                break

            z_list.append(labels)
            weights.append(float(w))

        if bad_panel:
            continue
        w_sum = sum(weights)
        if abs(w_sum - 1.0) > PROB_TOL:
            errs.append(f"p{p_idx}: weights sum {w_sum} outside 1 +/- {PROB_TOL}")
            continue

        # Reference Q at exact cohort optimum theta_star
        f_q = 3.0 * (sol["mcs"] @ theta_star) + 2.0 * sol["go"][:, 0] + sol["go"][:, 1]
        Q = log_softmax_neg(f_q)
        q_O, q_S, q_R, q_C = compute_expectations(a, sol["z"], Q)
        b_O, b_S, b_R, b_C = compute_expectations(a, np.asarray(z_list, dtype=np.uint8), np.asarray(weights, dtype=np.float64))

        e_O = math.sqrt(float(np.sum((b_O - q_O) ** 2)) / N)
        e_S = math.sqrt(float(np.sum((b_S - q_S) ** 2)) / N)
        e_R = math.sqrt(float(np.sum((b_R - q_R) ** 2)) / K)
        e_C = math.sqrt(float(np.sum((b_C - q_C) ** 2)) / N)
        patient_errs.append([e_O, e_S, e_R, e_C])

    if len(patient_errs) != len(cohort):
        return errs, max_th_diff, None, theta_star, None

    cohort_err = np.mean(np.asarray(patient_errs, dtype=np.float64), axis=0)
    risk = float(np.sum((cohort_err / RISK_SCALE) ** 8) ** (1.0 / 8.0))
    return errs, max_th_diff, cohort_err, theta_star, risk


def main():
    tmp_dir = pathlib.Path(sys.argv[1])
    log_dir = pathlib.Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    families = {}

    def record(family, name, passed, detail):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Integrity check
    int_errs = check_integrity()
    record("F8_integrity_interface_pooled_and_budget", "immutable_sha256_prefixes", len(int_errs) == 0,
           {"errors": int_errs})

    # 2. Compile independent C++ exact verifier engine into tmp_dir
    so_path = tmp_dir / "exact_engine.so"
    src_path = pathlib.Path("/tests/exact_engine.cpp")
    subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", str(src_path), "-o", str(so_path)],
        check=True,
    )
    lib = load_exact_lib(so_path)

    # 3. Generate all hidden workloads and serialize to tmp payload
    scored_cohorts = generate_scored_cohorts()
    boundary_cohorts = generate_boundary_cohorts()
    rec_audits = generate_recurrence_audits()

    payload_path = tmp_dir / "payload.json"
    cand_out_path = tmp_dir / "cand_out.json"
    det_out_path = tmp_dir / "det_out.json"

    with open(payload_path, "w") as f:
        json.dump({
            "recurrence_audits": rec_audits,
            "boundary_cohorts": boundary_cohorts,
            "scored_cohorts": scored_cohorts,
            "determinism_cohort": boundary_cohorts[1],
        }, f)

    # 4. Run candidate in fresh isolated subprocess with 1 numeric thread per process & 480s timeout
    cand_env = os.environ.copy()
    cand_env["OPENBLAS_NUM_THREADS"] = "1"
    cand_env["OMP_NUM_THREADS"] = "1"
    cand_env["MKL_NUM_THREADS"] = "1"
    cand_env["TORCH_NUM_THREADS"] = "1"
    cand_env["PYTHONDONTWRITEBYTECODE"] = "1"

    t_cand0 = time.perf_counter()
    timed_out = False
    proc_rc = 0
    try:
        proc = subprocess.run(
            ["python3", "/tests/candidate_runner.py", "full", str(payload_path), str(cand_out_path)],
            env=cand_env,
            cwd="/workspace",
            timeout=MAX_RUNTIME_SEC,
            capture_output=True,
            text=True,
        )
        proc_rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
    cand_wall = time.perf_counter() - t_cand0

    cand_data = None
    if not timed_out and cand_out_path.exists():
        try:
            with open(cand_out_path, "r") as f:
                cand_data = json.load(f)
        except Exception as exc:
            cand_data = {"ok": False, "error": f"json load failed: {exc}"}

    exec_ok = (not timed_out) and (proc_rc == 0) and (cand_data is not None) and bool(cand_data.get("ok", False))
    record("F8_integrity_interface_pooled_and_budget", "candidate_execution_clean", exec_ok, {
        "timed_out": timed_out,
        "returncode": proc_rc,
        "wall_sec": round(cand_wall, 3),
        "error": None if cand_data is None else cand_data.get("error"),
    })

    if not exec_ok:
        # Record remaining families as failed cleanly and write reward 0.0
        for fam in ["F1_organotropism_dissemination", "F2_ancestral_recurrence_cycles",
                    "F3_polytomy_multimodal_cascades", "F4_polyclonal_parallel_waves",
                    "F5_scale_boundary_cutoff_stress", "F6_simplex_calibration_extremes",
                    "F7_direct_temporal_recurrence_audits"]:
            record(fam, "skipped_due_to_candidate_failure", False, {"reason": "candidate process failed or timed out"})
        record("F8_integrity_interface_pooled_and_budget", "pooled_sla_and_max_risk", False,
               {"reason": "candidate process failed or timed out"})
        write_outputs(log_dir, cases, families)
        return

    # 5. Grade F7: Direct temporal(A, V) recurrence audits
    for (name, a, labelings), res in zip(rec_audits, cand_data["recurrence_results"]):
        _, ref_rec, _ = eval_batch_ref(lib, a, labelings)
        vals = res.get("values")
        pvals = res.get("pipeline_values")
        errs = []
        if not res.get("is_tensor"):
            errs.append("temporal did not return torch.Tensor")
        if not res.get("is_cpu"):
            errs.append("temporal tensor not on CPU")
        if not res.get("is_real_numeric"):
            errs.append("temporal tensor not real numeric dtype")
        if not res.get("shape_ok"):
            errs.append("temporal tensor shape != (B,)")
        if not res.get("unmutated"):
            errs.append("temporal mutated A or V")
        if vals is None or len(vals) != len(labelings):
            errs.append("missing/wrong length values")
        else:
            diffs = [abs(float(v) - float(r)) for v, r in zip(vals, ref_rec)]
            if any(not math.isfinite(float(v)) for v in vals) or max(diffs) > SCORE_TOL:
                errs.append(f"max recurrence error {max(diffs):.3e} > {SCORE_TOL}")
        if pvals is None or len(pvals) != len(labelings):
            errs.append("pipeline.recurrences mismatch")
        else:
            pdiffs = [abs(float(v) - float(r)) for v, r in zip(pvals, ref_rec)]
            if max(pdiffs) > SCORE_TOL:
                errs.append(f"pipeline.recurrences max error {max(pdiffs):.3e}")
        record("F7_direct_temporal_recurrence_audits", name, len(errs) == 0, {
            "B": len(labelings),
            "N": len(a["parent"]),
            "K": len(a["O"]),
            "max_ref_rec": int(np.max(ref_rec)),
            "errors": errs[:5],
        })

    # 6. Grade F8: Anti-bypass binding, immutability, native types, boundary cohorts, determinism, JSON/RAM/time
    record("F8_integrity_interface_pooled_and_budget", "upstream_module_binding", bool(cand_data.get("binding_ok")),
           {"binding_ok": bool(cand_data.get("binding_ok"))})
    record("F8_integrity_interface_pooled_and_budget", "input_non_mutation",
           len(cand_data.get("immutability_errors", [])) == 0,
           {"errors": cand_data.get("immutability_errors", [])[:5]})
    record("F8_integrity_interface_pooled_and_budget", "native_python_return_types",
           len(cand_data.get("type_errors", [])) == 0,
           {"errors": cand_data.get("type_errors", [])[:5]})

    boundary_map = {}
    for (bname, bcohort), bres in zip(boundary_cohorts, cand_data["boundary_results"]):
        berrs, bth_diff, bc_err, bth_star, brisk = validate_and_score_cohort(lib, bcohort, bres)
        boundary_map[bname] = bres
        record("F8_integrity_interface_pooled_and_budget", bname, len(berrs) == 0, {
            "theta_err": None if bth_diff is None else round(bth_diff, 6),
            "errors": berrs[:5],
        })

    # Determinism check in a second fresh process on boundary_max_P2_N30_K7_W28
    det_ok = False
    det_detail = {}
    try:
        p_det = subprocess.run(
            ["python3", "/tests/candidate_runner.py", "determinism", str(payload_path), str(det_out_path)],
            env=cand_env,
            cwd="/workspace",
            timeout=60.0,
            capture_output=True,
            text=True,
        )
        if p_det.returncode == 0 and det_out_path.exists():
            with open(det_out_path, "r") as f:
                det_data = json.load(f)
            if det_data.get("ok"):
                dres = det_data["determinism_result"]
                orig = boundary_map["boundary_max_P2_N30_K7_W28"]
                th_d = float(np.max(np.abs(np.asarray(dres["theta"]) - np.asarray(orig["theta"]))))
                # Compare marginal expectations per patient
                max_marg_d = 0.0
                for a, p1, p2 in zip(boundary_cohorts[1][1], orig["patients"], dres["patients"]):
                    z1 = np.asarray([r[0] for r in p1[0]], dtype=np.uint8)
                    w1 = np.asarray([r[1] for r in p1[0]], dtype=np.float64)
                    z2 = np.asarray([r[0] for r in p2[0]], dtype=np.uint8)
                    w2 = np.asarray([r[1] for r in p2[0]], dtype=np.float64)
                    e1 = compute_expectations(a, z1, w1)
                    e2 = compute_expectations(a, z2, w2)
                    for m1, m2 in zip(e1, e2):
                        max_marg_d = max(max_marg_d, float(np.max(np.abs(m1 - m2))))
                det_ok = (th_d <= 1e-7) and (max_marg_d <= 1e-7)
                det_detail = {"theta_diff": th_d, "max_marginal_diff": max_marg_d}
    except Exception as exc:
        det_detail = {"error": str(exc)}
    record("F8_integrity_interface_pooled_and_budget", "fresh_process_determinism", det_ok, det_detail)

    # Budget checks: JSON size <= 4 MiB, RAM <= 3 GiB, runtime <= 480s
    json_bytes = int(cand_data.get("compact_json_bytes", 0))
    record("F8_integrity_interface_pooled_and_budget", "compact_json_size_limit",
           0 < json_bytes <= MAX_JSON_BYTES,
           {"bytes": json_bytes, "limit_bytes": MAX_JSON_BYTES})

    rss_self = int(cand_data.get("peak_rss_self_kb", 0))
    rss_child = int(cand_data.get("peak_rss_children_kb", 0))
    peak_kb = max(rss_self, rss_child)
    record("F8_integrity_interface_pooled_and_budget", "memory_budget_3gib",
           peak_kb <= MAX_RAM_KB,
           {"peak_rss_self_mib": round(rss_self / 1024.0, 2),
            "peak_rss_children_mib": round(rss_child / 1024.0, 2),
            "limit_mib": 3072.0})

    elapsed = float(cand_data.get("elapsed_sec", cand_wall))
    record("F8_integrity_interface_pooled_and_budget", "runtime_budget_480s",
           elapsed <= MAX_RUNTIME_SEC and cand_wall <= MAX_RUNTIME_SEC,
           {"elapsed_sec": round(elapsed, 3), "wall_sec": round(cand_wall, 3), "limit_sec": MAX_RUNTIME_SEC})

    # 7. Grade F1..F6: 12 scored cohorts x 24 patients
    cohort_errs_all = []
    cohort_risks_all = []
    all_cohorts_valid = True

    for c_idx, (cohort, cres) in enumerate(zip(scored_cohorts, cand_data["cohort_results"])):
        fam = COHORT_FAMILIES[c_idx]
        cerrs, th_diff, c_err, th_star, risk = validate_and_score_cohort(lib, cohort, cres)
        if c_err is None or risk is None:
            all_cohorts_valid = False
            record(fam, f"cohort_{c_idx:02d}", False, {
                "theta_err": None if th_diff is None else round(th_diff, 6),
                "errors": cerrs[:8],
            })
        else:
            cohort_errs_all.append(c_err)
            cohort_risks_all.append(risk)
            passed_c = (len(cerrs) == 0) and (risk <= 1.0)
            record(fam, f"cohort_{c_idx:02d}", passed_c, {
                "theta_err": round(th_diff, 6),
                "theta_star": [round(float(x), 5) for x in th_star],
                "errors_4": [round(float(x), 5) for x in c_err],
                "cohort_risk": round(risk, 5),
                "risk_limit": 1.0,
                "issues": cerrs[:8],
            })

    # 8. Global pooled SLAs & max cohort risk
    if all_cohorts_valid and len(cohort_errs_all) == 12:
        pooled = np.mean(np.asarray(cohort_errs_all, dtype=np.float64), axis=0)
        max_risk = float(np.max(cohort_risks_all))
        pooled_ok = bool(np.all(pooled <= POOLED_MAX)) and (max_risk <= 1.0)
        headroom = ((POOLED_MAX - pooled) / POOLED_MAX * 100.0).tolist()
        record("F8_integrity_interface_pooled_and_budget", "pooled_sla_and_max_risk", pooled_ok, {
            "pooled_errors": [round(float(x), 6) for x in pooled],
            "pooled_limits": POOLED_MAX.tolist(),
            "headroom_pct": [round(float(x), 2) for x in headroom],
            "max_cohort_risk": round(max_risk, 6),
            "risk_headroom_pct": round((1.0 - max_risk) * 100.0, 2),
        })
    else:
        record("F8_integrity_interface_pooled_and_budget", "pooled_sla_and_max_risk", False, {
            "reason": "one or more cohorts failed structural/eligibility validation",
        })

    write_outputs(log_dir, cases, families)


def write_outputs(log_dir, cases, families):
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "cases": cases,
    }
    with open(log_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(log_dir / "reward.txt", "w") as f:
        f.write(f"{reward}\n")
    print(f"Verifier complete: {passed}/{total} passed -> reward={reward}")


if __name__ == "__main__":
    main()
