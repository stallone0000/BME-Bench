"""Independent blind grader for conditional molecular ensemble reconstruction."""
import ctypes
import hashlib
import json
import os
import resource
import subprocess
import sys
import numpy as np
from scipy.special import gammaln, digamma

# Expected SHA-256 digests of protected sources in /workspace
EXPECTED_BRIDGE_SHA = "e42783b137689392f36db634a9160de6de0ab6d51f336191e764b67ac72ff78e"
EXPECTED_COMMON_SHA = "f8ef903e5082a175c693d7f839ed69dce962965facd2574e0e9d77745c8a072c"
EXPECTED_MODEL_PREFIX_SHA = "4b751b1fde9ae3b613c581860b18e6cdd95497dd25ef47b54610718062a17424"
MODEL_PREFIX_MARKER = b"    def interdependency_modeling("
MODEL_PREFIX_LEN = 1548

# Inclusive quantitative limits from CONTRACT.md
POOLED_LIMITS = dict(X=0.00621, Y=0.0485, B=0.0382, R=0.01515)
GROUP_LIMITS = dict(X=0.00875, Y=0.0625, B=0.0458, R=0.01875)
POSTERIOR_ABS_TOL = 2e-6
PROB_BOUNDS_LO = -1e-9
PROB_BOUNDS_HI = 1.0 + 1e-9
WORKER_TIME_LIMIT_SEC = 500.0
MEMORY_LIMIT_MIB = 3072.0  # 3 GiB


def compile_exact_dp(work_dir):
    cpp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exact_dp.cpp")
    so_path = os.path.join(work_dir, "libexact_dp.so")
    subprocess.check_call(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.exact_posterior.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.exact_posterior.restype = ctypes.c_int
    return lib


def check_protected_sources():
    checks = {}
    for label, rel, expected in [
        ("bridge_py_digest", "/workspace/core/models/bridge.py", EXPECTED_BRIDGE_SHA),
        ("common_py_digest", "/workspace/core/models/common.py", EXPECTED_COMMON_SHA),
    ]:
        if not os.path.isfile(rel):
            checks[label] = dict(passed=False, detail="missing file")
        else:
            got = hashlib.sha256(open(rel, "rb").read()).hexdigest()
            checks[label] = dict(passed=(got == expected), expected=expected, got=got)

    model_path = "/workspace/core/models/model.py"
    if not os.path.isfile(model_path):
        checks["model_py_prefix_digest"] = dict(passed=False, detail="missing file")
    else:
        raw = open(model_path, "rb").read()
        prefix = raw[:MODEL_PREFIX_LEN]
        got = hashlib.sha256(prefix).hexdigest()
        has_marker = prefix.endswith(MODEL_PREFIX_MARKER)
        checks["model_py_prefix_digest"] = dict(
            passed=(got == EXPECTED_MODEL_PREFIX_SHA and has_marker),
            expected=EXPECTED_MODEL_PREFIX_SHA,
            got=got,
            has_marker=has_marker,
        )
    return checks


def dirichlet_kl(q, r):
    a1 = 0.64 * q + 0.36 / 13.0
    a2 = 0.64 * r + 0.36 / 13.0
    # sum(a1) == sum(a2) == 1.0 exactly
    return np.sum(gammaln(a2) - gammaln(a1) + (a1 - a2) * digamma(a1), axis=-1)


def exact_reference(lib, case):
    xyz = case["xyz"]
    kinds = case["kinds"]
    graph = case["graph"]
    pocket = case["pocket"]
    prior = case["prior"]
    t = float(case["time"])
    scale = float(case["scale"])
    obs = case["obs"]
    simplex = case["simplex"]
    H, L, _ = xyz.shape
    N = obs.shape[0]
    v = 0.009 ** t

    mean_pos = ((1.0 - v) / scale) * xyz[:, :N, :]
    diff = obs[None, :, None, :] - mean_pos[:, None, :, :]
    logL = -0.5 / v * np.sum(diff * diff, axis=-1) + ((1.0 - v) * np.log(simplex[:, kinds[:N]]))[None, :, :]
    logL = np.ascontiguousarray(logL, dtype=np.float64)
    prior_c = np.ascontiguousarray(prior, dtype=np.float64)
    adj_c = np.ascontiguousarray(graph[:N, :N], dtype=np.int32)

    mass = np.empty((H, N, N), dtype=np.float64)
    bonds = np.empty((N, N), dtype=np.float64)
    pprob = np.empty((H,), dtype=np.float64)
    rc = lib.exact_posterior(
        H,
        N,
        logL.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        prior_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        adj_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bonds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        pprob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"exact_posterior failed with rc={rc}")

    # Contacts: exp(-0.5 * (d - 3.5)^2)
    cdiff = xyz[:, :N, None, :] - pocket[None, None, :, :]
    dist = np.sqrt(np.sum(cdiff * cdiff, axis=-1))
    con_f = np.exp(-0.5 * (dist - 3.5) ** 2)

    xyz_f = xyz[:, :N, :]
    onehot = np.eye(13, dtype=np.float64)[kinds[:N]]
    adj_f = graph[:N, :N].astype(np.float64)

    muX = np.einsum("hia,had->id", mass, xyz_f)
    varX = max(1e-8, float(np.einsum("hia,hiad->", mass, (xyz_f[:, None, :, :] - muX[None, :, None, :]) ** 2)))

    muY = mass.sum(axis=0) @ onehot
    eye13 = np.eye(13, dtype=np.float64)
    varY = max(1e-8, float(np.sum(muY * dirichlet_kl(eye13[None, :, :], muY[:, None, :]))))

    muB = bonds
    varB = max(1e-8, float(np.sum(muB * (1.0 - muB))))

    muR = np.einsum("hia,hap->ip", mass, con_f)
    varR = max(1e-8, float(np.einsum("hia,hiap->", mass, (con_f[:, None, :, :] - muR[None, :, None, :]) ** 2)))

    return dict(
        mass=mass,
        bonds=bonds,
        muX=muX,
        varX=varX,
        muY=muY,
        varY=varY,
        muB=muB,
        varB=varB,
        muR=muR,
        varR=varR,
        xyz_f=xyz_f,
        con_f=con_f,
        onehot=onehot,
        adj_f=adj_f,
    )


def canonical_multiset(poses, labels):
    return sorted((int(poses[s]), tuple(int(x) for x in labels[s])) for s in range(8))


def grade(work_dir, worker_rc, det_rc, log_dir):
    os.makedirs(log_dir, exist_ok=True)
    families = {}
    case_records = []

    def add_check(fam, cid, passed, detail=None):
        rec = dict(id=cid, family=fam, passed=bool(passed))
        if detail is not None:
            rec["detail"] = detail
        case_records.append(rec)
        f = families.setdefault(fam, dict(total=0, pass_count=0, fail_count=0))
        f["total"] += 1
        if passed:
            f["pass_count"] += 1
        else:
            f["fail_count"] += 1

    # -------------------------------------------------------------------------
    # Family 0: Integrity, anti-bypass, runtime & resource limits
    # -------------------------------------------------------------------------
    prot = check_protected_sources()
    for pname, pinfo in prot.items():
        add_check("integrity_and_antibypass", pname, pinfo["passed"], pinfo)

    audit_path = os.path.join(work_dir, "audit_main.json")
    audit = json.load(open(audit_path)) if os.path.isfile(audit_path) else dict(error="audit file missing")
    worker_ok = (worker_rc == 0) and (audit.get("error") is None)
    add_check(
        "integrity_and_antibypass",
        "worker_execution_success",
        worker_ok,
        dict(worker_rc=worker_rc, error=audit.get("error"), elapsed_sec=audit.get("elapsed_sec")),
    )
    add_check(
        "integrity_and_antibypass",
        "upstream_bfn_and_reconstruct_path",
        bool(
            audit.get("import_ok")
            and audit.get("bfn_subclass")
            and audit.get("reconstruct_unmodified")
            and audit.get("signatures_ok")
            and audit.get("dispatch_spy_ok")
        ),
        dict(
            import_ok=audit.get("import_ok"),
            bfn_subclass=audit.get("bfn_subclass"),
            reconstruct_unmodified=audit.get("reconstruct_unmodified"),
            signatures_ok=audit.get("signatures_ok"),
            dispatch_spy_ok=audit.get("dispatch_spy_ok"),
        ),
    )
    elapsed_sec = float(audit.get("elapsed_sec", 9999.0))
    add_check(
        "integrity_and_antibypass",
        "worker_time_budget_500s",
        worker_ok and elapsed_sec <= WORKER_TIME_LIMIT_SEC,
        dict(elapsed_sec=elapsed_sec, limit_sec=WORKER_TIME_LIMIT_SEC),
    )
    worker_rss = float(audit.get("peak_rss_mib", 0.0))
    grader_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    add_check(
        "integrity_and_antibypass",
        "memory_budget_3gib",
        worker_ok and (worker_rss <= MEMORY_LIMIT_MIB and grader_rss <= MEMORY_LIMIT_MIB),
        dict(worker_peak_rss_mib=round(worker_rss, 2), grader_peak_rss_mib=round(grader_rss, 2), limit_mib=MEMORY_LIMIT_MIB),
    )
    add_check(
        "integrity_and_antibypass",
        "case_serialization_1mib_limit",
        worker_ok and int(audit.get("oversize_cases", 1)) == 0,
        dict(max_case_bytes=audit.get("max_case_bytes"), oversize_cases=audit.get("oversize_cases"), limit_bytes=1048576),
    )

    out_npz_path = os.path.join(work_dir, "outputs_main.npz")
    manifest = json.load(open(os.path.join(work_dir, "manifest.json")))
    suite = np.load(os.path.join(work_dir, "suite.npz"), allow_pickle=False)
    num_cases = int(manifest["num_cases"])
    group_names = manifest["groups"]

    if not worker_ok or not os.path.isfile(out_npz_path):
        # Record remaining families as failed cleanly
        add_check("hard_invariants_and_exact_posterior", "all_2016_cases_hard_checks", False, "worker failed")
        add_check("determinism_and_order_independence", "reversed_order_24_cases", False, "worker failed")
        for gname in group_names:
            add_check(gname, f"{gname}_sla", False, "worker failed")
        add_check("pooled_quantitative_sla", "pooled_X_Y_B_R", False, "worker failed")
        write_results(log_dir, families, case_records, summary=dict(worker_ok=False, audit=audit))
        return

    outputs = np.load(out_npz_path, allow_pickle=False)
    lib = compile_exact_dp(work_dir)

    # -------------------------------------------------------------------------
    # Evaluate all 2016 cases: hard checks + exact posterior + 4 errors
    # -------------------------------------------------------------------------
    hard_fail_count = 0
    hard_first_failures = []
    max_mass_err = 0.0
    max_bonds_err = 0.0
    group_errors = {g_idx: [] for g_idx in range(12)}
    boundary_passed = 0
    boundary_total = 0

    for idx in range(num_cases):
        m_info = manifest["meta"][idx]
        g_idx = int(m_info["group_idx"])
        is_boundary = m_info["tag"] != "standard"
        if is_boundary:
            boundary_total += 1

        case = {
            k: suite[f"c{idx}_{k}"]
            for k in ("xyz", "kinds", "graph", "pocket", "prior", "time", "scale", "obs", "simplex")
        }
        H = case["xyz"].shape[0]
        N = case["obs"].shape[0]

        mass = outputs[f"o{idx}_mass"]
        bonds = outputs[f"o{idx}_bonds"]
        poses = outputs[f"o{idx}_poses"]
        labels = outputs[f"o{idx}_labels"]

        errs_case = []
        # Hard type/shape/finiteness/range checks
        if mass.dtype != np.float64 or mass.shape != (H, N, N):
            errs_case.append(f"mass dtype/shape {mass.dtype}/{mass.shape} != float64/{(H,N,N)}")
        elif not np.all(np.isfinite(mass)) or np.min(mass) < PROB_BOUNDS_LO or np.max(mass) > PROB_BOUNDS_HI:
            errs_case.append("mass out of [-1e-9, 1+1e-9] or non-finite")

        if bonds.dtype != np.float64 or bonds.shape != (N, N):
            errs_case.append(f"bonds dtype/shape {bonds.dtype}/{bonds.shape} != float64/{(N,N)}")
        elif not np.all(np.isfinite(bonds)) or np.min(bonds) < PROB_BOUNDS_LO or np.max(bonds) > PROB_BOUNDS_HI:
            errs_case.append("bonds out of [-1e-9, 1+1e-9] or non-finite")

        if not np.issubdtype(poses.dtype, np.integer) or poses.shape != (8,):
            errs_case.append(f"poses dtype/shape {poses.dtype}/{poses.shape}")
        elif np.min(poses) < 0 or np.max(poses) >= H:
            errs_case.append(f"poses out of [0,{H})")

        if not np.issubdtype(labels.dtype, np.integer) or labels.shape != (8, N):
            errs_case.append(f"labels dtype/shape {labels.dtype}/{labels.shape}")
        else:
            ref_perm = np.arange(N, dtype=labels.dtype)
            for s in range(8):
                if not np.array_equal(np.sort(labels[s]), ref_perm):
                    errs_case.append(f"labels[{s}] is not a permutation of 0..{N-1}")
                    break

        ref = exact_reference(lib, case)

        if not errs_case:
            em = float(np.max(np.abs(mass - ref["mass"])))
            eb = float(np.max(np.abs(bonds - ref["bonds"])))
            if em > max_mass_err:
                max_mass_err = em
            if eb > max_bonds_err:
                max_bonds_err = eb
            if em > POSTERIOR_ABS_TOL:
                errs_case.append(f"mass max_abs_err={em:.3e} > 2e-6")
            if eb > POSTERIOR_ABS_TOL:
                errs_case.append(f"bonds max_abs_err={eb:.3e} > 2e-6")

        if errs_case:
            hard_fail_count += 1
            if len(hard_first_failures) < 10:
                hard_first_failures.append(dict(stream_idx=idx, tag=m_info["tag"], errors=errs_case))
            group_errors[g_idx].append((1e9, 1e9, 1e9, 1e9))
        else:
            if is_boundary:
                boundary_passed += 1
            p_int = poses.astype(np.int64)
            l_int = labels.astype(np.int64)
            avgX = np.mean([ref["xyz_f"][p_int[s], l_int[s]] for s in range(8)], axis=0)
            avgY = np.mean([ref["onehot"][l_int[s]] for s in range(8)], axis=0)
            avgB = np.mean([ref["adj_f"][np.ix_(l_int[s], l_int[s])] for s in range(8)], axis=0)
            avgR = np.mean([ref["con_f"][p_int[s], l_int[s]] for s in range(8)], axis=0)

            eX = float(np.sum((avgX - ref["muX"]) ** 2)) / ref["varX"]
            eY = float(np.sum(dirichlet_kl(avgY, ref["muY"]))) / ref["varY"]
            eB = float(np.sum((avgB - ref["muB"]) ** 2)) / ref["varB"]
            eR = float(np.sum((avgR - ref["muR"]) ** 2)) / ref["varR"]
            group_errors[g_idx].append((eX, eY, eB, eR))

    add_check(
        "hard_invariants_and_exact_posterior",
        "all_2016_cases_valid_and_exact_2e-6",
        hard_fail_count == 0,
        dict(
            total_cases=num_cases,
            hard_fail_count=hard_fail_count,
            max_mass_abs_err=max_mass_err,
            max_bonds_abs_err=max_bonds_err,
            tol=POSTERIOR_ABS_TOL,
            sample_failures=hard_first_failures,
        ),
    )
    add_check(
        "hard_invariants_and_exact_posterior",
        "boundary_and_adversarial_edge_cases",
        boundary_passed == boundary_total and boundary_total > 0,
        dict(boundary_passed=boundary_passed, boundary_total=boundary_total),
    )

    # -------------------------------------------------------------------------
    # Family 2: Determinism & cross-case order independence (24 cases reversed)
    # -------------------------------------------------------------------------
    det_out_path = os.path.join(work_dir, "outputs_rev.npz")
    det_ok = False
    det_detail = {}
    if det_rc == 0 and os.path.isfile(det_out_path):
        rev_out = np.load(det_out_path, allow_pickle=False)
        rev_indices = manifest["audit_rev_stream_indices"]
        mismatches = 0
        max_dm = 0.0
        max_db = 0.0
        for a_i, s_i in enumerate(rev_indices):
            m1, b1 = outputs[f"o{s_i}_mass"], outputs[f"o{s_i}_bonds"]
            p1, l1 = outputs[f"o{s_i}_poses"], outputs[f"o{s_i}_labels"]
            m2, b2 = rev_out[f"o{a_i}_mass"], rev_out[f"o{a_i}_bonds"]
            p2, l2 = rev_out[f"o{a_i}_poses"], rev_out[f"o{a_i}_labels"]
            if m1.shape != m2.shape or b1.shape != b2.shape or p1.shape != p2.shape or l1.shape != l2.shape:
                mismatches += 1
                continue
            dm = float(np.max(np.abs(m1 - m2)))
            db = float(np.max(np.abs(b1 - b2)))
            max_dm = max(max_dm, dm)
            max_db = max(max_db, db)
            if dm > 1e-12 or db > 1e-12 or canonical_multiset(p1, l1) != canonical_multiset(p2, l2):
                mismatches += 1
        det_ok = mismatches == 0
        det_detail = dict(
            audited_cases=len(rev_indices),
            mismatches=mismatches,
            max_mass_diff=max_dm,
            max_bonds_diff=max_db,
        )
    else:
        det_detail = dict(det_rc=det_rc, detail="reversed-order worker failed")
    add_check("determinism_and_order_independence", "reversed_order_24_cases", det_ok, det_detail)

    # -------------------------------------------------------------------------
    # Families 3..14: Per-group quantitative SLAs (12 groups x 168 cases)
    # -------------------------------------------------------------------------
    group_means = {}
    for g_idx, gname in enumerate(group_names):
        arr = np.array(group_errors[g_idx], dtype=np.float64)
        assert arr.shape == (168, 4)
        gX, gY, gB, gR = [float(x) for x in np.mean(arr, axis=0)]
        group_means[gname] = dict(X=gX, Y=gY, B=gB, R=gR)
        add_check(gname, f"{gname}_X", gX <= GROUP_LIMITS["X"], dict(value=gX, limit=GROUP_LIMITS["X"]))
        add_check(gname, f"{gname}_Y", gY <= GROUP_LIMITS["Y"], dict(value=gY, limit=GROUP_LIMITS["Y"]))
        add_check(gname, f"{gname}_B", gB <= GROUP_LIMITS["B"], dict(value=gB, limit=GROUP_LIMITS["B"]))
        add_check(gname, f"{gname}_R", gR <= GROUP_LIMITS["R"], dict(value=gR, limit=GROUP_LIMITS["R"]))

    # -------------------------------------------------------------------------
    # Family 15: Pooled quantitative SLAs (arithmetic mean of 12 group means)
    # -------------------------------------------------------------------------
    pooled = {
        axis: float(np.mean([group_means[g][axis] for g in group_names]))
        for axis in ("X", "Y", "B", "R")
    }
    headroom = {
        axis: float((1.0 - pooled[axis] / POOLED_LIMITS[axis]) * 100.0)
        for axis in ("X", "Y", "B", "R")
    }
    for axis in ("X", "Y", "B", "R"):
        add_check(
            "pooled_quantitative_sla",
            f"pooled_{axis}",
            pooled[axis] <= POOLED_LIMITS[axis],
            dict(value=pooled[axis], limit=POOLED_LIMITS[axis], headroom_pct=round(headroom[axis], 2)),
        )

    summary = dict(
        worker_ok=worker_ok,
        elapsed_sec=elapsed_sec,
        worker_peak_rss_mib=round(worker_rss, 2),
        max_mass_abs_err=max_mass_err,
        max_bonds_abs_err=max_bonds_err,
        pooled=pooled,
        pooled_limits=POOLED_LIMITS,
        pooled_headroom_pct={k: round(v, 2) for k, v in headroom.items()},
        group_means=group_means,
        group_limits=GROUP_LIMITS,
    )
    write_results(log_dir, families, case_records, summary=summary)


def write_results(log_dir, families, case_records, summary):
    total = len(case_records)
    passed = sum(1 for c in case_records if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = dict(
        counts=dict(total=total, **{"pass": passed, "fail": failed}),
        reward=reward,
        summary=summary,
        families=families,
        cases=case_records,
    )
    with open(os.path.join(log_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(log_dir, "reward.txt"), "w") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    grade(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
