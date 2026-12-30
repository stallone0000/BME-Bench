"""Hidden blind verifier for the rolling donor panel task (strictly from CONTRACT.md)."""
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, "/tests")
import trusted_bridge
from hidden_suite import (
    CAPS,
    DISCOVERY_MIN_ARI,
    DISCOVERY_MIN_RECALL,
    REGIME_ORDER,
    ExperimentSession,
    build_experiment_specs,
    build_validity_probes,
)

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
EXPECTED_BRIDGE_SHA256 = "7580cdb548437290bad54133af44c3119bd64241f7aad5ee2bc34d7f5d46d7a0"
EXPECTED_ENGINE_SHA256 = "c6743c6ac4aa4cef2bfc93859daf2bf801a5472546cb5824c50697f4b60c0654"
OVERALL_BUDGET_SEC = 960.0
PROBE_TIMEOUT_SEC = 60.0
SCORED_CALL_TIMEOUT_SEC = 120.0
MAX_COMBINED_MEM_MIB = 3072.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_workspace():
    snap = {}
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fn in sorted(files):
            if fn.endswith(".pyc") or fn.endswith(".pyo"):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, WORKSPACE)
            if os.path.islink(full):
                snap[rel] = ("symlink", os.readlink(full))
            else:
                snap[rel] = ("file", sha256_file(full))
    return snap


def run_isolated_call(module_name, data, timeout_sec, scratch_root):
    """
    Execute cluster.initialize or consensus.resolve in a fresh Python subprocess
    with ONLY that single module copied to a fresh temporary working directory.
    Returns (result_tuple, worker_peak_rss_kib, elapsed_sec).
    """
    call_dir = tempfile.mkdtemp(prefix=f"call_{module_name}_", dir=scratch_root)
    workdir = os.path.join(call_dir, "work")
    io_dir = os.path.join(call_dir, "io")
    os.makedirs(workdir, exist_ok=True)
    os.makedirs(io_dir, exist_ok=True)

    try:
        src_mod = os.path.join(WORKSPACE, f"{module_name}.py")
        shutil.copyfile(src_mod, os.path.join(workdir, f"{module_name}.py"))

        in_path = os.path.join(io_dir, "in.npz")
        out_path = os.path.join(io_dir, "out.bin")
        meta_path = os.path.join(io_dir, "meta.json")
        np.savez(in_path, **data)

        env = {
            "PATH": os.environ.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"),
            "HOME": workdir,
            "TMPDIR": workdir,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONHASHSEED": "0",
        }
        cmd = [
            sys.executable,
            "-I",
            "/tests/isolated_worker.py",
            module_name,
            workdir,
            in_path,
            out_path,
            meta_path,
        ]

        t0 = time.monotonic()
        error_log = tempfile.TemporaryFile(dir=io_dir)
        proc = subprocess.Popen(
            cmd,
            cwd=workdir,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=error_log,
        )
        deadline = t0 + max(1.0, float(timeout_sec))
        rusage = None
        status = None
        while True:
            pid, st, ru = os.wait4(proc.pid, os.WNOHANG)
            if pid != 0:
                status = st
                rusage = ru
                break
            if time.monotonic() > deadline:
                proc.kill()
                try:
                    _, st, ru = os.wait4(proc.pid, 0)
                    rusage = ru
                except ChildProcessError:
                    pass
                raise TimeoutError(f"{module_name} exceeded timeout {timeout_sec:.1f}s")
            time.sleep(0.01)

        elapsed = time.monotonic() - t0
        error_log.seek(max(0, error_log.tell()-4096))
        stderr_bytes = error_log.read()
        error_log.close()

        exit_code = os.waitstatus_to_exitcode(status)
        if exit_code != 0:
            err_tail = stderr_bytes.decode("utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"{module_name} exited with code {exit_code}: {err_tail}")

        worker_rss_kib = int(rusage.ru_maxrss) if rusage is not None else 0
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as mf:
                meta = json.load(mf)
            worker_rss_kib = max(worker_rss_kib, int(meta.get("self_rss_kib", 0)), int(meta.get("child_rss_kib", 0)))

        n_rows, n_loci = data["alt"].shape
        k = int(data["k"])
        if module_name == "cluster":
            shapes = [(k, n_loci), (n_rows,), (k,)]
        else:
            shapes = [(k, n_loci), (n_rows, k * (k + 1) // 2)]

        with open(out_path, "rb") as f:
            raw = f.read()
        expected_bytes = sum(int(np.prod(s)) * 8 for s in shapes)
        if len(raw) != expected_bytes:
            raise ValueError(f"{module_name} output size {len(raw)} != expected {expected_bytes}")

        arrays = []
        off = 0
        for s in shapes:
            count = int(np.prod(s))
            arr = np.frombuffer(raw, dtype="<f8", count=count, offset=off).reshape(s).copy()
            off += count * 8
            arrays.append(arr)
        return tuple(arrays), worker_rss_kib, elapsed
    finally:
        shutil.rmtree(call_dir, ignore_errors=True)


def check_determinism(first, second):
    for idx, (a, b) in enumerate(zip(first, second)):
        diff = np.abs(a - b)
        tol = 1e-6 * (1.0 + np.abs(b))
        bad = diff > tol
        if bad.any():
            max_excess = float(np.max(diff - tol))
            return False, f"output[{idx}] failed determinism check (max excess {max_excess:.3e})"
    return True, "ok"


def compute_discovery_metrics(true_is_singlet, true_donor, labels, k):
    """Exact contingency table, linear_sum_assignment(-C), min recall, and exact ARI."""
    s_true = true_donor[true_is_singlet]
    s_pred = labels[true_is_singlet].astype(np.int64)
    c_mat = np.zeros((k, k), dtype=np.int64)
    np.add.at(c_mat, (s_true, s_pred), 1)
    row_ind, col_ind = linear_sum_assignment(-c_mat)
    assert np.array_equal(row_ind, np.arange(k))
    perm = col_ind.astype(np.int64)

    row_sums = c_mat.sum(axis=1)
    recalls = c_mat[np.arange(k), perm] / row_sums
    min_recall = float(recalls.min())

    def comb2(arr):
        arr64 = np.asarray(arr, dtype=np.float64)
        return arr64 * (arr64 - 1.0) / 2.0

    j_val = float(comb2(c_mat).sum())
    a_val = float(comb2(c_mat.sum(axis=1)).sum())
    d_val = float(comb2(c_mat.sum(axis=0)).sum())
    t_val = float(c_mat.sum())
    bt = t_val * (t_val - 1.0) / 2.0
    e_val = (a_val * d_val) / bt if bt > 0 else 0.0
    denom = 0.5 * (a_val + d_val) - e_val
    ari = float((j_val - e_val) / denom) if denom != 0 else 1.0
    return perm, min_recall, ari


def pair_column_index(k, a, b):
    """Map unordered distinct profile pair (a, b) to 0-based index among K(K-1)/2 pairs."""
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    return (lo * (2 * k - lo - 1)) // 2 + (hi - lo - 1)


def compute_lane_errors(dosage, prob, true_dosage, is_doublet, true_singlet_donor, true_doublet_pair, perm, k):
    """Compute the 5 exact CONTRACT.md lane error axes."""
    # Map predicted profiles into truth order via perm: profile index for true donor i is perm[i]
    mapped_dosage = dosage[perm, :]
    dosage_rms = float(np.sqrt(np.mean((mapped_dosage - true_dosage) ** 2)))

    sing_mask = ~is_doublet
    true_s_cols = perm[true_singlet_donor[sing_mask]]
    p_true_s = prob[sing_mask, true_s_cols]
    singlet_rms = float(np.sqrt(np.mean((1.0 - p_true_s) ** 2)))

    doub_mask = is_doublet
    sing_mass_on_doub = prob[doub_mask, :k].sum(axis=1)
    escape_rms = float(np.sqrt(np.mean(sing_mass_on_doub ** 2)))

    d_pairs = true_doublet_pair[doub_mask]
    mapped_a = perm[d_pairs[:, 0]]
    mapped_b = perm[d_pairs[:, 1]]
    true_pair_idx = pair_column_index(k, mapped_a, mapped_b)

    p_true_pair = prob[doub_mask, k + true_pair_idx]
    doublet_nll = float(np.sqrt(np.mean(-np.log(np.maximum(p_true_pair, 1e-12)))))

    pred_pair_idx = np.argmax(prob[doub_mask, k:], axis=1)
    pair_err = float(np.sqrt(np.mean(pred_pair_idx != true_pair_idx)))

    return {
        "dosage": dosage_rms,
        "singlet": singlet_rms,
        "escape": escape_rms,
        "doublet": doublet_nll,
        "pair": pair_err,
    }


def probe_project_binary_parity(compiled_bin, data, result):
    """Verify /usr/local/bin/project agrees byte-for-byte with freshly compiled engine."""
    n, l = data["alt"].shape
    k = int(data["k"])
    start, w, lock = result
    start = trusted_bridge.check(start, (k, l), 0.001, 0.999)
    w = trusted_bridge.check(w, (n,))
    lock = trusted_bridge.check(lock, (k,))
    raw = (
        data["alt"].tobytes()
        + data["ref"].tobytes()
        + lock.astype("u1").tobytes()
        + w.astype("<f4").tobytes()
        + start.astype("<f4").tobytes()
    )
    out_fresh = subprocess.check_output([compiled_bin, str(n), str(k), str(l)], input=raw, timeout=30)
    out_inst = subprocess.check_output(["/usr/local/bin/project", str(n), str(k), str(l)], input=raw, timeout=30)
    return out_fresh == out_inst


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    t_start = time.monotonic()
    scratch_root = tempfile.mkdtemp(prefix="bme144_verifier_")

    cases = []
    families = {}
    metrics_summary = {"experiments": {}, "regimes": {}, "pooled": {}}
    max_worker_rss_kib = 0

    def record_case(family, case_id, passed, detail=""):
        cases.append({"family": family, "id": case_id, "pass": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    try:
        # ------------------------------------------------------------------
        # 1. Pre-run workspace integrity & fresh engine compilation
        # ------------------------------------------------------------------
        pre_snapshot = snapshot_workspace()

        bridge_path = os.path.join(WORKSPACE, "bridge.py")
        engine_path = os.path.join(WORKSPACE, "engine.rs")
        cluster_path = os.path.join(WORKSPACE, "cluster.py")
        consensus_path = os.path.join(WORKSPACE, "consensus.py")

        bridge_ok = (
            os.path.isfile(bridge_path)
            and not os.path.islink(bridge_path)
            and sha256_file(bridge_path) == EXPECTED_BRIDGE_SHA256
        )
        record_case("integrity", "bridge_sha256", bridge_ok, "" if bridge_ok else "bridge.py modified or missing")

        engine_ok = (
            os.path.isfile(engine_path)
            and not os.path.islink(engine_path)
            and sha256_file(engine_path) == EXPECTED_ENGINE_SHA256
        )
        record_case("integrity", "engine_sha256", engine_ok, "" if engine_ok else "engine.rs modified or missing")

        mods_ok = (
            os.path.isfile(cluster_path)
            and not os.path.islink(cluster_path)
            and os.path.isfile(consensus_path)
            and not os.path.islink(consensus_path)
        )
        record_case("integrity", "submission_files_present", mods_ok, "" if mods_ok else "missing cluster.py or consensus.py")

        compiled_bin = os.path.join(scratch_root, "fresh_project")
        try:
            subprocess.check_call(
                ["rustc", "--edition=2021", "-O", "/tests/trusted_engine.rs", "-o", compiled_bin],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=60,
            )
            compile_ok = True
            compile_msg = ""
        except Exception as exc:
            compile_ok = False
            compile_msg = str(exc)
        record_case("integrity", "fresh_engine_compile", compile_ok, compile_msg)

        # Synthetic parity probe (exact ties, locks, zero reliability)
        parity_ok = False
        parity_msg = ""
        if compile_ok and os.path.isfile("/usr/local/bin/project"):
            try:
                syn_alt = np.array([[1, 0, 2, 0], [0, 1, 0, 2], [1, 1, 1, 1], [0, 0, 1, 1]], dtype=np.uint8)
                syn_ref = np.array([[0, 1, 0, 2], [1, 0, 2, 0], [1, 1, 1, 1], [2, 1, 0, 0]], dtype=np.uint8)
                syn_data = {"alt": syn_alt, "ref": syn_ref, "k": 4}
                syn_start = np.array([
                    [0.9, 0.1, 0.9, 0.1],
                    [0.1, 0.9, 0.1, 0.9],
                    [0.5, 0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.5, 0.5],  # exact tie with row 2
                ], dtype=np.float64)
                syn_w = np.array([1.0, 0.0, 0.5, 1.0], dtype=np.float64)
                syn_lock = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
                parity_ok = probe_project_binary_parity(compiled_bin, syn_data, (syn_start, syn_w, syn_lock))
                if not parity_ok:
                    parity_msg = "/usr/local/bin/project output diverged from freshly compiled engine"
            except Exception as exc:
                parity_msg = str(exc)
        else:
            parity_msg = "missing /usr/local/bin/project or compile failed"
        record_case("integrity", "installed_project_parity", parity_ok, parity_msg)

        # Abort early only if basic compilation or files are broken
        can_run_candidate = mods_ok and compile_ok

        # ------------------------------------------------------------------
        # 2. Validity and determinism probes
        # ------------------------------------------------------------------
        probes = build_validity_probes()
        probe_zero_stats = None

        if can_run_candidate:
            # Probe 1: discovery zero rate (repeated twice for determinism)
            try:
                res1, rss1, _ = run_isolated_call("cluster", probes["disc_zero"], PROBE_TIMEOUT_SEC, scratch_root)
                max_worker_rss_kib = max(max_worker_rss_kib, rss1)
                _, probe_zero_stats = trusted_bridge.project(probes["disc_zero"], res1, executable=compiled_bin)
                parity_p1 = probe_project_binary_parity(compiled_bin, probes["disc_zero"], res1) if parity_ok else False
                record_case("probes", "discovery_zero_rate_valid", True, "")
                record_case("probes", "discovery_zero_rate_engine_parity", parity_p1, "" if parity_p1 else "parity mismatch")

                res2, rss2, _ = run_isolated_call("cluster", probes["disc_zero"], PROBE_TIMEOUT_SEC, scratch_root)
                max_worker_rss_kib = max(max_worker_rss_kib, rss2)
                det_ok, det_msg = check_determinism(res1, res2)
                record_case("probes", "discovery_zero_rate_determinism", det_ok, det_msg)
            except Exception as exc:
                record_case("probes", "discovery_zero_rate_valid", False, str(exc))
                record_case("probes", "discovery_zero_rate_engine_parity", False, "skipped")
                record_case("probes", "discovery_zero_rate_determinism", False, "skipped")

            # Probe 2: discovery nonzero rate
            try:
                res_nz, rss_nz, _ = run_isolated_call("cluster", probes["disc_nonzero"], PROBE_TIMEOUT_SEC, scratch_root)
                max_worker_rss_kib = max(max_worker_rss_kib, rss_nz)
                trusted_bridge.project(probes["disc_nonzero"], res_nz, executable=compiled_bin)
                record_case("probes", "discovery_nonzero_rate_valid", True, "")
            except Exception as exc:
                record_case("probes", "discovery_nonzero_rate_valid", False, str(exc))

            # Probe 3: readout with projected counts including zeros (repeated twice for determinism)
            if probe_zero_stats is not None:
                try:
                    k_p = probes["readout"]["k"]
                    w_p = probes["readout"]["alt"].shape[1] // 2
                    zeros_p = np.zeros((k_p, w_p), dtype=np.float64)
                    read_in = dict(
                        probes["readout"],
                        count=np.hstack((probe_zero_stats["count"][:, w_p:], zeros_p)),
                        total=np.hstack((probe_zero_stats["total"][:, w_p:], zeros_p)),
                    )
                    assert (read_in["total"][:, :w_p] == 0).any(), "probe left block must include zero totals"
                    assert (read_in["total"][:, w_p:] == 0).all(), "probe right block must be zero"

                    r1, rss_r1, _ = run_isolated_call("consensus", read_in, PROBE_TIMEOUT_SEC, scratch_root)
                    max_worker_rss_kib = max(max_worker_rss_kib, rss_r1)
                    _, prob_r1 = trusted_bridge.validate(read_in, r1)
                    record_case("probes", "readout_with_zeros_valid", True, "")

                    r2, rss_r2, _ = run_isolated_call("consensus", read_in, PROBE_TIMEOUT_SEC, scratch_root)
                    max_worker_rss_kib = max(max_worker_rss_kib, rss_r2)
                    trusted_bridge.validate(read_in, r2)
                    det_r_ok, det_r_msg = check_determinism(r1, r2)
                    record_case("probes", "readout_with_zeros_determinism", det_r_ok, det_r_msg)

                    # Follow-up transfer check on probe output
                    next_stats, _ = trusted_bridge.retain(read_in, r1[0], prob_r1)
                    read_in2 = dict(probes["readout"], **next_stats)
                    r3, rss_r3, _ = run_isolated_call("consensus", read_in2, PROBE_TIMEOUT_SEC, scratch_root)
                    max_worker_rss_kib = max(max_worker_rss_kib, rss_r3)
                    trusted_bridge.validate(read_in2, r3)
                    record_case("probes", "readout_post_transfer_valid", True, "")
                except Exception as exc:
                    record_case("probes", "readout_with_zeros_valid", False, str(exc))
                    record_case("probes", "readout_with_zeros_determinism", False, "skipped")
                    record_case("probes", "readout_post_transfer_valid", False, "skipped")
            else:
                record_case("probes", "readout_with_zeros_valid", False, "discovery zero probe failed")
                record_case("probes", "readout_with_zeros_determinism", False, "skipped")
                record_case("probes", "readout_post_transfer_valid", False, "skipped")
        else:
            for cid in (
                "discovery_zero_rate_valid",
                "discovery_zero_rate_engine_parity",
                "discovery_zero_rate_determinism",
                "discovery_nonzero_rate_valid",
                "readout_with_zeros_valid",
                "readout_with_zeros_determinism",
                "readout_post_transfer_valid",
            ):
                record_case("probes", cid, False, "prerequisite failed")

        # ------------------------------------------------------------------
        # 3. 24 Independent Scored Experiments (4 Regimes x 6)
        # ------------------------------------------------------------------
        specs = build_experiment_specs()
        regime_exp_metrics = {r: [] for r in REGIME_ORDER}
        all_exp_metrics = []
        budget_exhausted = False

        for spec in specs:
            if not can_run_candidate or budget_exhausted:
                record_case(spec.regime, f"{spec.exp_id}_execution", False, "skipped due to earlier failure or budget")
                continue

            remaining = OVERALL_BUDGET_SEC - (time.monotonic() - t_start)
            if remaining <= 2.0:
                budget_exhausted = True
                record_case(spec.regime, f"{spec.exp_id}_execution", False, "overall 960s budget exhausted")
                continue

            try:
                session = ExperimentSession(spec)
                disc_data, true_is_singlet, true_donor = session.build_discovery()
                call_to = min(SCORED_CALL_TIMEOUT_SEC, remaining)
                disc_res, rss_d, dt_d = run_isolated_call("cluster", disc_data, call_to, scratch_root)
                max_worker_rss_kib = max(max_worker_rss_kib, rss_d)

                labels, stats = trusted_bridge.project(disc_data, disc_res, executable=compiled_bin)
                perm, min_recall, ari = compute_discovery_metrics(true_is_singlet, true_donor, labels, spec.k)

                rec_ok = min_recall >= DISCOVERY_MIN_RECALL
                ari_ok = ari >= DISCOVERY_MIN_ARI
                record_case(
                    spec.regime,
                    f"{spec.exp_id}_discovery_floors",
                    rec_ok and ari_ok,
                    f"min_recall={min_recall:.4f} (>={DISCOVERY_MIN_RECALL}), ari={ari:.4f} (>={DISCOVERY_MIN_ARI})",
                )

                # Initial carried stats for Lane 1: right half of discovery stats -> left half, zeros -> right half
                w = spec.l // 2
                zeros_w = np.zeros((spec.k, w), dtype=np.float64)
                carried = {
                    "count": np.hstack((stats["count"][:, w:], zeros_w)),
                    "total": np.hstack((stats["total"][:, w:], zeros_w)),
                }

                lane_metrics = []
                lane_times = []
                retained = None
                for lane_num in range(1, 5):
                    remaining = OVERALL_BUDGET_SEC - (time.monotonic() - t_start)
                    if remaining <= 2.0:
                        budget_exhausted = True
                        raise TimeoutError("overall 960s budget exhausted before lane")

                    # Strictly online: generate next lane AFTER previous commit!
                    lane_base, true_dosage, is_doublet, true_s_donor, true_d_pair = session.generate_lane(lane_num, retained)
                    lane_input = dict(lane_base, **carried)
                    call_to = min(SCORED_CALL_TIMEOUT_SEC, remaining)
                    lane_res, rss_l, dt_l = run_isolated_call("consensus", lane_input, call_to, scratch_root)
                    max_worker_rss_kib = max(max_worker_rss_kib, rss_l)
                    lane_times.append(dt_l)

                    dosage, prob = trusted_bridge.validate(lane_input, lane_res)
                    errs = compute_lane_errors(
                        dosage, prob, true_dosage, is_doublet, true_s_donor, true_d_pair, perm, spec.k
                    )
                    lane_metrics.append(errs)

                    if lane_num < 4:
                        carried, retained = trusted_bridge.retain(lane_input, dosage, prob)

                exp_avg = {
                    ax: float(np.mean([lm[ax] for lm in lane_metrics]))
                    for ax in ("dosage", "singlet", "escape", "doublet", "pair")
                }
                regime_exp_metrics[spec.regime].append(exp_avg)
                all_exp_metrics.append(exp_avg)
                metrics_summary["experiments"][spec.exp_id] = {
                    "regime": spec.regime,
                    "min_recall": min_recall,
                    "ari": ari,
                    "errors": exp_avg,
                    "lanes": lane_metrics,
                    "disc_sec": round(dt_d, 3),
                    "lane_sec": [round(x, 3) for x in lane_times],
                }
                record_case(spec.regime, f"{spec.exp_id}_execution", True, "4 lanes completed")
            except Exception as exc:
                record_case(spec.regime, f"{spec.exp_id}_execution", False, str(exc))

        # ------------------------------------------------------------------
        # 4. Regime & Pooled Cap Checks (inclusive max, no rounding)
        # ------------------------------------------------------------------
        axes = ("dosage", "singlet", "escape", "doublet", "pair")
        for reg in REGIME_ORDER:
            exps = regime_exp_metrics[reg]
            if len(exps) == 6:
                reg_avg = {ax: float(np.mean([e[ax] for e in exps])) for ax in axes}
                metrics_summary["regimes"][reg] = reg_avg
                for ax in axes:
                    val = reg_avg[ax]
                    cap = CAPS[reg][ax]
                    ok = val <= cap
                    hr = 100.0 * (1.0 - val / cap)
                    record_case(reg, f"{reg.lower()}_{ax}_cap", ok, f"{val:.6f} <= {cap:.6f} (headroom {hr:+.2f}%)")
            else:
                for ax in axes:
                    record_case(reg, f"{reg.lower()}_{ax}_cap", False, f"only {len(exps)}/6 experiments completed")

        if len(all_exp_metrics) == 24:
            pooled_avg = {ax: float(np.mean([e[ax] for e in all_exp_metrics])) for ax in axes}
            metrics_summary["pooled"] = pooled_avg
            for ax in axes:
                val = pooled_avg[ax]
                cap = CAPS["Pooled"][ax]
                ok = val <= cap
                hr = 100.0 * (1.0 - val / cap)
                record_case("Pooled", f"pooled_{ax}_cap", ok, f"{val:.6f} <= {cap:.6f} (headroom {hr:+.2f}%)")
        else:
            for ax in axes:
                record_case("Pooled", f"pooled_{ax}_cap", False, f"only {len(all_exp_metrics)}/24 experiments completed")

        # ------------------------------------------------------------------
        # 5. Post-run workspace invariance & resource limits
        # ------------------------------------------------------------------
        post_snapshot = snapshot_workspace()
        ws_unchanged = post_snapshot == pre_snapshot
        record_case("resources", "workspace_unchanged", ws_unchanged, "" if ws_unchanged else "workspace mutated during verification")

        elapsed_total = time.monotonic() - t_start
        time_ok = elapsed_total <= OVERALL_BUDGET_SEC
        record_case("resources", "wall_time_budget", time_ok, f"{elapsed_total:.2f}s <= {OVERALL_BUDGET_SEC:.1f}s")

        verifier_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        combined_mem_mib = (verifier_rss_kib + max_worker_rss_kib) / 1024.0
        mem_ok = combined_mem_mib <= MAX_COMBINED_MEM_MIB
        record_case(
            "resources",
            "combined_memory_budget",
            mem_ok,
            f"{combined_mem_mib:.1f} MiB (verifier {verifier_rss_kib/1024.0:.1f} + worker {max_worker_rss_kib/1024.0:.1f}) <= {MAX_COMBINED_MEM_MIB:.1f} MiB",
        )

        total_cases = len(cases)
        pass_cases = sum(1 for c in cases if c["pass"])
        fail_cases = total_cases - pass_cases
        reward = 1.0 if (total_cases > 0 and fail_cases == 0) else 0.0

        results = {
            "counts": {"total": total_cases, "pass": pass_cases, "fail": fail_cases},
            "families": families,
            "cases": cases,
            "metrics": metrics_summary,
            "resources": {
                "elapsed_sec": round(elapsed_total, 3),
                "verifier_peak_rss_mib": round(verifier_rss_kib / 1024.0, 2),
                "max_worker_peak_rss_mib": round(max_worker_rss_kib / 1024.0, 2),
                "combined_peak_rss_mib": round(combined_mem_mib, 2),
            },
            "reward": reward,
        }
        with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
            f.write(f"{reward:.1f}\n")

        print(f"VERIFICATION COMPLETE: pass={pass_cases}/{total_cases} reward={reward:.1f} elapsed={elapsed_total:.1f}s mem={combined_mem_mib:.1f}MiB")
    except Exception:
        tb = traceback.format_exc()
        err_res = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "fatal", "id": "verifier_crash", "pass": False, "detail": tb[-1500:]}],
            "reward": 0.0,
        }
        with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
            json.dump(err_res, f, indent=2)
        with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
            f.write("0.0\n")
        print(tb, file=sys.stderr)
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)


if __name__ == "__main__":
    main()
