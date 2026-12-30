"""Independent blind hidden verifier orchestrator for BME-Bench."""
import hashlib
import json
import os
import pickle
import struct
import subprocess
import sys
import time
import traceback
import numpy as np

import reference_instrument as ref
import regimes as reg

WORKSPACE = "/workspace"
RESULTS_PATH = "/logs/verifier/results.json"
REWARD_PATH = "/logs/verifier/reward.txt"
TIME_LIMIT_SEC = 570.0
MEM_LIMIT_MIB = 3072.0  # 3 GiB total


def _read_exact(fd, n):
    chunks = []
    got = 0
    while got < n:
        chunk = os.read(fd, n - got)
        if not chunk:
            raise EOFError("Worker pipe closed unexpectedly")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _recv_obj(fd):
    hdr = _read_exact(fd, 8)
    (size,) = struct.unpack("!Q", hdr)
    return pickle.loads(_read_exact(fd, size))


def _send_obj(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        sent += os.write(fd, view[sent:])


def _self_mem_kib():
    try:
        with open("/proc/self/smaps_rollup", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except Exception:
        pass
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def _snapshot_dir(root):
    snap = {}
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in sorted(dirs) if d != "__pycache__"]
        for fn in sorted(files):
            if fn.endswith(".pyc"):
                continue
            p = os.path.join(base, fn)
            rel = os.path.relpath(p, root)
            try:
                st = os.lstat(p)
                if os.path.isfile(p) and not os.path.islink(p):
                    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                    snap[rel] = ("file", st.st_size, h)
                else:
                    snap[rel] = ("other", st.st_mode)
            except Exception as exc:
                snap[rel] = ("err", str(exc))
    return snap


class PersistentWorker:
    def __init__(self, script_path, workspace):
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        self.proc = subprocess.Popen(
            [sys.executable, script_path, str(self.p2c_r), str(self.c2p_w), workspace],
            pass_fds=(self.p2c_r, self.c2p_w),
            cwd=workspace,
            env=env,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)
        self.peak_rss_kib = 0
        self.stdout_violations = []
        init_res = _recv_obj(self.c2p_r)
        self.peak_rss_kib = max(self.peak_rss_kib, int(init_res.get("rss_kib", 0)))
        if init_res.get("stdout"):
            self.stdout_violations.append(f"import stdout: {init_res['stdout'][:120]!r}")
        if not init_res.get("ok"):
            raise RuntimeError(f"Worker {os.path.basename(script_path)} init failed:\n{init_res.get('error')}")

    def call(self, payload):
        _send_obj(self.p2c_w, payload)
        res = _recv_obj(self.c2p_r)
        self.peak_rss_kib = max(self.peak_rss_kib, int(res.get("rss_kib", 0)))
        if res.get("stdout"):
            self.stdout_violations.append(f"call stdout: {res['stdout'][:120]!r}")
        return res

    def close(self):
        try:
            _send_obj(self.p2c_w, {"cmd": "quit"})
        except Exception:
            pass
        for fd in (self.p2c_w, self.c2p_r):
            try:
                os.close(fd)
            except Exception:
                pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
            self.proc.wait()


def run_study_pipeline(w1, w2, trace, cal, study):
    r1 = w1.call({"trace": trace, "calibration": cal})
    if not r1.get("ok"):
        return False, None, f"Stage-1 measure error: {r1.get('error')}"
    r2 = w2.call({
        "location": r1["location"],
        "uncertainty": r1["uncertainty"],
        "study": study,
    })
    if not r2.get("ok"):
        return False, None, f"Stage-2 recover error: {r2.get('error')}"
    return True, r2["x"], None


def main():
    t0 = time.monotonic()
    cases = []
    families = {}
    regime_metrics_all = {}
    pooled_metrics = {}
    fatal_error = None

    def add_case(family, name, passed, detail=None):
        cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail or {},
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["passed"] = False

    w1 = None
    w2 = None
    ws_before = _snapshot_dir(WORKSPACE)
    tests_dir = os.path.dirname(os.path.abspath(__file__))

    try:
        # 1. Static integrity & boundary checks
        ok_int, int_issues = ref.verify_workspace_integrity(WORKSPACE)
        add_case(
            "integrity_and_boundary",
            "workspace_file_integrity",
            ok_int,
            {"issues": int_issues},
        )
        if not ok_int:
            raise RuntimeError("Workspace integrity failed: " + "; ".join(int_issues))

        # 2. Launch isolated Stage-1 and Stage-2 persistent workers
        w1 = PersistentWorker(os.path.join(tests_dir, "worker_stage1.py"), WORKSPACE)
        w2 = PersistentWorker(os.path.join(tests_dir, "worker_stage2.py"), WORKSPACE)
        add_case("integrity_and_boundary", "two_process_worker_launch", True, {})

        enc = ref.ReferenceEncoder()

        # 3. Edge-case & interface robustness checks
        edge_studies = reg.build_edge_studies(enc)
        for ename, (trace, cal, study, tb) in edge_studies:
            ok_run, x_hat, err = run_study_pipeline(w1, w2, trace, cal, study)
            if not ok_run:
                add_case("edge_and_determinism", ename, False, {"error": err})
            else:
                _, _, _, xyz_p = ref.render(enc, x_hat, study)
                phys_ok, pstats = ref.check_physical_limits(x_hat, xyz_p)
                add_case(
                    "edge_and_determinism",
                    ename,
                    phys_ok,
                    {"physical_limits": pstats},
                )

        # 4. All 12 hidden regimes (4 studies x B=48 beats each)
        regimes_data = reg.build_all_regimes(enc)
        canary_inputs = []
        canary_outputs = []

        for r_idx, (r_name, studies) in enumerate(regimes_data):
            study_metrics = []
            regime_phys_ok = True
            regime_run_ok = True
            study_errors = []
            worst_phys = {}

            for s_idx, (trace, cal, study, tb) in enumerate(studies):
                if time.monotonic() - t0 > TIME_LIMIT_SEC:
                    raise TimeoutError(f"Exceeded {TIME_LIMIT_SEC}s wall-clock limit")
                ok_run, x_hat, err = run_study_pipeline(w1, w2, trace, cal, study)
                if not ok_run:
                    regime_run_ok = False
                    study_errors.append(f"s{s_idx}: {err}")
                    continue

                if (r_idx == 1 and s_idx == 0) or (r_idx == 6 and s_idx == 1):
                    canary_inputs.append((f"{r_name}_s{s_idx}", trace, cal, study))
                    canary_outputs.append(x_hat.copy())

                m, phys_ok, pstats = ref.score_study(enc, x_hat, tb, study)
                study_metrics.append(m)
                if not phys_ok:
                    regime_phys_ok = False
                    study_errors.append(f"s{s_idx} physical violation: {pstats}")
                if not worst_phys:
                    worst_phys = dict(pstats)
                else:
                    worst_phys["max_abs_x"] = max(worst_phys["max_abs_x"], pstats["max_abs_x"])
                    worst_phys["max_disp_mm"] = max(worst_phys["max_disp_mm"], pstats["max_disp_mm"])
                    worst_phys["max_step_mm"] = max(worst_phys["max_step_mm"], pstats["max_step_mm"])
                    worst_phys["min_facet_dot"] = min(worst_phys["min_facet_dot"], pstats["min_facet_dot"])

            if regime_run_ok and len(study_metrics) == 4:
                rm = {k: float(np.mean([sm[k] for sm in study_metrics])) for k in ref.METRIC_KEYS}
                regime_metrics_all[r_name] = rm
                failed_metrics = {
                    k: {"value": rm[k], "limit": ref.REGIME_LIMITS[k]}
                    for k in ref.METRIC_KEYS
                    if rm[k] > ref.REGIME_LIMITS[k]
                }
                add_case(
                    r_name,
                    f"{r_name}_physical_limits",
                    regime_phys_ok,
                    {"worst_physical": worst_phys, "errors": study_errors},
                )
                add_case(
                    r_name,
                    f"{r_name}_accuracy_limits",
                    len(failed_metrics) == 0,
                    {"metrics": rm, "failed_metrics": failed_metrics},
                )
            else:
                add_case(
                    r_name,
                    f"{r_name}_execution",
                    False,
                    {"errors": study_errors},
                )

        # 5. Determinism & zero cross-study learning check (reversed order replay)
        if len(canary_inputs) == 2:
            det_ok = True
            det_diffs = {}
            for (cname, trace, cal, study), orig_x in zip(reversed(canary_inputs), reversed(canary_outputs)):
                ok_run, x_rep, err = run_study_pipeline(w1, w2, trace, cal, study)
                if not ok_run:
                    det_ok = False
                    det_diffs[cname] = {"error": err}
                else:
                    max_diff = float(np.max(np.abs(x_rep - orig_x)))
                    det_diffs[cname] = {"max_abs_diff": max_diff}
                    if max_diff > 1e-10:
                        det_ok = False
            add_case("edge_and_determinism", "determinism_and_no_cross_study_state", det_ok, det_diffs)
        else:
            add_case("edge_and_determinism", "determinism_and_no_cross_study_state", False, {"error": "canaries not reached"})

        # 6. Pooled SLA across all 12 regimes
        if len(regime_metrics_all) == len(reg.REGIME_SPECS):
            for k in ref.METRIC_KEYS:
                pooled_metrics[k] = float(np.mean([regime_metrics_all[rn][k] for rn, _ in reg.REGIME_SPECS]))
            for k in ref.METRIC_KEYS:
                lim = ref.POOLED_LIMITS[k]
                val = pooled_metrics[k]
                headroom_pct = 100.0 * (lim - val) / lim
                add_case(
                    "pooled_sla_and_resources",
                    f"pooled_{k}",
                    val <= lim,
                    {"value": val, "limit": lim, "headroom_pct": round(headroom_pct, 2)},
                )
        else:
            add_case(
                "pooled_sla_and_resources",
                "pooled_all_regimes_complete",
                False,
                {"completed_regimes": len(regime_metrics_all), "expected": len(reg.REGIME_SPECS)},
            )

        # 7. Stdout hygiene, workspace immutability, and resource budgets
        stdout_issues = w1.stdout_violations + w2.stdout_violations
        add_case(
            "integrity_and_boundary",
            "stdout_reserved_for_harness",
            len(stdout_issues) == 0,
            {"violations": stdout_issues[:10]},
        )

        ws_after = _snapshot_dir(WORKSPACE)
        ws_clean = ws_after == ws_before
        ws_diff = {
            "added": sorted(set(ws_after) - set(ws_before)),
            "removed": sorted(set(ws_before) - set(ws_after)),
            "changed": sorted(k for k in set(ws_after) & set(ws_before) if ws_after[k] != ws_before[k]),
        }
        add_case("integrity_and_boundary", "no_persistent_workspace_writes", ws_clean, ws_diff)

        elapsed = time.monotonic() - t0
        total_pss_mib = (_self_mem_kib() + w1.peak_rss_kib + w2.peak_rss_kib) / 1024.0
        add_case(
            "pooled_sla_and_resources",
            "wall_clock_budget",
            elapsed <= TIME_LIMIT_SEC,
            {"elapsed_sec": round(elapsed, 3), "limit_sec": TIME_LIMIT_SEC},
        )
        add_case(
            "pooled_sla_and_resources",
            "memory_budget",
            total_pss_mib <= MEM_LIMIT_MIB,
            {"total_peak_pss_mib": round(total_pss_mib, 2), "limit_mib": MEM_LIMIT_MIB},
        )

    except Exception:
        fatal_error = traceback.format_exc()
        add_case("integrity_and_boundary", "fatal_verifier_error", False, {"error": fatal_error})
    finally:
        if w1 is not None:
            w1.close()
        if w2 is not None:
            w2.close()

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    all_passed = (total > 0) and (n_fail == 0) and (fatal_error is None)
    elapsed = time.monotonic() - t0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": 1.0 if all_passed else 0.0,
        "elapsed_sec": round(elapsed, 3),
        "pooled_metrics": pooled_metrics,
        "pooled_limits": ref.POOLED_LIMITS,
        "regime_metrics": regime_metrics_all,
        "regime_limits": ref.REGIME_LIMITS,
        "families": families,
        "cases": cases,
    }
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(REWARD_PATH, "w", encoding="utf-8") as f:
        f.write("1.0\n" if all_passed else "0.0\n")

    print(
        f"Verifier finished: reward={results['reward']} "
        f"({n_pass}/{total} passed, {elapsed:.2f}s)"
    )


if __name__ == "__main__":
    main()
