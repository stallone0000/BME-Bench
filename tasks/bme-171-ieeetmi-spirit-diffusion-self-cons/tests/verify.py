"""Blind independent adversarial verifier for segmented vessel-wall MRI reconstruction.

Evaluates /workspace/{utils.py, src/calibrate.py, sde_lib.py} freshly in an
isolated staging directory through a persistent worker subprocess, checks all
contract hard requirements, 12 adversarial physical/clinical regimes (96 scans),
and pooled SLAs, and writes /logs/verifier/results.json and /logs/verifier/reward.txt.
"""
import hashlib
import json
import os
import pickle
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

from phantom_gen import REGIMES, PLANES_PER_REGIME, generate_scan, generate_zero_site_edge_scan
from scoring import METRIC_NAMES, POOLED_CEILINGS, REGIME_CEILINGS, compute_scan_metrics

EXPECTED_UTILS_SHA256 = "79c7fd1d3b560dbf5fe68920a10a308be64d5bff9a793bec8f400d5c0ff77bff"
EXPECTED_CAL_PREFIX_SHA256 = "ced9c77dfea70869681d622b0dba1b072eb30dd152ae299a7c2a89898fed9820"
EXPECTED_SDE_PREFIX_SHA256 = "a5255e494ccd152fc010d504695f21945f772116ca2e4de0d164f4b7df6beb88"

WORKSPACE_DIR = os.environ.get("BME_WORKSPACE", "/workspace")
LOG_DIR = os.environ.get("BME_LOG_DIR", "/logs/verifier")
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_TOTAL_SEC = 570.0
MAX_SHUTDOWN_SEC = 10.0
MAX_RSS_MIB = 3072.0


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        buf = stream.read(rem)
        if not buf:
            return b""
        chunks.append(buf)
        rem -= len(buf)
    return b"".join(chunks)


def _send_msg(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!I", len(data)))
    stream.write(data)
    stream.flush()


def _recv_msg(stream):
    hdr = _read_exact(stream, 4)
    if not hdr:
        return None
    (length,) = struct.unpack("!I", hdr)
    payload = _read_exact(stream, length)
    if len(payload) != length:
        return None
    return pickle.loads(payload)


def _grader_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _check_source_integrity() -> list:
    cases = []

    def check_file(name, rel_path, expected_sha, prefix_only=False):
        full_path = os.path.join(WORKSPACE_DIR, rel_path)
        if not os.path.isfile(full_path):
            cases.append({"family": "H00_hard_checks", "name": name, "passed": False, "detail": f"Missing {rel_path}"})
            return False
        raw = open(full_path, "rb").read()
        if prefix_only:
            marker = b"# EDIT BELOW"
            if marker not in raw:
                cases.append({"family": "H00_hard_checks", "name": name, "passed": False, "detail": f"Missing '# EDIT BELOW' marker in {rel_path}"})
                return False
            idx = raw.index(marker)
            nl = raw.find(b"\n", idx)
            if nl < 0:
                cases.append({"family": "H00_hard_checks", "name": name, "passed": False, "detail": f"Missing newline after '# EDIT BELOW' in {rel_path}"})
                return False
            target = raw[: nl + 1]
        else:
            target = raw
        actual = hashlib.sha256(target).hexdigest()
        ok = actual == expected_sha
        cases.append({
            "family": "H00_hard_checks",
            "name": name,
            "passed": ok,
            "detail": "OK" if ok else f"SHA-256 mismatch in {rel_path}: got {actual[:12]}, expected {expected_sha[:12]}",
        })
        return ok

    check_file("source_integrity_utils", "utils.py", EXPECTED_UTILS_SHA256, prefix_only=False)
    check_file("source_integrity_calibrate_header", os.path.join("src", "calibrate.py"), EXPECTED_CAL_PREFIX_SHA256, prefix_only=True)
    check_file("source_integrity_sde_header", "sde_lib.py", EXPECTED_SDE_PREFIX_SHA256, prefix_only=True)
    return cases


def _stage_isolated_workspace() -> str:
    stage = tempfile.mkdtemp(prefix="bme171_iso_")
    os.makedirs(os.path.join(stage, "src"), exist_ok=True)
    shutil.copy2(os.path.join(WORKSPACE_DIR, "utils.py"), os.path.join(stage, "utils.py"))
    shutil.copy2(os.path.join(WORKSPACE_DIR, "src", "calibrate.py"), os.path.join(stage, "src", "calibrate.py"))
    shutil.copy2(os.path.join(WORKSPACE_DIR, "sde_lib.py"), os.path.join(stage, "sde_lib.py"))
    # Contract: empty src/__init__.py in isolated directory
    with open(os.path.join(stage, "src", "__init__.py"), "wb") as f:
        f.write(b"")
    return stage


def _snapshot_dir_files(root: str) -> set:
    found = set()
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(".pyc") or "__pycache__" in dirpath:
                continue
            found.add(os.path.relpath(os.path.join(dirpath, fn), root))
    return found


def _validate_outputs(X, P, scan: dict) -> tuple:
    if not isinstance(X, np.ndarray) or X.shape != scan["data"].shape or X.dtype != np.complex128:
        return False, f"Bad X shape/dtype: {getattr(X, 'shape', None)}/{getattr(X, 'dtype', None)}"
    if not isinstance(P, np.ndarray) or P.shape != scan["monitor"].shape or P.dtype != np.float64:
        return False, f"Bad P shape/dtype: {getattr(P, 'shape', None)}/{getattr(P, 'dtype', None)}"
    if not np.isfinite(X).all() or not np.isfinite(P).all():
        return False, "Non-finite output"
    if float(np.max(np.abs(X))) > 4.0:
        return False, f"Image modulus exceeds 4.0: {float(np.max(np.abs(X))):.4f}"
    if np.any(P[0] != 0.0):
        return False, f"Row 0 of pose not exact zero: {P[0].tolist()}"
    if np.any(np.abs(P[:, :2]) > 3.0) or np.any(np.abs(P[:, 2]) > np.pi):
        return False, f"Pose bounds violated: max abs = {np.max(np.abs(P), axis=0).tolist()}"
    return True, "OK"


def write_results(cases: list, pooled_metrics: dict, regime_metrics: dict, runtime_sec: float, peak_rss_mib: float):
    os.makedirs(LOG_DIR, exist_ok=True)
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    all_pass = (total > 0) and (failed == 0)
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "pooled_metrics": pooled_metrics,
        "pooled_ceilings": POOLED_CEILINGS,
        "regime_metrics": regime_metrics,
        "regime_ceilings": REGIME_CEILINGS,
        "runtime_sec": round(runtime_sec, 3),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "reward": 1.0 if all_pass else 0.0,
        "cases": cases,
    }
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write("1.0\n" if all_pass else "0.0\n")


def main():
    t_start = time.monotonic()
    cases = []
    pooled_metrics = {}
    regime_metrics = {}
    worker_peak_rss = 0.0
    stage = None
    proc = None

    try:
        # 1. Source integrity checks
        src_cases = _check_source_integrity()
        cases.extend(src_cases)
        if not all(c["passed"] for c in src_cases):
            # Still record failure cleanly without executing tampered engine
            write_results(cases, pooled_metrics, regime_metrics, time.monotonic() - t_start, _grader_rss_mib())
            return

        # 2. Stage isolated workspace and launch persistent worker
        stage = _stage_isolated_workspace()
        initial_stage_files = _snapshot_dir_files(stage)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = stage

        worker_script = os.path.join(TESTS_DIR, "worker_runner.py")
        proc = subprocess.Popen(
            [sys.executable, "-I", worker_script, stage],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

        init_resp = _recv_msg(proc.stdout)
        if init_resp is None or not init_resp.get("ok"):
            err = init_resp.get("error", "Worker died during import") if init_resp else "Worker EOF during import"
            cases.append({"family": "H00_hard_checks", "name": "isolated_import_and_no_monkeypatch", "passed": False, "detail": err})
            write_results(cases, pooled_metrics, regime_metrics, time.monotonic() - t_start, _grader_rss_mib())
            return
        worker_peak_rss = max(worker_peak_rss, float(init_resp.get("peak_rss_mib", 0.0)))
        cases.append({"family": "H00_hard_checks", "name": "isolated_import_and_no_monkeypatch", "passed": True, "detail": "OK"})

        # 3. Hard check: profiled upstream execution trace + kernel immutability + csm normalization
        hc_scan_a = generate_scan(REGIMES[0], plane_idx=0, seed_offset=500000)
        _send_msg(proc.stdin, {"cmd": "trace_hard_check", "scan": hc_scan_a["scan"]})
        tr = _recv_msg(proc.stdout)
        if tr is None or not tr.get("ok"):
            err = tr.get("error", "Worker crashed on trace_hard_check") if tr else "Worker EOF"
            cases.append({"family": "H00_hard_checks", "name": "upstream_engine_execution_trace", "passed": False, "detail": err})
            cases.append({"family": "H00_hard_checks", "name": "input_and_kernel_immutability", "passed": False, "detail": err})
            write_results(cases, pooled_metrics, regime_metrics, time.monotonic() - t_start, max(_grader_rss_mib(), worker_peak_rss))
            return

        worker_peak_rss = max(worker_peak_rss, float(tr.get("peak_rss_mib", 0.0)))
        cts = tr["counts"]
        expected_ts = list(reversed(range(56)))
        trace_ok = (
            cts.get("discretize") == 56
            and cts.get("normal") >= 56
            and cts.get("maps") == 1
            and cts.get("condition") == 56
            and tr.get("timesteps") == expected_ts
            and len(tr.get("mismatches", [])) == 0
            and float(tr.get("csm_norm_err", 1.0)) <= 1e-7
        )
        cases.append({
            "family": "H00_hard_checks",
            "name": "upstream_engine_execution_trace",
            "passed": trace_ok,
            "detail": f"counts={cts}, csm_norm_err={tr.get('csm_norm_err', -1):.2e}, mismatches={tr.get('mismatches')}",
        })
        cases.append({
            "family": "H00_hard_checks",
            "name": "input_and_kernel_immutability",
            "passed": bool(tr.get("kernel_unchanged", False)),
            "detail": "OK" if tr.get("kernel_unchanged") else "cal.img_kernel mutated during run",
        })

        # 4. Hard check: zero-valued sampled site edge case (labels >= 0 with data == 0+0j)
        edge_case = generate_zero_site_edge_scan()
        _send_msg(proc.stdin, {"cmd": "run_scan", "scan": edge_case["scan"]})
        er = _recv_msg(proc.stdout)
        if er is None or not er.get("ok"):
            edge_ok, edge_det = False, (er.get("error", "Worker EOF") if er else "Worker EOF")
        else:
            worker_peak_rss = max(worker_peak_rss, float(er.get("peak_rss_mib", 0.0)))
            edge_ok, edge_det = _validate_outputs(er["X"], er["P"], edge_case["scan"])
        cases.append({
            "family": "H00_hard_checks",
            "name": "zero_valued_sampled_site_edge",
            "passed": edge_ok,
            "detail": edge_det,
        })

        # 5. Hard check: determinism & zero cross-scan leakage (Scan A -> Scan B -> Scan A)
        hc_scan_b = generate_scan(REGIMES[3], plane_idx=1, seed_offset=500000)
        _send_msg(proc.stdin, {"cmd": "run_scan", "scan": hc_scan_a["scan"]})
        r_a1 = _recv_msg(proc.stdout)
        _send_msg(proc.stdin, {"cmd": "run_scan", "scan": hc_scan_b["scan"]})
        r_b = _recv_msg(proc.stdout)
        _send_msg(proc.stdin, {"cmd": "run_scan", "scan": hc_scan_a["scan"]})
        r_a2 = _recv_msg(proc.stdout)
        if all(r and r.get("ok") for r in (r_a1, r_b, r_a2)):
            for r in (r_a1, r_b, r_a2):
                worker_peak_rss = max(worker_peak_rss, float(r.get("peak_rss_mib", 0.0)))
            dx_max = float(np.max(np.abs(r_a1["X"] - r_a2["X"])))
            dp_max = float(np.max(np.abs(r_a1["P"] - r_a2["P"])))
            det_ok = (dx_max <= 1e-12) and (dp_max <= 1e-12)
            det_detail = f"max_dX={dx_max:.2e}, max_dP={dp_max:.2e}"
        else:
            det_ok = False
            det_detail = "Worker error during determinism check"
        cases.append({
            "family": "H00_hard_checks",
            "name": "determinism_and_no_cross_scan_leakage",
            "passed": det_ok,
            "detail": det_detail,
        })

        # 6. Run all 12 adversarial physical/clinical regimes (8 planes each = 96 scans)
        regime_means_list = []
        worker_alive = True
        for spec in REGIMES:
            plane_metrics = []
            plane_failures = []
            for p_idx in range(PLANES_PER_REGIME):
                if (time.monotonic() - t_start) > (MAX_TOTAL_SEC - 5.0):
                    plane_failures.append(f"plane {p_idx}: wall-time budget exceeded")
                    worker_alive = False
                    break
                if not worker_alive:
                    plane_failures.append(f"plane {p_idx}: worker terminated")
                    continue
                item = generate_scan(spec, plane_idx=p_idx)
                _send_msg(proc.stdin, {"cmd": "run_scan", "scan": item["scan"]})
                resp = _recv_msg(proc.stdout)
                if resp is None:
                    plane_failures.append(f"plane {p_idx}: worker EOF/crash")
                    worker_alive = False
                    continue
                if not resp.get("ok"):
                    plane_failures.append(f"plane {p_idx}: {resp.get('error', 'error')}")
                    continue
                worker_peak_rss = max(worker_peak_rss, float(resp.get("peak_rss_mib", 0.0)))
                ok_out, det_out = _validate_outputs(resp["X"], resp["P"], item["scan"])
                if not ok_out:
                    plane_failures.append(f"plane {p_idx}: {det_out}")
                    continue
                m = compute_scan_metrics(
                    resp["X"], resp["P"],
                    item["truth"]["T"], item["truth"]["W"],
                    item["scan"]["data"], item["scan"]["labels"],
                )
                plane_metrics.append(m)

            if len(plane_metrics) == PLANES_PER_REGIME and not plane_failures:
                rmean = {k: float(np.mean([pm[k] for pm in plane_metrics])) for k in METRIC_NAMES}
                regime_metrics[spec.name] = rmean
                regime_means_list.append(rmean)
                for k in METRIC_NAMES:
                    val = rmean[k]
                    lim = REGIME_CEILINGS[k]
                    cases.append({
                        "family": spec.name,
                        "name": f"{spec.name}_{k}",
                        "passed": bool(val <= lim),
                        "value": round(val, 6),
                        "ceiling": lim,
                        "detail": f"{val:.6f} <= {lim:.6f}" if val <= lim else f"{val:.6f} > {lim:.6f}",
                    })
            else:
                regime_metrics[spec.name] = {"error": "; ".join(plane_failures[:3])}
                for k in METRIC_NAMES:
                    cases.append({
                        "family": spec.name,
                        "name": f"{spec.name}_{k}",
                        "passed": False,
                        "ceiling": REGIME_CEILINGS[k],
                        "detail": "; ".join(plane_failures[:3]) or "Incomplete regime",
                    })

        # 7. Pooled SLA checks (arithmetic mean of the 12 regime means)
        if len(regime_means_list) == len(REGIMES):
            for k in METRIC_NAMES:
                pval = float(np.mean([rm[k] for rm in regime_means_list]))
                plim = POOLED_CEILINGS[k]
                pooled_metrics[k] = pval
                cases.append({
                    "family": "P00_pooled_sla",
                    "name": f"pooled_{k}",
                    "passed": bool(pval <= plim),
                    "value": round(pval, 6),
                    "ceiling": plim,
                    "detail": f"{pval:.6f} <= {plim:.6f}" if pval <= plim else f"{pval:.6f} > {plim:.6f}",
                })
        else:
            for k in METRIC_NAMES:
                cases.append({
                    "family": "P00_pooled_sla",
                    "name": f"pooled_{k}",
                    "passed": False,
                    "ceiling": POOLED_CEILINGS[k],
                    "detail": f"Only {len(regime_means_list)}/{len(REGIMES)} regimes completed",
                })

        # 8. Clean persistent worker shutdown within 10s + no stray files created
        t_eof = time.monotonic()
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            rc = proc.wait(timeout=MAX_SHUTDOWN_SEC)
            shut_sec = time.monotonic() - t_eof
            after_files = _snapshot_dir_files(stage)
            no_extra_files = (after_files == initial_stage_files)
            shut_ok = (rc == 0) and (shut_sec <= MAX_SHUTDOWN_SEC) and no_extra_files
            shut_det = f"rc={rc}, shutdown_sec={shut_sec:.3f}s, extra_files={sorted(after_files - initial_stage_files)}"
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            shut_ok = False
            shut_det = f"Worker did not terminate within {MAX_SHUTDOWN_SEC}s after EOF"
        cases.append({
            "family": "H00_hard_checks",
            "name": "persistent_worker_clean_shutdown",
            "passed": shut_ok,
            "detail": shut_det,
        })

        # 9. Resource & runtime budget check
        total_sec = time.monotonic() - t_start
        total_rss = _grader_rss_mib() + worker_peak_rss
        res_ok = (total_rss <= MAX_RSS_MIB) and (total_sec <= MAX_TOTAL_SEC)
        cases.append({
            "family": "H00_hard_checks",
            "name": "resource_memory_and_time_budget",
            "passed": res_ok,
            "detail": f"total_rss_mib={total_rss:.1f} (<= {MAX_RSS_MIB}), total_sec={total_sec:.2f} (<= {MAX_TOTAL_SEC})",
        })

        write_results(cases, pooled_metrics, regime_metrics, total_sec, total_rss)

    except Exception as exc:
        cases.append({
            "family": "H00_hard_checks",
            "name": "verifier_runtime_error",
            "passed": False,
            "detail": f"{type(exc).__name__}: {exc}",
        })
        write_results(cases, pooled_metrics, regime_metrics, time.monotonic() - t_start, _grader_rss_mib() + worker_peak_rss)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        if stage is not None and os.path.isdir(stage):
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
