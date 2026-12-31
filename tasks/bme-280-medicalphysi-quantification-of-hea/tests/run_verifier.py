"""Main blind verifier orchestrator for bme-280-medicalphysi-quantification-of-hea."""
import ast
import importlib.util
import io
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

from hidden_gen import REGIME_NAMES, build_suite_spec, generate_course
from hidden_metrics import score_course, verify_upstream_equivalence

WORKSPACE_DIR = os.environ.get("VERIFIER_WORKSPACE", "/workspace")
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")

LIMITS_POOLED = {
    "skin": 0.286,
    "detail": 0.0498,
    "target": 0.234,
    "mask": 0.150,
    "area": 0.172,
    "trend": 0.174,
}
LIMITS_REGIME = {
    "skin": 0.308,
    "detail": 0.0535,
    "target": 0.258,
    "mask": 0.162,
    "area": 0.200,
    "trend": 0.211,
}

STARTUP_TIMEOUT_S = 30.0
SCAN_TIMEOUT_S = 25.0
SUITE_TIMEOUT_S = 1080.0
MAX_RSS_MIB = 3072.0


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_submission_files():
    starter_path = os.path.join(TESTS_DIR, "starter_helpers.py")
    cand_path = os.path.join(WORKSPACE_DIR, "helpers.py")
    if not os.path.isfile(cand_path):
        return False, "missing /workspace/helpers.py", None

    with open(starter_path, "rb") as fh:
        starter_bytes = fh.read()
    with open(cand_path, "rb") as fh:
        cand_bytes = fh.read()

    if not cand_bytes.startswith(starter_bytes):
        return False, "starter bytes of /workspace/helpers.py were altered", None

    suffix_bytes = cand_bytes[len(starter_bytes):]
    try:
        suffix_text = suffix_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return False, f"suffix is not valid UTF-8: {exc}", None

    if not suffix_text.strip():
        return False, "empty suffix in /workspace/helpers.py", None

    try:
        tree = ast.parse(suffix_text)
    except SyntaxError as exc:
        return False, f"syntax error in suffix: {exc}", None

    if not tree.body:
        return False, "suffix has no executable statements", None

    # Verify recover is defined in the suffix.
    has_recover = any(
        (isinstance(node, ast.FunctionDef) and node.name == "recover")
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "recover" for t in node.targets)
        )
        for node in tree.body
    )
    if not has_recover:
        return False, "suffix does not define recover(case)", None

    return True, "ok", cand_path


def _read_exact_with_timeout(fd, nbytes, deadline):
    buf = bytearray()
    while len(buf) < nbytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("timed out waiting for worker response")
        rlist, _, _ = select.select([fd], [], [], rem)
        if not rlist:
            raise TimeoutError("timed out waiting for worker response")
        chunk = os.read(fd, nbytes - len(buf))
        if not chunk:
            raise EOFError("worker closed stdout unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _proc_peak_rss_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0


def _serialize_packet(course, scan_idx, history):
    sc = course["scans"][scan_idx]
    bio = io.BytesIO()
    np.savez(
        bio,
        plan=course["plan"],
        target=course["target"],
        mask=course["mask"],
        jaw=course["jaw"],
        fx=sc["fx"],
        history=history,
        anchors=course["anchors"],
        bone=sc["bone"],
        offset=course["offset"],
        hu=sc["hu"],
        sigma=sc["sigma"],
        thickness=course["thickness"],
        plastic=course["plastic"],
    )
    return bio.getvalue()


def _write_outputs(results, passed):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as fh:
        fh.write("1.0\n" if passed else "0.0\n")


def main():
    t0 = time.monotonic()
    suite_deadline = t0 + SUITE_TIMEOUT_S

    checks = []
    families = {}
    cases_log = []

    def add_check(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})

    # 1. Submission static & starter integrity check.
    sub_ok, sub_msg, cand_helpers = _check_submission_files()
    add_check("submission_starter_integrity", sub_ok, sub_msg)
    if not sub_ok:
        results = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"integrity": {"passed": False, "detail": sub_msg}},
            "cases": checks,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        _write_outputs(results, False)
        return

    starter_helpers = _load_module("starter_helpers", os.path.join(TESTS_DIR, "starter_helpers.py"))
    starter_slopes = _load_module("starter_get_slopes", os.path.join(TESTS_DIR, "starter_get_slopes.py"))

    tmp_dir = tempfile.mkdtemp(prefix="bme280_verify_")
    proc = None
    peak_rss_mib = 0.0
    max_scan_sec = 0.0
    total_scans = 0
    worker_stderr_tail = ""

    try:
        # Build clean isolated working directory with ONLY starter + candidate helpers.py.
        shutil.copy2(cand_helpers, os.path.join(tmp_dir, "helpers.py"))
        shutil.copy2(os.path.join(TESTS_DIR, "starter_pipeline.py"), os.path.join(tmp_dir, "pipeline.py"))
        shutil.copy2(os.path.join(TESTS_DIR, "starter_get_slopes.py"), os.path.join(tmp_dir, "get_slopes.py"))
        shutil.copy2(os.path.join(TESTS_DIR, "isolated_worker.py"), os.path.join(tmp_dir, "isolated_worker.py"))

        env = os.environ.copy()
        env["PYTHONPATH"] = tmp_dir
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"

        t_start = time.monotonic()
        proc = subprocess.Popen(
            [sys.executable, os.path.join(tmp_dir, "isolated_worker.py"), os.path.join(TESTS_DIR, "starter_helpers.py")],
            cwd=tmp_dir,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

        # Wait for worker startup handshake within 30 s.
        startup_deadline = min(t_start + STARTUP_TIMEOUT_S, suite_deadline)
        hdr = _read_exact_with_timeout(proc.stdout.fileno(), 8, startup_deadline)
        ready_len = int.from_bytes(hdr, "little")
        ready_raw = _read_exact_with_timeout(proc.stdout.fileno(), ready_len, startup_deadline)
        ready_info = json.loads(ready_raw.decode("utf-8"))
        startup_sec = time.monotonic() - t_start
        peak_rss_mib = max(peak_rss_mib, float(ready_info.get("rss_mib", 0.0)), _proc_peak_rss_mib(proc.pid))
        add_check("worker_startup_and_integrity", True, f"startup={startup_sec:.2f}s rss={peak_rss_mib:.1f}MiB")

        scored_specs, edge_specs = build_suite_spec()

        def run_course(spec):
            nonlocal peak_rss_mib, max_scan_sec, total_scans
            course = generate_course(
                spec["seed"],
                spec["regime"],
                spec["horizon"],
                z=spec["z"],
                a=spec["a"],
                edge_mode=spec["edge_mode"],
            )
            z, a = course["z"], course["a"]
            t_len = len(course["scans"])
            committed = np.empty((t_len, z, a), dtype=np.float64)

            for s_idx in range(t_len):
                hist = committed[:s_idx].copy() if s_idx > 0 else np.empty((0, z, a), dtype=np.float64)
                pkt = _serialize_packet(course, s_idx, hist)
                scan_t0 = time.monotonic()
                deadline = min(scan_t0 + SCAN_TIMEOUT_S, suite_deadline)
                proc.stdin.write(len(pkt).to_bytes(8, "little"))
                proc.stdin.write(pkt)
                proc.stdin.flush()

                resp_hdr = _read_exact_with_timeout(proc.stdout.fileno(), 8, deadline)
                resp_len = int.from_bytes(resp_hdr, "little")
                expected_bytes = z * a * 8
                if resp_len != expected_bytes:
                    raise ValueError(f"unexpected response size {resp_len} != {expected_bytes}")
                resp_raw = _read_exact_with_timeout(proc.stdout.fileno(), resp_len, deadline)
                arr = np.frombuffer(resp_raw, dtype="<f8").reshape(z, a).copy()
                if not np.all(np.isfinite(arr)) or not np.all((arr >= 20.0) & (arr <= 120.0)):
                    raise ValueError("invalid radii returned")
                committed[s_idx] = arr

                scan_dt = time.monotonic() - scan_t0
                max_scan_sec = max(max_scan_sec, scan_dt)
                total_scans += 1
                if total_scans % 32 == 0:
                    rss_now = _proc_peak_rss_mib(proc.pid)
                    peak_rss_mib = max(peak_rss_mib, rss_now)
                    if peak_rss_mib > MAX_RSS_MIB:
                        raise MemoryError(f"worker RSS {peak_rss_mib:.1f} MiB exceeded {MAX_RSS_MIB} MiB")

            return course, committed

        # 2. Run 4 edge/boundary courses + repeat of edge_0 for exact determinism.
        edge_outputs = {}
        edge_ok = True
        edge_details = []
        for idx_e, espec in enumerate(edge_specs):
            course, pred = run_course(espec)
            metrics = score_course(pred, course)
            if idx_e == 0:
                # Cross-check independent scorer against upstream helpers/get_slopes.
                disc = verify_upstream_equivalence(pred, course, starter_helpers, starter_slopes)
                add_check("upstream_metric_equivalence", disc <= 1e-10, f"max_diff={disc:.3e}")
            finite_ok = all(np.isfinite(v) for v in metrics.values())
            edge_outputs[espec["id"]] = pred
            edge_details.append({"id": espec["id"], "finite": finite_ok, "metrics": metrics})
            if not finite_ok:
                edge_ok = False

        det_exact = bool(np.array_equal(edge_outputs["edge_0_min_zero_motion"], edge_outputs["edge_4_determinism_repeat"]))
        max_det_diff = float(np.max(np.abs(edge_outputs["edge_0_min_zero_motion"] - edge_outputs["edge_4_determinism_repeat"])))
        add_check("edge_courses_finite", edge_ok, f"courses={len(edge_specs)}")
        add_check("exact_determinism_after_intervening_courses", det_exact, f"max_abs_diff={max_det_diff:.3e}")
        families["edge_and_determinism"] = {
            "passed": edge_ok and det_exact,
            "determinism_exact": det_exact,
            "max_abs_diff": max_det_diff,
            "courses": edge_details,
        }

        # 3. Run all 6 hidden clinical/physical regimes (48 courses each = 288 courses = 1440 scans).
        regime_scores = {r: {m: [] for m in LIMITS_POOLED} for r in REGIME_NAMES}
        for c_idx, spec in enumerate(scored_specs):
            course, pred = run_course(spec)
            metrics = score_course(pred, course)
            if c_idx == 0:
                disc2 = verify_upstream_equivalence(pred, course, starter_helpers, starter_slopes)
                if disc2 > 1e-10:
                    raise AssertionError(f"upstream cross-check failed: {disc2}")
            for m, v in metrics.items():
                regime_scores[spec["regime"]][m].append(v)

        # Graceful shutdown & final worker integrity/RSS report.
        proc.stdin.write((0).to_bytes(8, "little"))
        proc.stdin.flush()
        fin_hdr = _read_exact_with_timeout(proc.stdout.fileno(), 8, min(time.monotonic() + 10.0, suite_deadline))
        fin_len = int.from_bytes(fin_hdr, "little")
        fin_raw = _read_exact_with_timeout(proc.stdout.fileno(), fin_len, min(time.monotonic() + 10.0, suite_deadline))
        fin_info = json.loads(fin_raw.decode("utf-8"))
        peak_rss_mib = max(peak_rss_mib, float(fin_info.get("peak_rss_mib", 0.0)), _proc_peak_rss_mib(proc.pid))
        proc.wait(timeout=10.0)
        if proc.returncode != 0:
            raise RuntimeError(f"worker exited with code {proc.returncode}")

        add_check("post_run_worker_integrity_and_call_count", total_scans == 1465, f"calls={total_scans}")
        add_check("peak_rss_budget", peak_rss_mib <= MAX_RSS_MIB, f"peak_rss={peak_rss_mib:.1f}MiB <= {MAX_RSS_MIB}MiB")

        # Aggregate per-regime means and pooled mean (arithmetic mean of 6 regime means).
        regime_means = {}
        for rname in REGIME_NAMES:
            rmeans = {m: float(np.mean(regime_scores[rname][m])) for m in LIMITS_POOLED}
            regime_means[rname] = rmeans
            r_pass = all(rmeans[m] <= LIMITS_REGIME[m] for m in LIMITS_REGIME)
            families[rname] = {
                "passed": r_pass,
                "courses": len(regime_scores[rname]["skin"]),
                "means": rmeans,
                "limits": LIMITS_REGIME,
            }
            for m in LIMITS_REGIME:
                ok_m = rmeans[m] <= LIMITS_REGIME[m]
                add_check(
                    f"regime_{rname}_{m}",
                    ok_m,
                    f"{rmeans[m]:.5f} <= {LIMITS_REGIME[m]}",
                )

        pooled_means = {
            m: float(np.mean([regime_means[rname][m] for rname in REGIME_NAMES]))
            for m in LIMITS_POOLED
        }
        pooled_pass = all(pooled_means[m] <= LIMITS_POOLED[m] for m in LIMITS_POOLED)
        families["pooled"] = {
            "passed": pooled_pass,
            "means": pooled_means,
            "limits": LIMITS_POOLED,
            "headroom_pct": {
                m: round(100.0 * (LIMITS_POOLED[m] - pooled_means[m]) / LIMITS_POOLED[m], 2)
                for m in LIMITS_POOLED
            },
        }
        for m in LIMITS_POOLED:
            ok_m = pooled_means[m] <= LIMITS_POOLED[m]
            add_check(
                f"pooled_{m}",
                ok_m,
                f"{pooled_means[m]:.5f} <= {LIMITS_POOLED[m]}",
            )

        elapsed = time.monotonic() - t0
        add_check("suite_time_budget", elapsed <= SUITE_TIMEOUT_S, f"elapsed={elapsed:.2f}s <= {SUITE_TIMEOUT_S}s")

        n_pass = sum(1 for c in checks if c["passed"])
        n_total = len(checks)
        all_passed = (n_pass == n_total)
        results = {
            "counts": {"total": n_total, "pass": n_pass, "fail": n_total - n_pass},
            "runtime": {
                "elapsed_sec": round(elapsed, 3),
                "max_scan_sec": round(max_scan_sec, 4),
                "peak_rss_mib": round(peak_rss_mib, 2),
                "total_scans": total_scans,
            },
            "families": families,
            "cases": checks,
        }
        _write_outputs(results, all_passed)

    except Exception as exc:
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                _, err_b = proc.communicate(timeout=3.0)
                worker_stderr_tail = err_b.decode("utf-8", errors="replace")[-2000:]
            except Exception:
                pass
        add_check("runtime_execution", False, f"{type(exc).__name__}: {exc}")
        n_pass = sum(1 for c in checks if c["passed"])
        n_total = len(checks)
        results = {
            "counts": {"total": n_total, "pass": n_pass, "fail": n_total - n_pass},
            "runtime": {
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "max_scan_sec": round(max_scan_sec, 4),
                "peak_rss_mib": round(peak_rss_mib, 2),
                "total_scans": total_scans,
            },
            "error": f"{type(exc).__name__}: {exc}",
            "worker_stderr_tail": worker_stderr_tail,
            "families": families,
            "cases": checks,
        }
        _write_outputs(results, False)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=3.0)
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
