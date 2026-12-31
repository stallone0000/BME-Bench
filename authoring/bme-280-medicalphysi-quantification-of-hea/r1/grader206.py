"""Streaming phantom evaluation."""
import hashlib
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

from ref_metrics import (
    STARTER_HELPERS_LEN,
    STARTER_HELPERS_SHA256,
    STARTER_HELPERS_SOURCE,
    score_course,
    verify_starter_bytes,
)
from generator import COURSES_PER_HORIZON, HORIZONS, REGIME_SPECS, generate_boundary_cases, iter_suite_courses

POOLED_LIMITS = {
    "skin": 0.286,
    "detail": 0.0498,
    "target": 0.252,
    "mask": 0.169,
    "area": 0.172,
    "trend": 0.171,
}
REGIME_LIMITS = {
    "skin": 0.304,
    "detail": 0.0535,
    "target": 0.277,
    "mask": 0.189,
    "area": 0.200,
    "trend": 0.206,
}
MAX_RSS_MIB = 3072.0
SUITE_TIMEOUT_SEC = 1080.0
CASE_TIMEOUT_SEC = 25.0

ISOLATED_WORKER_CODE = r'''"""Isolated verifier-side worker enforcing read-only input, no monkey-patching, and strict validation."""
import io
import sys
import numpy as np

UPSTREAM_FUNCS = [
    "get_contour_z_spacing",
    "trim_contours_to_match_z",
    "get_min_mandible_slice",
    "trim_contours_to_match_zs_neck",
    "get_dist_mask_body",
    "get_distances_of_points_from_cloud",
    "cloud",
    "points",
    "get_distances_from_contours",
    "measure",
]

def _code_sig(fn):
    c = fn.__code__
    return (c.co_code, c.co_varnames, c.co_names)

def _validate(r, case):
    if not isinstance(r, np.ndarray) or r.dtype not in (np.float32, np.float64):
        raise TypeError(f"float32/64 ndarray required, got {type(r)} {getattr(r, 'dtype', None)}")
    expected_shape = case["hu"].shape[:-1]
    if r.shape != expected_shape:
        raise ValueError(f"shape mismatch: got {r.shape}, expected {expected_shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError("non-finite values in recovered surface")
    if not np.all((r >= 20.0) & (r <= 120.0)):
        raise ValueError(f"radius out of [20, 120]: [{float(np.min(r))}, {float(np.max(r))}]")
    return np.ascontiguousarray(r, dtype="<f8")

if __name__ == "__main__":
    stream = sys.stdin.buffer
    out = sys.stdout.buffer
    sys.stdout = sys.stderr

    import _clean_ref
    expected_sigs = {name: _code_sig(getattr(_clean_ref, name)) for name in UPSTREAM_FUNCS}

    import helpers
    for name in UPSTREAM_FUNCS:
        fn = getattr(helpers, name, None)
        if fn is None or not callable(fn) or _code_sig(fn) != expected_sigs[name]:
            raise RuntimeError(f"Upstream measurement function modified or patched: {name}")
    if not hasattr(helpers, "recover") or not callable(helpers.recover):
        raise RuntimeError("helpers.recover is missing or not callable")

    # Signal ready with 8-byte magic
    out.write(b"READY001")
    out.flush()

    while True:
        header = stream.read(8)
        if not header or len(header) < 8:
            break
        nbytes = int.from_bytes(header, "little")
        raw = bytearray()
        while len(raw) < nbytes:
            chunk = stream.read(nbytes - len(raw))
            if not chunk:
                raise EOFError("Truncated input payload")
            raw.extend(chunk)
        with np.load(io.BytesIO(bytes(raw)), allow_pickle=False) as data:
            case = {}
            for k in data.files:
                arr = np.array(data[k], copy=True)
                arr.setflags(write=False)
                case[k] = arr
        res = _validate(helpers.recover(case), case)
        # Re-verify upstream functions were not patched during recover()
        for name in UPSTREAM_FUNCS:
            fn = getattr(helpers, name, None)
            if fn is None or _code_sig(fn) != expected_sigs[name]:
                raise RuntimeError(f"Runtime monkey-patching detected during recover(): {name}")
        payload = res.tobytes()
        out.write(len(payload).to_bytes(8, "little"))
        out.write(payload)
        out.flush()
'''


def _pack_case(case):
    buf = io.BytesIO()
    np.savez(buf, **case)
    return buf.getvalue()


def _read_exact(fd, nbytes, deadline):
    chunks = bytearray()
    while len(chunks) < nbytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Timed out reading from candidate worker")
        rlist, _, _ = select.select([fd], [], [], min(rem, 0.5))
        if not rlist:
            continue
        chunk = os.read(fd, nbytes - len(chunks))
        if not chunk:
            raise EOFError("Candidate worker closed stdout unexpectedly")
        chunks.extend(chunk)
    return bytes(chunks)


def _get_peak_rss_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        pass
    return 0.0


class IsolatedRunner:
    def __init__(self, tmpdir, suffix_bytes):
        self.tmpdir = tmpdir
        self.proc = None
        self.peak_rss_mib = 0.0
        self.stderr_tail = ""
        self.started_in = 0.
        self.slowest = 0.
        self.calls = 0
        self.digest = hashlib.sha256()

        # Write clean reference copy of starter helpers
        with open(os.path.join(tmpdir, "_clean_ref.py"), "wb") as fh:
            fh.write(STARTER_HELPERS_SOURCE.encode("utf-8"))
        # Write isolated submission helpers = clean starter bytes + candidate suffix
        with open(os.path.join(tmpdir, "helpers.py"), "wb") as fh:
            fh.write(STARTER_HELPERS_SOURCE.encode("utf-8"))
            fh.write(suffix_bytes)
        with open(os.path.join(tmpdir, "isolated_worker.py"), "w", encoding="utf-8") as fh:
            fh.write(ISOLATED_WORKER_CODE)

    def start_clean(self, timeout_sec=30.0):
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": self.tmpdir,
            "TMPDIR": self.tmpdir,
            "PYTHONPATH": self.tmpdir,
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
        start = time.monotonic()
        self.proc = subprocess.Popen(
            [sys.executable, "-s", os.path.join(self.tmpdir, "isolated_worker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.tmpdir,
            env=env,
        )
        magic = _read_exact(self.proc.stdout.fileno(), 8, time.monotonic() + timeout_sec)
        self.started_in = time.monotonic() - start
        if magic != b"READY001":
            raise RuntimeError(f"Unexpected worker ready banner: {magic!r}")
        self.peak_rss_mib = max(self.peak_rss_mib, _get_peak_rss_mib(self.proc.pid))

    def call(self, case, timeout_sec=CASE_TIMEOUT_SEC):
        payload = _pack_case(case)
        self.proc.stdin.write(len(payload).to_bytes(8, "little"))
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

        start = time.monotonic()
        deadline = start + timeout_sec
        hdr = _read_exact(self.proc.stdout.fileno(), 8, deadline)
        out_len = int.from_bytes(hdr, "little")
        if out_len != case["hu"][...,0].size * 8:
            raise ValueError("Invalid output size")
        raw = _read_exact(self.proc.stdout.fileno(), out_len, deadline)
        self.peak_rss_mib = max(self.peak_rss_mib, _get_peak_rss_mib(self.proc.pid))
        self.slowest = max(self.slowest,time.monotonic() - start)
        self.calls += 1
        self.digest.update(raw)
        shape = case["hu"].shape[:-1]
        arr = np.frombuffer(raw, dtype="<f8").reshape(shape).copy()
        if not ((arr >= 20) & (arr <= 120)).all():
            raise ValueError("Invalid returned radii")
        return arr

    def stream_course(self, case):
        # Only the parent has the full course. A committed scan is immutable.
        history = np.empty((0, *case["plan"].shape))
        for i in range(len(case["fx"])):
            packet = {k: v[i:i+1] if k in ("hu", "sigma", "bone", "fx") else v
                      for k, v in case.items()}
            packet["history"] = history
            row = self.call(packet)
            history = np.concatenate((history, row))
        return history

    def close(self):
        proc = self.proc
        if proc is None:
            return
        self.proc = None
        self.peak_rss_mib = max(self.peak_rss_mib, _get_peak_rss_mib(proc.pid))
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=3.0)
            except OSError:
                pass
        except OSError:
            pass
        try:
            if proc.stderr and not proc.stderr.closed:
                err = proc.stderr.read()
                self.stderr_tail = err.decode("utf-8", errors="replace")[-4000:]
                proc.stderr.close()
        except OSError:
            pass
        try:
            if proc.stdout and not proc.stdout.closed:
                proc.stdout.close()
        except OSError:
            pass


def write_outputs(log_dir, results, reward):
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    with open(os.path.join(log_dir, "reward.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")


def main():
    t_start = time.monotonic()
    verify_starter_bytes()
    workspace_dir = os.environ.get("VERIFIER_WORKSPACE", "/workspace")
    log_dir = os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier")
    helpers_path = os.path.join(workspace_dir, "helpers.py")

    cases_log = []
    families = {}
    all_passed = True

    def record_case(cid, family, passed, details=None):
        nonlocal all_passed
        if not passed:
            all_passed = False
        entry = {"id": cid, "family": family, "status": "pass" if passed else "fail"}
        if details is not None:
            entry["details"] = details
        cases_log.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Integrity & prefix verification on /workspace/helpers.py
    suffix_bytes = None
    if not os.path.isfile(helpers_path):
        record_case("integrity_helpers_exists", "integrity_and_interface", False, {"error": "helpers.py missing"})
    else:
        with open(helpers_path, "rb") as fh:
            raw_helpers = fh.read()
        prefix_ok = (
            len(raw_helpers) >= STARTER_HELPERS_LEN
            and hashlib.sha256(raw_helpers[:STARTER_HELPERS_LEN]).hexdigest() == STARTER_HELPERS_SHA256
        )
        record_case(
            "integrity_starter_prefix_intact",
            "integrity_and_interface",
            prefix_ok,
            {"actual_len": len(raw_helpers), "expected_prefix_len": STARTER_HELPERS_LEN},
        )
        suffix_raw = raw_helpers[STARTER_HELPERS_LEN:] if prefix_ok else b""
        suffix_nonempty = len(suffix_raw.strip()) > 0
        record_case(
            "integrity_suffix_nonempty",
            "integrity_and_interface",
            suffix_nonempty,
            {"suffix_bytes": len(suffix_raw)},
        )
        if prefix_ok and suffix_nonempty:
            suffix_bytes = suffix_raw

    if suffix_bytes is None:
        results = {
            "counts": {
                "total": len(cases_log),
                "pass": sum(1 for c in cases_log if c["status"] == "pass"),
                "fail": sum(1 for c in cases_log if c["status"] == "fail"),
            },
            "families": families,
            "cases": cases_log,
            "runtime_sec": round(time.monotonic() - t_start, 3),
        }
        write_outputs(log_dir, results, 0.0)
        return

    tmpdir = tempfile.mkdtemp(prefix="bme280_verify_")
    runner = IsolatedRunner(tmpdir, suffix_bytes)
    worker_error = None
    try:
        try:
            runner.start_clean(timeout_sec=30.0)
            record_case("integrity_isolated_import_and_no_patch", "integrity_and_interface", True)
        except Exception as exc:
            worker_error = str(exc)
            runner.close()
            record_case(
                "integrity_isolated_import_and_no_patch",
                "integrity_and_interface",
                False,
                {"error": worker_error, "stderr_tail": runner.stderr_tail},
            )

        if worker_error is None:
            # 2. Boundary cases + determinism/statelessness check
            boundary_cases = generate_boundary_cases()
            b_outputs = {}
            for bid, bcase, bY in boundary_cases:
                try:
                    R_b = runner.stream_course(bcase)
                    b_outputs[bid] = R_b
                    bm = score_course(R_b, bY, bcase)
                    ok_b = all(np.isfinite(list(bm.values())))
                    record_case(bid, "boundary_and_edge_cases", ok_b, bm)
                except Exception as exc:
                    worker_error = f"{bid}: {exc}"
                    record_case(bid, "boundary_and_edge_cases", False, {"error": worker_error})
                    break

            # Determinism & zero-statefulness check: replay B01 after B02..B04
            if worker_error is None:
                try:
                    bid0, bcase0, _ = boundary_cases[0]
                    R_b0_again = runner.stream_course(bcase0)
                    det_ok = bool(np.array_equal(b_outputs[bid0], R_b0_again))
                    max_diff = float(np.max(np.abs(b_outputs[bid0] - R_b0_again)))
                    record_case(
                        "determinism_and_statelessness",
                        "integrity_and_interface",
                        det_ok,
                        {"max_abs_diff": max_diff},
                    )
                except Exception as exc:
                    worker_error = f"determinism: {exc}"
                    record_case("determinism_and_statelessness", "integrity_and_interface", False, {"error": worker_error})

        # 3. Full 6-regime x 48-course = 288-course hidden suite
        regime_metrics = {spec["name"]: [] for spec in REGIME_SPECS}
        max_abs_d_suite = 0.0
        max_prot_suite = -1e9

        if worker_error is None:
            for r_i, r_name, F, c_i, cid, case, Y in iter_suite_courses():
                if time.monotonic() - t_start > SUITE_TIMEOUT_SEC:
                    worker_error = f"Suite timeout exceeded ({SUITE_TIMEOUT_SEC}s) at {cid}"
                    break
                try:
                    R = runner.stream_course(case)
                    m = score_course(R, Y, case)
                    regime_metrics[r_name].append(m)
                    max_abs_d_suite = max(max_abs_d_suite, m["max_abs_d"])
                    max_prot_suite = max(max_prot_suite, m["protrusion"])
                except Exception as exc:
                    worker_error = f"{cid}: {exc}"
                    break

        runner.close()

        # Memory budget check
        mem_ok = runner.peak_rss_mib <= MAX_RSS_MIB
        record_case(
            "resource_memory_budget",
            "integrity_and_interface",
            mem_ok,
            {"peak_rss_mib": round(runner.peak_rss_mib, 2), "limit_mib": MAX_RSS_MIB},
        )

        if worker_error is not None:
            record_case(
                "suite_execution_complete",
                "integrity_and_interface",
                False,
                {"error": worker_error, "stderr_tail": runner.stderr_tail},
            )
        else:
            record_case("suite_execution_complete", "integrity_and_interface", True)

            # Evaluate all 6 regime averages
            regime_avgs = {}
            for spec in REGIME_SPECS:
                r_name = spec["name"]
                mlist = regime_metrics[r_name]
                assert len(mlist) == COURSES_PER_HORIZON*len(HORIZONS), f"Incomplete courses for {r_name}, got {len(mlist)}"
                avg = {k: float(np.mean([m[k] for m in mlist])) for k in REGIME_LIMITS}
                avg["max_abs_d"] = float(max(m["max_abs_d"] for m in mlist))
                avg["max_protrusion"] = float(max(m["protrusion"] for m in mlist))
                regime_avgs[r_name] = avg

                failed_axes = [k for k, lim in REGIME_LIMITS.items() if avg[k] > lim]
                record_case(
                    f"regime_{r_name}",
                    r_name,
                    len(failed_axes) == 0,
                    {"means": {k: avg[k] for k in REGIME_LIMITS}, "limits": REGIME_LIMITS, "failed_axes": failed_axes,
                     "max_abs_d": round(avg["max_abs_d"], 4), "max_protrusion": round(avg["max_protrusion"], 4)},
                )

            # Pooled averages across the 6 regimes
            pooled = {k: float(np.mean([regime_avgs[s["name"]][k] for s in REGIME_SPECS])) for k in POOLED_LIMITS}
            for k, lim in POOLED_LIMITS.items():
                record_case(
                    f"pooled_{k}",
                    "pooled",
                    pooled[k] <= lim,
                    {"value": round(pooled[k], 6), "limit": lim, "headroom_pct": round(100.0 * (lim - pooled[k]) / lim, 2)},
                )

        runtime_sec = round(time.monotonic() - t_start, 3)
        results = {
            "counts": {
                "total": len(cases_log),
                "pass": sum(1 for c in cases_log if c["status"] == "pass"),
                "fail": sum(1 for c in cases_log if c["status"] == "fail"),
            },
            "families": families,
            "cases": cases_log,
            "runtime_sec": runtime_sec,
            "peak_rss_mib": round(runner.peak_rss_mib, 2),
        }
        if time.monotonic()-t_start > SUITE_TIMEOUT_SEC:
            raise TimeoutError("Suite timeout")
        if worker_error is None:
            results.update(scan_calls=runner.calls, surface_sha256=runner.digest.hexdigest(),
                           startup_sec=round(runner.started_in,4), slowest_sec=round(runner.slowest,4))
            results["pooled_summary"] = pooled
            results["pooled_headroom_pct"] = {k: round(100.0 * (POOLED_LIMITS[k] - pooled[k]) / POOLED_LIMITS[k], 2) for k in POOLED_LIMITS}
            results["max_abs_d"] = round(max_abs_d_suite, 6)
            results["max_protrusion"] = round(max_prot_suite, 6)

        reward = 1.0 if all_passed else 0.0
        write_outputs(log_dir, results, reward)
    finally:
        runner.close()
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
