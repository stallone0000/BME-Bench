"""Independent hidden verifier for nine-field fluence recovery."""

import hashlib
import json
import os
import pickle
import resource
import struct
import subprocess
import sys
import time
import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = "/workspace"
LOG_DIR = "/logs/verifier"

CASES_PER_REGIME = 12
TOTAL_CASES = 12 * CASES_PER_REGIME  # 144
MAX_RSS_KB = 3 * 1024 * 1024  # 3 GiB

CEIL_POOLED = {
    "field": 0.057,
    "grad": 0.175,
    "struct": 0.00192,
    "energy": 0.0215,
    "dose": 0.00625,
    "tdist": 0.00337,
}
CEIL_REGIME = {
    "field": 0.062,
    "grad": 0.180,
    "struct": 0.00225,
    "energy": 0.0272,
    "dose": 0.00705,
    "tdist": 0.00375,
}
SAFETY_CEIL = 0.021
REPEATABILITY_TOL = 1e-10


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_frozen_files():
    with open(os.path.join(TESTS_DIR, "frozen_hashes.json"), "r") as f:
        expected = json.load(f)
    mismatches = []
    for fname, exp_hash in expected.items():
        fpath = os.path.join(WORKSPACE_DIR, fname)
        if not os.path.isfile(fpath):
            mismatches.append(f"missing:{fname}")
            continue
        actual = _sha256_file(fpath)
        if actual != exp_hash:
            mismatches.append(f"modified:{fname}")
    return len(mismatches) == 0, mismatches


def _interp_quantile(vals: np.ndarray, q: float) -> float:
    s = np.sort(np.asarray(vals, dtype=np.float64))
    n = s.size
    pos = (n - 1) * q
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    if lo == hi:
        return float(s[lo])
    w = pos - lo
    return float(s[lo] * (1.0 - w) + s[hi] * w)


def _score_case(X: np.ndarray, F: np.ndarray, A, ptv: np.ndarray, organ: np.ndarray):
    X = np.asarray(X, dtype=np.float64)
    F = np.asarray(F, dtype=np.float64)
    R = X - F
    D = (A @ X.ravel()).reshape(12, 32, 32)
    T = (A @ F.ravel()).reshape(12, 32, 32)

    field_err = float(np.sqrt(np.sum(R ** 2) / np.sum(F ** 2)))

    def tv(M):
        return float(
            np.sum(np.abs(M[:, :, 1:] - M[:, :, :-1]))
            + np.sum(np.abs(M[:, 1:, :] - M[:, :-1, :]))
        )

    grad_err = tv(R) / tv(F)

    corrs = []
    for b in range(9):
        p = X[b].ravel() - float(np.mean(X[b]))
        q = F[b].ravel() - float(np.mean(F[b]))
        num = float(np.dot(p, q))
        den = float(np.sqrt(float(np.dot(p, p)) * float(np.dot(q, q)) + 1e-8) + 1e-8)
        corrs.append(num / den)
    struct_err = 1.0 - float(np.mean(corrs))

    energy_err = float(
        np.mean(
            [abs(25.0 * float(np.sum(R[b]))) / (25.0 * float(np.sum(F[b]))) for b in range(9)]
        )
    )

    pos = T > 0.0
    dose_err = float(np.sqrt(np.mean((D[pos] - T[pos]) ** 2)))

    tdist_err = float(np.mean(np.abs(np.sort(D[ptv]) - np.sort(T[ptv]))))

    d95_err = abs(_interp_quantile(D[ptv], 0.05) - _interp_quantile(T[ptv], 0.05))
    d2_err = abs(_interp_quantile(D[organ], 0.98) - _interp_quantile(T[organ], 0.98))
    safety_err = float(max(d95_err, d2_err))

    return {
        "field": field_err,
        "grad": grad_err,
        "struct": struct_err,
        "energy": energy_err,
        "dose": dose_err,
        "tdist": tdist_err,
        "d95_err": float(d95_err),
        "d2_err": float(d2_err),
        "safety": safety_err,
    }


def _send_ipc(stream, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("<Q", len(payload)) + payload)
    stream.flush()


def _read_exact_fd(fd: int, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("worker closed response pipe")
        buf.extend(chunk)
    return bytes(buf)


def _recv_ipc_fd(fd: int):
    hdr = _read_exact_fd(fd, 8)
    (length,) = struct.unpack("<Q", hdr)
    return pickle.loads(_read_exact_fd(fd, length))


class IsolatedCandidateSession:
    def __init__(self):
        self.r_fd, self.w_fd = os.pipe()
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, "-I", os.path.join(TESTS_DIR, "isolated_worker.py"), str(self.w_fd)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            pass_fds=(self.w_fd,),
            env=env,
        )
        os.close(self.w_fd)
        self.w_fd = None
        self.ready_msg = _recv_ipc_fd(self.r_fd)

    def call(self, inputs: dict):
        _send_ipc(self.proc.stdin, {"cmd": "run", "inputs": inputs})
        return _recv_ipc_fd(self.r_fd)

    def close(self):
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                _send_ipc(self.proc.stdin, {"cmd": "stop"})
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=5)
        try:
            if self.r_fd is not None:
                os.close(self.r_fd)
                self.r_fd = None
        except Exception:
            pass


def _write_outputs(results: dict, passed: bool):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w") as f:
        f.write("1.0\n" if passed else "0.0\n")


def main():
    t0 = time.monotonic()
    cases_log = []
    families = {}

    # 1. Integrity check on frozen upstream files
    frozen_ok, frozen_mismatches = _check_frozen_files()
    cases_log.append(
        {
            "id": "integrity_frozen_files",
            "family": "integrity_and_contract",
            "passed": frozen_ok,
            "detail": "ok" if frozen_ok else ",".join(frozen_mismatches),
        }
    )
    if not frozen_ok:
        families["integrity_and_contract"] = {"total": 1, "pass": 0, "fail": 1}
        results = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": families,
            "cases": cases_log,
            "error": f"Frozen file integrity violation: {frozen_mismatches}",
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        _write_outputs(results, False)
        return

    # Import frozen upstream predictor and hidden phantom generator in parent process
    sys.path.insert(0, WORKSPACE_DIR)
    sys.path.insert(0, TESTS_DIR)
    import predict as frozen_predict
    import phantom_gen

    # Start fresh isolated candidate worker
    session = None
    try:
        session = IsolatedCandidateSession()
    except Exception as exc:
        cases_log.append(
            {
                "id": "worker_startup",
                "family": "integrity_and_contract",
                "passed": False,
                "detail": f"worker startup failed: {exc}",
            }
        )
        families["integrity_and_contract"] = {"total": 2, "pass": 1, "fail": 1}
        results = {
            "counts": {"total": 2, "pass": 1, "fail": 1},
            "families": families,
            "cases": cases_log,
            "error": f"Worker startup failed: {exc}",
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        _write_outputs(results, False)
        return

    if session.ready_msg.get("status") != "ready":
        err_msg = session.ready_msg.get("error", "unknown import error")
        session.close()
        cases_log.append(
            {
                "id": "candidate_import",
                "family": "integrity_and_contract",
                "passed": False,
                "detail": err_msg[:500],
            }
        )
        families["integrity_and_contract"] = {"total": 2, "pass": 1, "fail": 1}
        results = {
            "counts": {"total": 2, "pass": 1, "fail": 1},
            "families": families,
            "cases": cases_log,
            "error": err_msg[:500],
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        _write_outputs(results, False)
        return

    cases_log.append(
        {
            "id": "candidate_import",
            "family": "integrity_and_contract",
            "passed": True,
            "detail": session.ready_msg.get("module_path", ""),
        }
    )

    # 2. Evaluate all 12 regimes x 12 cases = 144 cases
    regime_metrics = {r["name"]: [] for r in phantom_gen.REGIMES}
    all_metrics = []
    sentinel_pairs = []  # (regime_idx, case_idx, inputs, X_orig)
    sentinel_targets = {(0, 0), (6, 3), (8, 5), (11, 7)}
    peak_worker_rss_kb = 0
    contract_failures = 0
    safety_failures = 0

    try:
        for r_idx, rcfg in enumerate(phantom_gen.REGIMES):
            rname = rcfg["name"]
            r_pass = 0
            r_fail = 0
            for c_idx in range(CASES_PER_REGIME):
                cid = f"{rname}_c{c_idx:02d}"
                inputs, truth = phantom_gen.generate_case(
                    r_idx, c_idx, frozen_predict.predict_patient_9_fluences
                )
                resp = session.call(inputs)
                peak_worker_rss_kb = max(peak_worker_rss_kb, int(resp.get("rss_kb", 0)))
                if resp.get("status") != "ok":
                    contract_failures += 1
                    r_fail += 1
                    cases_log.append(
                        {
                            "id": cid,
                            "family": rname,
                            "passed": False,
                            "detail": resp.get("error", "unknown error")[:400],
                        }
                    )
                    continue

                X = resp["X"]
                if (r_idx, c_idx) in sentinel_targets:
                    sentinel_pairs.append((r_idx, c_idx, inputs, X.copy()))

                m = _score_case(X, truth["F"], inputs["A"], inputs["ptv"], inputs["organ"])
                regime_metrics[rname].append(m)
                all_metrics.append(m)
                case_ok = m["safety"] <= SAFETY_CEIL
                if case_ok:
                    r_pass += 1
                else:
                    r_fail += 1
                    safety_failures += 1
                cases_log.append(
                    {
                        "id": cid,
                        "family": rname,
                        "passed": case_ok,
                        "metrics": {k: round(v, 6) for k, v in m.items()},
                    }
                )
            families[rname] = {"total": CASES_PER_REGIME, "pass": r_pass, "fail": r_fail}
    except Exception as exc:
        contract_failures += 1
        cases_log.append(
            {
                "id": "worker_runtime_crash",
                "family": "integrity_and_contract",
                "passed": False,
                "detail": str(exc),
            }
        )
    finally:
        session.close()

    # 3. Repeatability & zero cross-case statefulness check (fresh isolated worker, reversed order)
    repeat_ok = False
    repeat_max_diff = None
    repeat_detail = "skipped due to prior errors"
    if contract_failures == 0 and len(sentinel_pairs) == len(sentinel_targets):
        rep_session = None
        try:
            rep_session = IsolatedCandidateSession()
            if rep_session.ready_msg.get("status") == "ready":
                diffs = []
                for r_idx, c_idx, inputs, X_orig in reversed(sentinel_pairs):
                    resp = rep_session.call(inputs)
                    peak_worker_rss_kb = max(peak_worker_rss_kb, int(resp.get("rss_kb", 0)))
                    if resp.get("status") != "ok":
                        diffs.append(float("inf"))
                        repeat_detail = resp.get("error", "repeat error")[:300]
                        break
                    diffs.append(float(np.max(np.abs(resp["X"] - X_orig))))
                if len(diffs) == len(sentinel_pairs) and np.all(np.isfinite(diffs)):
                    repeat_max_diff = float(max(diffs))
                    repeat_ok = repeat_max_diff <= REPEATABILITY_TOL
                    repeat_detail = f"max_abs_diff={repeat_max_diff:.3e}"
            else:
                repeat_detail = rep_session.ready_msg.get("error", "import error")[:300]
        except Exception as exc:
            repeat_detail = f"repeatability crash: {exc}"
        finally:
            if rep_session is not None:
                rep_session.close()

    cases_log.append(
        {
            "id": "repeatability_and_stateless",
            "family": "repeatability_and_resources",
            "passed": repeat_ok,
            "detail": repeat_detail,
        }
    )

    # 4. Memory budget check (<= 3 GiB worker RSS)
    parent_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    mem_ok = peak_worker_rss_kb <= MAX_RSS_KB
    cases_log.append(
        {
            "id": "memory_budget_3gib",
            "family": "repeatability_and_resources",
            "passed": mem_ok,
            "detail": f"worker_peak_rss_mb={peak_worker_rss_kb/1024.0:.1f} parent_peak_rss_mb={parent_rss_kb/1024.0:.1f}",
        }
    )
    families["repeatability_and_resources"] = {
        "total": 2,
        "pass": int(repeat_ok) + int(mem_ok),
        "fail": int(not repeat_ok) + int(not mem_ok),
    }

    # 5. Pooled & per-regime lock evaluation
    pooled = {}
    regime_max = {}
    regime_means = {}
    lock_checks_pass = 0
    lock_checks_total = 12
    all_locks_ok = False

    if contract_failures == 0 and len(all_metrics) == TOTAL_CASES:
        for rname, mlist in regime_metrics.items():
            regime_means[rname] = {
                k: float(np.mean([m[k] for m in mlist])) for k in CEIL_POOLED
            }
        for k in CEIL_POOLED:
            pooled[k] = float(np.mean([m[k] for m in all_metrics]))
            regime_max[k] = float(max(regime_means[r][k] for r in regime_means))
            p_ok = pooled[k] <= CEIL_POOLED[k]
            r_ok = regime_max[k] <= CEIL_REGIME[k]
            lock_checks_pass += int(p_ok) + int(r_ok)
            cases_log.append(
                {
                    "id": f"pooled_lock_{k}",
                    "family": "quantitative_locks",
                    "passed": p_ok,
                    "value": round(pooled[k], 6),
                    "ceiling": CEIL_POOLED[k],
                }
            )
            cases_log.append(
                {
                    "id": f"regime_lock_{k}",
                    "family": "quantitative_locks",
                    "passed": r_ok,
                    "value": round(regime_max[k], 6),
                    "ceiling": CEIL_REGIME[k],
                }
            )
        all_locks_ok = lock_checks_pass == lock_checks_total
    else:
        for k in CEIL_POOLED:
            cases_log.append(
                {"id": f"pooled_lock_{k}", "family": "quantitative_locks", "passed": False, "detail": "incomplete run"}
            )
            cases_log.append(
                {"id": f"regime_lock_{k}", "family": "quantitative_locks", "passed": False, "detail": "incomplete run"}
            )

    families["quantitative_locks"] = {
        "total": lock_checks_total,
        "pass": lock_checks_pass,
        "fail": lock_checks_total - lock_checks_pass,
    }

    int_cases = [c for c in cases_log if c["family"] == "integrity_and_contract"]
    families["integrity_and_contract"] = {
        "total": len(int_cases),
        "pass": sum(1 for c in int_cases if c["passed"]),
        "fail": sum(1 for c in int_cases if not c["passed"]),
    }

    total_n = len(cases_log)
    pass_n = sum(1 for c in cases_log if c["passed"])
    fail_n = total_n - pass_n
    overall_pass = (
        frozen_ok
        and contract_failures == 0
        and safety_failures == 0
        and repeat_ok
        and mem_ok
        and all_locks_ok
        and fail_n == 0
    )

    safety_max = float(max((m["safety"] for m in all_metrics), default=float("inf")))
    results = {
        "counts": {"total": total_n, "pass": pass_n, "fail": fail_n},
        "families": families,
        "pooled": {k: round(v, 6) for k, v in pooled.items()},
        "pooled_ceilings": CEIL_POOLED,
        "regime_max": {k: round(v, 6) for k, v in regime_max.items()},
        "regime_ceilings": CEIL_REGIME,
        "regime_means": {
            r: {k: round(v, 6) for k, v in d.items()} for r, d in regime_means.items()
        },
        "safety_max": round(safety_max, 6) if np.isfinite(safety_max) else None,
        "safety_ceiling": SAFETY_CEIL,
        "repeatability_max_diff": repeat_max_diff,
        "worker_peak_rss_mb": round(peak_worker_rss_kb / 1024.0, 2),
        "parent_peak_rss_mb": round(parent_rss_kb / 1024.0, 2),
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "overall_pass": overall_pass,
        "cases": cases_log,
    }
    _write_outputs(results, overall_pass)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        os.makedirs(LOG_DIR, exist_ok=True)
        err = traceback.format_exc()
        _write_outputs(
            {
                "counts": {"total": 1, "pass": 0, "fail": 1},
                "families": {"grader_internal": {"total": 1, "pass": 0, "fail": 1}},
                "cases": [{"id": "grader_fatal", "family": "grader_internal", "passed": False, "detail": err[:1000]}],
                "error": err[:1000],
            },
            False,
        )
