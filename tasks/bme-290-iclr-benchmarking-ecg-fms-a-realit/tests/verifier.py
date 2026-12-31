"""Independent hidden verifier for 12-lead ECG vector restoration."""
import hashlib
import importlib.util
import json
import os
import resource
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phantom as ph

WORKSPACE = Path("/workspace")
TESTS_DIR = Path(__file__).resolve().parent
LOGS_DIR = Path("/logs/verifier")

LIMITS_POOLED = {
    "displacement": 0.0049,
    "complex": 0.0094,
    "repolarization": 0.0082,
    "gap": 0.0073,
    "drift": 0.0340,
}
LIMITS_WORST = {
    "displacement": 0.0071,
    "complex": 0.0122,
    "repolarization": 0.0126,
    "gap": 0.0100,
    "drift": 0.0491,
}

HARD_LIMIT_BASE_DIFF = 0.0345
HARD_LIMIT_MEDIAN_RES = 0.063
HARD_LIMIT_MAG = 8.0
MAX_RSS_MIB = 3072.0
MAX_WALL_SEC = 580.0
DETERMINISM_TOL = 1e-12


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _send_msg(sock, payload: bytes):
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def _recv_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Worker IPC closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock) -> bytes:
    hdr = _recv_exact(sock, 4)
    (length,) = struct.unpack("!I", hdr)
    return _recv_exact(sock, length)


def check_integrity(manifest):
    """Verify fixed framework file digests and preserved byte prefixes."""
    cases = []
    ok = True

    for rel, expected in manifest["fixed_sha256"].items():
        p = WORKSPACE / rel
        if not p.is_file():
            cases.append({"name": f"fixed_digest:{rel}", "passed": False, "detail": "missing file"})
            ok = False
            continue
        actual = _sha256_bytes(p.read_bytes())
        passed = actual == expected
        if not passed:
            ok = False
        cases.append(
            {
                "name": f"fixed_digest:{rel}",
                "passed": passed,
                "detail": "ok" if passed else f"sha256 mismatch ({actual[:12]} != {expected[:12]})",
            }
        )

    for rel, spec in manifest["prefix_sha256"].items():
        p = WORKSPACE / rel
        if not p.is_file():
            cases.append({"name": f"prefix_digest:{rel}", "passed": False, "detail": "missing file"})
            ok = False
            continue
        raw = p.read_bytes()
        pref = raw[: spec["length"]]
        actual = _sha256_bytes(pref)
        passed = len(pref) == spec["length"] and actual == spec["sha256"]
        if not passed:
            ok = False
        cases.append(
            {
                "name": f"prefix_digest:{rel}",
                "passed": passed,
                "detail": "ok" if passed else "preserved prefix modified",
            }
        )

    return ok, cases


def build_clean_probe_env(manifest, clean_dir: Path):
    """Stage a clean copy of probe + models + verified original data prefixes (no candidate code)."""
    for rel in manifest["fixed_sha256"]:
        dst = clean_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORKSPACE / rel, dst)

    # Write ONLY the verified untouched prefixes + stub raise NotImplementedError
    for rel, spec in manifest["prefix_sha256"].items():
        dst = clean_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        pref = (WORKSPACE / rel).read_bytes()[: spec["length"]]
        dst.write_bytes(pref + b"        raise NotImplementedError\n")

    sys.path.insert(0, str(clean_dir))
    import probe as clean_probe
    net = clean_probe.frozen()
    return clean_probe, net


def build_candidate_stage(manifest, stage_dir: Path):
    """Stage ONLY the two edited modules + verified fixed files into an isolated directory."""
    for rel in manifest["fixed_sha256"]:
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORKSPACE / rel, dst)
    for rel in manifest["prefix_sha256"]:
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORKSPACE / rel, dst)


class WorkerClient:
    def __init__(self, stage_dir: Path, sock_dir: Path):
        self.sock_path = str(sock_dir / "worker.sock")
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(self.sock_path)
        self.srv.listen(1)
        self.srv.settimeout(30.0)

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        # Scrub any custom env vars that shouldn't leak
        env.pop("PYTHONPATH", None)

        self.proc = subprocess.Popen(
            [sys.executable, str(TESTS_DIR / "worker.py"), str(stage_dir), self.sock_path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        try:
            self.conn, _ = self.srv.accept()
            self.conn.settimeout(120.0)
        except Exception:
            self.close()
            raise

    def eval_record(self, leads: np.ndarray, field: np.ndarray, triggers: np.ndarray):
        payload = (
            b"EVAL"
            + struct.pack("!I", len(triggers))
            + np.ascontiguousarray(leads, dtype=np.float64).tobytes()
            + np.ascontiguousarray(field, dtype=np.float64).tobytes()
            + np.ascontiguousarray(triggers, dtype=np.int64).tobytes()
        )
        _send_msg(self.conn, payload)
        resp = _recv_msg(self.conn)
        tag = resp[:4]
        if tag == b"ERR!":
            return None, None, resp[4:].decode("utf-8", errors="replace")
        if tag != b"OK!!":
            return None, None, f"Protocol error: {tag!r}"
        arr_bytes = 1000 * 3 * 8
        B = np.frombuffer(resp[4 : 4 + arr_bytes], dtype=np.float64).reshape(1000, 3).copy()
        H = np.frombuffer(resp[4 + arr_bytes : 4 + 2 * arr_bytes], dtype=np.float64).reshape(1000, 3).copy()
        return B, H, None

    def shutdown(self):
        stats = None
        try:
            _send_msg(self.conn, b"QUIT")
            resp = _recv_msg(self.conn)
            if resp[:4] == b"BYE!":
                tot, out_b, max_thr, sub_c, rss_kb, child_cpu = struct.unpack("!IIIIQd", resp[4:36])
                stats = {
                    "worker_records": tot,
                    "stdout_bytes": out_b,
                    "max_torch_threads": max_thr,
                    "subprocess_attempts": sub_c,
                    "worker_rss_mib": rss_kb / 1024.0,
                    "child_cpu_sec": child_cpu,
                }
        except Exception:
            pass
        self.close()
        return stats

    def close(self):
        for obj in (getattr(self, "conn", None), getattr(self, "srv", None)):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        if getattr(self, "proc", None) is not None:
            try:
                self.proc.wait(timeout=5.0)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass


def write_outputs(results: dict, reward: float):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    (LOGS_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (LOGS_DIR / "reward.txt").write_text(f"{reward:.1f}\n")


def run_verifier():
    t_start = time.monotonic()
    manifest = json.loads((TESTS_DIR / "manifest.json").read_text())

    families = {}
    cases = []

    def add_case(family: str, name: str, passed: bool, detail: str = ""):
        cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
        f = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        f["total"] += 1
        if passed:
            f["pass"] += 1
        else:
            f["fail"] += 1

    # 1. Integrity & anti-bypass prefix/fixed-file checks
    integ_ok, integ_cases = check_integrity(manifest)
    for c in integ_cases:
        add_case("integrity_and_antibypass", c["name"], c["passed"], c["detail"])

    if not integ_ok:
        total = len(cases)
        passed = sum(1 for c in cases if c["passed"])
        write_outputs(
            {
                "counts": {"total": total, "pass": passed, "fail": total - passed},
                "families": families,
                "cases": cases,
                "metrics": {"aborted": "integrity check failed"},
            },
            0.0,
        )
        return

    tmp_root = Path(tempfile.mkdtemp(prefix="bme_verif_"))
    try:
        clean_dir = tmp_root / "clean_probe"
        stage_dir = tmp_root / "candidate_stage"
        sock_dir = tmp_root / "ipc"
        clean_dir.mkdir()
        stage_dir.mkdir()
        sock_dir.mkdir()

        clean_probe, net = build_clean_probe_env(manifest, clean_dir)
        build_candidate_stage(manifest, stage_dir)

        try:
            worker = WorkerClient(stage_dir, sock_dir)
        except Exception as exc:
            add_case("integrity_and_antibypass", "worker_startup", False, str(exc))
            total = len(cases)
            passed = sum(1 for c in cases if c["passed"])
            write_outputs(
                {
                    "counts": {"total": total, "pass": passed, "fail": total - passed},
                    "families": families,
                    "cases": cases,
                    "metrics": {"aborted": f"worker startup failed: {exc}"},
                },
                0.0,
            )
            return

        add_case("integrity_and_antibypass", "worker_startup", True, "isolated worker started")

        # 2. Determinism & zero cross-record state leakage check (12 records forward then reversed)
        det_recs = [ph.generate_record(r_idx, 0, master_seed=999001) for r_idx in range(ph.REGIMES_PER_SUITE)]
        fwd_out = []
        det_err = None
        for r_idx, (leads, field, triggers, _C, _D, _Y) in enumerate(det_recs):
            B, H, err = worker.eval_record(leads, field, triggers)
            if err is not None:
                det_err = f"regime {r_idx}: {err}"
                break
            fwd_out.append((B, H))

        if det_err is not None:
            add_case("determinism_and_no_leakage", "forward_pass", False, det_err)
            worker.shutdown()
            total = len(cases)
            passed = sum(1 for c in cases if c["passed"])
            write_outputs(
                {
                    "counts": {"total": total, "pass": passed, "fail": total - passed},
                    "families": families,
                    "cases": cases,
                    "metrics": {"aborted": f"determinism pass failed: {det_err}"},
                },
                0.0,
            )
            return

        add_case("determinism_and_no_leakage", "forward_pass", True, "12 probe records evaluated")
        max_det_diff = 0.0
        rev_err = None
        for r_idx in range(ph.REGIMES_PER_SUITE - 1, -1, -1):
            leads, field, triggers, _C, _D, _Y = det_recs[r_idx]
            B2, H2, err = worker.eval_record(leads, field, triggers)
            if err is not None:
                rev_err = f"regime {r_idx}: {err}"
                break
            B1, H1 = fwd_out[r_idx]
            d = max(float(np.max(np.abs(B1 - B2))), float(np.max(np.abs(H1 - H2))))
            if d > max_det_diff:
                max_det_diff = d

        det_ok = (rev_err is None) and (max_det_diff <= DETERMINISM_TOL)
        add_case(
            "determinism_and_no_leakage",
            "reverse_order_invariance",
            det_ok,
            rev_err if rev_err else f"max_abs_diff={max_det_diff:.2e}",
        )

        # 3. Full 12-regime x 96-record evaluation (1152 records)
        regime_metrics = {}
        hard_fail_base_diff = 0
        hard_fail_median_res = 0
        hard_fail_runtime = 0
        first_runtime_err = None
        max_observed_base_diff = 0.0
        max_observed_median_res = 0.0
        aborted = None

        for r_idx, rname in enumerate(ph.REGIME_NAMES):
            disp_l, qrs_l, rep_l, gap_l, drift_l = [], [], [], [], []
            r_hard_ok = True

            for batch_start in range(0, ph.RECORDS_PER_REGIME, 16):
                if time.monotonic() - t_start > MAX_WALL_SEC:
                    aborted = f"wall time budget exceeded at {rname} batch {batch_start}"
                    break
                probe_batch = []
                batch_ok = True
                for k in range(batch_start, batch_start + 16):
                    leads, field, triggers, C, D, Y = ph.generate_record(r_idx, k)
                    B, H, err = worker.eval_record(leads, field, triggers)
                    if err is not None:
                        hard_fail_runtime += 1
                        r_hard_ok = False
                        batch_ok = False
                        if first_runtime_err is None:
                            first_runtime_err = f"{rname}[{k}]: {err}"
                        break

                    X = H @ field.T
                    obs = np.isfinite(leads)

                    base_diff = float(np.max(np.abs(np.diff(B, axis=0))))
                    if base_diff > max_observed_base_diff:
                        max_observed_base_diff = base_diff
                    if base_diff > HARD_LIMIT_BASE_DIFF:
                        hard_fail_base_diff += 1
                        r_hard_ok = False

                    med_res = float(np.median(np.abs((leads - X - B @ field.T)[obs])))
                    if med_res > max_observed_median_res:
                        max_observed_median_res = med_res
                    if med_res > HARD_LIMIT_MEDIAN_RES:
                        hard_fail_median_res += 1
                        r_hard_ok = False

                    disp_l.append(float(np.mean(np.abs(B - D))))

                    q_mask = np.zeros(ph.N_SAMPLES, dtype=bool)
                    t_mask = np.zeros(ph.N_SAMPLES, dtype=bool)
                    for r in triggers:
                        ri = int(r)
                        q_mask[max(0, ri - 7) : min(ph.N_SAMPLES, ri + 8)] = True
                        t_mask[max(0, ri + 8) : min(ph.N_SAMPLES, ri + 41)] = True

                    qrs_l.append(float(np.mean(np.abs(X[q_mask] - Y[q_mask]))))
                    rep_l.append(float(np.mean(np.abs(X[t_mask] - Y[t_mask]))))
                    gap_l.append(float(np.mean(np.abs(X[~obs] - Y[~obs]))))

                    probe_batch.append(Y)
                    probe_batch.append(X)

                if not batch_ok:
                    aborted = first_runtime_err
                    break

                # Exact CONTRACT.md batching: 16 records interleaved [clean, restored] in float32 -> float64 subtraction
                p_out = clean_probe.measure(net, probe_batch).astype(np.float64)
                dr = np.mean(np.abs(p_out[1::2] - p_out[0::2]), axis=1)
                drift_l.extend(dr.tolist())

            if aborted is not None:
                add_case(rname, "regime_completed", False, aborted)
                break

            rm = {
                "displacement": float(np.mean(disp_l)),
                "complex": float(np.mean(qrs_l)),
                "repolarization": float(np.mean(rep_l)),
                "gap": float(np.mean(gap_l)),
                "drift": float(np.mean(drift_l)),
            }
            regime_metrics[rname] = rm

            # Per-regime worst-limit checks + hard-limit pass check
            add_case(rname, "hard_limits_96_records", r_hard_ok, "all 96 records valid" if r_hard_ok else "hard limit violated")
            for metric_key, lim in LIMITS_WORST.items():
                val = rm[metric_key]
                add_case(rname, f"{metric_key}_within_worst_limit", val <= lim, f"{val:.6f} <= {lim:.6f}")

        w_stats = worker.shutdown() or {}
        elapsed_sec = time.monotonic() - t_start
        parent_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        worker_rss_mib = float(w_stats.get("worker_rss_mib", 0.0))
        combined_rss_mib = parent_rss_mib + worker_rss_mib

        # 4. Hard limits & resource budget family
        add_case(
            "hard_limits_and_resources",
            "zero_runtime_errors",
            hard_fail_runtime == 0 and aborted is None,
            "ok" if (hard_fail_runtime == 0 and aborted is None) else str(first_runtime_err or aborted),
        )
        add_case(
            "hard_limits_and_resources",
            "baseline_diff_limit",
            hard_fail_base_diff == 0 and aborted is None,
            f"max={max_observed_base_diff:.6f} <= {HARD_LIMIT_BASE_DIFF} (violations={hard_fail_base_diff})",
        )
        add_case(
            "hard_limits_and_resources",
            "residual_median_limit",
            hard_fail_median_res == 0 and aborted is None,
            f"max={max_observed_median_res:.6f} <= {HARD_LIMIT_MEDIAN_RES} (violations={hard_fail_median_res})",
        )
        add_case(
            "hard_limits_and_resources",
            "zero_candidate_stdout",
            int(w_stats.get("stdout_bytes", 0)) == 0,
            f"stdout_bytes={w_stats.get('stdout_bytes', 0)}",
        )
        add_case(
            "hard_limits_and_resources",
            "no_subprocesses",
            int(w_stats.get("subprocess_attempts", 0)) == 0 and float(w_stats.get("child_cpu_sec", 0.0)) == 0.0,
            f"attempts={w_stats.get('subprocess_attempts', 0)}, child_cpu={w_stats.get('child_cpu_sec', 0.0):.3f}s",
        )
        add_case(
            "hard_limits_and_resources",
            "torch_threads_limit",
            int(w_stats.get("max_torch_threads", 0)) <= 2,
            f"max_torch_threads={w_stats.get('max_torch_threads', 0)} <= 2",
        )
        add_case(
            "hard_limits_and_resources",
            "memory_under_3gib",
            combined_rss_mib < MAX_RSS_MIB,
            f"combined_rss={combined_rss_mib:.1f} MiB (parent={parent_rss_mib:.1f}, worker={worker_rss_mib:.1f}) < {MAX_RSS_MIB:.0f}",
        )
        add_case(
            "hard_limits_and_resources",
            "runtime_under_600s",
            elapsed_sec < 600.0,
            f"elapsed={elapsed_sec:.2f}s < 600s",
        )

        # 5. Pooled & Worst-Regime Acceptance SLAs (exact CONTRACT.md table)
        pooled = {}
        worst = {}
        if len(regime_metrics) == ph.REGIMES_PER_SUITE:
            for k in LIMITS_POOLED:
                vals = [regime_metrics[rn][k] for rn in ph.REGIME_NAMES]
                pooled[k] = float(np.mean(vals))
                worst[k] = float(np.max(vals))
                add_case(
                    "acceptance_slas",
                    f"pooled_{k}",
                    pooled[k] <= LIMITS_POOLED[k],
                    f"{pooled[k]:.6f} <= {LIMITS_POOLED[k]:.6f}",
                )
                add_case(
                    "acceptance_slas",
                    f"worst_regime_{k}",
                    worst[k] <= LIMITS_WORST[k],
                    f"{worst[k]:.6f} <= {LIMITS_WORST[k]:.6f}",
                )
        else:
            for k in LIMITS_POOLED:
                add_case("acceptance_slas", f"pooled_{k}", False, "incomplete evaluation")
                add_case("acceptance_slas", f"worst_regime_{k}", False, "incomplete evaluation")

        total = len(cases)
        passed = sum(1 for c in cases if c["passed"])
        failed = total - passed
        reward = 1.0 if (total > 0 and failed == 0) else 0.0

        results = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": families,
            "cases": cases,
            "metrics": {
                "elapsed_sec": round(elapsed_sec, 3),
                "combined_rss_mib": round(combined_rss_mib, 2),
                "max_base_diff": max_observed_base_diff,
                "max_median_res": max_observed_median_res,
                "pooled": pooled,
                "worst_regime": worst,
                "limits_pooled": LIMITS_POOLED,
                "limits_worst": LIMITS_WORST,
                "regimes": regime_metrics,
                "worker": w_stats,
            },
        }
        write_outputs(results, reward)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    try:
        run_verifier()
    except Exception as exc:
        write_outputs(
            {
                "counts": {"total": 1, "pass": 0, "fail": 1},
                "families": {"verifier_error": {"total": 1, "pass": 0, "fail": 1}},
                "cases": [{"family": "verifier_error", "name": "unexpected_exception", "passed": False, "detail": str(exc)}],
                "metrics": {"error": str(exc)},
            },
            0.0,
        )
