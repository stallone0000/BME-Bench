"""Isolated blind verifier for needle-driver tracking contract."""
import json
import os
import resource
import struct
import subprocess
import sys
import time
import numpy as np

import ref_ops
import suite_gen

SUBMISSION_TIMEOUT_SEC = 480.0
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB

WORKER_BOOTSTRAP = r"""
import io, os, sys, struct, resource, traceback
import numpy as np

# Ensure /tests is never on sys.path
sys.path = [p for p in sys.path if not os.path.abspath(p).startswith("/tests")]
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

# Capture stdout/stderr during import to enforce silent import
_buf_out = io.StringIO()
_buf_err = io.StringIO()
_orig_out, _orig_err = sys.stdout, sys.stderr
_raw_in = sys.stdin.buffer
_raw_out = os.fdopen(int(os.environ.pop("BME_IPC_FD")), "wb", buffering=0)

def _send_msg(tag: int, payload: bytes):
    _raw_out.write(struct.pack("<BQ", tag, len(payload)))
    if payload:
        _raw_out.write(payload)
    _raw_out.flush()

def _recv_exact(n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = _raw_in.read(rem)
        if not b:
            raise EOFError("IPC stream closed")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)

try:
    sys.stdout, sys.stderr = _buf_out, _buf_err
    import action_utils
    fn = getattr(action_utils, "reconstruct", None)
    sys.stdout, sys.stderr = _orig_out, _orig_err
    imp_out = _buf_out.getvalue()
    imp_err = _buf_err.getvalue()
    if fn is None or not callable(fn):
        _send_msg(0, b"action_utils.reconstruct is missing or not callable")
        sys.exit(2)
    info = f"{len(imp_out)}:{len(imp_err)}:{imp_out[:200]}|{imp_err[:200]}".encode("utf-8")
    _send_msg(1, info)
except Exception as exc:
    sys.stdout, sys.stderr = _orig_out, _orig_err
    _send_msg(0, f"Import failed: {type(exc).__name__}: {exc}\n{traceback.format_exc()}".encode("utf-8"))
    sys.exit(2)

# Redirect stray prints inside reconstruct to stderr so IPC fd=3 stays pristine
sys.stdout = sys.stderr

while True:
    hdr = _raw_in.read(1)
    if not hdr:
        break
    cmd = hdr[0]
    if cmd == 0:
        # Report peak RSS in KiB and exit
        rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        _send_msg(2, struct.pack("<Q", rss_kib))
        break
    elif cmd == 1:
        # Receive clip: T (I), f (d), baseline (d), sigma (d), pixels (T*2*9*2*8), enc ((T+6)*9*8)
        meta = _recv_exact(4 + 8 * 3)
        T, f_val, bl_val, sig_val = struct.unpack("<Iddd", meta)
        px_bytes = _recv_exact(T * 2 * 9 * 2 * 8)
        enc_bytes = _recv_exact((T + 6) * 9 * 8)
        pixels = np.frombuffer(px_bytes, dtype=np.float64).reshape(T, 2, 9, 2).copy()
        enc = np.frombuffer(enc_bytes, dtype=np.float64).reshape(T + 6, 9).copy()
        try:
            res = fn(pixels, enc, float(f_val), float(bl_val), float(sig_val))
            if not isinstance(res, np.ndarray):
                _send_msg(0, f"Non-ndarray return: {type(res).__name__}".encode("utf-8"))
                continue
            if res.dtype != np.float64:
                _send_msg(0, f"Wrong dtype: {res.dtype}".encode("utf-8"))
                continue
            if res.shape != (T, 9):
                _send_msg(0, f"Wrong shape: {res.shape} != ({T}, 9)".encode("utf-8"))
                continue
            arr_c = np.ascontiguousarray(res, dtype=np.float64)
            _send_msg(1, arr_c.tobytes())
        except Exception as exc:
            _send_msg(0, f"Exception in reconstruct: {type(exc).__name__}: {exc}".encode("utf-8"))
"""


class SubmissionWorker:
    def __init__(self, timeout_sec: float = SUBMISSION_TIMEOUT_SEC):
        self.timeout_sec = timeout_sec
        self.t_start = time.monotonic()
        self.proc = None
        self.r_fd = None
        self.r_file = None
        self.import_silent = False
        self.import_msg = ""
        self.peak_rss_bytes = 0

    def start(self):
        r_fd, w_fd = os.pipe()
        os.set_inheritable(w_fd, True)
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["NUMEXPR_NUM_THREADS"] = "2"
        env["PYTHONPATH"] = "/workspace"
        env["BME_IPC_FD"] = str(w_fd)

        self.proc = subprocess.Popen(
            [sys.executable, "-c", WORKER_BOOTSTRAP],
            cwd="/workspace",
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(w_fd,),
        )
        os.close(w_fd)
        self.r_fd = r_fd
        self.r_file = os.fdopen(r_fd, "rb", buffering=0)

        tag, payload = self._recv_msg()
        if tag != 1:
            msg = payload.decode("utf-8", errors="replace")
            self.import_msg = msg
            return False, msg
        parts = payload.decode("utf-8", errors="replace").split(":", 2)
        out_len = int(parts[0])
        err_len = int(parts[1])
        self.import_silent = (out_len == 0 and err_len == 0)
        self.import_msg = "ok" if self.import_silent else f"Non-silent import (stdout={out_len}B, stderr={err_len}B): {parts[2]}"
        return True, "ok"

    def _remaining(self) -> float:
        return self.timeout_sec - (time.monotonic() - self.t_start)

    def _recv_exact(self, n: int) -> bytes:
        import select
        chunks = []
        rem = n
        while rem > 0:
            left = self._remaining()
            if left <= 0:
                raise TimeoutError(f"Submission exceeded {self.timeout_sec:.1f}s timeout")
            rlist, _, _ = select.select([self.r_fd], [], [], min(left, 5.0))
            if not rlist:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"Worker exited prematurely with code {self.proc.returncode}")
                continue
            b = os.read(self.r_fd, rem)
            if not b:
                raise RuntimeError(f"Worker closed IPC channel (rc={self.proc.poll()})")
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    def _recv_msg(self):
        hdr = self._recv_exact(9)
        tag, length = struct.unpack("<BQ", hdr)
        payload = self._recv_exact(length) if length > 0 else b""
        return tag, payload

    def call(self, pixels: np.ndarray, enc: np.ndarray, f: float, baseline: float, sigma: float):
        if self._remaining() <= 0:
            raise TimeoutError(f"Submission exceeded {self.timeout_sec:.1f}s timeout")
        T = int(pixels.shape[0])
        px_c = np.ascontiguousarray(pixels, dtype=np.float64)
        enc_c = np.ascontiguousarray(enc, dtype=np.float64)
        req = b"\x01" + struct.pack("<Iddd", T, float(f), float(baseline), float(sigma))
        self.proc.stdin.write(req)
        self.proc.stdin.write(px_c.tobytes())
        self.proc.stdin.write(enc_c.tobytes())
        self.proc.stdin.flush()

        tag, payload = self._recv_msg()
        if tag != 1:
            return None, payload.decode("utf-8", errors="replace")
        arr = np.frombuffer(payload, dtype=np.float64).reshape(T, 9).copy()
        return arr, "ok"

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(b"\x00")
                self.proc.stdin.flush()
                tag, payload = self._recv_msg()
                if tag == 2 and len(payload) == 8:
                    rss_kib = struct.unpack("<Q", payload)[0]
                    self.peak_rss_bytes = rss_kib * 1024
        except Exception:
            pass
        finally:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                if self.r_file:
                    self.r_file.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5.0)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
            self.proc = None


def write_results(results: dict, reward: float):
    os.makedirs("/logs/verifier", exist_ok=True)
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")


def main():
    t_verify_start = time.monotonic()
    cases = []
    families = {}
    metrics_out = {"pooled": {}, "regimes": {}, "ceilings": {"pooled": ref_ops.POOLED_CEIL, "regime": ref_ops.REGIME_CEIL}}

    def record(family: str, name: str, passed: bool, detail: str = "", extra: dict = None):
        entry = {"family": family, "name": name, "pass": bool(passed), "detail": detail}
        if extra:
            entry.update(extra)
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Prefix integrity check BEFORE running untrusted code
    ok_pref, msg_pref = ref_ops.verify_action_utils_prefix("/workspace/action_utils.py")
    record("contract_integrity", "prefix_integrity", ok_pref, msg_pref)

    worker = SubmissionWorker(timeout_sec=SUBMISSION_TIMEOUT_SEC)
    worker_started = False
    fatal_error = None

    if ok_pref:
        try:
            ok_imp, msg_imp = worker.start()
            worker_started = ok_imp
            if not ok_imp:
                record("contract_integrity", "silent_import", False, msg_imp)
                fatal_error = msg_imp
            else:
                record("contract_integrity", "silent_import", worker.import_silent, worker.import_msg)
        except Exception as exc:
            fatal_error = f"Worker startup failure: {type(exc).__name__}: {exc}"
            record("contract_integrity", "silent_import", False, fatal_error)
    else:
        record("contract_integrity", "silent_import", False, "Skipped due to prefix integrity failure")
        fatal_error = msg_pref

    # 2. Edge & boundary checks
    if worker_started and fatal_error is None:
        edge_ok = True
        edge_msgs = []
        try:
            for cname, Q, px, enc, f, bl, sig in suite_gen.generate_edge_cases():
                X, err = worker.call(px, enc, f, bl, sig)
                if X is None:
                    edge_ok = False
                    edge_msgs.append(f"{cname}: {err}")
                    continue
                ok_b, msg_b = ref_ops.check_state_array(X, Q.shape[0])
                if not ok_b:
                    edge_ok = False
                    edge_msgs.append(f"{cname}: {msg_b}")
        except Exception as exc:
            edge_ok = False
            edge_msgs.append(str(exc))
            fatal_error = str(exc)
        record("contract_integrity", "edge_and_boundary_cases", edge_ok, "ok" if edge_ok else "; ".join(edge_msgs))
    else:
        record("contract_integrity", "edge_and_boundary_cases", False, fatal_error or "Skipped")

    # 3. Anti-bypass sensor coupling checks (both pixels AND enc must genuinely drive reconstruction)
    if worker_started and fatal_error is None:
        coup_ok = True
        coup_msgs = []
        try:
            (px_a, px_a_shift, enc_s, f_a, bl_a, sig_a), (px_b, enc_pos, enc_neg, f_b, bl_b, sig_b, win) = (
                suite_gen.generate_coupling_probes()
            )
            Xa, ea = worker.call(px_a, enc_s, f_a, bl_a, sig_a)
            Xas, eas = worker.call(px_a_shift, enc_s, f_a, bl_a, sig_a)
            if Xa is None or Xas is None:
                coup_ok = False
                coup_msgs.append(f"optical probe failed: {ea} / {eas}")
            else:
                dx_opt = float(np.mean(Xas[:, 0] - Xa[:, 0]))
                if dx_opt < 1.5:
                    coup_ok = False
                    coup_msgs.append(f"Optical coupling too weak: dx={dx_opt:.3f}mm (<1.5mm)")

            Xbp, ebp = worker.call(px_b, enc_pos, f_b, bl_b, sig_b)
            Xbn, ebn = worker.call(px_b, enc_neg, f_b, bl_b, sig_b)
            if Xbp is None or Xbn is None:
                coup_ok = False
                coup_msgs.append(f"encoder outage probe failed: {ebp} / {ebn}")
            else:
                dx_enc = float(np.mean(Xbp[win[0] : win[1], 0] - Xbn[win[0] : win[1], 0]))
                if dx_enc < 2.0:
                    coup_ok = False
                    coup_msgs.append(f"Encoder outage coupling too weak: dx={dx_enc:.3f}mm (<2.0mm)")
        except Exception as exc:
            coup_ok = False
            coup_msgs.append(str(exc))
            fatal_error = str(exc)
        record("contract_integrity", "anti_bypass_sensor_coupling", coup_ok, "ok" if coup_ok else "; ".join(coup_msgs))
    else:
        record("contract_integrity", "anti_bypass_sensor_coupling", False, fatal_error or "Skipped")

    # 4. Main 12-regime x 48-clip evaluation (T = 76)
    det_probes = []  # Save 6 clips + outputs for post-suite determinism / statelessness check
    regime_means = {}
    all_regimes_valid = True

    for r_idx, reg_name in enumerate(suite_gen.REGIME_NAMES):
        if not worker_started or fatal_error is not None:
            all_regimes_valid = False
            record(reg_name, "physical_admissibility_48_clips", False, fatal_error or "Skipped")
            for mk in ref_ops.METRIC_KEYS:
                record(reg_name, f"sla_{mk}", False, fatal_error or "Skipped")
            continue

        clip_scores = []
        admissible_ok = True
        adm_err = ""
        try:
            for clip_i, (Q, px, enc, f, bl, sig, meta) in suite_gen.generate_regime_clips(r_idx):
                X, err = worker.call(px, enc, f, bl, sig)
                if X is None:
                    admissible_ok = False
                    adm_err = f"clip {clip_i}: {err}"
                    break
                ok_b, msg_b = ref_ops.check_state_array(X, suite_gen.CLIP_LEN)
                if not ok_b:
                    admissible_ok = False
                    adm_err = f"clip {clip_i}: {msg_b}"
                    break
                if clip_i == 0 and r_idx in (0, 3, 5, 7, 9, 11):
                    det_probes.append((f"{reg_name}_c0", px.copy(), enc.copy(), f, bl, sig, X.copy()))
                clip_scores.append(ref_ops.score_clip(Q, X, f))
        except Exception as exc:
            admissible_ok = False
            adm_err = str(exc)
            fatal_error = str(exc)

        record(reg_name, "physical_admissibility_48_clips", admissible_ok, "ok" if admissible_ok else adm_err)
        if not admissible_ok or len(clip_scores) != suite_gen.CLIPS_PER_REGIME:
            all_regimes_valid = False
            for mk in ref_ops.METRIC_KEYS:
                record(reg_name, f"sla_{mk}", False, adm_err or "Incomplete regime")
            continue

        rmean = {mk: float(np.mean([c[mk] for c in clip_scores])) for mk in ref_ops.METRIC_KEYS}
        regime_means[reg_name] = rmean
        metrics_out["regimes"][reg_name] = rmean
        for mk in ref_ops.METRIC_KEYS:
            val = rmean[mk]
            ceil = ref_ops.REGIME_CEIL[mk]
            hr = 100.0 * (1.0 - val / ceil)
            record(
                reg_name,
                f"sla_{mk}",
                val <= ceil,
                f"val={val:.6f} ceil={ceil:.6f} headroom={hr:+.2f}%",
                {"value": val, "ceiling": ceil, "headroom_pct": round(hr, 2)},
            )

    # 5. Pooled SLA across all 12 regimes
    if all_regimes_valid and len(regime_means) == len(suite_gen.REGIME_NAMES):
        pooled = {
            mk: float(np.mean([regime_means[r][mk] for r in suite_gen.REGIME_NAMES]))
            for mk in ref_ops.METRIC_KEYS
        }
        metrics_out["pooled"] = pooled
        for mk in ref_ops.METRIC_KEYS:
            val = pooled[mk]
            ceil = ref_ops.POOLED_CEIL[mk]
            hr = 100.0 * (1.0 - val / ceil)
            record(
                "pooled_sla",
                f"pooled_{mk}",
                val <= ceil,
                f"val={val:.6f} ceil={ceil:.6f} headroom={hr:+.2f}%",
                {"value": val, "ceiling": ceil, "headroom_pct": round(hr, 2)},
            )
    else:
        for mk in ref_ops.METRIC_KEYS:
            record("pooled_sla", f"pooled_{mk}", False, fatal_error or "Incomplete 12-regime evaluation")

    # 6. Post-suite determinism & no-cross-clip-leakage check (permuted replay in same interpreter)
    if worker_started and fatal_error is None and det_probes:
        det_ok = True
        det_msgs = []
        try:
            for pname, px, enc, f, bl, sig, X_ref in reversed(det_probes):
                X2, err = worker.call(px, enc, f, bl, sig)
                if X2 is None:
                    det_ok = False
                    det_msgs.append(f"{pname}: {err}")
                    continue
                max_diff = float(np.max(np.abs(X2 - X_ref)))
                if max_diff > 1e-12:
                    det_ok = False
                    det_msgs.append(f"{pname}: max_diff={max_diff:.3e} (>1e-12)")
        except Exception as exc:
            det_ok = False
            det_msgs.append(str(exc))
            fatal_error = str(exc)
        record("contract_integrity", "determinism_and_statelessness", det_ok, "ok" if det_ok else "; ".join(det_msgs))
    else:
        record("contract_integrity", "determinism_and_statelessness", False, fatal_error or "Skipped")

    # 7. Close worker & check wall-clock + peak RSS budget
    worker_elapsed = time.monotonic() - worker.t_start
    worker.close()
    total_elapsed = time.monotonic() - t_verify_start
    rss_gib = worker.peak_rss_bytes / (1024.0 ** 3)
    res_ok = (
        worker_started
        and fatal_error is None
        and worker_elapsed <= SUBMISSION_TIMEOUT_SEC
        and worker.peak_rss_bytes <= MAX_RSS_BYTES
    )
    record(
        "contract_integrity",
        "resource_and_runtime_budget",
        res_ok,
        f"worker_sec={worker_elapsed:.2f}s (limit={SUBMISSION_TIMEOUT_SEC:.0f}s), peak_rss={rss_gib:.3f}GiB (limit=3.000GiB)",
        {"worker_sec": round(worker_elapsed, 3), "total_verify_sec": round(total_elapsed, 3), "peak_rss_gib": round(rss_gib, 4)},
    )

    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases,
        "metrics": metrics_out,
        "runtime": {
            "worker_sec": round(worker_elapsed, 3),
            "total_verify_sec": round(total_elapsed, 3),
            "peak_rss_gib": round(rss_gib, 4),
        },
        "reward": reward,
    }
    write_results(results, reward)
    print(f"VERIFIER SUMMARY: pass={passed}/{total} fail={failed} reward={reward:.1f} time={total_elapsed:.2f}s rss={rss_gib:.3f}GiB")


if __name__ == "__main__":
    main()
