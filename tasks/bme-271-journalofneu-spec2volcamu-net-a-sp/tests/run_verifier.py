"""Independent blind verifier enforcing CONTRACT.md and scoring all 12 hidden regimes."""
import ast
import hashlib
import importlib.util
import json
import os
import pickle
import select
import struct
import subprocess
import sys
import time
import traceback
import numpy as np

from workloads import POOLED_LIMITS, REGIME_LIMITS, REGIME_SPECS, generate_subject
from metrics import score_subject


EXPECTED_INSTRUMENT_SHA256 = "f409329d4c4f880ecbea38bf36fa783882ee50d658c3b38ada74b63bb065f51a"

STARTER_MODEL_SOURCE = """import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        pass

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        pass

    def forward(self, response, atlas, mask, paired):
        basis = maps(atlas, mask)
        coeff = self.calibrate(response, basis, paired)
        return coeff, volumes(coeff, basis)


class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SpectrogramEncoder()
        self.decoder = VolumeDecoder()

    def forward(self, power, lead, spectra, atlas, mask, paired):
        activity, response = self.encoder(power, lead, spectra)
        coeff, volume = self.decoder(response, atlas, mask, paired)
        return activity, coeff, volume
"""

MAX_TOTAL_RSS_MIB = 3072.0
CALL_TIMEOUT_SEC = 45.0
N_SUBJECTS_PER_REGIME = 10


def _strip_allowed_method_bodies(src):
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    if (node.name == "SpectrogramEncoder" and item.name == "restore") or (
                        node.name == "VolumeDecoder" and item.name == "calibrate"
                    ):
                        item.body = [ast.Pass()]
    ast.fix_missing_locations(tree)
    return ast.dump(tree, include_attributes=False)


def _peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _read_exact_timeout(fd, n, timeout_sec):
    chunks = []
    rem = n
    deadline = time.monotonic() + timeout_sec
    while rem > 0:
        wait = deadline - time.monotonic()
        if wait <= 0:
            raise TimeoutError(f"Worker timed out after {timeout_sec:.1f}s")
        r, _, _ = select.select([fd], [], [], wait)
        if not r:
            raise TimeoutError(f"Worker timed out after {timeout_sec:.1f}s")
        b = os.read(fd, rem)
        if not b:
            raise EOFError("Worker closed pipe unexpectedly")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _send_obj(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("<Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        sent += os.write(fd, view[sent:])


def _recv_obj(fd, timeout_sec):
    hdr = _read_exact_timeout(fd, 8, timeout_sec)
    (length,) = struct.unpack("<Q", hdr)
    payload = _read_exact_timeout(fd, length, timeout_sec)
    return pickle.loads(payload)


class PersistentStageWorker:
    def __init__(self, stage):
        self.stage = stage
        self.p_in_r, self.p_in_w = os.pipe()
        self.p_out_r, self.p_out_w = os.pipe()
        env = os.environ.copy()
        env.update(
            {
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "TORCH_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
            }
        )
        cmd = [
            sys.executable,
            "/tests/worker_stage.py",
            "--stage",
            stage,
            "--in-fd",
            str(self.p_in_r),
            "--out-fd",
            str(self.p_out_w),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(self.p_in_r, self.p_out_w),
            env=env,
        )
        os.close(self.p_in_r)
        os.close(self.p_out_w)
        self.peak_rss_mib = 0.0
        self.stdout_bytes = b""
        self.stderr_bytes = b""
        ready = _recv_obj(self.p_out_r, timeout_sec=30.0)
        if not ready.get("ok"):
            raise RuntimeError(f"Worker {stage} init failed: {ready.get('error')}")

    def call(self, *args, timeout_sec=CALL_TIMEOUT_SEC):
        _send_obj(self.p_in_w, {"cmd": "call", "args": args})
        resp = _recv_obj(self.p_out_r, timeout_sec=timeout_sec)
        self.peak_rss_mib = max(self.peak_rss_mib, float(resp.get("peak_rss_mib", 0.0)))
        if not resp.get("ok"):
            raise RuntimeError(f"Worker {self.stage} error: {resp.get('error')}")
        return resp["result"]

    def close(self):
        try:
            _send_obj(self.p_in_w, {"cmd": "quit"})
        except Exception:
            pass
        for fd in (self.p_in_w, self.p_out_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            out, err = self.proc.communicate(timeout=5.0)
            self.stdout_bytes = out or b""
            self.stderr_bytes = err or b""
        except subprocess.TimeoutExpired:
            self.proc.kill()
            out, err = self.proc.communicate()
            self.stdout_bytes = out or b""
            self.stderr_bytes = err or b""


def _load_verified_instrument():
    path = "/workspace/instrument.py"
    with open(path, "rb") as fh:
        data = fh.read()
    digest = hashlib.sha256(data).hexdigest()
    spec = importlib.util.spec_from_file_location("verified_instrument", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return digest, mod


def _check_upstream_cascade_subprocess(subj, A_split, B_split, V_split):
    """Verify model.Reconstruction() executes through genuine instrument.py and matches split workers."""
    code = r"""
import sys, pickle, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, '/workspace')
import instrument
calls = {'features': 0, 'maps': 0, 'volumes': 0}
orig_f, orig_m, orig_v = instrument.features, instrument.maps, instrument.volumes
def wrap_f(*a, **k):
    calls['features'] += 1
    return orig_f(*a, **k)
def wrap_m(*a, **k):
    calls['maps'] += 1
    return orig_m(*a, **k)
def wrap_v(*a, **k):
    calls['volumes'] += 1
    return orig_v(*a, **k)
instrument.features = wrap_f
instrument.maps = wrap_m
instrument.volumes = wrap_v
import model
data = pickle.load(sys.stdin.buffer)
a, b, v = model.Reconstruction()(data['power'], data['lead'], data['spectra'], data['atlas'], data['mask'], data['paired'])
pickle.dump({'calls': calls, 'a': np.asarray(a, dtype=np.float64), 'b': np.asarray(b, dtype=np.float64), 'v': np.asarray(v, dtype=np.float64)}, sys.stdout.buffer)
"""
    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TORCH_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    payload = pickle.dumps(
        {
            "power": subj["power"],
            "lead": subj["lead"],
            "spectra": subj["spectra"],
            "atlas": subj["atlas"],
            "mask": subj["mask"],
            "paired": subj["paired"],
        },
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        timeout=CALL_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        return False, f"Reconstruction subprocess exited {proc.returncode}: {proc.stderr.decode('utf-8', 'replace')[:400]}"
    try:
        res = pickle.loads(proc.stdout)
    except Exception as exc:
        return False, f"Failed to decode Reconstruction output (possible stdout pollution): {exc}"
    calls = res["calls"]
    if calls["features"] != 1 or calls["maps"] != 1 or calls["volumes"] != 1:
        return False, f"Expected exact 1 call each to instrument operators, got {calls}"
    da = float(np.max(np.abs(res["a"] - A_split)))
    db = float(np.max(np.abs(res["b"] - B_split)))
    dv = float(np.max(np.abs(res["v"] - V_split)))
    if max(da, db, dv) > 1e-5:
        return False, f"Cascade mismatch vs split workers: max_diff=(A:{da:.3e}, B:{db:.3e}, V:{dv:.3e})"
    return True, f"calls={calls}, max_diff=({da:.2e}, {db:.2e}, {dv:.2e})"


def write_results(cases, summary):
    os.makedirs("/logs/verifier", exist_ok=True)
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
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "summary": summary,
    }
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
        fh.write(f"{reward:.1f}\n")
    return reward


def main():
    t_start = time.monotonic()
    import torch
    torch.set_num_threads(1)

    cases = []
    summary = {}

    def add_case(case_id, family, passed, detail="", metrics=None):
        entry = {"id": case_id, "family": family, "passed": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)

    # ------------------------------------------------------------------
    # Family 1: integrity_and_anti_bypass
    # ------------------------------------------------------------------
    inst_ok = False
    inst_mod = None
    try:
        digest, inst_mod = _load_verified_instrument()
        inst_ok = (digest == EXPECTED_INSTRUMENT_SHA256)
        add_case(
            "instrument_exact_bytes",
            "integrity_and_anti_bypass",
            inst_ok,
            f"sha256={digest}",
        )
    except Exception as exc:
        add_case("instrument_exact_bytes", "integrity_and_anti_bypass", False, f"error={exc}")

    ast_ok = False
    try:
        with open("/workspace/model.py", "r", encoding="utf-8") as fh:
            cand_src = fh.read()
        ast_ok = _strip_allowed_method_bodies(cand_src) == _strip_allowed_method_bodies(STARTER_MODEL_SOURCE)
        add_case(
            "model_ast_enclosing_structure",
            "integrity_and_anti_bypass",
            ast_ok,
            "matches starter enclosing AST" if ast_ok else "enclosing syntax tree modified outside restore/calibrate",
        )
    except Exception as exc:
        add_case("model_ast_enclosing_structure", "integrity_and_anti_bypass", False, f"parse_error={exc}")

    if not (inst_ok and ast_ok):
        summary["aborted_early"] = "integrity_check_failed"
        summary["elapsed_sec"] = round(time.monotonic() - t_start, 3)
        write_results(cases, summary)
        return

    features_fn = inst_mod.features
    maps_fn = inst_mod.maps
    volumes_fn = inst_mod.volumes

    # Start the two separate persistent worker processes
    w_restore = None
    w_calibrate = None
    try:
        w_restore = PersistentStageWorker("restore")
        w_calibrate = PersistentStageWorker("calibrate")
    except Exception as exc:
        if w_restore:
            w_restore.close()
        if w_calibrate:
            w_calibrate.close()
        add_case("worker_startup", "interface_determinism_isolation", False, str(exc))
        summary["elapsed_sec"] = round(time.monotonic() - t_start, 3)
        write_results(cases, summary)
        return

    def run_split_subject(subj):
        A_hat = w_restore.call(subj["power"], subj["lead"], subj["spectra"])
        # Exact CONTRACT.md: convert restore output to float64 before next operation,
        # then features(A, spectra) returns float32 response; maps(atlas, mask) returns float32 basis.
        resp = features_fn(A_hat, subj["spectra"])
        basis32 = maps_fn(subj["atlas"], subj["mask"])
        B_hat = w_calibrate.call(resp, basis32, subj["paired"])
        V_hat = volumes_fn(B_hat, basis32.astype(np.float64))
        V_hat = np.asarray(V_hat, dtype=np.float64)
        if not np.all(np.isfinite(V_hat)):
            raise ValueError("Volume output contains NaN or Inf")
        off_mask = V_hat[:, ~subj["mask"]]
        if off_mask.size > 0 and float(np.max(np.abs(off_mask))) != 0.0:
            raise ValueError(f"Nonzero off-mask volume: max={float(np.max(np.abs(off_mask))):.3e}")
        return A_hat, B_hat, V_hat

    try:
        # ------------------------------------------------------------------
        # Family 2: interface_determinism_isolation + upstream cascade check
        # ------------------------------------------------------------------
        # Small boundary subject (N=24, M=10)
        small_subj = generate_subject(0, 99, features_fn, maps_fn, volumes_fn, N=24, M=10, seed_tag=990101)
        small_ok = True
        small_msg = "N=24, M=10 passed"
        A_small = B_small = V_small = None
        try:
            A_small, B_small, V_small = run_split_subject(small_subj)
        except Exception as exc:
            small_ok = False
            small_msg = str(exc)
        add_case("small_epoch_boundary_contract", "interface_determinism_isolation", small_ok, small_msg)

        # Upstream cascade equivalence check on small subject
        if small_ok:
            casc_ok, casc_msg = _check_upstream_cascade_subprocess(small_subj, A_small, B_small, V_small)
            add_case("upstream_cascade_equivalence", "integrity_and_anti_bypass", casc_ok, casc_msg)
        else:
            add_case("upstream_cascade_equivalence", "integrity_and_anti_bypass", False, "skipped due to small_epoch failure")

        # Determinism & no cross-subject state leakage (A -> B -> A in same persistent workers)
        det_ok = True
        det_msg = ""
        try:
            subj_a = generate_subject(1, 91, features_fn, maps_fn, volumes_fn, N=48, M=16, seed_tag=990202)
            subj_b = generate_subject(5, 92, features_fn, maps_fn, volumes_fn, N=48, M=16, seed_tag=990303)
            A1, B1, _ = run_split_subject(subj_a)
            _ = run_split_subject(subj_b)
            A2, B2, _ = run_split_subject(subj_a)
            da = float(np.max(np.abs(A1 - A2)))
            db = float(np.max(np.abs(B1 - B2)))
            if max(da, db) > 1e-7:
                det_ok = False
                det_msg = f"non-deterministic or cross-subject state detected: max_diff=(A:{da:.3e}, B:{db:.3e})"
            else:
                det_msg = f"max_diff=(A:{da:.2e}, B:{db:.2e})"
        except Exception as exc:
            det_ok = False
            det_msg = str(exc)
        add_case("determinism_and_no_cross_subject_state", "interface_determinism_isolation", det_ok, det_msg)

        # ------------------------------------------------------------------
        # Families 3..8: 12 hidden acquisition regimes x 10 subjects each
        # ------------------------------------------------------------------
        regime_means = []
        runtime_failure = None
        for ri, spec in enumerate(REGIME_SPECS):
            subj_metrics = []
            reg_error = None
            for si in range(N_SUBJECTS_PER_REGIME):
                try:
                    subj = generate_subject(ri, si, features_fn, maps_fn, volumes_fn, N=144, M=48)
                    A_hat, B_hat, V_hat = run_split_subject(subj)
                    sc = score_subject(A_hat, B_hat, V_hat, subj)
                    subj_metrics.append(sc)
                except Exception as exc:
                    reg_error = f"subj={si}: {exc}"
                    runtime_failure = f"{spec['name']} {reg_error}"
                    break
            if reg_error is not None:
                add_case(spec["name"], spec["family"], False, reg_error)
                regime_means.append(None)
                # Abort remaining regimes cleanly if worker crashed/hung
                for rj in range(ri + 1, len(REGIME_SPECS)):
                    add_case(REGIME_SPECS[rj]["name"], REGIME_SPECS[rj]["family"], False, f"skipped after {runtime_failure}")
                    regime_means.append(None)
                break
            mean_m = {k: float(np.mean([m[k] for m in subj_metrics])) for k in POOLED_LIMITS}
            regime_means.append(mean_m)
            failed_axes = [k for k in POOLED_LIMITS if not (mean_m[k] <= REGIME_LIMITS[k])]
            passed_reg = len(failed_axes) == 0
            detail = (
                "all 5 regime bounds met"
                if passed_reg
                else "exceeded regime limits: " + ", ".join(f"{k}={mean_m[k]:.5f}>{REGIME_LIMITS[k]}" for k in failed_axes)
            )
            add_case(spec["name"], spec["family"], passed_reg, detail, metrics=mean_m)

        # ------------------------------------------------------------------
        # Family 9: pooled_contract_slas
        # ------------------------------------------------------------------
        if all(m is not None for m in regime_means):
            pooled = {k: float(np.mean([m[k] for m in regime_means])) for k in POOLED_LIMITS}
            max_reg = {k: float(np.max([m[k] for m in regime_means])) for k in POOLED_LIMITS}
            summary["pooled"] = pooled
            summary["max_regime"] = max_reg
            summary["pooled_headroom_pct"] = {
                k: round((POOLED_LIMITS[k] - pooled[k]) / POOLED_LIMITS[k] * 100.0, 2)
                for k in POOLED_LIMITS
            }
            summary["max_regime_headroom_pct"] = {
                k: round((REGIME_LIMITS[k] - max_reg[k]) / REGIME_LIMITS[k] * 100.0, 2)
                for k in REGIME_LIMITS
            }
            for k in ["source", "volume", "structure", "active", "quiet"]:
                ok_k = pooled[k] <= POOLED_LIMITS[k]
                add_case(
                    f"pooled_{k}",
                    "pooled_contract_slas",
                    ok_k,
                    f"value={pooled[k]:.6f} <= limit={POOLED_LIMITS[k]:.6f}",
                    metrics={"value": pooled[k], "limit": POOLED_LIMITS[k]},
                )
        else:
            for k in ["source", "volume", "structure", "active", "quiet"]:
                add_case(f"pooled_{k}", "pooled_contract_slas", False, "incomplete regime evaluation")

    finally:
        w_restore.close()
        w_calibrate.close()

    # Check stdout silence and memory budget across parent + both persistent workers
    stdout_len = len(w_restore.stdout_bytes) + len(w_calibrate.stdout_bytes)
    add_case(
        "silent_stdout_and_readonly_interface",
        "interface_determinism_isolation",
        stdout_len == 0,
        "0 stdout bytes" if stdout_len == 0 else f"candidate emitted {stdout_len} stdout bytes",
    )

    total_rss_mib = _peak_rss_mib() + w_restore.peak_rss_mib + w_calibrate.peak_rss_mib
    summary["peak_rss_mib"] = {
        "parent": round(_peak_rss_mib(), 2),
        "restore_worker": round(w_restore.peak_rss_mib, 2),
        "calibrate_worker": round(w_calibrate.peak_rss_mib, 2),
        "total": round(total_rss_mib, 2),
        "limit": MAX_TOTAL_RSS_MIB,
    }
    add_case(
        "memory_budget_under_3gib",
        "interface_determinism_isolation",
        total_rss_mib <= MAX_TOTAL_RSS_MIB,
        f"total_peak_rss={total_rss_mib:.1f} MiB <= {MAX_TOTAL_RSS_MIB:.1f} MiB",
    )

    summary["elapsed_sec"] = round(time.monotonic() - t_start, 3)
    write_results(cases, summary)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        os.makedirs("/logs/verifier", exist_ok=True)
        err = traceback.format_exc()
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"grader_internal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"id": "grader_crash", "family": "grader_internal", "passed": False, "detail": err[:1500]}],
            "summary": {"error": err[:1500]},
        }
        with open("/logs/verifier/results.json", "w", encoding="utf-8") as fh:
            json.dump(fallback, fh, indent=2)
        with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as fh:
            fh.write("0.0\n")
