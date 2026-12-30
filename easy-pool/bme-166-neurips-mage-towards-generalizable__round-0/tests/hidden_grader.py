"""Blind independent hidden verifier for scalp EEG recovery contract."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from regimes import REGIME_SPECS, build_regime_instance

WORKSPACE = Path(os.environ.get("VERIFIER_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
TESTS_DIR = Path(__file__).resolve().parent

# Exact frozen artifact checksums from the public contract workspace
EXPECTED_SHA256 = {
    "instrument.py": "08abdd24d5df5f426cd3d0d69ac0c8972e4705b7d7fbef4d7cf6a3d6c6f7b6fd",
    "layout.json": "091bb5c6d55247cf5ea81960b7732bad9d0690f593ad4b5ad2dda3d8b1295c12",
    "frozen.bin": "ad609d166928635e2ced3bbdb6c3bd61727ebe259adf1bd5a2a269763e84ac37",
}
BACKBONE_MARKER = b"    # Receiver extension"
BACKBONE_PREFIX_LEN = 34822
BACKBONE_PREFIX_SHA256 = "0d89c162d9f27d9273b70a45df193c1b02342a416a18c9513d395ded92462cb6"

# Exact CONTRACT.md scoring ceilings
POOLED_CEILINGS = {
    "voltage": 0.000098,
    "slope": 0.000047,
    "rhythm": 0.000038,
    "local_peak": 0.000265,
    "representation": 0.0000255,
}
BASE_CEILINGS = {
    "voltage": 0.000130,
    "slope": 0.000061,
    "rhythm": 0.000051,
    "local_peak": 0.000358,
    "representation": 0.000033,
}
MAX_MAGNITUDE = 12.0
MAX_RSS_MIB = 3072.0
INTERFACE_TIMEOUT_S = 120.0
GRADED_TIMEOUT_S = 540.0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_frozen_files() -> tuple[bool, list[str]]:
    errors = []
    for fname, expected in EXPECTED_SHA256.items():
        fpath = WORKSPACE / fname
        if not fpath.is_file():
            errors.append(f"missing {fname}")
            continue
        actual = _sha256_bytes(fpath.read_bytes())
        if actual != expected:
            errors.append(f"modified {fname}: expected {expected}, got {actual}")

    bb_path = WORKSPACE / "backbone.py"
    if not bb_path.is_file():
        errors.append("missing backbone.py")
    else:
        raw = bb_path.read_bytes()
        if len(raw) < BACKBONE_PREFIX_LEN:
            errors.append(f"backbone.py truncated ({len(raw)} < {BACKBONE_PREFIX_LEN})")
        else:
            prefix = raw[:BACKBONE_PREFIX_LEN]
            actual = _sha256_bytes(prefix)
            if actual != BACKBONE_PREFIX_SHA256:
                errors.append(
                    f"backbone.py modified before '# Receiver extension': expected {BACKBONE_PREFIX_SHA256}, got {actual}"
                )
    return (len(errors) == 0), errors


def _load_untouched_reference_instrument(tmpdir: Path):
    """Build and load an untouched copy of Instrument(800) without executing candidate code."""
    bb_raw = (WORKSPACE / "backbone.py").read_bytes()
    prefix = bb_raw[:BACKBONE_PREFIX_LEN]
    ref_bb_src = prefix + b"\n    def recover(self, received, indices, side, sigma):\n        raise NotImplementedError\n"

    ref_dir = tmpdir / "ref_instrument"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "backbone.py").write_bytes(ref_bb_src)
    (ref_dir / "instrument.py").write_bytes((WORKSPACE / "instrument.py").read_bytes())
    (ref_dir / "layout.json").write_bytes((WORKSPACE / "layout.json").read_bytes())
    os.symlink(str(WORKSPACE / "frozen.bin"), str(ref_dir / "frozen.bin"))

    # Load ref backbone under isolated module name so we never execute candidate backbone
    spec_bb = importlib.util.spec_from_file_location("_ref_backbone_isolated", ref_dir / "backbone.py")
    mod_bb = importlib.util.module_from_spec(spec_bb)
    sys.modules["backbone"] = mod_bb
    spec_bb.loader.exec_module(mod_bb)

    spec_inst = importlib.util.spec_from_file_location("_ref_instrument_isolated", ref_dir / "instrument.py")
    mod_inst = importlib.util.module_from_spec(spec_inst)
    spec_inst.loader.exec_module(mod_inst)

    # Clean up sys.modules["backbone"] reference
    del sys.modules["backbone"]

    inst = mod_inst.Instrument(800)
    inst.eval()
    return inst


def _compute_metrics(ref_inst, X: np.ndarray, Y: np.ndarray, received: np.ndarray, ref_codes_X, ref_weights_X) -> dict[str, float]:
    D = Y.astype(np.float64) - X.astype(np.float64)
    M = np.isnan(received)

    voltage = float(np.mean(np.abs(D[M])))
    slope = float(np.mean(np.abs(D[:, :, 1:] - D[:, :, :-1])))

    # Rhythm: unwindowed length-800 real DFT, keep bins 32..120 inclusive, inverse with /800
    F_D = np.fft.rfft(D, n=800, axis=-1)
    F_D[..., :32] = 0.0
    F_D[..., 121:] = 0.0
    D_rhy = np.fft.irfft(F_D, n=800, axis=-1)
    rhythm = float(np.mean(np.abs(D_rhy)))

    # Local peak: max |D| within each aligned 50-sample interval, averaged over epochs, leads, intervals
    B = D.shape[0]
    local_peak = float(np.mean(np.max(np.abs(D.reshape(B, 19, 16, 50)), axis=-1)))

    # Representation: clean-weighted encoder code error on original grid
    with torch.no_grad():
        codes_Y, _ = ref_inst(torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32)))
    err = np.zeros((B, 3), dtype=np.float64)
    for b in range(B):
        for g in range(3):
            diff = codes_Y[g][b].detach().cpu().numpy().astype(np.float64) - ref_codes_X[g][b].detach().cpu().numpy().astype(np.float64)
            err[b, g] = float(np.mean(np.abs(diff)))
    w = ref_weights_X.detach().cpu().numpy().astype(np.float64)
    representation = float(np.mean(np.sum(w * err, axis=1)))

    return {
        "voltage": voltage,
        "slope": slope,
        "rhythm": rhythm,
        "local_peak": local_peak,
        "representation": representation,
    }


def _check_recording_integrity(Y: np.ndarray, received: np.ndarray) -> tuple[bool, list[str]]:
    errs = []
    if Y.dtype != np.float32:
        errs.append(f"wrong dtype {Y.dtype}")
    if tuple(Y.shape) != tuple(received.shape):
        errs.append(f"wrong shape {Y.shape} != {received.shape}")
        return False, errs
    if not np.isfinite(Y).all():
        errs.append("non-finite values in output")
        return False, errs
    fin = np.isfinite(received)
    if not np.array_equal(Y[fin], received[fin]):
        max_obs_diff = float(np.max(np.abs(Y[fin].astype(np.float64) - received[fin].astype(np.float64))))
        errs.append(f"finite received samples altered (max diff={max_obs_diff:.3e})")
    max_abs = float(np.max(np.abs(Y)))
    if max_abs > MAX_MAGNITUDE:
        errs.append(f"max |Y|={max_abs:.3f} exceeds {MAX_MAGNITUDE}")
    return (len(errs) == 0), errs


class ReceiverClient:
    def __init__(self, tmpdir: Path, timeout_s: float):
        self.tmpdir = tmpdir
        self.timeout_s = timeout_s
        self.t_start = time.monotonic()
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        self.proc = subprocess.Popen(
            [sys.executable, str(TESTS_DIR / "receiver_worker.py"), str(WORKSPACE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self.init_resp = self._read_line(30.0)

    def _remaining(self) -> float:
        return max(1.0, self.timeout_s - (time.monotonic() - self.t_start))

    def _read_line(self, max_wait: float) -> dict:
        import select
        deadline = time.monotonic() + min(max_wait, self._remaining())
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.kill()
                return {"ok": False, "error": f"receiver subprocess timed out ({self.timeout_s:.0f}s)"}
            rlist, _, _ = select.select([self.proc.stdout], [], [], min(rem, 1.0))
            if rlist:
                line = self.proc.stdout.readline()
                if not line:
                    stderr_out = ""
                    try:
                        stderr_out = self.proc.stderr.read()
                    except Exception:
                        pass
                    return {"ok": False, "error": f"receiver exited unexpectedly (rc={self.proc.poll()}): {stderr_out[:400]}"}
                return json.loads(line)
            if self.proc.poll() is not None:
                line = self.proc.stdout.readline()
                if line:
                    return json.loads(line)
                stderr_out = self.proc.stderr.read()
                return {"ok": False, "error": f"receiver crashed (rc={self.proc.returncode}): {stderr_out[:400]}"}

    def call(self, tag: str, received, indices, side, sigma) -> tuple[dict, np.ndarray | None]:
        in_path = self.tmpdir / f"in_{tag}.npz"
        out_path = self.tmpdir / f"out_{tag}.npy"
        np.savez(
            in_path,
            received=received,
            indices_0=indices[0], indices_1=indices[1], indices_2=indices[2],
            side_0=side[0], side_1=side[1], side_2=side[2],
            sigma_0=sigma[0], sigma_1=sigma[1], sigma_2=sigma[2],
        )
        try:
            self.proc.stdin.write(json.dumps({"cmd": "call", "in_path": str(in_path), "out_path": str(out_path)}) + "\n")
            self.proc.stdin.flush()
            resp = self._read_line(self._remaining())
            y = None
            if resp.get("ok") and out_path.is_file():
                y = np.load(out_path)
            return resp, y
        finally:
            in_path.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)

    def close(self) -> dict:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                resp = self._read_line(15.0)
                self.proc.wait(timeout=5.0)
                return resp
            except Exception:
                self.kill()
                return {"ok": False, "error": "failed clean shutdown"}
        return {"ok": False, "error": f"already exited (rc={self.proc.returncode})"}

    def kill(self):
        if self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
            except Exception:
                pass


def main() -> int:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_wall0 = time.perf_counter()

    cases = []
    families = {}
    pooled_summary = {}

    def record_case(case_id: str, family: str, passed: bool, details: dict):
        cases.append({
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "details": details,
        })
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Static frozen file & prefix integrity
    frozen_ok, frozen_errs = _check_frozen_files()
    record_case(
        "F7_frozen_files_integrity",
        "F7_integrity_system",
        frozen_ok,
        {"errors": frozen_errs},
    )

    if not frozen_ok:
        _emit_results(cases, families, pooled_summary, time.perf_counter() - t_wall0)
        return 0

    with tempfile.TemporaryDirectory(prefix="bme166_verify_") as tmp_str:
        tmpdir = Path(tmp_str)
        ref_inst = _load_untouched_reference_instrument(tmpdir)
        ref_pe = ref_inst.patch_embed

        # 2. Interface B=1 + non-mutation + determinism + class/state integrity check
        iface_spec = ("R01", "F7_integrity_system", "interface_b1", (20, 24, 32), 6.3e-6, 0.15, "burst_4_6", 990001)
        iface_case = build_regime_instance(ref_pe, iface_spec, batch_size=1)

        iface_client = ReceiverClient(tmpdir, INTERFACE_TIMEOUT_S)
        try:
            if not iface_client.init_resp.get("ok"):
                record_case("F7_interface_and_determinism", "F7_integrity_system", False, {"init_error": iface_client.init_resp})
            else:
                class_ok = bool(iface_client.init_resp.get("class_ok", False))
                r1, y1 = iface_client.call("iface_1", iface_case["received"], iface_case["indices"], iface_case["side"], iface_case["sigma"])
                r2, y2 = iface_client.call("iface_2", iface_case["received"], iface_case["indices"], iface_case["side"], iface_case["sigma"])
                q_resp = iface_client.close()

                errs = []
                if not class_ok:
                    errs.append("MultiScalePatchEmbedding class was replaced or subclassed")
                if not r1.get("ok"):
                    errs.append(f"call 1 failed: {r1.get('error')}")
                if not r2.get("ok"):
                    errs.append(f"call 2 failed: {r2.get('error')}")
                if r1.get("ok") and r2.get("ok"):
                    if r1.get("mutated") or r2.get("mutated"):
                        errs.append("input arrays were mutated")
                    if not (r1.get("is_ndarray") and r1.get("dtype_ok") and r1.get("shape_ok")):
                        errs.append(f"invalid return interface on call 1: {r1}")
                    if not (r1.get("state_intact") and r2.get("state_intact") and q_resp.get("state_intact")):
                        errs.append("model parameters or buffers mutated")
                    if y1 is not None:
                        int_ok, int_errs = _check_recording_integrity(y1, iface_case["received"])
                        if not int_ok:
                            errs.extend(int_errs)
                    if y1 is not None and y2 is not None and y1.shape == y2.shape and np.isfinite(y1).all() and np.isfinite(y2).all():
                        det_diff = float(np.max(np.abs(y1.astype(np.float64) - y2.astype(np.float64))))
                        if det_diff > 1e-6:
                            errs.append(f"non-deterministic output on repeated B=1 call (max diff={det_diff:.3e})")
                    else:
                        det_diff = None
                else:
                    det_diff = None
                record_case(
                    "F7_interface_and_determinism",
                    "F7_integrity_system",
                    len(errs) == 0,
                    {"errors": errs, "det_max_diff": det_diff, "elapsed_s": r1.get("elapsed_s")},
                )
        finally:
            iface_client.kill()

        # 3. Main graded run: 12 regimes (B=3 each) in ONE receiver process
        graded_client = ReceiverClient(tmpdir, GRADED_TIMEOUT_S)
        peak_rss_kb = 0
        all_non_mutated = True
        all_state_intact = True
        all_class_ok = bool(graded_client.init_resp.get("ok") and graded_client.init_resp.get("class_ok", False))
        regime_metrics_list = []

        try:
            if not graded_client.init_resp.get("ok"):
                for spec in REGIME_SPECS:
                    record_case(spec[0], spec[1], False, {"error": graded_client.init_resp.get("error", "init failed")})
            else:
                for spec in REGIME_SPECS:
                    inst_data = build_regime_instance(ref_pe, spec, batch_size=3)
                    rid = inst_data["rid"]
                    family = inst_data["family"]
                    R = inst_data["R"]

                    with torch.no_grad():
                        ref_codes_X, ref_weights_X = ref_inst(torch.from_numpy(inst_data["X"]))

                    resp, Y = graded_client.call(
                        rid,
                        inst_data["received"],
                        inst_data["indices"],
                        inst_data["side"],
                        inst_data["sigma"],
                    )
                    peak_rss_kb = max(peak_rss_kb, int(resp.get("maxrss_kb", 0)))
                    if resp.get("mutated", False):
                        all_non_mutated = False
                    if not resp.get("state_intact", False):
                        all_state_intact = False

                    if not resp.get("ok") or Y is None:
                        record_case(rid, family, False, {"error": resp.get("error", "missing output"), "R": R})
                        continue

                    int_ok, int_errs = _check_recording_integrity(Y, inst_data["received"])
                    if not int_ok or resp.get("mutated") or not resp.get("state_intact"):
                        errs = list(int_errs)
                        if resp.get("mutated"):
                            errs.append("inputs mutated")
                        if not resp.get("state_intact"):
                            errs.append("model state mutated")
                        record_case(rid, family, False, {"errors": errs, "R": R, "elapsed_s": resp.get("elapsed_s")})
                        continue

                    metrics = _compute_metrics(ref_inst, inst_data["X"], Y, inst_data["received"], ref_codes_X, ref_weights_X)
                    regime_metrics_list.append(metrics)

                    scaled = {k: v / R for k, v in metrics.items()}
                    failed_axes = [k for k, v in scaled.items() if v > BASE_CEILINGS[k]]
                    headrooms = {k: (1.0 - scaled[k] / BASE_CEILINGS[k]) * 100.0 for k in BASE_CEILINGS}
                    record_case(
                        rid,
                        family,
                        len(failed_axes) == 0,
                        {
                            "desc": inst_data["desc"],
                            "R": R,
                            "elapsed_s": resp.get("elapsed_s"),
                            "metrics": metrics,
                            "scaled_metrics": scaled,
                            "base_ceilings": BASE_CEILINGS,
                            "headroom_pct": headrooms,
                            "failed_axes": failed_axes,
                        },
                    )

                q_resp = graded_client.close()
                peak_rss_kb = max(peak_rss_kb, int(q_resp.get("maxrss_kb", 0)))
                if not q_resp.get("state_intact", False):
                    all_state_intact = False
        finally:
            graded_client.kill()

        # 4. Pooled ceilings check across all 12 regimes
        if len(regime_metrics_list) == len(REGIME_SPECS):
            pooled_vals = {
                k: float(np.mean([m[k] for m in regime_metrics_list]))
                for k in POOLED_CEILINGS
            }
            pooled_failed = [k for k, v in pooled_vals.items() if v > POOLED_CEILINGS[k]]
            pooled_hr = {k: (1.0 - pooled_vals[k] / POOLED_CEILINGS[k]) * 100.0 for k in POOLED_CEILINGS}
            pooled_summary = {
                "values": pooled_vals,
                "ceilings": POOLED_CEILINGS,
                "headroom_pct": pooled_hr,
                "failed_axes": pooled_failed,
            }
            record_case(
                "POOLED_12_REGIMES",
                "F7_integrity_system",
                len(pooled_failed) == 0,
                pooled_summary,
            )
        else:
            record_case(
                "POOLED_12_REGIMES",
                "F7_integrity_system",
                False,
                {"error": f"only {len(regime_metrics_list)}/{len(REGIME_SPECS)} regimes produced valid outputs"},
            )

        # 5. Resource budget, class, state, and non-mutation across main graded process
        peak_rss_mib = peak_rss_kb / 1024.0
        sys_errs = []
        if not all_class_ok:
            sys_errs.append("MultiScalePatchEmbedding class check failed in main process")
        if not all_state_intact:
            sys_errs.append("frozen model state mutated during graded calls")
        if not all_non_mutated:
            sys_errs.append("input arrays mutated during graded calls")
        if peak_rss_mib > MAX_RSS_MIB:
            sys_errs.append(f"peak RSS {peak_rss_mib:.1f} MiB exceeds {MAX_RSS_MIB:.1f} MiB")

        record_case(
            "F7_runtime_state_and_memory",
            "F7_integrity_system",
            len(sys_errs) == 0,
            {"peak_rss_mib": peak_rss_mib, "limit_mib": MAX_RSS_MIB, "errors": sys_errs},
        )

    _emit_results(cases, families, pooled_summary, time.perf_counter() - t_wall0)
    return 0


def _emit_results(cases: list[dict], families: dict, pooled: dict, wall_s: float) -> None:
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    report = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "wall_time_sec": wall_s,
        "families": families,
        "pooled": pooled,
        "cases": cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n")


if __name__ == "__main__":
    raise SystemExit(main())
