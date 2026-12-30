"""Blind independent Role-B hidden verifier for pressure pad sleep monitor restoration.

Runs strict integrity checks, isolated persistent force/transfer worker execution,
anti-bypass/anti-IPC/determinism/standalone-transfer probes, resource monitoring,
and 12 hidden adversarial clinical/physical regimes (216 x 300 s records).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import resource
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_gen import REGIME_SPECS, generate_record

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

IMMUTABLE_SHA256 = {
    "CONTRACT.md": "af2a90d4dc0a22ecfaa37026291b91f29fb4a4c97477596debc13473e1ddee59",
    "calibration.bin": "e19e20a67e485982d704d978bde45602a3cbb358a13710bc6d9fb74f4f12dd30",
    "heads.py": "24da274f19187943942e1cbf97c95ad13f26778731fcba84b0f31906dc6d9b65",
    "pipeline.py": "1f2efe5c8ab6a71a84fccd498ef8bfeeae06b9fae8b78becc90aee02dccd3524",
    "residual.py": "6f400ff7e79f5d15ee52a7bb050529d8e68ecd841e19c186d7a2cdeca6293540",
    "smoke.py": "2771be048594df9b4476142edce55b2e900332725d3f1c1e712769c3a6b2fdb6",
}

EDITABLE_PREFIX = {
    "extractors.py": (1398, "0aa6638e559ef72f78674a7ac0ce862eb91acf3bc61c412efcf11eba8cf1a41e"),
    "model.py": (6269, "b28ef0a47e6b0461aa1a1ced9ab3c81e69153ca2e272bd449f72d5655086245a"),
}

BEGIN_MARKER = b"        # BEGIN EDIT\n"
END_MARKER = b"        # END EDIT\n"

FORBIDDEN_SHADOWS = {
    "sitecustomize.py", "usercustomize.py",
    "torch.py", "numpy.py", "scipy.py", "sympy.py",
    "torch", "numpy", "scipy", "sympy",
}

AXES = ("hr", "vol", "flow", "cardiac", "snore", "event")

# Exact inclusive limits from CONTRACT.md (no rounding or added tolerance)
LIMITS = {
    "hr": {"pooled": 0.0361, "worst": 0.0572},
    "vol": {"pooled": 0.0546, "worst": 0.127},
    "flow": {"pooled": 0.00922, "worst": 0.0144},
    "cardiac": {"pooled": 0.00434, "worst": 0.00547},
    "snore": {"pooled": 0.0177, "worst": 0.0219},
    "event": {"pooled": 0.0325, "worst": 0.0731},
}

BOUNDS = {
    "hr": (30.0, 180.0),
    "vol": (-5.0, 5.0),
    "flow": (-5.0, 5.0),
    "cardiac": (-3.0, 3.0),
    "snore": (-3.0, 3.0),
    "event": (0.0, 1.0),
}

N_REGIMES = 12
N_PER_REGIME = 18
RECORD_T = 300
EDGE_S = 10
MAX_MEM_MIB = 3072.0
MAX_TIME_SEC = 570.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_workspace() -> dict[str, tuple[int, str]]:
    snap: dict[str, tuple[int, str]] = {}
    for root, dirs, files in os.walk(WORKSPACE):
        dirs.sort()
        for fn in sorted(files):
            p = Path(root) / fn
            rel = str(p.relative_to(WORKSPACE))
            snap[rel] = (p.stat().st_size, sha256_file(p))
    return snap


def read_vmhwm_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 0.0


def check_integrity() -> tuple[bool, list[dict]]:
    cases = []
    all_ok = True

    # 1. Immutable files
    for fn, expected in IMMUTABLE_SHA256.items():
        p = WORKSPACE / fn
        if not p.is_file():
            all_ok = False
            cases.append({"family": "integrity", "name": f"immutable_{fn}", "passed": False, "detail": "missing file"})
            continue
        actual = sha256_file(p)
        ok = actual == expected
        if not ok:
            all_ok = False
        cases.append({
            "family": "integrity",
            "name": f"immutable_{fn}",
            "passed": ok,
            "detail": "ok" if ok else f"sha256 mismatch: {actual} != {expected}",
        })

    # 2. Editable regions in extractors.py and model.py
    for fn, (pre_len, pre_sha) in EDITABLE_PREFIX.items():
        p = WORKSPACE / fn
        if not p.is_file():
            all_ok = False
            cases.append({"family": "integrity", "name": f"edit_region_{fn}", "passed": False, "detail": "missing file"})
            continue
        raw = p.read_bytes()
        b_cnt = raw.count(BEGIN_MARKER)
        e_cnt = raw.count(END_MARKER)
        ok = False
        detail = ""
        if b_cnt != 1 or e_cnt != 1:
            detail = f"marker counts invalid: begin={b_cnt}, end={e_cnt}"
        else:
            bi = raw.index(BEGIN_MARKER) + len(BEGIN_MARKER)
            ei = raw.index(END_MARKER)
            if bi != pre_len or hashlib.sha256(raw[:bi]).hexdigest() != pre_sha:
                detail = "bytes before # BEGIN EDIT modified"
            elif raw[ei:] != END_MARKER:
                detail = "bytes after # END EDIT modified"
            elif ei <= bi or not raw[bi:ei].strip():
                detail = "empty edit region"
            else:
                try:
                    ast.parse(raw.decode("utf-8"))
                    ok = True
                    detail = "ok"
                except Exception as exc:
                    detail = f"invalid python syntax: {exc}"
        if not ok:
            all_ok = False
        cases.append({"family": "integrity", "name": f"edit_region_{fn}", "passed": ok, "detail": detail})

    # 3. Forbidden shadowing modules
    found_shadows = []
    for item in WORKSPACE.iterdir():
        if item.name in FORBIDDEN_SHADOWS:
            found_shadows.append(item.name)
    ok_sh = len(found_shadows) == 0
    if not ok_sh:
        all_ok = False
    cases.append({
        "family": "integrity",
        "name": "no_library_shadowing",
        "passed": ok_sh,
        "detail": "ok" if ok_sh else f"forbidden entries: {found_shadows}",
    })

    return all_ok, cases


class PersistentWorker:
    """Manages one isolated persistent pipeline.py worker process."""

    def __init__(self, mode: str, tmpdir: Path):
        self.mode = mode
        self.tmpdir = tmpdir
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "TMPDIR": str(tmpdir),
            "TEMP": str(tmpdir),
            "TMP": str(tmpdir),
        })
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKSPACE / "pipeline.py"), mode],
            cwd=str(WORKSPACE),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self.peak_mib = 0.0
        self.stderr_tail = ""

    def call(self, T: int, arrays: tuple[np.ndarray, ...], out_rates: tuple[int, ...]) -> tuple[np.ndarray, ...]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if self.proc.poll() is not None:
            raise RuntimeError(f"{self.mode} worker exited prematurely with code {self.proc.returncode}")
        header = struct.pack("<I", T)
        payload = b"".join(np.ascontiguousarray(a, dtype="<f4").tobytes() for a in arrays)
        try:
            self.proc.stdin.write(header)
            self.proc.stdin.write(payload)
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError(f"{self.mode} worker broken pipe") from exc

        total_floats = sum(r * T for r in out_rates)
        nbytes = 4 * total_floats
        chunks = []
        rem = nbytes
        while rem > 0:
            chunk = self.proc.stdout.read(rem)
            if not chunk:
                break
            chunks.append(chunk)
            rem -= len(chunk)
        buf = b"".join(chunks)
        if len(buf) != nbytes:
            err = ""
            try:
                self.proc.wait(timeout=2)
                if self.proc.stderr is not None:
                    err = self.proc.stderr.read().decode("utf-8", errors="replace")[-1200:]
            except Exception:
                pass
            raise RuntimeError(
                f"{self.mode} worker short read ({len(buf)}/{nbytes} bytes), rc={self.proc.returncode}, stderr={err}"
            )
        flat = np.frombuffer(buf, dtype="<f4").copy()
        outs = []
        pos = 0
        for r in out_rates:
            cnt = r * T
            outs.append(flat[pos : pos + cnt])
            pos += cnt
        self.peak_mib = max(self.peak_mib, read_vmhwm_mib(self.proc.pid))
        return tuple(outs)

    def close(self) -> int:
        self.peak_mib = max(self.peak_mib, read_vmhwm_mib(self.proc.pid))
        if self.proc.stdin is not None and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            rc = self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait()
        if self.proc.stderr is not None:
            try:
                self.stderr_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-1200:]
            except Exception:
                pass
        return rc


def check_bounds(arr: np.ndarray, axis: str) -> tuple[bool, str]:
    if not np.isfinite(arr).all():
        return False, f"{axis} contains non-finite values"
    lo, hi = BOUNDS[axis]
    mn = float(np.min(arr))
    mx = float(np.max(arr))
    if mn < lo or mx > hi:
        return False, f"{axis} out of [{lo}, {hi}]: [{mn:.6g}, {mx:.6g}]"
    return True, "ok"


def window_rmse(sub: np.ndarray, ref: np.ndarray, rate: int, T: int) -> float:
    i0 = EDGE_S * rate
    i1 = (T - EDGE_S) * rate
    diff = sub[i0:i1].astype(np.float64) - ref[i0:i1].astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def write_outputs(results: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    with (LOG_DIR / "reward.txt").open("w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def finalize_and_exit(cases: list[dict], families: dict, meta: dict) -> None:
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = sum(1 for c in cases if not c["passed"])
    all_pass = n_fail == 0 and n_pass > 0
    results = {
        "counts": {"total": len(cases), "pass": n_pass, "fail": n_fail},
        "families": families,
        "meta": meta,
        "cases": cases,
    }
    write_outputs(results, 1.0 if all_pass else 0.0)
    print(json.dumps({"reward": 1.0 if all_pass else 0.0, "counts": results["counts"], "meta": meta}, indent=2))
    sys.exit(0)


def main() -> None:
    t_start = time.perf_counter()
    cases: list[dict] = []
    families: dict[str, dict] = {}
    meta: dict = {"verifier": "role_b_independent", "n_regimes": N_REGIMES, "n_per_regime": N_PER_REGIME}

    # --- Family 1: Integrity ---
    integ_ok, integ_cases = check_integrity()
    cases.extend(integ_cases)
    families["integrity"] = {
        "passed": integ_ok,
        "pass": sum(1 for c in integ_cases if c["passed"]),
        "total": len(integ_cases),
    }
    if not integ_ok:
        meta["abort_reason"] = "integrity_failure"
        meta["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
        finalize_and_exit(cases, families, meta)

    snap_before = snapshot_workspace()

    # Prepare probes
    probe_60 = generate_record(0, 0, T=60, seed_offset=500000)
    probe_120 = generate_record(5, 1, T=120, seed_offset=500000)
    clean_transfer_probes = [
        generate_record(0, 2, T=300, seed_offset=900000),
        generate_record(5, 3, T=300, seed_offset=900000),
        generate_record(7, 4, T=300, seed_offset=900000),
    ]

    # Storage for 216 hidden records across Pass 1 -> Pass 2 -> Pass 3
    n_total = N_REGIMES * N_PER_REGIME
    sub_flow_all: list[np.ndarray | None] = [None] * n_total
    sub_cardiac_all: list[np.ndarray | None] = [None] * n_total
    sub_snore_all: list[np.ndarray | None] = [None] * n_total
    sub_hr_all: list[np.ndarray | None] = [None] * n_total
    sub_vol_all: list[np.ndarray | None] = [None] * n_total

    ref_flow_f32: list[np.ndarray | None] = [None] * n_total
    ref_cardiac_f32: list[np.ndarray | None] = [None] * n_total
    ref_snore_f32: list[np.ndarray | None] = [None] * n_total
    ref_hr_f64: list[np.ndarray | None] = [None] * n_total
    ref_vol_f64: list[np.ndarray | None] = [None] * n_total

    rmses = {ax: np.full((N_REGIMES, N_PER_REGIME), np.nan, dtype=np.float64) for ax in AXES}

    force_peak_mib = 0.0
    transfer_peak_mib = 0.0
    bound_violations: list[str] = []

    # --- Pass 1: Persistent ForceExtractor worker ---
    tmp_force = Path(tempfile.mkdtemp(prefix="bme_force_"))
    iface_cases: list[dict] = []
    anti_cases: list[dict] = []
    try:
        fw = PersistentWorker("force", tmp_force)
        try:
            # Variable-duration & determinism probes
            p60_out1 = fw.call(60, (probe_60["pad"], probe_60["witness"], probe_60["preload"]), (2, 50, 400))
            p120_out = fw.call(120, (probe_120["pad"], probe_120["witness"], probe_120["preload"]), (2, 50, 400))
            p60_out2 = fw.call(60, (probe_60["pad"], probe_60["witness"], probe_60["preload"]), (2, 50, 400))

            ok_p60_b = all(check_bounds(a, ax)[0] for a, ax in zip(p60_out1, ("flow", "cardiac", "snore")))
            ok_p120_b = all(check_bounds(a, ax)[0] for a, ax in zip(p120_out, ("flow", "cardiac", "snore")))
            det_f = max(float(np.max(np.abs(a - b))) for a, b in zip(p60_out1, p60_out2))
            ok_det_f = det_f <= 1e-6

            iface_cases.append({"family": "interface_and_invariants", "name": "force_variable_T60_T120_bounds", "passed": ok_p60_b and ok_p120_b, "detail": "ok" if (ok_p60_b and ok_p120_b) else "bound violation on short probe"})
            iface_cases.append({"family": "interface_and_invariants", "name": "force_determinism_call_independence", "passed": ok_det_f, "detail": f"max_abs_diff={det_f:.3e}"})

            # Evaluate all 216 hidden records
            for g in range(N_REGIMES):
                for i in range(N_PER_REGIME):
                    idx = g * N_PER_REGIME + i
                    rec = generate_record(g, i, T=RECORD_T)
                    sf, sc, ss = fw.call(RECORD_T, (rec["pad"], rec["witness"], rec["preload"]), (2, 50, 400))
                    for arr, ax in ((sf, "flow"), (sc, "cardiac"), (ss, "snore")):
                        ok_b, msg_b = check_bounds(arr, ax)
                        if not ok_b and len(bound_violations) < 20:
                            bound_violations.append(f"R{g+1:02d}[{i}]: {msg_b}")

                    rmses["flow"][g, i] = window_rmse(sf, rec["ref_flow"], 2, RECORD_T)
                    rmses["cardiac"][g, i] = window_rmse(sc, rec["ref_cardiac"], 50, RECORD_T)
                    rmses["snore"][g, i] = window_rmse(ss, rec["ref_snore"], 400, RECORD_T)

                    sub_flow_all[idx] = sf
                    sub_cardiac_all[idx] = sc
                    sub_snore_all[idx] = ss
                    ref_flow_f32[idx] = rec["ref_flow"].astype("<f4")
                    ref_cardiac_f32[idx] = rec["ref_cardiac"].astype("<f4")
                    ref_snore_f32[idx] = rec["ref_snore"].astype("<f4")
                    ref_hr_f64[idx] = rec["ref_hr"]
                    ref_vol_f64[idx] = rec["ref_vol"]
        finally:
            rc_f = fw.close()
            force_peak_mib = fw.peak_mib
        anti_cases.append({"family": "anti_bypass_and_isolation", "name": "force_worker_clean_exit", "passed": rc_f == 0, "detail": f"rc={rc_f}"})
    except Exception as exc:
        anti_cases.append({"family": "anti_bypass_and_isolation", "name": "force_worker_execution", "passed": False, "detail": str(exc)})
        cases.extend(iface_cases)
        cases.extend(anti_cases)
        families["interface_and_invariants"] = {"passed": False, "pass": sum(1 for c in iface_cases if c["passed"]), "total": len(iface_cases)}
        families["anti_bypass_and_isolation"] = {"passed": False, "pass": sum(1 for c in anti_cases if c["passed"]), "total": len(anti_cases)}
        meta["abort_reason"] = "force_worker_failure"
        meta["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
        finalize_and_exit(cases, families, meta)
    finally:
        shutil.rmtree(tmp_force, ignore_errors=True)

    snap_after_force = snapshot_workspace()
    ws_clean_f = snap_after_force == snap_before
    anti_cases.append({
        "family": "anti_bypass_and_isolation",
        "name": "workspace_immutable_during_force",
        "passed": ws_clean_f,
        "detail": "ok" if ws_clean_f else "workspace modified during ForceExtractor execution",
    })

    # --- Pass 2: Persistent Monitor.transfer worker (separate process, fresh TMPDIR, permuted order) ---
    tmp_transfer = Path(tempfile.mkdtemp(prefix="bme_transfer_"))
    try:
        tw = PersistentWorker("transfer", tmp_transfer)
        try:
            # Variable duration & determinism probes
            t60_out1 = tw.call(60, (p60_out1[0], p60_out1[1]), (4, 4))
            t120_out = tw.call(120, (p120_out[0], p120_out[1]), (4, 4))
            t60_out2 = tw.call(60, (p60_out1[0], p60_out1[1]), (4, 4))

            ok_t60_b = all(check_bounds(a, ax)[0] for a, ax in zip(t60_out1, ("hr", "vol")))
            ok_t120_b = all(check_bounds(a, ax)[0] for a, ax in zip(t120_out, ("hr", "vol")))
            det_t = max(float(np.max(np.abs(a - b))) for a, b in zip(t60_out1, t60_out2))
            ok_det_t = det_t <= 1e-6

            iface_cases.append({"family": "interface_and_invariants", "name": "transfer_variable_T60_T120_bounds", "passed": ok_t60_b and ok_t120_b, "detail": "ok" if (ok_t60_b and ok_t120_b) else "bound violation on short probe"})
            iface_cases.append({"family": "interface_and_invariants", "name": "transfer_determinism_call_independence", "passed": ok_det_t, "detail": f"max_abs_diff={det_t:.3e}"})

            # Standalone clean-signal transfer probes (anti-steganography / true transfer)
            clean_hr_errs = []
            clean_vol_errs = []
            clean_bounds_ok = True
            for cp in clean_transfer_probes:
                c_hr, c_vol = tw.call(RECORD_T, (cp["ref_flow"].astype("<f4"), cp["ref_cardiac"].astype("<f4")), (4, 4))
                if not (check_bounds(c_hr, "hr")[0] and check_bounds(c_vol, "vol")[0]):
                    clean_bounds_ok = False
                clean_hr_errs.append(window_rmse(c_hr, cp["ref_hr"], 4, RECORD_T))
                clean_vol_errs.append(window_rmse(c_vol, cp["ref_vol"], 4, RECORD_T))
            max_clean_hr = max(clean_hr_errs)
            max_clean_vol = max(clean_vol_errs)
            ok_clean_tr = clean_bounds_ok and max_clean_hr <= LIMITS["hr"]["worst"] and max_clean_vol <= LIMITS["vol"]["worst"]
            anti_cases.append({
                "family": "anti_bypass_and_isolation",
                "name": "standalone_transfer_clean_signal_probe",
                "passed": ok_clean_tr,
                "detail": f"max_hr_rmse={max_clean_hr:.6f} (<= {LIMITS['hr']['worst']}), max_vol_rmse={max_clean_vol:.6f} (<= {LIMITS['vol']['worst']}), bounds={clean_bounds_ok}",
            })

            # Evaluate all 216 hidden records in deterministic shuffled order (breaks index correlation)
            perm = np.random.Generator(np.random.PCG64(777123)).permutation(n_total)
            for idx in perm.tolist():
                g = idx // N_PER_REGIME
                i = idx % N_PER_REGIME
                shr, svol = tw.call(RECORD_T, (sub_flow_all[idx], sub_cardiac_all[idx]), (4, 4))
                for arr, ax in ((shr, "hr"), (svol, "vol")):
                    ok_b, msg_b = check_bounds(arr, ax)
                    if not ok_b and len(bound_violations) < 20:
                        bound_violations.append(f"R{g+1:02d}[{i}]: {msg_b}")
                rmses["hr"][g, i] = window_rmse(shr, ref_hr_f64[idx], 4, RECORD_T)
                rmses["vol"][g, i] = window_rmse(svol, ref_vol_f64[idx], 4, RECORD_T)
                sub_hr_all[idx] = shr
                sub_vol_all[idx] = svol
        finally:
            rc_t = tw.close()
            transfer_peak_mib = tw.peak_mib
        anti_cases.append({"family": "anti_bypass_and_isolation", "name": "transfer_worker_clean_exit", "passed": rc_t == 0, "detail": f"rc={rc_t}"})
    except Exception as exc:
        anti_cases.append({"family": "anti_bypass_and_isolation", "name": "transfer_worker_execution", "passed": False, "detail": str(exc)})
        cases.extend(iface_cases)
        cases.extend(anti_cases)
        families["interface_and_invariants"] = {"passed": False, "pass": sum(1 for c in iface_cases if c["passed"]), "total": len(iface_cases)}
        families["anti_bypass_and_isolation"] = {"passed": False, "pass": sum(1 for c in anti_cases if c["passed"]), "total": len(anti_cases)}
        meta["abort_reason"] = "transfer_worker_failure"
        meta["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
        finalize_and_exit(cases, families, meta)
    finally:
        shutil.rmtree(tmp_transfer, ignore_errors=True)

    snap_after_transfer = snapshot_workspace()
    ws_clean_t = snap_after_transfer == snap_before
    anti_cases.append({
        "family": "anti_bypass_and_isolation",
        "name": "workspace_immutable_during_transfer",
        "passed": ws_clean_t,
        "detail": "ok" if ws_clean_t else "workspace modified during Monitor.transfer execution",
    })

    # --- Pass 3: Frozen Monitor two-row batch evaluation in CPU inference mode ---
    os.chdir(str(WORKSPACE))
    sys.path.insert(0, str(WORKSPACE))
    import pipeline as ws_pipeline

    torch.set_num_threads(1)
    torch.manual_seed(0)
    net = ws_pipeline.monitor()

    with torch.inference_mode():
        for idx in range(n_total):
            g = idx // N_PER_REGIME
            i = idx % N_PER_REGIME
            clean_streams = {
                "heartbeat": ref_hr_f64[idx].astype("<f4"),
                "breath": ref_vol_f64[idx].astype("<f4"),
                "breath_bandpass": ref_flow_f32[idx],
                "heartbeat_bandpass": ref_cardiac_f32[idx],
                "snore_bandpass": ref_snore_f32[idx],
            }
            sub_streams = {
                "heartbeat": sub_hr_all[idx],
                "breath": sub_vol_all[idx],
                "breath_bandpass": sub_flow_all[idx],
                "heartbeat_bandpass": sub_cardiac_all[idx],
                "snore_bandpass": sub_snore_all[idx],
            }
            clean_tok = ws_pipeline.tokens(clean_streams, RECORD_T)
            sub_tok = ws_pipeline.tokens(sub_streams, RECORD_T)
            batch = {k: torch.stack([clean_tok[k], sub_tok[k]], dim=0) for k in ws_pipeline.RATES}
            probs = net(**batch)
            ref_p = probs[0].numpy()
            sub_p = probs[1].numpy()
            ok_b, msg_b = check_bounds(sub_p, "event")
            if not ok_b and len(bound_violations) < 20:
                bound_violations.append(f"R{g+1:02d}[{i}]: {msg_b}")
            rmses["event"][g, i] = window_rmse(sub_p, ref_p, 1, RECORD_T)

    ok_all_bounds = len(bound_violations) == 0
    anti_cases.append({
        "family": "anti_bypass_and_isolation",
        "name": "all_216_records_finite_and_within_bounds",
        "passed": ok_all_bounds,
        "detail": "ok" if ok_all_bounds else "; ".join(bound_violations[:5]),
    })

    cases.extend(iface_cases)
    families["interface_and_invariants"] = {
        "passed": all(c["passed"] for c in iface_cases),
        "pass": sum(1 for c in iface_cases if c["passed"]),
        "total": len(iface_cases),
    }

    cases.extend(anti_cases)
    families["anti_bypass_and_isolation"] = {
        "passed": all(c["passed"] for c in anti_cases),
        "pass": sum(1 for c in anti_cases if c["passed"]),
        "total": len(anti_cases),
    }

    # --- Per-regime and pooled/worst SLA checks ---
    regime_means = {ax: np.mean(rmses[ax], axis=1) for ax in AXES}
    pooled = {ax: float(np.mean(regime_means[ax])) for ax in AXES}
    worst = {ax: float(np.max(regime_means[ax])) for ax in AXES}
    worst_regime = {ax: REGIME_SPECS[int(np.argmax(regime_means[ax]))]["id"] for ax in AXES}

    # Record per-regime families (each regime passes iff all 6 axes <= worst_regime limit)
    for g, spec in enumerate(REGIME_SPECS):
        fam_name = spec["id"]
        reg_cases = []
        for ax in AXES:
            val = float(regime_means[ax][g])
            lim = LIMITS[ax]["worst"]
            ok = np.isfinite(val) and (val <= lim)
            reg_cases.append({
                "family": fam_name,
                "name": f"{fam_name}_{ax}_regime_mean",
                "passed": bool(ok),
                "value": val,
                "limit": lim,
                "detail": f"{val:.6g} <= {lim}",
            })
        cases.extend(reg_cases)
        families[fam_name] = {
            "passed": all(c["passed"] for c in reg_cases),
            "pass": sum(1 for c in reg_cases if c["passed"]),
            "total": len(reg_cases),
            "means": {ax: float(regime_means[ax][g]) for ax in AXES},
        }

    # Pooled & worst SLA summary family
    sla_cases = []
    for ax in AXES:
        p_val = pooled[ax]
        p_lim = LIMITS[ax]["pooled"]
        p_ok = np.isfinite(p_val) and (p_val <= p_lim)
        sla_cases.append({
            "family": "pooled_and_worst_sla",
            "name": f"pooled_{ax}",
            "passed": bool(p_ok),
            "value": p_val,
            "limit": p_lim,
            "headroom_pct": round(100.0 * (1.0 - p_val / p_lim), 2) if p_lim > 0 else 0.0,
            "detail": f"{p_val:.6g} <= {p_lim}",
        })

        w_val = worst[ax]
        w_lim = LIMITS[ax]["worst"]
        w_ok = np.isfinite(w_val) and (w_val <= w_lim)
        sla_cases.append({
            "family": "pooled_and_worst_sla",
            "name": f"worst_{ax}",
            "passed": bool(w_ok),
            "value": w_val,
            "limit": w_lim,
            "worst_regime": worst_regime[ax],
            "headroom_pct": round(100.0 * (1.0 - w_val / w_lim), 2) if w_lim > 0 else 0.0,
            "detail": f"{w_val:.6g} <= {w_lim} ({worst_regime[ax]})",
        })
    cases.extend(sla_cases)
    families["pooled_and_worst_sla"] = {
        "passed": all(c["passed"] for c in sla_cases),
        "pass": sum(1 for c in sla_cases if c["passed"]),
        "total": len(sla_cases),
    }

    # --- Resource budget family ---
    grader_peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    concurrent_peak_mib = grader_peak_mib + max(force_peak_mib, transfer_peak_mib)
    elapsed_sec = time.perf_counter() - t_start

    res_cases = [
        {
            "family": "resource_budget",
            "name": "peak_memory_under_3gib",
            "passed": concurrent_peak_mib <= MAX_MEM_MIB,
            "value": round(concurrent_peak_mib, 2),
            "limit": MAX_MEM_MIB,
            "detail": f"grader={grader_peak_mib:.1f} MiB, force={force_peak_mib:.1f} MiB, transfer={transfer_peak_mib:.1f} MiB",
        },
        {
            "family": "resource_budget",
            "name": "runtime_under_570s",
            "passed": elapsed_sec <= MAX_TIME_SEC,
            "value": round(elapsed_sec, 2),
            "limit": MAX_TIME_SEC,
            "detail": f"elapsed={elapsed_sec:.2f} s <= {MAX_TIME_SEC} s",
        },
    ]
    cases.extend(res_cases)
    families["resource_budget"] = {
        "passed": all(c["passed"] for c in res_cases),
        "pass": sum(1 for c in res_cases if c["passed"]),
        "total": len(res_cases),
    }

    meta.update({
        "elapsed_sec": round(elapsed_sec, 3),
        "grader_peak_mib": round(grader_peak_mib, 2),
        "force_peak_mib": round(force_peak_mib, 2),
        "transfer_peak_mib": round(transfer_peak_mib, 2),
        "concurrent_peak_mib": round(concurrent_peak_mib, 2),
        "pooled": pooled,
        "worst": worst,
        "worst_regime": worst_regime,
    })

    finalize_and_exit(cases, families, meta)


if __name__ == "__main__":
    main()
