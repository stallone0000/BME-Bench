"""Blind independent verifier for the streaming cardiac phantom task.

Enforces source integrity, isolated staging, fresh per-session CPU child execution
with strict epoch-by-epoch causal delivery, single-thread math, < 3 GiB peak RSS,
determinism, coordinate/separation invariants, authoritative ODE readout rendering,
and all 78 inclusive regime/axis limits from CONTRACT.md.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import resource
import select
import shutil
import signal
import struct
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce single-thread math before importing numpy/scipy/torch
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path(os.environ.get("BME_WORKSPACE", "/workspace")).resolve()
LOG_DIR = Path(os.environ.get("BME_VERIFIER_LOG_DIR", "/logs/verifier"))

# Import authoritative readout from /tests/nets (never from /workspace/nets)
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from nets import readout as auth_readout  # noqa: E402
from phantom_suite import (  # noqa: E402
    AXES,
    LIMITS,
    REGIME_ORDER,
    SessionSpec,
    build_suite_specs,
    generate_session,
)

MAX_FILE_BYTES = 1024 * 1024  # 1 MiB
MAX_RSS_KIB = 3 * 1024 * 1024  # Strictly below 3 GiB (3,145,728 KiB)
WATCHDOG_SEC = 580.0
MIN_SEPARATION_SAMPLES = 90.0  # 450 ms at 200 Hz

UNCHANGED_FILES = ("__init__.py", "equations.py", "ode_params.py", "readout.py")
EDITABLE_FILES = ("decoder.py", "ODE_solver.py")
ALL_SUPPLIED_FILES = UNCHANGED_FILES + EDITABLE_FILES


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _marker_prefix(ref_bytes: bytes) -> bytes:
    marker = b"# EDIT BELOW"
    idx = ref_bytes.index(marker)
    end_line = ref_bytes.index(b"\n", idx) + 1
    return ref_bytes[:end_line]


def check_source_integrity() -> Tuple[bool, List[dict]]:
    """Verify /workspace/nets source integrity against reference /tests/nets."""
    ref_dir = TESTS_DIR / "nets"
    cand_dir = WORKSPACE_DIR / "nets"
    checks: List[dict] = []
    all_ok = True

    for fname in ALL_SUPPLIED_FILES:
        cpath = cand_dir / fname
        rpath = ref_dir / fname
        entry = {"id": f"integrity:{fname}", "family": "source_integrity", "pass": False, "detail": ""}
        if not cpath.exists():
            entry["detail"] = f"Missing required module {cpath}"
            all_ok = False
            checks.append(entry)
            continue
        if cpath.is_symlink() or not cpath.is_file():
            entry["detail"] = f"Not a regular file: {cpath}"
            all_ok = False
            checks.append(entry)
            continue
        st = cpath.stat()
        if st.st_size > MAX_FILE_BYTES:
            entry["detail"] = f"File exceeds 1 MiB limit ({st.st_size} bytes)"
            all_ok = False
            checks.append(entry)
            continue

        cbytes = cpath.read_bytes()
        rbytes = rpath.read_bytes()
        if fname in UNCHANGED_FILES:
            if _sha256_bytes(cbytes) != _sha256_bytes(rbytes):
                entry["detail"] = f"Modified forbidden file {fname}"
                all_ok = False
                checks.append(entry)
                continue
        else:
            prefix = _marker_prefix(rbytes)
            if not cbytes.startswith(prefix):
                entry["detail"] = f"Bytes up to and including '# EDIT BELOW' were modified in {fname}"
                all_ok = False
                checks.append(entry)
                continue

        entry["pass"] = True
        entry["detail"] = f"OK ({st.st_size} bytes)"
        checks.append(entry)

    return all_ok, checks


def stage_candidate(tmp_root: Path) -> Path:
    """Stage ONLY the 6 named modules (4 authoritative + 2 candidate) into an isolated dir."""
    staged = tmp_root / "staged"
    nets_dir = staged / "nets"
    nets_dir.mkdir(parents=True, exist_ok=True)
    for fname in UNCHANGED_FILES:
        shutil.copyfile(TESTS_DIR / "nets" / fname, nets_dir / fname)
    for fname in EDITABLE_FILES:
        shutil.copyfile(WORKSPACE_DIR / "nets" / fname, nets_dir / fname)
    return staged


def _write_frame(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    header = struct.pack("!Q", len(payload))
    buf = memoryview(header + payload)
    sent = 0
    total = len(buf)
    while sent < total:
        n = os.write(fd, buf[sent:])
        if n <= 0:
            raise BrokenPipeError("Pipe write failed")
        sent += n


def _read_exact(fd: int, nbytes: int, deadline: float) -> bytes:
    chunks: List[bytes] = []
    got = 0
    while got < nbytes:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("Timed out reading from session child")
        rlist, _, _ = select.select([fd], [], [], min(rem, 1.0))
        if not rlist:
            continue
        chunk = os.read(fd, nbytes - got)
        if not chunk:
            raise EOFError("Unexpected EOF from session child")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _read_frame(fd: int, deadline: float) -> Any:
    hdr = _read_exact(fd, 8, deadline)
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(fd, length, deadline)
    return pickle.loads(payload)


def _child_session_main(staged_dir: str, child_cwd: str, r_fd: int, w_fd: int) -> None:
    """Isolated fresh CPU child executing one 4-epoch streaming session."""
    try:
        os.chdir(child_cwd)
        # Strip /workspace and /tests from sys.path; expose only staged_dir + stdlib/site-packages
        tests_str = str(TESTS_DIR)
        ws_str = str(WORKSPACE_DIR)
        sys.path = [staged_dir] + [
            p for p in sys.path
            if p not in ("", ".", tests_str, ws_str)
            and not p.startswith(tests_str + os.sep)
            and not p.startswith(ws_str + os.sep)
        ]
        # Evict any pre-loaded nets module before importing staged candidate
        for mod_name in list(sys.modules.keys()):
            if mod_name == "nets" or mod_name.startswith("nets."):
                del sys.modules[mod_name]

        import importlib
        importlib.invalidate_caches()
        dec_mod = importlib.import_module("nets.decoder")
        est_mod = importlib.import_module("nets.ODE_solver")

        DecoderCls = dec_mod.CNNLSTMDecoder
        EstimatorCls = est_mod.ECGParameterEstimator
        if not (isinstance(DecoderCls, type) and issubclass(DecoderCls, torch.nn.Module)):
            raise TypeError("CNNLSTMDecoder must be a torch.nn.Module subclass")
        if not (isinstance(EstimatorCls, type) and issubclass(EstimatorCls, torch.nn.Module)):
            raise TypeError("ECGParameterEstimator must be a torch.nn.Module subclass")

        decoder = DecoderCls().eval()
        estimator = EstimatorCls().eval()

        # Receive 4 epochs one at a time, strictly causally
        while True:
            msg = _read_frame(r_fd, time.monotonic() + WATCHDOG_SEC)
            cmd = msg[0]
            if cmd == "STOP":
                break
            assert cmd == "EPOCH"
            _, radar, quiet, kernel, count = msg
            with torch.no_grad():
                features = decoder(radar, quiet, kernel, count)
                beats = estimator(features)

            if type(beats) is not np.ndarray:
                raise TypeError(f"Expected plain numpy.ndarray, got {type(beats).__name__}")
            if beats.dtype != np.float64:
                raise TypeError(f"Expected dtype float64, got {beats.dtype}")
            if beats.shape != (count, 3):
                raise ValueError(f"Expected shape ({count}, 3), got {beats.shape}")
            if not np.isfinite(beats).all():
                raise ValueError("Non-finite values in beats prediction")

            # Copy to guarantee immutability before next epoch arrives
            beats_copy = np.array(beats, dtype=np.float64, copy=True)
            rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            _write_frame(w_fd, ("OK", beats_copy, rss_kib))

        rss_final = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        _write_frame(w_fd, ("DONE", rss_final))
    except BaseException as exc:
        tb = traceback.format_exc(limit=8)
        try:
            _write_frame(w_fd, ("ERR", f"{type(exc).__name__}: {exc}", tb))
        except Exception:
            pass
        os._exit(1)
    os._exit(0)


def run_isolated_session(
    staged_dir: Path,
    child_cwd: Path,
    session_data: dict,
    deadline: float,
) -> Tuple[bool, Optional[List[np.ndarray]], int, str]:
    """Run one session in a fresh forked child process with epoch-by-epoch causal delivery."""
    if time.monotonic() >= deadline:
        return False, None, 0, "Watchdog timeout exceeded before session start"

    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(p2c_w)
        os.close(c2p_r)
        _child_session_main(str(staged_dir), str(child_cwd), p2c_r, c2p_w)
        os._exit(1)

    os.close(p2c_r)
    os.close(c2p_w)
    preds: List[np.ndarray] = []
    peak_rss_kib = 0
    err_msg = ""
    ok = True
    try:
        kernel = session_data["kernel"]
        for ep_idx, ep in enumerate(session_data["epochs"]):
            # Pass fresh read-only-like copies of current epoch only
            _write_frame(
                p2c_w,
                ("EPOCH", ep["radar"].copy(), ep["quiet"].copy(), kernel.copy(), int(ep["count"])),
            )
            resp = _read_frame(c2p_r, deadline)
            if resp[0] == "ERR":
                ok = False
                err_msg = f"Epoch {ep_idx} candidate error: {resp[1]}"
                break
            if resp[0] != "OK":
                ok = False
                err_msg = f"Epoch {ep_idx} unexpected child message: {resp[0]}"
                break
            _, beats_ep, rss_kib = resp
            peak_rss_kib = max(peak_rss_kib, int(rss_kib))
            if peak_rss_kib >= MAX_RSS_KIB:
                ok = False
                err_msg = f"Epoch {ep_idx} peak RSS {peak_rss_kib} KiB >= 3 GiB limit ({MAX_RSS_KIB} KiB)"
                break

            N = ep["N"]
            r_ep = beats_ep[:, 0]
            s_ep = beats_ep[:, 1]
            d_ep = beats_ep[:, 2]
            if not (np.all(r_ep >= 0.0) and np.all(r_ep < float(N))):
                ok = False
                err_msg = f"Epoch {ep_idx} R anchor out of [0, {N}): min={r_ep.min():.4f}, max={r_ep.max():.4f}"
                break
            if not (np.all(s_ep >= -1.0) and np.all(s_ep <= 1.0)):
                ok = False
                err_msg = f"Epoch {ep_idx} s out of [-1, 1]: min={s_ep.min():.4f}, max={s_ep.max():.4f}"
                break
            if not (np.all(d_ep >= -1.0) and np.all(d_ep <= 1.0)):
                ok = False
                err_msg = f"Epoch {ep_idx} d out of [-1, 1]: min={d_ep.min():.4f}, max={d_ep.max():.4f}"
                break
            preds.append(beats_ep)

        if ok:
            _write_frame(p2c_w, ("STOP",))
            done_msg = _read_frame(c2p_r, deadline)
            if done_msg[0] == "DONE":
                peak_rss_kib = max(peak_rss_kib, int(done_msg[1]))
                if peak_rss_kib >= MAX_RSS_KIB:
                    ok = False
                    err_msg = f"Final peak RSS {peak_rss_kib} KiB >= 3 GiB limit ({MAX_RSS_KIB} KiB)"
    except TimeoutError as exc:
        ok = False
        err_msg = str(exc)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    except BaseException as exc:
        ok = False
        err_msg = f"IPC/runtime failure: {type(exc).__name__}: {exc}"
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    finally:
        for fd in (p2c_w, c2p_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            _, status = os.waitpid(pid, 0)
            if ok and status != 0:
                ok = False
                err_msg = f"Child exited abnormally with wait status {status}"
        except ChildProcessError:
            pass

    return ok, (preds if ok else None), peak_rss_kib, err_msg


def score_session(session_data: dict, pred_epochs: List[np.ndarray]) -> Tuple[bool, Dict[str, float], str]:
    """Check adjacent R separation and compute the 6 session error axes via authoritative readout."""
    true_rows = []
    est_rows = []
    offset = 0
    for ep, est in zip(session_data["epochs"], pred_epochs):
        tr = ep["truth"].copy()
        tr[:, 0] += float(offset)
        es = est.copy()
        es[:, 0] += float(offset)
        true_rows.append(tr)
        est_rows.append(es)
        offset += int(ep["N"])

    beats_true = np.vstack(true_rows)
    beats_est = np.vstack(est_rows)
    assert beats_true.shape == (48, 3) and beats_est.shape == (48, 3)

    r_est = beats_est[:, 0]
    r_true = beats_true[:, 0]
    min_sep = float(np.min(np.diff(r_est)))
    if min_sep < MIN_SEPARATION_SAMPLES:
        return False, {}, f"Separation violated: min diff(r) = {min_sep:.4f} samples ({5.0 * min_sep:.2f} ms < 450 ms)"

    Z_true = auth_readout.cycles(beats_true)
    W_true, T_true = auth_readout.assemble(r_true, Z_true, offset)

    Z_est = auth_readout.cycles(beats_est)
    W_est, T_est = auth_readout.assemble(r_est, Z_est, offset)

    dr = r_est - r_true
    err_R = 5.0 * float(np.mean(np.abs(dr)))
    err_RR = 5.0 * float(np.mean(np.abs(np.diff(dr))))
    err_T = 5.0 * float(np.mean(np.abs(T_est - T_true)))
    err_Wave = float(np.sqrt(np.mean((W_est - W_true) ** 2)))
    err_Cycle = float(np.sqrt(np.mean((Z_est - Z_true) ** 2)))

    max_true = Z_true.max(axis=1)
    max_est = Z_est.max(axis=1)
    rel_peak = np.abs(max_est / max_true - 1.0)
    err_Peak = float(np.mean(np.sort(rel_peak)[-8:]))

    metrics = {
        "R": err_R,
        "RR": err_RR,
        "T": err_T,
        "Wave": err_Wave,
        "Cycle": err_Cycle,
        "Peak": err_Peak,
        "min_sep_ms": 5.0 * min_sep,
    }
    if not all(np.isfinite(v) for v in metrics.values()):
        return False, metrics, "Non-finite metric value"
    return True, metrics, "OK"


def write_outputs(results: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")


def main() -> int:
    t_start = time.monotonic()
    deadline = t_start + WATCHDOG_SEC
    cases: List[dict] = []
    families_summary: Dict[str, dict] = {}
    all_passed = True

    # 1. Source integrity check
    integrity_ok, integrity_checks = check_source_integrity()
    cases.extend(integrity_checks)
    families_summary["source_integrity"] = {
        "pass": sum(1 for c in integrity_checks if c["pass"]),
        "fail": sum(1 for c in integrity_checks if not c["pass"]),
        "total": len(integrity_checks),
    }
    if not integrity_ok:
        all_passed = False
        results = {
            "counts": {
                "total": len(cases),
                "pass": sum(1 for c in cases if c["pass"]),
                "fail": sum(1 for c in cases if not c["pass"]),
            },
            "families": families_summary,
            "cases": cases,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
            "abort_reason": "source_integrity_failed",
        }
        write_outputs(results, 0.0)
        return 0

    tmp_root = Path(tempfile.mkdtemp(prefix="bme_verify_"))
    try:
        staged_dir = stage_candidate(tmp_root)
        child_cwd = tmp_root / "child_cwd"
        child_cwd.mkdir(parents=True, exist_ok=True)

        specs = build_suite_specs()

        # 2. Determinism & cross-session isolation check on 2 representative probe sessions
        probe_indices = (8, 148)  # Recovery Fast dense, Reposition Long dense
        det_pass = 0
        det_fail = 0
        for pidx in probe_indices:
            sp = specs[pidx]
            sdata = generate_session(sp)
            ok1, pred1, rss1, msg1 = run_isolated_session(staged_dir, child_cwd, sdata, deadline)
            ok2, pred2, rss2, msg2 = run_isolated_session(staged_dir, child_cwd, sdata, deadline)
            cid = f"determinism:s{sp.session_id:03d}"
            if not (ok1 and ok2 and pred1 is not None and pred2 is not None):
                det_fail += 1
                all_passed = False
                cases.append({
                    "id": cid,
                    "family": "determinism_isolation",
                    "pass": False,
                    "detail": f"Run failed: run1=({ok1}, {msg1}), run2=({ok2}, {msg2})",
                })
            else:
                max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pred1, pred2))
                if max_diff <= 1e-9:
                    det_pass += 1
                    cases.append({
                        "id": cid,
                        "family": "determinism_isolation",
                        "pass": True,
                        "detail": f"OK (max_diff={max_diff:.3e}, rss_kib={max(rss1, rss2)})",
                    })
                else:
                    det_fail += 1
                    all_passed = False
                    cases.append({
                        "id": cid,
                        "family": "determinism_isolation",
                        "pass": False,
                        "detail": f"Non-deterministic output across fresh isolated sessions (max_diff={max_diff:.3e})",
                    })
        families_summary["determinism_isolation"] = {
            "pass": det_pass,
            "fail": det_fail,
            "total": det_pass + det_fail,
        }

        # 3. Full 160-session streaming evaluation
        session_metrics: Dict[int, Dict[str, float]] = {}
        session_failed_ids: List[int] = []
        max_rss_kib = 0
        sess_pass = 0
        sess_fail = 0

        for sp in specs:
            sdata = generate_session(sp)
            ok_run, preds, rss_kib, run_msg = run_isolated_session(staged_dir, child_cwd, sdata, deadline)
            max_rss_kib = max(max_rss_kib, rss_kib)
            cid = f"session:s{sp.session_id:03d}_{sp.family}_{sp.pacing}_{sp.interference}"
            if not ok_run or preds is None:
                sess_fail += 1
                session_failed_ids.append(sp.session_id)
                all_passed = False
                cases.append({
                    "id": cid,
                    "family": "session_execution",
                    "pass": False,
                    "detail": run_msg,
                })
                if time.monotonic() >= deadline:
                    # Mark remaining sessions failed without spinning
                    for rem_sp in specs[sp.session_id + 1:]:
                        sess_fail += 1
                        session_failed_ids.append(rem_sp.session_id)
                        cases.append({
                            "id": f"session:s{rem_sp.session_id:03d}_{rem_sp.family}_{rem_sp.pacing}_{rem_sp.interference}",
                            "family": "session_execution",
                            "pass": False,
                            "detail": "Skipped after 580s watchdog expiry",
                        })
                    break
                continue

            ok_score, mdict, score_msg = score_session(sdata, preds)
            if not ok_score:
                sess_fail += 1
                session_failed_ids.append(sp.session_id)
                all_passed = False
                cases.append({
                    "id": cid,
                    "family": "session_execution",
                    "pass": False,
                    "detail": score_msg,
                })
                continue

            sess_pass += 1
            session_metrics[sp.session_id] = mdict
            cases.append({
                "id": cid,
                "family": "session_execution",
                "pass": True,
                "detail": (
                    f"R={mdict['R']:.3f} RR={mdict['RR']:.3f} T={mdict['T']:.3f} "
                    f"W={mdict['Wave']:.5f} C={mdict['Cycle']:.6f} P={mdict['Peak']:.5f}"
                ),
            })

        families_summary["session_execution"] = {
            "pass": sess_pass,
            "fail": sess_fail,
            "total": len(specs),
        }

        # 4. Aggregate 78 inclusive regime/axis limits (no partial means accepted!)
        regime_means: Dict[str, Dict[str, Optional[float]]] = {}
        regime_headroom_pct: Dict[str, Dict[str, Optional[float]]] = {}
        for reg in REGIME_ORDER:
            member_ids = [sp.session_id for sp in specs if reg in sp.regimes()]
            missing = [sid for sid in member_ids if sid not in session_metrics]
            reg_pass = 0
            reg_fail = 0
            regime_means[reg] = {}
            regime_headroom_pct[reg] = {}

            for axis in AXES:
                limit = LIMITS[reg][axis]
                cid = f"limit:{reg}:{axis}"
                if missing:
                    reg_fail += 1
                    all_passed = False
                    regime_means[reg][axis] = None
                    regime_headroom_pct[reg][axis] = None
                    cases.append({
                        "id": cid,
                        "family": f"regime:{reg}",
                        "pass": False,
                        "detail": f"Missing {len(missing)}/{len(member_ids)} sessions (no partial mean allowed); limit={limit}",
                    })
                else:
                    vals = [session_metrics[sid][axis] for sid in member_ids]
                    mean_val = float(np.mean(vals))
                    headroom = 100.0 * (limit - mean_val) / limit
                    passed = bool(np.isfinite(mean_val) and mean_val <= limit)
                    regime_means[reg][axis] = mean_val
                    regime_headroom_pct[reg][axis] = round(headroom, 3)
                    if passed:
                        reg_pass += 1
                    else:
                        reg_fail += 1
                        all_passed = False
                    cases.append({
                        "id": cid,
                        "family": f"regime:{reg}",
                        "pass": passed,
                        "detail": f"mean={mean_val:.6f} <= limit={limit} (headroom={headroom:+.2f}%, n={len(member_ids)})",
                    })
            families_summary[f"regime:{reg}"] = {
                "pass": reg_pass,
                "fail": reg_fail,
                "total": len(AXES),
            }

        # Compute minimum headroom across all 78 limits (if all sessions ran)
        all_hr = [
            v
            for reg_d in regime_headroom_pct.values()
            for v in reg_d.values()
            if v is not None
        ]
        min_hr = min(all_hr) if len(all_hr) == 78 else None

        reward = 1.0 if all_passed else 0.0
        results = {
            "counts": {
                "total": len(cases),
                "pass": sum(1 for c in cases if c["pass"]),
                "fail": sum(1 for c in cases if not c["pass"]),
            },
            "families": families_summary,
            "regime_means": regime_means,
            "regime_headroom_pct": regime_headroom_pct,
            "summary": {
                "reward": reward,
                "sessions_ok": sess_pass,
                "sessions_failed": sess_fail,
                "limits_passed": sum(
                    families_summary[f"regime:{r}"]["pass"] for r in REGIME_ORDER
                ),
                "limits_total": 78,
                "min_headroom_pct": min_hr,
                "max_rss_kib": max_rss_kib,
                "elapsed_sec": round(time.monotonic() - t_start, 3),
            },
            "cases": cases,
        }
        write_outputs(results, reward)
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as exc:
        err_res = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_internal": {"pass": 0, "fail": 1, "total": 1}},
            "cases": [{
                "id": "verifier_internal",
                "family": "verifier_internal",
                "pass": False,
                "detail": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=8)}",
            }],
        }
        write_outputs(err_res, 0.0)
        rc = 0
    sys.exit(rc)
