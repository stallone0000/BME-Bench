"""Main independent hidden verifier for bme-289-ieeejbhi-improving-medical-visual."""

import json
import math
import os
import pathlib
import pickle
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np

from generator import REGIME_SPECS, build_site_schedule, generate_site
from immutable_refs import compute_covariance, read_and_validate, verify_workspace_integrity

INNER_TIMEOUT_SEC = 875.0
MAX_COMBINED_VMHWM_MIB = 3072.0
REPLAY_TOL = 1e-5

THRESHOLDS = {
    "Covariance": {"pooled": 0.257, "regime": 0.265},
    "Miss": {"pooled": 0.197, "regime": 0.236},
    "False": {"pooled": 0.337, "regime": 0.441},
    "Field": {"pooled": 0.480, "regime": 0.563},
    "Spatial": {"pooled": 0.189, "regime": 0.215},
    "Contrast": {"pooled": 0.389, "regime": 0.444},
}


def _read_vmhwm_kib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        return 0
    return 0


def _recv_exact(conn, nbytes):
    buf = bytearray(nbytes)
    view = memoryview(buf)
    got = 0
    while got < nbytes:
        chunk = conn.recv(nbytes - got)
        if not chunk:
            raise EOFError("worker closed connection unexpectedly")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _rpc(conn, msg, deadline):
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError(f"inner evaluation time limit ({INNER_TIMEOUT_SEC}s) exceeded")
    conn.settimeout(rem)
    payload = pickle.dumps(msg, protocol=5)
    conn.sendall(struct.pack("!Q", len(payload)))
    conn.sendall(payload)
    hdr = _recv_exact(conn, 8)
    (size,) = struct.unpack("!Q", hdr)
    resp = pickle.loads(_recv_exact(conn, size))
    return resp


def _evaluate_site(conn, site_data, deadline, capture_outputs=False):
    """Run forecast + 4 paired propose calls on one site and compute exact float64 metrics."""
    cal_images = site_data["cal_images"]
    cal_reports = site_data["cal_reports"]
    ro_reports = site_data["ro_reports"]
    ro_clean = site_data["ro_clean"]

    # Step 1: report-only forecast (paired images never revealed before this return)
    resp_f = _rpc(
        conn,
        {
            "cmd": "forecast",
            "cal_images": cal_images.copy(),
            "cal_reports": cal_reports.copy(),
            "reports": ro_reports.copy(),
        },
        deadline,
    )
    if not resp_f.get("ok"):
        raise RuntimeError(f"forecast failed: {resp_f.get('error', 'unknown error')}")
    worker_vmhwm_kib = int(resp_f.get("vmhwm_kib", 0))

    proxy = resp_f["proxy"]
    if proxy.shape != (256, 64, 64):
        raise ValueError(f"forecast returned shape {proxy.shape}, expected (256, 64, 64)")

    cov_pred = compute_covariance(proxy, check_bounds=True)
    cov_true = compute_covariance(ro_clean, check_bounds=False)
    diff_cov = cov_pred.astype(np.float64) - cov_true.astype(np.float64)
    cov_err = float(np.linalg.norm(diff_cov) / np.linalg.norm(cov_true.astype(np.float64)))

    # Step 2: 4 sequential paired packets (fresh copies of calibration archive every call)
    all_M = []
    all_F = []
    all_p = []
    all_T = []
    max_slot_load = 0.0

    for pkt in site_data["packets"]:
        resp_p = _rpc(
            conn,
            {
                "cmd": "propose",
                "cal_images": cal_images.copy(),
                "cal_reports": cal_reports.copy(),
                "images": pkt["images"].copy(),
                "reports": pkt["reports"].copy(),
            },
            deadline,
        )
        if not resp_p.get("ok"):
            raise RuntimeError(f"propose failed: {resp_p.get('error', 'unknown error')}")
        worker_vmhwm_kib = max(worker_vmhwm_kib, int(resp_p.get("vmhwm_kib", 0)))

        queries, keys, mass, words, visual = resp_p["outputs"]
        M_np, F_np, p_np, pkt_slot_load = read_and_validate(
            pkt["images"], queries, keys, mass, words, visual
        )
        max_slot_load = max(max_slot_load, pkt_slot_load)
        all_M.append(M_np)
        all_F.append(F_np)
        all_p.append(p_np)
        all_T.append(pkt["T_clean"])

    M = np.concatenate(all_M, axis=0)  # (256, 4, 4096) float32
    F = np.concatenate(all_F, axis=0)  # (256, 4, 4096) float32
    p = np.concatenate(all_p, axis=0)  # (256, 4) float32
    T = np.concatenate(all_T, axis=0)  # (256, 4, 4096) float64

    M64 = M.astype(np.float64)
    F64 = F.astype(np.float64)
    p64 = p.astype(np.float64)

    T_sum_pix = T.sum(axis=-1)  # (256, 4)
    S_mask = T_sum_pix > 0.0
    U_mask = ~S_mask
    if not np.any(S_mask) or not np.any(U_mask):
        raise RuntimeError("degenerate site: S or U is empty")

    miss_err = float(np.sqrt(np.mean((1.0 - p64[S_mask]) ** 2)))
    false_err = float(np.sqrt(np.mean((p64[U_mask]) ** 2)))

    F_study = F64.sum(axis=1)  # (256, 4096)
    T_study = T.sum(axis=1)  # (256, 4096)
    field_err = float(np.linalg.norm(F_study - T_study) / np.linalg.norm(T_study))

    d = np.maximum(M64.sum(axis=-1), 1e-12)  # (256, 4)

    # Spatial: mean over S of 1 - sum_u min(M/d, T/sum(T))
    M_norm_S = M64[S_mask] / d[S_mask, None]
    T_norm_S = T[S_mask] / T_sum_pix[S_mask, None]
    spatial_err = float(np.mean(1.0 - np.minimum(M_norm_S, T_norm_S).sum(axis=-1)))

    # Contrast: mean over S of ||F/d - T|| / ||T||
    F_cond_S = F64[S_mask] / d[S_mask, None]
    T_S = T[S_mask]
    diff_norm = np.linalg.norm(F_cond_S - T_S, axis=-1)
    true_norm = np.linalg.norm(T_S, axis=-1)
    contrast_err = float(np.mean(diff_norm / true_norm))

    metrics = {
        "Covariance": cov_err,
        "Miss": miss_err,
        "False": false_err,
        "Field": field_err,
        "Spatial": spatial_err,
        "Contrast": contrast_err,
    }
    captured = {"cov": cov_pred, "M": M, "F": F, "p": p} if capture_outputs else None
    return metrics, max_slot_load, worker_vmhwm_kib, captured


def _write_outputs(results, passed):
    log_dir = pathlib.Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (log_dir / "reward.txt").write_text("1.0\n" if passed else "0.0\n", encoding="utf-8")


def main():
    t0 = time.monotonic()
    deadline = t0 + INNER_TIMEOUT_SEC
    cases = []
    families = {}
    metrics_by_regime = {r: [] for r, _ in REGIME_SPECS}
    max_worker_vmhwm_kib = 0
    fatal_error = None

    def add_case(name, family, ok, detail=None):
        cases.append({"name": name, "family": family, "passed": bool(ok), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if ok:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Static prefix and marker integrity check
    integrity_issues = verify_workspace_integrity("/workspace")
    add_case(
        "prefix_and_marker_integrity",
        "integrity_and_contract",
        len(integrity_issues) == 0,
        {"issues": integrity_issues},
    )

    if integrity_issues:
        results = {
            "counts": {
                "total": len(cases),
                "pass": sum(1 for c in cases if c["passed"]),
                "fail": sum(1 for c in cases if not c["passed"]),
            },
            "families": families,
            "cases": cases,
            "error": "workspace integrity violation",
            "elapsed_sec": round(time.monotonic() - t0, 3),
        }
        _write_outputs(results, False)
        return

    # 2. Spawn isolated candidate worker process
    tmp_dir = tempfile.mkdtemp(prefix="bme289_ipc_")
    os.chmod(tmp_dir, 0o700)
    sock_path = os.path.join(tmp_dir, "worker.sock")
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(1)
    srv.settimeout(30.0)

    worker_script = str(pathlib.Path(__file__).resolve().parent / "worker.py")
    proc = None
    conn = None
    first_site_meta = None
    first_site_outputs = None

    try:
        proc = subprocess.Popen(
            [sys.executable, worker_script, sock_path],
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        conn, _ = srv.accept()
        conn.settimeout(min(60.0, max(1.0, deadline - time.monotonic())))
        hdr = _recv_exact(conn, 8)
        (size,) = struct.unpack("!Q", hdr)
        init_resp = pickle.loads(_recv_exact(conn, size))
        if not init_resp.get("ok"):
            raise RuntimeError(init_resp.get("error", "worker initialization failed"))
        max_worker_vmhwm_kib = max(max_worker_vmhwm_kib, int(init_resp.get("vmhwm_kib", 0)))

        # 3. Evaluate all 24 sites in deterministic shuffled order
        schedule = build_site_schedule()
        for exec_idx, site_meta in enumerate(schedule):
            site_data = generate_site(site_meta)
            capture = exec_idx == 0
            try:
                s_metrics, s_slot, w_kib, captured = _evaluate_site(
                    conn, site_data, deadline, capture_outputs=capture
                )
                max_worker_vmhwm_kib = max(max_worker_vmhwm_kib, w_kib)
                if capture:
                    first_site_meta = site_meta
                    first_site_outputs = captured
                metrics_by_regime[site_meta["regime"]].append(s_metrics)
                add_case(
                    f"site_{site_meta['site_id']:02d}_{site_meta['regime']}",
                    site_meta["regime"],
                    True,
                    {"metrics": s_metrics, "max_slot_load": round(s_slot, 6)},
                )
            except Exception as exc:
                add_case(
                    f"site_{site_meta['site_id']:02d}_{site_meta['regime']}",
                    site_meta["regime"],
                    False,
                    {"error": str(exc)},
                )
                fatal_error = f"site {site_meta['site_id']} failed: {exc}"
                break

        # 4. Replay first executed site on the same reused worker interpreter
        if fatal_error is None and first_site_meta is not None:
            try:
                replay_site = generate_site(first_site_meta)
                _, _, w_kib, rep_out = _evaluate_site(
                    conn, replay_site, deadline, capture_outputs=True
                )
                max_worker_vmhwm_kib = max(max_worker_vmhwm_kib, w_kib)
                diffs = {
                    k: float(np.max(np.abs(rep_out[k].astype(np.float64) - first_site_outputs[k].astype(np.float64))))
                    for k in ("cov", "M", "F", "p")
                }
                replay_ok = all(v <= REPLAY_TOL for v in diffs.values())
                add_case(
                    "replay_first_site_determinism",
                    "replay_determinism",
                    replay_ok,
                    {"max_abs_diff": diffs, "tolerance": REPLAY_TOL},
                )
            except Exception as exc:
                add_case(
                    "replay_first_site_determinism",
                    "replay_determinism",
                    False,
                    {"error": str(exc)},
                )
                fatal_error = f"replay failed: {exc}"

        try:
            q_resp = _rpc(conn, {"cmd": "quit"}, time.monotonic() + 10.0)
            max_worker_vmhwm_kib = max(max_worker_vmhwm_kib, int(q_resp.get("vmhwm_kib", 0)))
        except Exception:
            pass
    except Exception as exc:
        fatal_error = str(exc)
        add_case("worker_execution", "integrity_and_contract", False, {"error": fatal_error})
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        try:
            srv.close()
        except OSError:
            pass
        if proc is not None:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 5. Memory and runtime budget checks
    elapsed_sec = time.monotonic() - t0
    verifier_vmhwm_kib = _read_vmhwm_kib()
    combined_mib = (verifier_vmhwm_kib + max_worker_vmhwm_kib) / 1024.0
    add_case(
        "memory_budget_vmhwm",
        "resource_budget",
        combined_mib <= MAX_COMBINED_VMHWM_MIB,
        {
            "verifier_vmhwm_mib": round(verifier_vmhwm_kib / 1024.0, 2),
            "worker_vmhwm_mib": round(max_worker_vmhwm_kib / 1024.0, 2),
            "combined_vmhwm_mib": round(combined_mib, 2),
            "limit_mib": MAX_COMBINED_VMHWM_MIB,
        },
    )
    add_case(
        "inner_runtime_budget",
        "resource_budget",
        elapsed_sec <= INNER_TIMEOUT_SEC,
        {"elapsed_sec": round(elapsed_sec, 3), "limit_sec": INNER_TIMEOUT_SEC},
    )

    # 6. Aggregate regime and pooled metrics (only if all 24 sites completed validly)
    regime_summary = {}
    pooled_summary = {}
    headroom_summary = {}
    all_sites_done = all(len(metrics_by_regime[r]) == cnt for r, cnt in REGIME_SPECS)

    if fatal_error is None and all_sites_done:
        for regime, _cnt in REGIME_SPECS:
            rows = metrics_by_regime[regime]
            regime_summary[regime] = {
                m: float(np.mean([r[m] for r in rows])) for m in THRESHOLDS
            }
        for m, lim in THRESHOLDS.items():
            reg_vals = {r: regime_summary[r][m] for r, _ in REGIME_SPECS}
            pooled_val = float(np.mean(list(reg_vals.values())))
            worst_regime = max(reg_vals, key=reg_vals.get)
            worst_val = float(reg_vals[worst_regime])
            pooled_summary[m] = pooled_val
            headroom_summary[m] = {
                "pooled": pooled_val,
                "pooled_limit": lim["pooled"],
                "pooled_headroom_pct": round(100.0 * (lim["pooled"] - pooled_val) / lim["pooled"], 2),
                "max_regime": worst_val,
                "worst_regime_name": worst_regime,
                "regime_limit": lim["regime"],
                "regime_headroom_pct": round(100.0 * (lim["regime"] - worst_val) / lim["regime"], 2),
            }
            add_case(
                f"sla_pooled_{m.lower()}",
                "sla_pooled",
                pooled_val <= lim["pooled"],
                {"value": pooled_val, "limit": lim["pooled"]},
            )
            add_case(
                f"sla_max_regime_{m.lower()}",
                "sla_max_regime",
                worst_val <= lim["regime"],
                {"value": worst_val, "worst_regime": worst_regime, "limit": lim["regime"]},
            )
    else:
        for m in THRESHOLDS:
            add_case(f"sla_pooled_{m.lower()}", "sla_pooled", False, {"error": fatal_error or "incomplete sites"})
            add_case(f"sla_max_regime_{m.lower()}", "sla_max_regime", False, {"error": fatal_error or "incomplete sites"})

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    overall_pass = (n_fail == 0) and (fatal_error is None) and all_sites_done

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "passed": overall_pass,
        "elapsed_sec": round(elapsed_sec, 3),
        "memory_mib": {
            "verifier": round(verifier_vmhwm_kib / 1024.0, 2),
            "worker": round(max_worker_vmhwm_kib / 1024.0, 2),
            "combined": round(combined_mib, 2),
            "limit": MAX_COMBINED_VMHWM_MIB,
        },
        "pooled_metrics": pooled_summary,
        "regime_metrics": regime_summary,
        "headroom": headroom_summary,
        "families": families,
        "cases": cases,
        "error": fatal_error,
    }
    _write_outputs(results, overall_pass)


if __name__ == "__main__":
    main()
