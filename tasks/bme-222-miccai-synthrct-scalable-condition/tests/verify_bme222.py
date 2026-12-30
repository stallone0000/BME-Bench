"""Blind independent hidden verifier for bme-222-miccai-synthrct-scalable-condition.

Strictly evaluates CONTRACT.md compliance, anti-bypass integrity, boundary stability,
12 hidden biomedical regimes (24 independent phantoms), and pooled/per-regime SLAs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import struct
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_suite import (
    CEILINGS,
    REGIME_SPECS,
    compute_jacobian,
    evaluate_prediction,
    generate_all_cases,
    ref_render,
)

EXPECTED_SHA256 = {
    "/workspace/pipeline.py": "8009e3bfc1e191da8639691576dd0468ec16dbe321a4375d8939d260b72a6581",
    "/workspace/transform.py": "de17710d1d5b2004c4eb35ce558baead7e5da7879654e96ff9bb9b0ab6b08803",
}
FUSION_PROTECTED_MARKER = b"    def _build_svf_canvas"
FUSION_PROTECTED_SUFFIX_SHA256 = "f89b13599858ad0e8cabc58fb8eee09a9c41a5ab6ce7c668d7125999844ef8a8"
FUSION_PROTECTED_SUFFIX_LEN = 2025
MAX_RSS_MB = 3072.0


def _send_msg(fd: int, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    payload = struct.pack("!Q", len(data)) + data
    view = memoryview(payload)
    sent = 0
    while sent < len(payload):
        sent += os.write(fd, view[sent:])


def _recv_msg(fd: int):
    hdr = b""
    while len(hdr) < 8:
        chunk = os.read(fd, 8 - len(hdr))
        if not chunk:
            return None
        hdr += chunk
    (n,) = struct.unpack("!Q", hdr)
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, min(65536, n - len(buf)))
        if not chunk:
            raise EOFError("worker closed pipe prematurely")
        buf.extend(chunk)
    return pickle.loads(bytes(buf))


def _check_static_integrity() -> tuple[bool, list[dict]]:
    checks = []
    all_ok = True

    for path, exp_hash in EXPECTED_SHA256.items():
        if not os.path.isfile(path):
            checks.append({"id": f"integrity:{os.path.basename(path)}", "pass": False, "detail": "missing file"})
            all_ok = False
            continue
        actual = hashlib.sha256(open(path, "rb").read()).hexdigest()
        ok = actual == exp_hash
        checks.append({
            "id": f"integrity:{os.path.basename(path)}",
            "pass": ok,
            "detail": "ok" if ok else f"sha256 mismatch: {actual} != {exp_hash}",
        })
        all_ok = all_ok and ok

    fusion_path = "/workspace/fusion.py"
    if not os.path.isfile(fusion_path):
        checks.append({"id": "integrity:fusion_protected_suffix", "pass": False, "detail": "missing fusion.py"})
        all_ok = False
    else:
        raw = open(fusion_path, "rb").read()
        # Locate line starting with four spaces and def _build_svf_canvas
        lines = raw.splitlines(keepends=True)
        start_offset = None
        pos = 0
        for line in lines:
            if line.startswith(FUSION_PROTECTED_MARKER):
                start_offset = pos
                break
            pos += len(line)
        if start_offset is None:
            checks.append({"id": "integrity:fusion_protected_suffix", "pass": False, "detail": "marker line not found"})
            all_ok = False
        else:
            suffix = raw[start_offset:]
            actual_hash = hashlib.sha256(suffix).hexdigest()
            ok = (len(suffix) == FUSION_PROTECTED_SUFFIX_LEN) and (actual_hash == FUSION_PROTECTED_SUFFIX_SHA256)
            checks.append({
                "id": "integrity:fusion_protected_suffix",
                "pass": ok,
                "detail": "ok" if ok else f"protected suffix modified (len={len(suffix)}, sha256={actual_hash})",
            })
            all_ok = all_ok and ok

    return all_ok, checks


def _build_zero_edge_case() -> dict:
    rng = np.random.default_rng(99001)
    D, H, W = 11, 10, 12
    S, L = 2, 8
    code = np.linalg.qr(rng.normal(size=(8, 3)))[0].astype(np.float32)
    query = rng.normal(size=(5, 3)).astype(np.float32) * 0.5
    ct = np.full((D, H, W), -500.0, dtype=np.float32)
    lung = np.full((D, H, W), 0.8, dtype=np.float32)
    spacing = np.array([2.0, 2.0, 2.0], dtype=np.float32)
    raw = np.zeros((S, 8, 3, L, H, W), dtype=np.float32)
    nav = np.zeros((8, 3, D, H, W), dtype=np.float32)
    valid = np.zeros((8, D, H, W), dtype=np.float32)
    valid[:, ::2, ::2, ::2] = 1.0
    return dict(ct=ct, lung=lung, spacing=spacing, code=code, query=query, raw=raw, nav=nav, valid=valid)


def run_verification(out_json: str, out_reward: str) -> int:
    t_start = time.perf_counter()
    results_cases = []
    families = {}

    def record_case(family: str, case_id: str, passed: bool, metrics: dict | None = None, detail: str = ""):
        entry = {"id": case_id, "family": family, "pass": bool(passed)}
        if metrics:
            entry["metrics"] = metrics
        if detail:
            entry["detail"] = detail
        results_cases.append(entry)
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "ok": True})
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
            fam["ok"] = False

    # 1. Static file integrity
    static_ok, static_checks = _check_static_integrity()
    for ch in static_checks:
        record_case("integrity_and_antibypass", ch["id"], ch["pass"], detail=ch["detail"])

    # 2. Generate 12 hidden regimes (24 independent phantoms)
    all_cases = generate_all_cases(master_seed=20260719)

    # 3. Spawn persistent isolated worker process
    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()
    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_bme222.py")
    proc = subprocess.Popen(
        [sys.executable, worker_script, str(p2c_r), str(c2p_w)],
        pass_fds=(p2c_r, c2p_w),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    os.close(p2c_r)
    os.close(c2p_w)

    worker_alive = False
    peak_rss_mb = 0.0
    try:
        ready = _recv_msg(c2p_r)
        if not ready or not ready.get("ok"):
            record_case("integrity_and_antibypass", "worker_startup", False,
                        detail=str(ready.get("error") if ready else "worker died on startup"))
        else:
            worker_alive = True
            record_case("integrity_and_antibypass", "worker_startup", True, detail="ready")

        if worker_alive:
            # 3a. Anti-bypass causal probe on R01 phantom 0
            probe_case = all_cases[0]
            scan0 = probe_case["scan"]
            D, H, W = scan0["ct"].shape
            # Smooth sinusoidal perturbation strictly in col(code) and orthogonal to degree-<=2 polynomials!
            zz = np.linspace(0.0, 2.0 * np.pi, D, endpoint=False, dtype=np.float64)[:, None, None]
            yy = np.linspace(0.0, 2.0 * np.pi, H, endpoint=False, dtype=np.float64)[None, :, None]
            xx = np.linspace(0.0, 2.0 * np.pi, W, endpoint=False, dtype=np.float64)[None, None, :]
            wave = (0.45 * np.sin(zz) * np.cos(yy) * np.cos(xx)).astype(np.float64)  # (D, H, W)
            # Mode 0 perturbation across all 3 components
            delta_v = np.zeros((8, 3, D, H, W), dtype=np.float32)
            for t in range(8):
                for a in range(3):
                    delta_v[t, a] = (float(scan0["code"][t, 0]) * wave).astype(np.float32)
            expected_q_delta = np.zeros((5, 3, D, H, W), dtype=np.float64)
            for q in range(5):
                for a in range(3):
                    expected_q_delta[q, a] = float(scan0["query"][q, 0]) * wave
            expected_delta_rms = float(np.sqrt(np.mean(expected_q_delta ** 2)))

            _send_msg(p2c_w, {"cmd": "antibypass_probe", "scan": scan0, "delta_v": delta_v})
            pr = _recv_msg(c2p_r)
            if not pr or not pr.get("ok"):
                record_case("integrity_and_antibypass", "antibypass_probe", False,
                            detail=str(pr.get("error") if pr else "worker crashed"))
            else:
                resp_rms = pr["merged_perturb_response_rms"]
                ratio = resp_rms / max(expected_delta_rms, 1e-6)
                ab_ok = (
                    pr["protected_intact"]
                    and pr["refine_calls"] == pr["expected_refine_calls"]
                    and pr["cal_abs_max"] > 0.1
                    and pr["cal_std"] > 0.05
                    and ratio >= 0.08
                    and pr["stdout_len"] == 0
                )
                record_case(
                    "integrity_and_antibypass",
                    "antibypass_probe",
                    ab_ok,
                    metrics={
                        "refine_calls": pr["refine_calls"],
                        "cal_std": round(pr["cal_std"], 4),
                        "merged_perturb_response_rms": round(resp_rms, 5),
                        "expected_delta_rms": round(expected_delta_rms, 5),
                        "response_ratio": round(ratio, 4),
                        "stdout_len": pr["stdout_len"],
                    },
                    detail="ok" if ab_ok else "failed paired-slab / merged-dependency / stdout check",
                )

            # 3b. Zero-field boundary stability test
            z_scan = _build_zero_edge_case()
            _send_msg(p2c_w, {"cmd": "decode", "scan": z_scan})
            zr = _recv_msg(c2p_r)
            if not zr or not zr.get("ok"):
                record_case("boundary_and_stability", "zero_field_stability", False,
                            detail=str(zr.get("error") if zr else "worker crashed"))
            else:
                z_out = zr["out"]
                z_disp, _ = ref_render(z_scan["ct"], z_out, z_scan["spacing"])
                z_J = compute_jacobian(z_disp, z_scan["spacing"])
                z_rms = float(np.sqrt(np.mean(z_out.astype(np.float64) ** 2)))
                z_ok = (
                    z_out.dtype == np.float32
                    and z_out.shape == (5, 3, *z_scan["ct"].shape)
                    and bool(np.isfinite(z_out).all())
                    and float(np.max(np.abs(z_out))) <= 40.0
                    and float(np.min(z_J)) > 0.0
                    and float(np.max(z_J)) < 4.0
                    and z_rms <= 0.1
                    and zr["stdout_len"] == 0
                    and zr["protected_intact"]
                )
                record_case(
                    "boundary_and_stability",
                    "zero_field_stability",
                    z_ok,
                    metrics={"rms_mm": round(z_rms, 6), "j_min": round(float(np.min(z_J)), 4), "j_max": round(float(np.max(z_J)), 4)},
                    detail="ok" if z_ok else "zero-field stability violation",
                )

            # 3c. Evaluate all 12 hidden regimes (24 independent phantoms)
            regime_results = {r: [] for r in range(len(REGIME_SPECS))}
            pred_cache_r0p0 = None
            stdout_total_leaked = 0
            runtime_protected_ok = True

            for c in all_cases:
                cid = f"{c['regime_name']}_p{c['phantom_idx']}"
                _send_msg(p2c_w, {"cmd": "decode", "scan": c["scan"]})
                resp = _recv_msg(c2p_r)
                if not resp or not resp.get("ok"):
                    err = resp.get("error") if resp else "worker crashed"
                    res = {
                        "ok": False, "error": err,
                        "landmark": float("inf"), "ct": float("inf"),
                        "logvol": float("inf"), "transition": float("inf"),
                    }
                    record_case(c["regime_name"], cid, False, detail=err)
                    regime_results[c["regime_idx"]].append(res)
                    continue

                peak_rss_mb = max(peak_rss_mb, float(resp.get("rss_mb", 0.0)))
                stdout_total_leaked += int(resp.get("stdout_len", 0))
                runtime_protected_ok = runtime_protected_ok and bool(resp.get("protected_intact", False))

                pred = resp["out"]
                if c["regime_idx"] == 0 and c["phantom_idx"] == 0:
                    pred_cache_r0p0 = pred.copy()

                res = evaluate_prediction(c, pred)
                dup_ok = res.get("dup_query_max_diff", 0.0) <= 1e-4
                phantom_ok = bool(res["ok"]) and dup_ok and (resp["stdout_len"] == 0) and bool(resp["protected_intact"])
                record_case(
                    c["regime_name"],
                    cid,
                    phantom_ok,
                    metrics={
                        "landmark": round(res["landmark"], 6),
                        "ct": round(res["ct"], 4),
                        "logvol": round(res["logvol"], 6),
                        "transition": round(res["transition"], 6),
                        "max_abs_v": round(res.get("max_abs_v", 999.0), 4),
                        "j_min": round(res.get("j_min", -1.0), 4),
                        "j_max": round(res.get("j_max", 999.0), 4),
                        "dup_query_max_diff": round(res.get("dup_query_max_diff", 0.0), 7),
                    },
                    detail="ok" if phantom_ok else res.get("error", "safeguard/dup-query/stdout violation"),
                )
                regime_results[c["regime_idx"]].append(res)

            # 3d. Determinism & zero cross-case state leakage re-run on R01 phantom 0
            if pred_cache_r0p0 is not None:
                _send_msg(p2c_w, {"cmd": "decode", "scan": all_cases[0]["scan"]})
                rerun = _recv_msg(c2p_r)
                if not rerun or not rerun.get("ok"):
                    record_case("integrity_and_antibypass", "determinism_no_state_leak", False, detail="re-run failed")
                else:
                    max_diff = float(np.max(np.abs(rerun["out"].astype(np.float64) - pred_cache_r0p0.astype(np.float64))))
                    det_ok = max_diff <= 1e-4 and rerun["stdout_len"] == 0
                    record_case(
                        "integrity_and_antibypass",
                        "determinism_no_state_leak",
                        det_ok,
                        metrics={"max_abs_diff": round(max_diff, 8)},
                        detail="ok" if det_ok else f"non-deterministic / cross-case leakage: max_diff={max_diff}",
                    )
            else:
                record_case("integrity_and_antibypass", "determinism_no_state_leak", False, detail="first run failed")

            # 3e. Stdout cleanliness, protected runtime integrity & memory budget checks
            record_case(
                "integrity_and_antibypass",
                "stdout_clean_and_runtime_intact",
                (stdout_total_leaked == 0) and runtime_protected_ok,
                metrics={"stdout_bytes_leaked": stdout_total_leaked, "runtime_protected_intact": runtime_protected_ok},
            )
            record_case(
                "boundary_and_stability",
                "memory_budget_3gib",
                peak_rss_mb <= MAX_RSS_MB,
                metrics={"peak_rss_mb": round(peak_rss_mb, 1), "limit_mb": MAX_RSS_MB},
            )

            # 4. Per-regime and pooled quantitative SLAs (CONTRACT.md inclusive ceilings)
            reg_avgs = []
            for r, spec in enumerate(REGIME_SPECS):
                rlist = regime_results[r]
                avg = {
                    m: 0.5 * (rlist[0][m] + rlist[1][m])
                    for m in ("landmark", "ct", "logvol", "transition")
                }
                reg_avgs.append(avg)
                reg_ok = all(avg[m] <= CEILINGS["regime"][m] for m in ("landmark", "ct", "logvol", "transition"))
                record_case(
                    spec["name"],
                    f"{spec['name']}_regime_sla",
                    reg_ok,
                    metrics={m: round(avg[m], 6) for m in ("landmark", "ct", "logvol", "transition")},
                    detail="ok" if reg_ok else "exceeded regime ceiling",
                )

            pooled = {
                m: float(np.mean([a[m] for a in reg_avgs]))
                for m in ("landmark", "ct", "logvol", "transition")
            }
            for m in ("landmark", "ct", "logvol", "transition"):
                ceil = CEILINGS["pooled"][m]
                ok = pooled[m] <= ceil
                hd_pct = (1.0 - pooled[m] / ceil) * 100.0 if np.isfinite(pooled[m]) else -999.0
                record_case(
                    "pooled_sla",
                    f"pooled_{m}",
                    ok,
                    metrics={"value": round(pooled[m], 6), "ceiling": ceil, "headroom_pct": round(hd_pct, 2)},
                    detail="ok" if ok else f"pooled {m} {pooled[m]:.6f} > {ceil}",
                )

        # Clean shutdown of worker
        try:
            _send_msg(p2c_w, {"cmd": "quit"})
        except Exception:
            pass
    finally:
        for fd in (p2c_w, c2p_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            stdout_raw, stderr_raw = proc.communicate(timeout=5)
        except Exception:
            proc.kill()
            stdout_raw, stderr_raw = b"", b""

    # Verify OS-level stdout of worker process was also strictly empty
    if worker_alive:
        record_case(
            "integrity_and_antibypass",
            "worker_os_stdout_empty",
            len(stdout_raw) == 0,
            metrics={"os_stdout_bytes": len(stdout_raw)},
            detail="ok" if len(stdout_raw) == 0 else f"worker emitted {len(stdout_raw)} bytes to OS stdout",
        )

    elapsed = time.perf_counter() - t_start
    total = len(results_cases)
    n_pass = sum(1 for c in results_cases if c["pass"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    summary = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "families": families,
        "cases": results_cases,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(out_reward, "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"VERIFIER_DONE reward={reward:.1f} pass={n_pass}/{total} elapsed={elapsed:.1f}s peak_rss_mb={peak_rss_mb:.1f}")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="/logs/verifier/results.json")
    parser.add_argument("--out-reward", default="/logs/verifier/reward.txt")
    args = parser.parse_args()
    sys.exit(run_verification(args.out_json, args.out_reward))


if __name__ == "__main__":
    main()
