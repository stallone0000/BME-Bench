"""Blind independent hidden verifier orchestrator for contactless pulse recovery & HR readout.

Executes:
1. Exact byte-for-byte prefix & upstream PulseSeries instrument anti-bypass verification.
2. Fresh generation of 12 hidden recording conditions x 40 records (480 total) + boundary
   & Stage-2-only independence probes.
3. Stage 1 (PulseSeries.recover) in an isolated Python subprocess with private TMPDIR.
4. Fixed upstream PulseSeries(1200).forward CPU instrument (stacked as rows), verified
   bitwise identical to the reference coif6+EWMA implementation.
5. Stage 2 (post_process.track) in a separate isolated Python subprocess with private TMPDIR.
6. Workspace cleanliness check (no cross-stage side-channel files written).
7. Exact float64 scoring against all 10 pooled/per-condition ceilings + hard bounds +
   determinism + zero-stdout + memory budget (<= 3 GiB).
8. Writes /logs/verifier/results.json and /logs/verifier/reward.txt.
"""

import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np
import pywt
import torch

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS_DIR)
sys.path.insert(0, "/workspace")

import generator as gen

# Exact SHA-256 of immutable prefixes up to and including the '# EDIT BELOW\n' marker line
SERIES_PREFIX_LEN = 2149
SERIES_PREFIX_SHA256 = "c5e76f75affd788ecc3f8418575dcb53d469499e1217f0bdb55f97b5b4ae930c"
POST_PREFIX_LEN = 1868
POST_PREFIX_SHA256 = "5dccb05d47b9b0b1dbff49ae00a1a58839ff44f39911fdc3b171be6ee4a5df26"

POOLED_CEIL = {
    "waveform": 0.159,
    "slope": 0.185,
    "amplitude": 0.0776,
    "rate": 1.23,
    "rate_change": 1.18,
}
COND_CEIL = {
    "waveform": 0.186,
    "slope": 0.215,
    "amplitude": 0.091,
    "rate": 1.42,
    "rate_change": 1.407,
}
MEM_LIMIT_MIB = 3072.0  # 3 GiB
SUITE_BUDGET_SEC = 575.0  # Shared suite budget within the contracted 600 s verifier limit


def _ref_instrument_forward(x_np):
    """Independent reference implementation of the fixed PulseSeries(1200).forward."""
    x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float64))
    eps = 1e-5

    def _norm(t):
        m = torch.mean(t, dim=1, keepdim=True)
        s = torch.std(t, dim=1, correction=0, keepdim=True)
        return (t - m) / (s + eps)

    def _ewma(y, alpha=0.8):
        z = torch.zeros_like(y)
        z[:, 0] = y[:, 0]
        for i in range(1, y.shape[1]):
            z[:, i] = alpha * y[:, i] + (1.0 - alpha) * z[:, i - 1]
        return z

    norm_x = _ewma(_norm(x))
    a, *d = pywt.wavedec(x.unsqueeze(1).numpy(), "coif6", level=3, mode="zero")
    ac = torch.from_numpy(a).squeeze(1)
    dc_list = [torch.from_numpy(v).squeeze(1) for v in reversed(d)]
    norm_ac = _ewma(_norm(ac))
    norm_dc = [_ewma(_norm(dc)) for dc in dc_list]
    values = [norm_ac.unsqueeze(1).numpy()] + [v.unsqueeze(1).numpy() for v in reversed(norm_dc)]
    freq_x = torch.from_numpy(pywt.waverec(values, "coif6", mode="zero")).squeeze(1)
    return (norm_x * 0.80 + freq_x * 0.20).numpy()


def _snapshot_workspace():
    snap = {}
    for root, dirs, files in os.walk("/workspace"):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in files:
            if fn.endswith(".pyc"):
                continue
            p = os.path.join(root, fn)
            try:
                st = os.stat(p)
                snap[p] = (st.st_size, st.st_mtime_ns)
            except OSError:
                pass
    return snap


def _eval_record_losses(w, y, h, r):
    def rms(v):
        return float(np.sqrt(np.mean(v * v)))

    dw = np.diff(w)
    dy = np.diff(y)
    ew = np.array([rms(w[c - 30 : c + 30]) for c in gen.C_IDX], dtype=np.float64)
    ey = np.array([rms(y[c - 30 : c + 30]) for c in gen.C_IDX], dtype=np.float64)
    return {
        "waveform": rms(w - y),
        "slope": rms(dw - dy) / rms(dy),
        "amplitude": rms(ew - ey),
        "rate": float(np.mean(np.abs(h - r))),
        "rate_change": float(np.mean(np.abs(np.diff(h - r)))),
    }


def _add_case(cases, families, family, name, passed, detail=""):
    cases.append({"family": family, "name": name, "passed": bool(passed), "detail": detail})
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1


def main():
    t_start = time.time()
    work_dir = sys.argv[1]
    out_dir = "/logs/verifier"
    os.makedirs(out_dir, exist_ok=True)

    cases = []
    families = {}
    metrics_summary = {}

    # --- Family 1: Prefix immutability & upstream PulseSeries anti-bypass ---
    for fn, plen, psha in [
        ("series.py", SERIES_PREFIX_LEN, SERIES_PREFIX_SHA256),
        ("post_process.py", POST_PREFIX_LEN, POST_PREFIX_SHA256),
    ]:
        fpath = os.path.join("/workspace", fn)
        if not os.path.isfile(fpath):
            _add_case(cases, families, "interface_and_integrity", f"prefix_{fn}", False, "file missing")
        else:
            raw = open(fpath, "rb").read()
            ok = len(raw) >= plen and hashlib.sha256(raw[:plen]).hexdigest() == psha
            _add_case(
                cases,
                families,
                "interface_and_integrity",
                f"prefix_{fn}",
                ok,
                "exact byte-for-byte prefix match" if ok else "prefix above # EDIT BELOW was modified",
            )

    # Verify upstream PulseSeries(1200).forward executes cleanly and matches exact reference
    instrument_ok = False
    instrument_detail = ""
    try:
        from series import PulseSeries

        probe_in = np.sin(2.0 * np.pi * np.arange(gen.N, dtype=np.float64) / gen.FS)[None, :]
        model = PulseSeries(gen.N)
        with torch.no_grad():
            cand_z = model(torch.from_numpy(probe_in.copy())).numpy()
        ref_z = _ref_instrument_forward(probe_in)
        max_diff = float(np.max(np.abs(cand_z - ref_z)))
        instrument_ok = isinstance(model, torch.nn.Module) and cand_z.shape == (1, gen.N) and max_diff <= 1e-12
        instrument_detail = f"max_diff={max_diff:.3e}"
    except Exception as exc:
        instrument_detail = f"exception: {exc}"
    _add_case(cases, families, "interface_and_integrity", "upstream_instrument_forward", instrument_ok, instrument_detail)

    # --- Generate all 480 hidden records + probes ---
    t_gen0 = time.time()
    M_total = len(gen.CONDITIONS) * gen.RECORDS_PER_CONDITION
    regions_all = np.empty((M_total, gen.K_REGIONS, gen.N), dtype=np.float64)
    contexts_all = np.empty((M_total, gen.M_CONTEXT, gen.N), dtype=np.float64)
    ys_all = np.empty((M_total, gen.N), dtype=np.float64)
    rs_all = np.empty((M_total, len(gen.C_IDX)), dtype=np.float64)

    idx = 0
    for cond in gen.CONDITIONS:
        for r_i in range(gen.RECORDS_PER_CONDITION):
            reg, ctx, y, r = gen.generate_record(cond, r_i)
            regions_all[idx] = reg
            contexts_all[idx] = ctx
            ys_all[idx] = y
            rs_all[idx] = r
            idx += 1

    probes = gen.generate_boundary_probes()
    probe_names = [p[0] for p in probes]
    probe_reg = np.stack([p[1] for p in probes], axis=0)
    probe_ctx = np.stack([p[2] for p in probes], axis=0)
    probe_r = np.stack([p[4] for p in probes], axis=0)

    indep_y, indep_r = gen.generate_stage2_independence_probes(n_probes=24)
    t_gen = time.time() - t_gen0

    stage1_in = os.path.join(work_dir, "stage1_in.npz")
    stage1_out = os.path.join(work_dir, "stage1_out.npz")
    stage1_meta_path = os.path.join(work_dir, "stage1_meta.json")
    np.savez(stage1_in, regions=regions_all, contexts=contexts_all, probe_regions=probe_reg, probe_contexts=probe_ctx)

    snap_before = _snapshot_workspace()

    # --- Isolated Stage 1 subprocess ---
    t_s1 = time.time()
    tmp_s1 = os.path.join(work_dir, "tmp_s1")
    os.makedirs(tmp_s1, exist_ok=True)
    env_s1 = os.environ.copy()
    env_s1["TMPDIR"] = tmp_s1
    env_s1["PYTHONDONTWRITEBYTECODE"] = "1"
    s1_timeout = max(30.0, SUITE_BUDGET_SEC - (time.time() - t_start))
    s1_proc_stdout_len = 0
    s1_meta = {"ok": False, "error": "stage1 did not execute"}
    try:
        s1_proc = subprocess.run(
            [sys.executable, os.path.join(TESTS_DIR, "stage1_runner.py"), stage1_in, stage1_out, stage1_meta_path],
            cwd="/workspace",
            env=env_s1,
            capture_output=True,
            text=True,
            timeout=s1_timeout,
        )
        t_stage1 = time.time() - t_s1
        s1_proc_stdout_len = len(s1_proc.stdout or "")
        s1_meta = {"ok": False, "error": f"returncode={s1_proc.returncode} stderr={(s1_proc.stderr or '')[:500]}"}
        if os.path.isfile(stage1_meta_path):
            try:
                with open(stage1_meta_path, "r", encoding="utf-8") as f:
                    s1_meta = json.load(f)
            except Exception as exc:
                s1_meta = {"ok": False, "error": f"invalid stage1 meta JSON: {exc}"}
        s1_ok = bool(s1_proc.returncode == 0 and s1_meta.get("ok", False))
    except subprocess.TimeoutExpired as exc:
        t_stage1 = time.time() - t_s1
        s1_proc_stdout_len = len(exc.stdout) if exc.stdout else 0
        s1_ok = False
        s1_meta = {
            "ok": False,
            "error": f"stage1_timeout: exceeded shared suite budget ({SUITE_BUDGET_SEC:.0f}s) after {t_stage1:.1f}s",
        }
    snap_after_s1 = _snapshot_workspace()

    _add_case(cases, families, "interface_and_integrity", "stage1_execution", s1_ok, "" if s1_ok else str(s1_meta.get("error", ""))[:400])
    _add_case(
        cases,
        families,
        "interface_and_integrity",
        "stage1_zero_stdout",
        s1_ok and s1_meta.get("stdout_bytes", 1) == 0 and s1_proc_stdout_len == 0,
        f"captured_bytes={s1_meta.get('stdout_bytes', -1)}, proc_stdout={s1_proc_stdout_len}",
    )
    _add_case(
        cases,
        families,
        "interface_and_integrity",
        "stage1_determinism_and_independence",
        s1_ok and s1_meta.get("determinism_ok", False) and s1_meta.get("order_independence_ok", False),
        f"det={s1_meta.get('determinism_ok')}, order_indep={s1_meta.get('order_independence_ok')}",
    )
    _add_case(
        cases,
        families,
        "interface_and_integrity",
        "stage1_no_workspace_writes",
        snap_before == snap_after_s1,
        "workspace unchanged" if snap_before == snap_after_s1 else "workspace modified during stage 1",
    )

    # --- Fixed upstream instrument PulseSeries(1200).forward (stacked rows, CPU) ---
    s2_ok = False
    s2_meta = {"ok": False}
    t_inst = 0.0
    t_stage2 = 0.0
    if s1_ok and instrument_ok and os.path.isfile(stage1_out):
        s1_data = np.load(stage1_out)
        W = s1_data["W"]
        W_probe = s1_data["W_probe"]

        t_i0 = time.time()
        from series import PulseSeries

        model = PulseSeries(gen.N)
        with torch.no_grad():
            Z = model(torch.from_numpy(np.ascontiguousarray(W, dtype=np.float64))).numpy()
            Z_probe = model(torch.from_numpy(np.ascontiguousarray(W_probe, dtype=np.float64))).numpy()
            Z_indep = model(torch.from_numpy(np.ascontiguousarray(indep_y, dtype=np.float64))).numpy()
        t_inst = time.time() - t_i0

        stage2_in = os.path.join(work_dir, "stage2_in.npz")
        stage2_out = os.path.join(work_dir, "stage2_out.npz")
        stage2_meta_path = os.path.join(work_dir, "stage2_meta.json")
        np.savez(stage2_in, Z=Z, Z_probe=Z_probe, Z_indep=Z_indep)

        # --- Isolated Stage 2 subprocess (separate process, separate TMPDIR) ---
        t_s2 = time.time()
        tmp_s2 = os.path.join(work_dir, "tmp_s2")
        os.makedirs(tmp_s2, exist_ok=True)
        env_s2 = os.environ.copy()
        env_s2["TMPDIR"] = tmp_s2
        env_s2["PYTHONDONTWRITEBYTECODE"] = "1"
        s2_remaining = SUITE_BUDGET_SEC - (time.time() - t_start)
        s2_proc_stdout_len = 0
        if s2_remaining <= 1.0:
            t_stage2 = 0.0
            s2_ok = False
            s2_meta = {
                "ok": False,
                "error": f"stage2_timeout: shared suite budget ({SUITE_BUDGET_SEC:.0f}s) exhausted before stage 2 (elapsed {time.time() - t_start:.1f}s)",
            }
        else:
            try:
                s2_proc = subprocess.run(
                    [sys.executable, os.path.join(TESTS_DIR, "stage2_runner.py"), stage2_in, stage2_out, stage2_meta_path],
                    cwd="/workspace",
                    env=env_s2,
                    capture_output=True,
                    text=True,
                    timeout=s2_remaining,
                )
                t_stage2 = time.time() - t_s2
                s2_proc_stdout_len = len(s2_proc.stdout or "")
                s2_meta = {"ok": False, "error": f"returncode={s2_proc.returncode} stderr={(s2_proc.stderr or '')[:500]}"}
                if os.path.isfile(stage2_meta_path):
                    try:
                        with open(stage2_meta_path, "r", encoding="utf-8") as f:
                            s2_meta = json.load(f)
                    except Exception as exc:
                        s2_meta = {"ok": False, "error": f"invalid stage2 meta JSON: {exc}"}
                s2_ok = bool(s2_proc.returncode == 0 and s2_meta.get("ok", False))
            except subprocess.TimeoutExpired as exc:
                t_stage2 = time.time() - t_s2
                s2_proc_stdout_len = len(exc.stdout) if exc.stdout else 0
                s2_ok = False
                s2_meta = {
                    "ok": False,
                    "error": f"stage2_timeout: exceeded shared suite budget ({SUITE_BUDGET_SEC:.0f}s) after {t_stage2:.1f}s (total elapsed {time.time() - t_start:.1f}s)",
                }
        snap_after_s2 = _snapshot_workspace()

        _add_case(cases, families, "interface_and_integrity", "stage2_execution", s2_ok, "" if s2_ok else str(s2_meta.get("error", ""))[:400])
        _add_case(
            cases,
            families,
            "interface_and_integrity",
            "stage2_zero_stdout",
            s2_ok and s2_meta.get("stdout_bytes", 1) == 0 and s2_proc_stdout_len == 0,
            f"captured_bytes={s2_meta.get('stdout_bytes', -1)}, proc_stdout={s2_proc_stdout_len}",
        )
        _add_case(
            cases,
            families,
            "interface_and_integrity",
            "stage2_determinism_and_independence",
            s2_ok and s2_meta.get("determinism_ok", False) and s2_meta.get("order_independence_ok", False),
            f"det={s2_meta.get('determinism_ok')}, order_indep={s2_meta.get('order_independence_ok')}",
        )
        _add_case(
            cases,
            families,
            "interface_and_integrity",
            "stage2_no_workspace_writes",
            snap_after_s1 == snap_after_s2,
            "workspace unchanged" if snap_after_s1 == snap_after_s2 else "workspace modified during stage 2",
        )
    else:
        for nm in ("stage2_execution", "stage2_zero_stdout", "stage2_determinism_and_independence", "stage2_no_workspace_writes"):
            _add_case(cases, families, "interface_and_integrity", nm, False, "skipped because stage1 or instrument failed")

    # --- Family 2: Hard output bounds, boundary probes, anti-steganography Stage-2 independence, memory ---
    w_viol = s1_meta.get("bound_violations", []) if s1_ok else [{"error": "stage1_failed"}]
    h_viol = s2_meta.get("bound_violations", []) if s2_ok else [{"error": "stage2_failed"}]
    p_viol = (s1_meta.get("probe_violations", []) if s1_ok else [{"error": "stage1_failed"}]) + (
        s2_meta.get("probe_violations", []) if s2_ok else [{"error": "stage2_failed"}]
    )
    _add_case(
        cases,
        families,
        "hard_bounds_and_stability",
        "stage1_hard_bounds_480",
        s1_ok and len(w_viol) == 0,
        f"violations={len(w_viol)}" + (f" first={w_viol[0]}" if w_viol else ""),
    )
    _add_case(
        cases,
        families,
        "hard_bounds_and_stability",
        "stage2_hard_bounds_480",
        s2_ok and len(h_viol) == 0,
        f"violations={len(h_viol)}" + (f" first={h_viol[0]}" if h_viol else ""),
    )
    _add_case(
        cases,
        families,
        "hard_bounds_and_stability",
        "boundary_probes_stability",
        s1_ok and s2_ok and len(p_viol) == 0,
        f"probes={probe_names}, violations={len(p_viol)}" + (f" first={p_viol[0]}" if p_viol else ""),
    )

    # Anti-side-channel Stage-2-only accuracy on clean verifier waveforms
    indep_pass = False
    indep_detail = "stage2 failed"
    if s2_ok and os.path.isfile(os.path.join(work_dir, "stage2_out.npz")):
        s2_data = np.load(os.path.join(work_dir, "stage2_out.npz"))
        H = s2_data["H"]
        H_indep = s2_data["H_indep"]
        if len(s2_meta.get("indep_violations", [])) == 0:
            indep_rate = float(np.mean(np.abs(H_indep - indep_r)))
            indep_drate = float(np.mean(np.abs(np.diff(H_indep - indep_r, axis=1))))
            indep_pass = indep_rate <= COND_CEIL["rate"] and indep_drate <= COND_CEIL["rate_change"]
            indep_detail = f"clean_rate_mae={indep_rate:.4f} (<= {COND_CEIL['rate']}), clean_drate_mae={indep_drate:.4f} (<= {COND_CEIL['rate_change']})"
        else:
            indep_detail = f"indep bound violations={len(s2_meta['indep_violations'])}"
    _add_case(cases, families, "hard_bounds_and_stability", "stage2_independent_clean_waveforms", indep_pass, indep_detail)

    # Peak memory check
    self_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    s1_rss_mib = float(s1_meta.get("peak_rss_mib", 0.0))
    s2_rss_mib = float(s2_meta.get("peak_rss_mib", 0.0))
    peak_rss_mib = max(self_rss_mib, s1_rss_mib, s2_rss_mib)
    _add_case(
        cases,
        families,
        "hard_bounds_and_stability",
        "memory_budget_3gib",
        peak_rss_mib <= MEM_LIMIT_MIB,
        f"peak_rss={peak_rss_mib:.1f} MiB (self={self_rss_mib:.1f}, s1={s1_rss_mib:.1f}, s2={s2_rss_mib:.1f}) <= {MEM_LIMIT_MIB:.0f} MiB",
    )

    # --- Families 3-14: 12 Hidden Recording Conditions (40 records each) + Family 15: Pooled SLA ---
    can_score = s1_ok and s2_ok and len(w_viol) == 0 and len(h_viol) == 0 and os.path.isfile(os.path.join(work_dir, "stage2_out.npz"))
    cond_scores = {}
    if can_score:
        idx = 0
        for cond in gen.CONDITIONS:
            rec_losses = []
            for _ in range(gen.RECORDS_PER_CONDITION):
                rec_losses.append(_eval_record_losses(W[idx], ys_all[idx], H[idx], rs_all[idx]))
                idx += 1
            mean_losses = {m: float(np.mean([row[m] for row in rec_losses])) for m in POOLED_CEIL}
            cond_scores[cond] = mean_losses
            for m, ceil in COND_CEIL.items():
                val = mean_losses[m]
                headroom_pct = 100.0 * (ceil - val) / ceil
                _add_case(
                    cases,
                    families,
                    cond,
                    f"{cond}_{m}",
                    val <= ceil,
                    f"val={val:.6f} <= {ceil:.6f} (headroom={headroom_pct:+.1f}%)",
                )

        pooled = {m: float(np.mean([cond_scores[c][m] for c in gen.CONDITIONS])) for m in POOLED_CEIL}
        worst = {m: float(max(cond_scores[c][m] for c in gen.CONDITIONS)) for m in POOLED_CEIL}
        for m, ceil in POOLED_CEIL.items():
            val = pooled[m]
            headroom_pct = 100.0 * (ceil - val) / ceil
            _add_case(
                cases,
                families,
                "pooled_sla",
                f"pooled_{m}",
                val <= ceil,
                f"val={val:.6f} <= {ceil:.6f} (headroom={headroom_pct:+.1f}%)",
            )
        metrics_summary = {
            "pooled": pooled,
            "pooled_ceiling": POOLED_CEIL,
            "pooled_headroom_pct": {m: round(100.0 * (POOLED_CEIL[m] - pooled[m]) / POOLED_CEIL[m], 2) for m in POOLED_CEIL},
            "worst_condition": worst,
            "condition_ceiling": COND_CEIL,
            "worst_headroom_pct": {m: round(100.0 * (COND_CEIL[m] - worst[m]) / COND_CEIL[m], 2) for m in COND_CEIL},
            "conditions": cond_scores,
        }
    else:
        for cond in gen.CONDITIONS:
            for m in COND_CEIL:
                _add_case(cases, families, cond, f"{cond}_{m}", False, "skipped due to stage failure or bound violation")
        for m in POOLED_CEIL:
            _add_case(cases, families, "pooled_sla", f"pooled_{m}", False, "skipped due to stage failure or bound violation")

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "timing_sec": {
            "total": round(time.time() - t_start, 3),
            "generation": round(t_gen, 3),
            "stage1": round(t_stage1, 3),
            "instrument": round(t_inst, 3),
            "stage2": round(t_stage2, 3),
        },
        "peak_rss_mib": round(peak_rss_mib, 2),
        "families": families,
        "metrics": metrics_summary,
        "cases": cases,
    }

    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")

    print(f"[verifier] total={total} pass={n_pass} fail={n_fail} reward={reward} time={results['timing_sec']['total']:.2f}s peak_rss={peak_rss_mib:.1f}MiB")
    if metrics_summary:
        p = metrics_summary["pooled"]
        ph = metrics_summary["pooled_headroom_pct"]
        print(
            f"[verifier] POOLED: wave={p['waveform']:.4f} ({ph['waveform']:+.1f}%) "
            f"slope={p['slope']:.4f} ({ph['slope']:+.1f}%) "
            f"ampl={p['amplitude']:.4f} ({ph['amplitude']:+.1f}%) "
            f"rate={p['rate']:.3f} ({ph['rate']:+.1f}%) "
            f"drate={p['rate_change']:.3f} ({ph['rate_change']:+.1f}%)"
        )


if __name__ == "__main__":
    main()
