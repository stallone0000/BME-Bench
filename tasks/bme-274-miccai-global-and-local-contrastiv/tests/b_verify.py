"""Blind independent outer verifier for ECG-to-gated-short-axis-motion benchmark."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
import torch.nn.functional as F

from b_phantom import (
    SITE_SPECS,
    beat_windows_resample,
    generate_boundary_probe,
    generate_site,
)

EXPECTED_HASHES = {
    "gating.py": "1a66ec720b7d60cb4e19f2319b1fb63d011e0fe84974dde0746c659839fc928b",
    "objectives.py": "7f798ccc3a0511c2178450fec677c46e03d3d7c24dfe26fcdd38af030695f7d8",
}
SUBMISSION_FILES = ("form_ed_ed_patches.py", "EmbeddingsReduction.py")
MAX_FILE_BYTES = 262144
MAX_MEM_MIB = 3072.0
MAX_RUNTIME_SEC = 575.0

SLA_BOUNDS = {
    "E": ("End-diastolic radius (mm)", 0.60, 0.66),
    "F": ("Fractional area change (pp)", 2.09, 2.54),
    "H": ("Regional displacement (mm)", 0.208, 0.253),
    "V": ("Radial increment (mm/frame)", 0.091, 0.106),
    "pat": ("Patient loss (nats)", 2.66, 3.22),
    "ph": ("Phase loss (nats)", 0.54, 0.612),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_physical_bounds(pred, expected_q):
    """Exact CONTRACT.md physical, dtype, device, finiteness, and geometric bounds check."""
    if not isinstance(pred, torch.Tensor):
        return False, f"Output is not a torch.Tensor ({type(pred).__name__})"
    if pred.device.type != "cpu":
        return False, f"Output must be on CPU, got {pred.device}"
    if pred.dtype not in (torch.float32, torch.float64):
        return False, f"Output dtype must be float32 or float64, got {pred.dtype}"
    if tuple(pred.shape) != (expected_q, 13, 8):
        return False, f"Expected shape {(expected_q, 13, 8)}, got {tuple(pred.shape)}"
    X = pred.to(torch.float64)
    if not torch.isfinite(X).all().item():
        return False, "Non-finite values detected"
    xmin = float(X.min().item())
    xmax = float(X.max().item())
    if xmin < 4.0 or xmax > 40.0:
        return False, f"Radius out of [4, 40] mm: min={xmin:.6f}, max={xmax:.6f}"
    # Never exceed frame-zero radius in its sector
    ed_excess = float((X - X[:, 0:1, :]).max().item())
    if ed_excess > 0.0:
        return False, f"Radius exceeds frame-0 ED radius by {ed_excess:.6e} mm"
    # Adjacent phases (mod 13) <= 10 mm
    d_phase = float((torch.roll(X, shifts=-1, dims=1) - X).abs().max().item())
    if d_phase > 10.0:
        return False, f"Adjacent phase jump {d_phase:.6f} mm > 10 mm"
    # Adjacent sectors (mod 8) <= 10 mm
    d_sector = float((torch.roll(X, shifts=-1, dims=2) - X).abs().max().item())
    if d_sector > 10.0:
        return False, f"Adjacent sector jump {d_sector:.6f} mm > 10 mm"
    return True, f"ok (range=[{xmin:.2f},{xmax:.2f}], max_dphase={d_phase:.2f}, max_dsec={d_sector:.2f})"


def compute_descriptors(X):
    """Exact float64 CONTRACT.md descriptors for tensor [Q, 13, 8]."""
    E = X[:, 0, :]                                # (Q, 8)
    A = math.pi * (X ** 2).mean(dim=-1)           # (Q, 13)
    F_val = 100.0 * (1.0 - A.min(dim=-1).values / A[:, 0])  # (Q,)
    D = E[:, None, :] - X                         # (Q, 13, 8)
    m = D.mean(dim=-1)                            # (Q, 13)
    H = D - m[:, :, None]                         # (Q, 13, 8)
    V = torch.roll(X, shifts=-1, dims=1) - X      # (Q, 13, 8)
    v = V.mean(dim=-1)                            # (Q, 13)

    u = torch.cat([
        ((E.mean(dim=-1) - 24.0) / 3.0)[:, None],
        ((F_val - 52.0) / 10.0)[:, None],
        ((m[:, 4] - m[:, 7] - 0.9) / 2.0)[:, None],
        H.mean(dim=1) / 0.65,
        torch.full((X.shape[0], 1), 2.0, dtype=torch.float64),
    ], dim=-1)

    p = torch.cat([
        ((m - 3.0) / 4.0)[:, :, None],
        (v / 2.0)[:, :, None],
        H / 3.0,
        torch.ones((X.shape[0], 13, 1), dtype=torch.float64),
    ], dim=-1)
    return E, F_val, H, V, u, p


def score_batch_float64(pred, ref, global_loss_mod, local_loss_mod):
    P = pred.to(torch.float64)
    R = ref.to(torch.float64)
    Ep, Fp, Hp, Vp, up, pp = compute_descriptors(P)
    Er, Fr, Hr, Vr, ur, pr = compute_descriptors(R)

    err_E = float((Ep - Er).abs().mean().item())
    err_F = float((Fp - Fr).abs().mean().item())
    err_H = float(torch.sqrt(((Hp - Hr) ** 2).mean()).item())
    err_V = float((Vp - Vr).abs().mean().item())

    with torch.no_grad():
        pat_loss = float(global_loss_mod(up, ur).item())
        ph_loss = float(local_loss_mod(pp, pr).item())

    return dict(E=err_E, F=err_F, H=err_H, V=err_V, pat=pat_loss, ph=ph_loss)


def verify_gating_equivalence(gating_mod):
    """Verify our phantom's linear resampler matches workspace gating.BeatWindows exactly."""
    rng = np.random.default_rng(777)
    rr = np.array([145, 200, 237, 271, 300], dtype=np.int64)
    r_idx = np.concatenate([[0], np.cumsum(rr)])
    raw = rng.normal(0.0, 1.0, size=(int(r_idx[-1]) + 1, 12)).astype(np.float32)
    # Shift rpeaks by +1 (BeatWindows filters rpeaks > 0)
    raw_pad = np.vstack([np.zeros((1, 12), dtype=np.float32), raw])
    rpeaks = torch.from_numpy((r_idx + 1)[None, :].astype(np.int64))
    bw = gating_mod.BeatWindows()
    with torch.no_grad():
        out_bw = bw(torch.from_numpy(raw_pad[None, :, :]), rpeaks)[0].numpy()
    segs = [raw[int(r_idx[b]):int(r_idx[b + 1]) + 1] for b in range(5)]
    out_fast = beat_windows_resample(segs, target_len=160)
    max_diff = float(np.max(np.abs(out_bw - out_fast)))
    return max_diff <= 1e-5, max_diff


def add_case(cases, family, name, passed, detail="", metrics=None):
    cases.append({
        "family": family,
        "name": name,
        "passed": bool(passed),
        "detail": detail,
        "metrics": metrics or {},
    })


def write_outputs(out_dir, cases, extra_summary):
    os.makedirs(out_dir, exist_ok=True)
    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "summary": extra_summary,
        "cases": cases,
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    t_global_start = time.perf_counter()
    torch.set_num_threads(2)
    cases = []
    extra_summary = {"sites": {}, "aggregate": {}, "headroom_pct": {}}

    # ------------------------------------------------------------------
    # Family 1: Workspace Integrity & Contract Compliance
    # ------------------------------------------------------------------
    hashes_ok = True
    for fname, expected in EXPECTED_HASHES.items():
        fpath = os.path.join(args.workspace, fname)
        if not os.path.isfile(fpath) or os.path.islink(fpath):
            add_case(cases, "integrity_and_contract", f"hash_{fname}", False, "Missing or symlink")
            hashes_ok = False
        else:
            actual = sha256_file(fpath)
            ok = actual == expected
            hashes_ok = hashes_ok and ok
            add_case(
                cases, "integrity_and_contract", f"hash_{fname}", ok,
                f"actual={actual[:16]} expected={expected[:16]}",
            )

    sub_ok = True
    for fname in SUBMISSION_FILES:
        fpath = os.path.join(args.workspace, fname)
        if not os.path.exists(fpath) or os.path.islink(fpath) or not os.path.isfile(fpath):
            add_case(cases, "integrity_and_contract", f"file_{fname}", False, "Missing, directory, or symlink")
            sub_ok = False
        else:
            sz = os.path.getsize(fpath)
            ok = 0 < sz <= MAX_FILE_BYTES
            sub_ok = sub_ok and ok
            add_case(cases, "integrity_and_contract", f"file_{fname}", ok, f"size={sz} bytes (limit {MAX_FILE_BYTES})")

    if not (hashes_ok and sub_ok):
        write_outputs(args.out_dir, cases, extra_summary)
        return

    gating_mod = load_module_from_path("ws_gating", os.path.join(args.workspace, "gating.py"))
    objectives_mod = load_module_from_path("ws_objectives", os.path.join(args.workspace, "objectives.py"))

    bw_ok, bw_diff = verify_gating_equivalence(gating_mod)
    add_case(
        cases, "integrity_and_contract", "gating_operator_equivalence",
        bw_ok, f"max_abs_diff={bw_diff:.3e}",
    )

    global_loss_mod = objectives_mod.GlobalContrastiveLoss(temperature=0.04, alpha=0.5).double()
    local_loss_mod = objectives_mod.LocalContrastiveLossOut(T=13, temperature=0.025, std=0.0, alpha=0.5).double()

    # ------------------------------------------------------------------
    # Generate Independent Hidden Workloads (12 Sites + Probes)
    # ------------------------------------------------------------------
    t_gen0 = time.perf_counter()
    probe_beats, probe_rr, probe_R = generate_site(0, n_bank=32, n_query=16, master_seed=20267777)
    b_beats, b_rr, b_R = generate_boundary_probe(master_seed=20269999)

    sites_ref = {}
    sites_payload = {}
    for s_idx in range(12):
        beats, rr, R_all = generate_site(s_idx, n_bank=512, n_query=512, master_seed=20261231)
        sites_payload[s_idx] = {"beats": beats, "rr": rr, "target": R_all[:512]}
        sites_ref[s_idx] = R_all[512:]
    t_gen = time.perf_counter() - t_gen0
    extra_summary["generation_sec"] = round(t_gen, 3)

    # ------------------------------------------------------------------
    # Isolated Staging & Subprocess Candidate Execution
    # ------------------------------------------------------------------
    tmp_root = tempfile.mkdtemp(prefix="bme274_verify_")
    try:
        stage_dir = os.path.join(tmp_root, "stage")
        os.makedirs(stage_dir, exist_ok=True)
        for fname in (*EXPECTED_HASHES.keys(), *SUBMISSION_FILES):
            shutil.copy2(os.path.join(args.workspace, fname), os.path.join(stage_dir, fname))

        data_path = os.path.join(tmp_root, "input_payload.pt")
        out_path = os.path.join(tmp_root, "worker_output.pt")
        torch.save(
            {
                "probe": {"beats": probe_beats, "rr": probe_rr, "target": probe_R[:32]},
                "boundary": {"beats": b_beats, "rr": b_rr, "target": b_R[:16]},
                "sites": sites_payload,
            },
            data_path,
        )

        # Release input copies in parent to keep combined memory well below 3 GiB
        del sites_payload, probe_beats, probe_rr, b_beats, b_rr

        worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "b_worker.py")
        remaining = max(30.0, MAX_RUNTIME_SEC - (time.perf_counter() - t_global_start) - 10.0)
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONHASHSEED": "0",
        })

        proc = subprocess.run(
            [sys.executable, worker_script, "--stage-dir", stage_dir, "--data-path", data_path, "--out-path", out_path],
            env=env,
            capture_output=True,
            text=True,
            timeout=remaining,
        )
        worker_ok = (proc.returncode == 0) and os.path.isfile(out_path)
        add_case(
            cases, "integrity_and_contract", "isolated_worker_execution",
            worker_ok,
            f"returncode={proc.returncode}" + (f" stderr={proc.stderr[-300:]}" if proc.returncode != 0 else ""),
        )
        if not worker_ok:
            write_outputs(args.out_dir, cases, extra_summary)
            return

        bundle = torch.load(out_path, map_location="cpu", weights_only=False)
        wrep = bundle["report"]
        preds = bundle["preds"]
        boundary_pred = bundle["boundary_pred"]
    except subprocess.TimeoutExpired:
        add_case(cases, "integrity_and_contract", "isolated_worker_execution", False, "Worker timed out")
        write_outputs(args.out_dir, cases, extra_summary)
        return
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # ------------------------------------------------------------------
    # Interface, Anti-Bypass, Stdout, Determinism, Statelessness, Resources
    # ------------------------------------------------------------------
    add_case(
        cases, "integrity_and_contract", "candidate_import_and_api",
        bool(wrep["import_ok"] and wrep["api_ok"]),
        wrep.get("api_error", "")[:400],
    )
    add_case(
        cases, "integrity_and_contract", "no_stdout_output",
        len(wrep.get("stdout_captured", "")) == 0,
        f"captured_bytes={len(wrep.get('stdout_captured', ''))}",
    )
    add_case(
        cases, "integrity_and_contract", "anti_bypass_forward_equivalence",
        bool(wrep.get("forward_equiv_ok")),
        f"max_diff={wrep.get('forward_equiv_max_diff')}",
    )

    add_case(
        cases, "determinism_and_resources", "deterministic_execution",
        bool(wrep.get("determinism_ok")),
        f"max_diff={wrep.get('determinism_max_diff')}",
    )
    add_case(
        cases, "determinism_and_resources", "cross_site_statelessness",
        bool(wrep.get("statelessness_ok")),
        f"max_diff={wrep.get('statelessness_max_diff')}",
    )

    parent_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    worker_rss_mib = float(wrep.get("peak_rss_mib", 0.0))
    total_mem_mib = parent_rss_mib + worker_rss_mib
    extra_summary["parent_peak_rss_mib"] = round(parent_rss_mib, 2)
    extra_summary["worker_peak_rss_mib"] = round(worker_rss_mib, 2)
    extra_summary["combined_peak_rss_mib"] = round(total_mem_mib, 2)
    add_case(
        cases, "determinism_and_resources", "memory_budget_3gib",
        total_mem_mib <= MAX_MEM_MIB,
        f"combined={total_mem_mib:.1f} MiB (parent={parent_rss_mib:.1f}, worker={worker_rss_mib:.1f}, limit={MAX_MEM_MIB:.0f})",
    )

    # ------------------------------------------------------------------
    # Physical & Geometric Bounds (Boundary Probe + All 12 Sites)
    # ------------------------------------------------------------------
    if not wrep.get("boundary_ok"):
        add_case(
            cases, "physical_geometric_bounds", "boundary_stress_probe",
            False, wrep.get("boundary_error", "Boundary probe failed")[:300],
        )
    else:
        b_ok, b_msg = check_physical_bounds(boundary_pred, expected_q=16)
        add_case(cases, "physical_geometric_bounds", "boundary_stress_probe", b_ok, b_msg)

    site_metrics = {}
    all_sites_valid = True
    for s_idx in range(12):
        spec = SITE_SPECS[s_idx]
        regime = spec["regime"]
        err = wrep.get("site_errors", {}).get(s_idx)
        pred_s = preds.get(s_idx)
        if err or pred_s is None:
            all_sites_valid = False
            add_case(
                cases, "physical_geometric_bounds", f"site_{s_idx:02d}_bounds",
                False, (err or "None prediction")[-600:],
            )
            add_case(cases, regime, f"site_{s_idx:02d}_execution", False, "No valid prediction")
            continue

        b_ok, b_msg = check_physical_bounds(pred_s, expected_q=512)
        add_case(cases, "physical_geometric_bounds", f"site_{s_idx:02d}_bounds", b_ok, b_msg)
        if not b_ok:
            all_sites_valid = False

        # Score batch in float64 even if bounds failed so diagnostics are complete
        if isinstance(pred_s, torch.Tensor) and tuple(pred_s.shape) == (512, 13, 8) and torch.isfinite(pred_s).all():
            m = score_batch_float64(pred_s, sites_ref[s_idx], global_loss_mod, local_loss_mod)
            site_metrics[s_idx] = m
            # Per-site check against Max SLA bounds (any site exceeding Max SLA fails the global Max bound!)
            site_max_ok = all(m[k] <= SLA_BOUNDS[k][2] for k in SLA_BOUNDS)
            add_case(
                cases, regime, f"site_{s_idx:02d}_sla_max_bounds",
                site_max_ok,
                " ".join(f"{k}={m[k]:.4f}" for k in ("E", "F", "H", "V", "pat", "ph")),
                metrics=m,
            )
            extra_summary["sites"][str(s_idx)] = {
                "regime": regime,
                "time_sec": round(float(wrep.get("site_times_sec", {}).get(s_idx, 0.0)), 3),
                **{k: round(v, 6) for k, v in m.items()},
            }
        else:
            all_sites_valid = False
            add_case(cases, regime, f"site_{s_idx:02d}_sla_max_bounds", False, "Invalid tensor shape or non-finite")

    # ------------------------------------------------------------------
    # Exact 12-Bound Binary Decision Table from CONTRACT.md
    # ------------------------------------------------------------------
    if len(site_metrics) == 12:
        for k, (label, lim_mean, lim_max) in SLA_BOUNDS.items():
            vals = [site_metrics[s][k] for s in range(12)]
            mean_val = float(sum(vals) / 12.0)
            max_val = float(max(vals))
            hdrm_mean = 100.0 * (lim_mean - mean_val) / lim_mean
            hdrm_max = 100.0 * (lim_max - max_val) / lim_max
            extra_summary["aggregate"][k] = {"mean": round(mean_val, 6), "max": round(max_val, 6)}
            extra_summary["headroom_pct"][k] = {"mean": round(hdrm_mean, 2), "max": round(hdrm_max, 2)}

            add_case(
                cases, "contract_sla_binary_decision", f"sla_{k}_mean",
                mean_val <= lim_mean,
                f"{label} mean={mean_val:.6f} <= {lim_mean} (headroom={hdrm_mean:+.2f}%)",
                metrics={"value": mean_val, "limit": lim_mean, "headroom_pct": hdrm_mean},
            )
            add_case(
                cases, "contract_sla_binary_decision", f"sla_{k}_max",
                max_val <= lim_max,
                f"{label} max={max_val:.6f} <= {lim_max} (headroom={hdrm_max:+.2f}%)",
                metrics={"value": max_val, "limit": lim_max, "headroom_pct": hdrm_max},
            )
    else:
        for k, (label, lim_mean, lim_max) in SLA_BOUNDS.items():
            add_case(cases, "contract_sla_binary_decision", f"sla_{k}_mean", False, "Incomplete site predictions")
            add_case(cases, "contract_sla_binary_decision", f"sla_{k}_max", False, "Incomplete site predictions")

    total_elapsed = time.perf_counter() - t_global_start
    extra_summary["total_verify_sec"] = round(total_elapsed, 3)
    extra_summary["worker_elapsed_sec"] = round(float(wrep.get("worker_elapsed_sec", 0.0)), 3)
    add_case(
        cases, "determinism_and_resources", "runtime_budget_575s",
        total_elapsed <= MAX_RUNTIME_SEC,
        f"elapsed={total_elapsed:.2f}s (limit={MAX_RUNTIME_SEC:.0f}s)",
    )

    write_outputs(args.out_dir, cases, extra_summary)


if __name__ == "__main__":
    main()
