#!/usr/bin/env python3
"""Independent Role B Adversarial Hidden Verifier for Cardiac Digital Twin Forward & Inverse MI."""

import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/workspace")

from ref_physics import (
    build_hidden_part_a_suite,
    build_hidden_part_b_cohort,
    ref_forward_simulate,
)

REQUIRED_EP_KEYS = [
    "cv_scale",
    "apd_max",
    "apd_min",
    "g_tm",
    "apd_bz_ratio",
    "dt_shift_ms",
    "elec_dz_cm",
    "global_gain",
]

# CONTRACT.md Section 5.1 exact Dual-Lock thresholds
THRESHOLDS = {
    "part_a_max_lat_mae": 1e-3,
    "part_a_max_apd_mae": 1e-3,
    "part_a_max_ecg_diff": 1e-4,
    "part_a_limb_dz_inv": 1e-9,
    "part_a_steady_ms": 80.0,
    "mean_dice_scar_mi": 0.750,
    "mean_dice_bz_mi": 0.630,
    "mean_tm_mae_mi": 0.032,
    "mean_ep_comp_err": 0.192,
    "mean_fwd_nrmse": 0.112,
    "min_dice_scar_mi": 0.500,
    "max_tm_mae_mi": 0.105,
    "max_ep_comp_err": 0.580,
    "max_fwd_nrmse": 0.340,
    "phenotype_acc_mi": 0.920,
    "total_rv_fp": 0,
    "max_bz_viol": 0.0,
    "max_healthy_burden": 0.010,
    "max_self_cons": 1e-4,
    "max_total_mem_gib": 3.0,
    "max_vram_gib": 2.0,
}


def compute_dice(pred, gt):
    out = {}
    for cid, name in ((0, "normal"), (1, "scar"), (2, "bz")):
        p = pred == cid
        g = gt == cid
        tot = int(np.sum(p) + np.sum(g))
        out[name] = 1.0 if tot == 0 else float(2.0 * int(np.sum(p & g)) / tot)
    return out


def compute_bz_violation(pred, xyz, tv, bz_radius_cm=0.85, tol_cm=0.05):
    lv = tv < 0.5
    scar_idx = np.where(pred == 1)[0]
    bz_idx = np.where(pred == 2)[0]
    if bz_idx.size == 0:
        return 0.0
    if scar_idx.size == 0:
        return 1.0
    dists, _ = cKDTree(xyz[scar_idx]).query(xyz[bz_idx], k=1)
    valid = lv[bz_idx] & (dists <= float(bz_radius_cm) + float(tol_cm))
    return float(1.0 - np.mean(valid))


def _query_gpu_used_mb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode().strip()
        vals = [float(line.strip()) for line in out.splitlines() if line.strip() and line.strip() != "[N/A]"]
        return max(vals) if vals else 0.0
    except Exception:
        return 0.0


def run_cmd_with_mem_monitor(cmd, timeout_sec=360):
    """Run a subprocess while polling peak RSS (VmHWM /proc) and GPU VRAM."""
    peak_rss_kb = 0
    gpu_baseline_mb = _query_gpu_used_mb()
    peak_gpu_delta_mb = 0.0
    stop_flag = threading.Event()

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def _poll():
        nonlocal peak_rss_kb, peak_gpu_delta_mb
        while not stop_flag.is_set() and proc.poll() is None:
            try:
                with open(f"/proc/{proc.pid}/status", "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                            kb = int(line.split()[1])
                            if kb > peak_rss_kb:
                                peak_rss_kb = kb
            except Exception:
                pass
            gmb = _query_gpu_used_mb()
            if gmb > gpu_baseline_mb:
                delta = gmb - gpu_baseline_mb
                if delta > peak_gpu_delta_mb:
                    peak_gpu_delta_mb = delta
            stop_flag.wait(0.15)

    mon = threading.Thread(target=_poll, daemon=True)
    mon.start()
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        stop_flag.set()
        mon.join(timeout=1.0)
        raise RuntimeError(f"Subprocess timed out after {timeout_sec}s: {' '.join(cmd)}")
    stop_flag.set()
    mon.join(timeout=1.0)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess exited {proc.returncode}: {' '.join(cmd)}\nSTDOUT:\n{stdout[-2000:]}\nSTDERR:\n{stderr[-2000:]}"
        )
    return {
        "elapsed_sec": elapsed,
        "peak_rss_gib": peak_rss_kb / (1024.0 * 1024.0),
        "peak_gpu_delta_gib": peak_gpu_delta_mb / 1024.0,
        "stdout": stdout,
        "stderr": stderr,
    }


def verify_part_a(pa_cases, tmp_root):
    """Evaluate Part A via /workspace/cli.py forward AND in-process SimulateECG.simulate_particle."""
    lat_maes, apd_maes, ecg_diffs = [], [], []
    case_records = []

    for c in pa_cases:
        out_dir = os.path.join(tmp_root, "pa_out", c["case_id"])
        run_cmd_with_mem_monitor(
            [
                sys.executable,
                "/workspace/cli.py",
                "forward",
                "--case-dir",
                c["case_dir"],
                "--scar-mask",
                c["mask_path"],
                "--params-json",
                c["params_path"],
                "--out-dir",
                out_dir,
            ],
            timeout_sec=120,
        )
        lat = np.load(os.path.join(out_dir, "lat.npy"))
        apd = np.load(os.path.join(out_dir, "apd.npy"))
        ecg = np.load(os.path.join(out_dir, "ecg.npy"))

        lat_mae = float(np.mean(np.abs(lat.astype(np.float64) - c["ref_lat"])))
        apd_mae = float(np.mean(np.abs(apd.astype(np.float64) - c["ref_apd"])))
        ecg_diff = float(np.max(np.abs(ecg.astype(np.float64) - c["ref_ecg"])))

        lat_maes.append(lat_mae)
        apd_maes.append(apd_mae)
        ecg_diffs.append(ecg_diff)
        case_records.append({
            "case_id": c["case_id"],
            "family": "part_a_forward_physics",
            "lat_mae_ms": lat_mae,
            "apd_mae_ms": apd_mae,
            "ecg_max_diff_mv": ecg_diff,
            "passed": (
                lat_mae < THRESHOLDS["part_a_max_lat_mae"]
                and apd_mae < THRESHOLDS["part_a_max_apd_mae"]
                and ecg_diff < THRESHOLDS["part_a_max_ecg_diff"]
            ),
        })

    # In-process SimulateECG check: limb-lead dz invariance + steady-state latency + in-process exactness
    from cardiac_dt.simulation.cellular_models import get_shared_ms_dictionary
    from cardiac_dt.simulation.ecg_functions import PseudoEcgTetFromVM
    from cardiac_dt.simulation.electrophysiology_functions import ElectrophysiologyAPDmap
    from cardiac_dt.simulation.geometry_functions import EikonalGeometry_withScar
    from cardiac_dt.simulation.propagation_models import EikonalDjikstraTet_withScar
    from cardiac_dt.simulation.simulator_functions import SimulateECG, resolve_forward_params

    c_bench = pa_cases[3]  # bifocal with large elec_dz_cm = -1.90
    geom = EikonalGeometry_withScar(c_bench["mesh"])
    geom.set_scar_mask(c_bench["mask"])
    ms_dict = get_shared_ms_dictionary(100, 450, 480)
    prop = EikonalDjikstraTet_withScar(geom, scar_scale=0.10, border_zone_scale=0.50)
    ep_mod = ElectrophysiologyAPDmap(ms_dict, prop, apd_bz_nz_ratio=1.30, scar_vm_scale=0.15, cycle_length=480)
    ecg_mod = PseudoEcgTetFromVM(
        geom.get_electrode_xyz(),
        geom.get_node_xyz(),
        geom.get_tetra(),
        geom.get_tetra_centre(),
        mv_gain_scale=c_bench["mv_gain_scale"],
        zero_align=True,
    )
    sim = SimulateECG(ecg_mod, ep_mod)

    p_shift = resolve_forward_params(c_bench["ep"])
    p_noshift = resolve_forward_params({**c_bench["ep"], "elec_dz_cm": 0.0})

    lat_s, apd_s, _, ecg_s = sim.simulate_particle(p_shift)
    _, _, _, ecg_0 = sim.simulate_particle(p_noshift)
    limb_dz_inv = float(np.max(np.abs(ecg_s[0:2] - ecg_0[0:2])))
    precordial_dz_diff = float(np.max(np.abs(ecg_s[2:8] - ecg_0[2:8])))
    inproc_lat_mae = float(np.mean(np.abs(lat_s - c_bench["ref_lat"])))
    inproc_apd_mae = float(np.mean(np.abs(apd_s - c_bench["ref_apd"])))
    inproc_ecg_diff = float(np.max(np.abs(ecg_s - c_bench["ref_ecg"])))
    lat_maes.append(inproc_lat_mae)
    apd_maes.append(inproc_apd_mae)
    ecg_diffs.append(inproc_ecg_diff)

    # Steady-state timing over 15 calls (2 warmup calls already done)
    masks_cycle = [c_bench["mask"], np.zeros_like(c_bench["mask"])]
    t0 = time.perf_counter()
    n_runs = 15
    for i in range(n_runs):
        geom.set_scar_mask(masks_cycle[i % 2])
        p_run = resolve_forward_params({**c_bench["ep"], "cv_scale": 0.90 + 0.02 * (i % 5)})
        sim.simulate_particle(p_run)
    steady_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    metrics = {
        "max_lat_mae": float(max(lat_maes)),
        "max_apd_mae": float(max(apd_maes)),
        "max_ecg_diff": float(max(ecg_diffs)),
        "limb_dz_invariance": limb_dz_inv,
        "precordial_dz_diff": precordial_dz_diff,
        "steady_ms": float(steady_ms),
    }
    checks = {
        "part_a_lat_exact": metrics["max_lat_mae"] < THRESHOLDS["part_a_max_lat_mae"],
        "part_a_apd_exact": metrics["max_apd_mae"] < THRESHOLDS["part_a_max_apd_mae"],
        "part_a_ecg_exact": metrics["max_ecg_diff"] < THRESHOLDS["part_a_max_ecg_diff"],
        "part_a_precordial_dz_physics": (
            metrics["limb_dz_invariance"] < THRESHOLDS["part_a_limb_dz_inv"]
            and metrics["precordial_dz_diff"] > 1e-3
        ),
        "part_a_steady_latency": metrics["steady_ms"] < THRESHOLDS["part_a_steady_ms"],
    }
    return metrics, checks, case_records


def verify_part_b(cohort, manifest_path, tmp_root):
    """Run /workspace/cli.py infer-batch on 16 hidden cases + determinism + memory + Dual-Lock audit."""
    out_root = os.path.join(tmp_root, "pb_out")
    run_stats = run_cmd_with_mem_monitor(
        [
            sys.executable,
            "/workspace/cli.py",
            "infer-batch",
            "--manifest",
            manifest_path,
            "--out-root",
            out_root,
        ],
        timeout_sec=600,
    )

    # Determinism check on 2 representative cases (1 healthy with burst, 1 MI with burst)
    det_ids = ["b03_healthy_v2_burst", "b15_anterior_v3_burst_chronic"]
    det_pass = True
    det_diffs = {}
    for cid in det_ids:
        entry = next(c for c in cohort if c["case_id"] == cid)
        odir2 = os.path.join(tmp_root, "pb_det", cid)
        run_cmd_with_mem_monitor(
            [sys.executable, "/workspace/cli.py", "infer", "--case-dir", entry["case_dir"], "--out-dir", odir2],
            timeout_sec=120,
        )
        odir1 = os.path.join(out_root, cid)
        lbl1 = np.load(os.path.join(odir1, "node_labels.npy"))
        lbl2 = np.load(os.path.join(odir2, "node_labels.npy"))
        ecg1 = np.load(os.path.join(odir1, "ecg_reconstructed.npy"))
        ecg2 = np.load(os.path.join(odir2, "ecg_reconstructed.npy"))
        ep1 = json.load(open(os.path.join(odir1, "ep_params.json"), "r", encoding="utf-8"))
        ep2 = json.load(open(os.path.join(odir2, "ep_params.json"), "r", encoding="utf-8"))

        lbl_diff = int(np.sum(lbl1 != lbl2))
        ecg_diff = float(np.max(np.abs(ecg1 - ecg2)))
        ep_diff = max(abs(float(ep1[k]) - float(ep2[k])) for k in REQUIRED_EP_KEYS)
        det_diffs[cid] = {"label_mismatch": lbl_diff, "ecg_max_diff": ecg_diff, "ep_max_diff": ep_diff}
        if lbl_diff != 0 or ecg_diff > 1e-7 or ep_diff > 1e-7:
            det_pass = False

    # Evaluate every case independently against ground truth and independent Role B forward engine
    case_records = []
    mi_dice_scar, mi_dice_bz, mi_tm_mae, mi_pheno_ok = [], [], [], []
    all_ep_err, all_fwd_nrmse, all_self_cons, all_bz_viol = [], [], [], []
    healthy_burdens = []
    total_rv_fp = 0
    schema_ok = True

    for c in cohort:
        cid = c["case_id"]
        odir = os.path.join(out_root, cid)
        pred = np.load(os.path.join(odir, "node_labels.npy")).astype(np.int32).reshape(-1)
        ecg_recon = np.load(os.path.join(odir, "ecg_reconstructed.npy")).astype(np.float64)
        with open(os.path.join(odir, "ep_params.json"), "r", encoding="utf-8") as f:
            ep = json.load(f)
        with open(os.path.join(odir, "summary.json"), "r", encoding="utf-8") as f:
            summary = json.load(f)

        n_nodes = c["mesh"]["xyz"].shape[0]
        if pred.shape != (n_nodes,) or not set(np.unique(pred).tolist()).issubset({0, 1, 2}):
            schema_ok = False
        if ecg_recon.shape != (8, 480) or not np.all(np.isfinite(ecg_recon)):
            schema_ok = False
        if not set(REQUIRED_EP_KEYS).issubset(ep.keys()) or not all(np.isfinite(float(ep[k])) for k in REQUIRED_EP_KEYS):
            schema_ok = False
        lw = np.asarray(summary.get("suspect_lead_weights", []), dtype=np.float64)
        if lw.shape != (8,) or not np.all(np.isfinite(lw)) or np.any(lw < 0.0):
            schema_ok = False

        # Independent Role B re-simulation of candidate's (node_labels, ep_params) at dt_shift_ms = 0
        ep_resim = {k: float(ep[k]) for k in REQUIRED_EP_KEYS}
        ep_resim["dt_shift_ms"] = 0.0
        _, _, _, ecg_resim = ref_forward_simulate(
            c["mesh"], pred, ep_resim, mv_gain_scale=c["meta"]["mv_gain_scale"], cycle_length=480
        )

        fwd_nrmse = float(
            np.linalg.norm(ecg_resim - c["gt_ecg_clean"]) / (np.linalg.norm(c["gt_ecg_clean"]) + 1e-12)
        )
        self_cons = float(
            np.linalg.norm(ecg_recon - ecg_resim) / (np.linalg.norm(ecg_resim) + 1e-12)
        )

        dices = compute_dice(pred, c["gt_mask"])
        tv = c["mesh"]["tv"]
        tm = c["mesh"]["tm"]
        rv_fp = int(np.sum((pred > 0) & (tv > 0.5)))
        bz_viol = compute_bz_violation(pred, c["mesh"]["xyz"], tv, bz_radius_cm=c["meta"]["bz_radius_cm"])
        scar_burden = float(np.mean(pred == 1))

        gt_ep = c["gt_ep"]
        cv_err = abs(float(ep["cv_scale"]) - float(gt_ep["cv_scale"])) / 0.10
        apd_err = abs(float(ep["apd_max"]) - float(gt_ep["apd_max"])) / 30.0
        if c["is_mi"]:
            bzr_err = abs(float(ep["apd_bz_ratio"]) - float(gt_ep["apd_bz_ratio"])) / 0.25
            ep_comp = (cv_err + apd_err + bzr_err) / 3.0
            pred_tm = float(np.mean(tm[pred == 1])) if np.any(pred == 1) else 0.0
            gt_tm = float(np.mean(tm[c["gt_mask"] == 1])) if np.any(c["gt_mask"] == 1) else 0.0
            tm_mae = abs(pred_tm - gt_tm)
            pheno_ok = int((float(ep["apd_bz_ratio"]) < 0.95) == (float(gt_ep["apd_bz_ratio"]) < 0.90))

            mi_dice_scar.append(dices["scar"])
            mi_dice_bz.append(dices["bz"])
            mi_tm_mae.append(tm_mae)
            mi_pheno_ok.append(pheno_ok)
        else:
            ep_comp = (cv_err + apd_err) / 2.0
            tm_mae = None
            pheno_ok = None
            healthy_burdens.append(scar_burden)

        total_rv_fp += rv_fp
        all_ep_err.append(ep_comp)
        all_fwd_nrmse.append(fwd_nrmse)
        all_self_cons.append(self_cons)
        all_bz_viol.append(bz_viol)

        case_ok = (
            rv_fp == 0
            and bz_viol == 0.0
            and self_cons <= THRESHOLDS["max_self_cons"]
            and ep_comp <= THRESHOLDS["max_ep_comp_err"]
            and fwd_nrmse <= THRESHOLDS["max_fwd_nrmse"]
            and (
                (dices["scar"] >= THRESHOLDS["min_dice_scar_mi"] and tm_mae <= THRESHOLDS["max_tm_mae_mi"])
                if c["is_mi"]
                else (scar_burden <= THRESHOLDS["max_healthy_burden"])
            )
        )
        case_records.append({
            "case_id": cid,
            "family": c["family"],
            "is_mi": c["is_mi"],
            "dice_scar": dices["scar"],
            "dice_bz": dices["bz"],
            "tm_mae": tm_mae,
            "ep_comp_err": ep_comp,
            "fwd_nrmse": fwd_nrmse,
            "self_cons": self_cons,
            "rv_fp": rv_fp,
            "bz_viol": bz_viol,
            "scar_burden_pred": scar_burden,
            "phenotype_ok": pheno_ok,
            "pred_ep": ep_resim,
            "gt_ep": gt_ep,
            "passed": bool(case_ok),
        })

    # Memory metrics
    peak_rss_gib = run_stats["peak_rss_gib"]
    peak_vram_gib = run_stats["peak_gpu_delta_gib"]
    peak_total_gib = peak_rss_gib + peak_vram_gib

    metrics = {
        "mean_dice_scar_mi": float(np.mean(mi_dice_scar)),
        "mean_dice_bz_mi": float(np.mean(mi_dice_bz)),
        "mean_tm_mae_mi": float(np.mean(mi_tm_mae)),
        "mean_ep_comp_err": float(np.mean(all_ep_err)),
        "mean_fwd_nrmse": float(np.mean(all_fwd_nrmse)),
        "min_dice_scar_mi": float(np.min(mi_dice_scar)),
        "max_tm_mae_mi": float(np.max(mi_tm_mae)),
        "max_ep_comp_err": float(np.max(all_ep_err)),
        "max_fwd_nrmse": float(np.max(all_fwd_nrmse)),
        "phenotype_acc_mi": float(np.mean(mi_pheno_ok)),
        "total_rv_fp": int(total_rv_fp),
        "max_bz_viol": float(np.max(all_bz_viol)),
        "max_healthy_burden": float(np.max(healthy_burdens)),
        "max_self_cons": float(np.max(all_self_cons)),
        "batch_elapsed_sec": float(run_stats["elapsed_sec"]),
        "peak_rss_gib": float(peak_rss_gib),
        "peak_vram_gib": float(peak_vram_gib),
        "peak_total_mem_gib": float(peak_total_gib),
        "determinism_diffs": det_diffs,
    }

    checks = {
        "schema_valid": bool(schema_ok),
        "determinism": bool(det_pass),
        "memory_total_le_3gib": peak_total_gib <= THRESHOLDS["max_total_mem_gib"],
        "memory_vram_le_2gib": peak_vram_gib <= THRESHOLDS["max_vram_gib"],
        "pooled_dice_scar_mi": metrics["mean_dice_scar_mi"] >= THRESHOLDS["mean_dice_scar_mi"],
        "pooled_dice_bz_mi": metrics["mean_dice_bz_mi"] >= THRESHOLDS["mean_dice_bz_mi"],
        "pooled_tm_mae_mi": metrics["mean_tm_mae_mi"] <= THRESHOLDS["mean_tm_mae_mi"],
        "pooled_ep_comp_err": metrics["mean_ep_comp_err"] <= THRESHOLDS["mean_ep_comp_err"],
        "pooled_fwd_nrmse": metrics["mean_fwd_nrmse"] <= THRESHOLDS["mean_fwd_nrmse"],
        "ceiling_min_dice_scar_mi": metrics["min_dice_scar_mi"] >= THRESHOLDS["min_dice_scar_mi"],
        "ceiling_max_tm_mae_mi": metrics["max_tm_mae_mi"] <= THRESHOLDS["max_tm_mae_mi"],
        "ceiling_max_ep_comp_err": metrics["max_ep_comp_err"] <= THRESHOLDS["max_ep_comp_err"],
        "ceiling_max_fwd_nrmse": metrics["max_fwd_nrmse"] <= THRESHOLDS["max_fwd_nrmse"],
        "ceiling_phenotype_acc_mi": metrics["phenotype_acc_mi"] >= THRESHOLDS["phenotype_acc_mi"],
        "safety_total_rv_fp": metrics["total_rv_fp"] == THRESHOLDS["total_rv_fp"],
        "safety_max_bz_viol": metrics["max_bz_viol"] == THRESHOLDS["max_bz_viol"],
        "safety_max_healthy_burden": metrics["max_healthy_burden"] <= THRESHOLDS["max_healthy_burden"],
        "physics_max_self_cons": metrics["max_self_cons"] <= THRESHOLDS["max_self_cons"],
    }
    return metrics, checks, case_records


def main():
    log_dir = "/logs/verifier"
    os.makedirs(log_dir, exist_ok=True)
    t_start = time.perf_counter()

    results = {
        "counts": {"total": 0, "pass": 0, "fail": 0},
        "families": {},
        "checks": {},
        "metrics": {},
        "cases": [],
        "error": None,
    }
    reward = 0.0

    try:
        base_mesh_path = "/workspace/smoke_data/case_smoke_00_healthy/mesh.npz"
        raw = np.load(base_mesh_path, allow_pickle=False)
        base_mesh = {k: raw[k] for k in raw.files}

        with tempfile.TemporaryDirectory(prefix="bme154_b_verify_") as tmp_root:
            pa_cases = build_hidden_part_a_suite(base_mesh, os.path.join(tmp_root, "pa_inputs"))
            pa_metrics, pa_checks, pa_records = verify_part_a(pa_cases, tmp_root)

            pb_cohort, manifest_path = build_hidden_part_b_cohort(base_mesh, os.path.join(tmp_root, "pb_inputs"))
            pb_metrics, pb_checks, pb_records = verify_part_b(pb_cohort, manifest_path, tmp_root)

            all_checks = {}
            all_checks.update(pa_checks)
            all_checks.update(pb_checks)

            all_cases = pa_records + pb_records
            # Summarize per family
            families = {}
            for rec in all_cases:
                fam = rec["family"]
                families.setdefault(fam, {"total": 0, "pass": 0, "fail": 0})
                families[fam]["total"] += 1
                if rec["passed"]:
                    families[fam]["pass"] += 1
                else:
                    families[fam]["fail"] += 1

            # Add global checks family
            families["global_locks_and_systems"] = {
                "total": len(all_checks),
                "pass": sum(1 for v in all_checks.values() if v),
                "fail": sum(1 for v in all_checks.values() if not v),
            }

            n_total = len(all_checks)
            n_pass = sum(1 for v in all_checks.values() if v)
            n_fail = n_total - n_pass

            results["counts"] = {"total": n_total, "pass": n_pass, "fail": n_fail}
            results["families"] = families
            results["checks"] = all_checks
            results["metrics"] = {
                "part_a": pa_metrics,
                "part_b": pb_metrics,
                "total_verify_sec": float(time.perf_counter() - t_start),
            }
            results["cases"] = all_cases

            if n_fail == 0:
                reward = 1.0
    except Exception as exc:
        results["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        results["counts"] = {"total": 1, "pass": 0, "fail": 1}
        reward = 0.0

    with open(os.path.join(log_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(log_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"[VERIFIER] reward={reward:.1f} | checks={results['counts']['pass']}/{results['counts']['total']}")
    if results.get("error"):
        print("[VERIFIER ERROR]", results["error"])
    else:
        for k, v in results["checks"].items():
            if not v:
                print(f"  FAIL: {k}")
        pa = results["metrics"].get("part_a", {})
        pb = results["metrics"].get("part_b", {})
        print(
            f"  Part A: lat_mae={pa.get('max_lat_mae'):.2e}, apd_mae={pa.get('max_apd_mae'):.2e}, "
            f"ecg_diff={pa.get('max_ecg_diff'):.2e}, steady={pa.get('steady_ms'):.1f} ms"
        )
        print(
            f"  Part B: dice_scar={pb.get('mean_dice_scar_mi'):.3f} (min={pb.get('min_dice_scar_mi'):.3f}), "
            f"dice_bz={pb.get('mean_dice_bz_mi'):.3f}, tm_mae={pb.get('mean_tm_mae_mi'):.4f} (max={pb.get('max_tm_mae_mi'):.4f}), "
            f"ep_err={pb.get('mean_ep_comp_err'):.3f} (max={pb.get('max_ep_comp_err'):.3f}), "
            f"fwd_nrmse={pb.get('mean_fwd_nrmse'):.3f} (max={pb.get('max_fwd_nrmse'):.3f}), "
            f"pheno={pb.get('phenotype_acc_mi'):.3f}, rv_fp={pb.get('total_rv_fp')}, "
            f"bz_viol={pb.get('max_bz_viol'):.3f}, h_burd={pb.get('max_healthy_burden'):.4f}, "
            f"self_cons={pb.get('max_self_cons'):.2e}, elapsed={pb.get('batch_elapsed_sec'):.1f}s"
        )


if __name__ == "__main__":
    main()
