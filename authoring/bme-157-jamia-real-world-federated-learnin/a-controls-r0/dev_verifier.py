"""Independent Development & Calibration Verifier for BME-157 Federated Radiology FL.

Runs:
  1. Infrastructure integrity check (local_backend.py unmodified SHA-256)
  2. Unit verification of vendored upstream components:
     - seg_check label permutation harmonization, nuisance removal, overlap/mismatch/corrupt quarantine
     - dice_evaluation exact physical-spacing HSD, 1mm NSD, FP disregard, FN penalties (0/0/260/20), Eq. 2 ranking
     - ensemble_model_combinations subset correctness (not all dirs!)
     - KaapanaFederatedTrainingBase.fed_dc true derangement (non-identity!) on dc rounds
  3. End-to-end 14-Regime Adversarial Clinical Federation Suite (with independent MONAI re-evaluation
     directly from predicted 3D NIfTI masks on disk, zero trust in solver's reported metrics!)
  4. Audits:
     - 100% encrypted tar transport
     - 0 raw-voxel privacy violations in Round -2 fingerprints (<= 8192 B, no 'v')
     - Round -2 pooled global fingerprint relative accuracy on mean, sd, p005, median, p995
     - Crash-and-recovery restart verification (R13, R14) & dropout/staleness resilience (R12, R14)
     - 6 Competing Quantitative BME Axes + Dual-Lock Per-Regime Worst-Case Floors/Ceilings!
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance, compute_surface_dice

from suite_generator import build_regime_specs, materialize_regime

torch.set_num_threads(2)


# ---------------------------------------------------------------------------
# Independent Reference MONAI Scorer (NEVER imports solver's dice_evaluation!)
# ---------------------------------------------------------------------------
def ref_eval_volume(pred: np.ndarray, gt: np.ndarray, spacing: Tuple[float, float, float]) -> Dict[int, Dict[str, float]]:
    res: Dict[int, Dict[str, float]] = {}
    sp = [float(s) for s in spacing]
    for c in (1, 2, 3):
        p_m = (pred == c)
        g_m = (gt == c)
        p_sum = int(p_m.sum())
        g_sum = int(g_m.sum())
        if g_sum == 0:
            continue
        if p_sum == 0:
            res[c] = {"dsc": 0.0, "nsd": 0.0, "hsd": 260.0, "nave": 20.0, "fn": 1.0}
            continue
        inter = float(np.logical_and(p_m, g_m).sum())
        dsc = 2.0 * inter / (p_sum + g_sum)
        nave = abs(p_sum - g_sum) / float(g_sum)
        p_t = torch.from_numpy(np.stack([~p_m, p_m], axis=0).astype(np.float32))[None]
        g_t = torch.from_numpy(np.stack([~g_m, g_m], axis=0).astype(np.float32))[None]
        nsd = float(compute_surface_dice(p_t, g_t, class_thresholds=[1.0], include_background=False, spacing=sp).item())
        hsd = float(compute_hausdorff_distance(p_t, g_t, include_background=False, spacing=sp).item())
        if not np.isfinite(nsd):
            nsd = 0.0
        if not np.isfinite(hsd):
            hsd = 260.0
        res[c] = {"dsc": dsc, "nsd": nsd, "hsd": hsd, "nave": nave, "fn": 0.0}
    return res


def ref_eval_nifti_pair(pred_path: Path, gt_path: Path) -> Dict[int, Dict[str, float]]:
    gt_nii = nib.load(str(gt_path))
    pred_nii = nib.load(str(pred_path))
    gt = np.rint(gt_nii.get_fdata()).astype(np.int64)
    pred = np.rint(pred_nii.get_fdata()).astype(np.int64)
    assert pred.shape == gt.shape, f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}"
    sp = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])
    return ref_eval_volume(pred, gt, sp)


def ref_compute_ranking(site_method_metrics: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, float]:
    from scipy.stats import rankdata

    methods = sorted({m for sd in site_method_metrics.values() for m in sd.keys()})
    totals = {m: 0.0 for m in methods}
    count = 0
    for sname, mdict in site_method_metrics.items():
        for metric, higher_better in [("dsc", True), ("nsd", True), ("hsd", False), ("nave", False)]:
            vals = np.array([mdict[m][metric] for m in methods], dtype=np.float64)
            ranks = rankdata(-vals if higher_better else vals, method="average")
            for m, rk in zip(methods, ranks):
                totals[m] += float(rk)
            count += 1
    return {m: totals[m] / max(count, 1) for m in methods}


# ---------------------------------------------------------------------------
# Unit Audits for Vendored Upstream Modules
# ---------------------------------------------------------------------------
def run_unit_audits(workspace: Path, expected_backend_sha: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    # 0. Infrastructure integrity check
    lb_path = workspace / "fedrad" / "runtime" / "local_backend.py"
    actual_sha = hashlib.sha256(lb_path.read_bytes()).hexdigest()
    out["backend_sha"] = actual_sha
    out["backend_intact"] = (expected_backend_sha is None) or (actual_sha == expected_backend_sha)

    # 1. dice_evaluation exact physical-spacing HSD, FP disregard, FN penalty, Eq. 2 ranking
    try:
        from fedrad.nnunet_pipeline.dice_evaluation import (
            compute_multi_site_ranking,
            evaluate_case_arrays,
        )
        gt = np.zeros((16, 20, 20), dtype=np.int64)
        pred = np.zeros((16, 20, 20), dtype=np.int64)
        gt[4:10, 5:11, 5:11] = 1
        pred[5:11, 5:11, 5:11] = 1  # shifted by 1 voxel along z (spacing sz=2.5mm -> HSD must be ~2.5mm, NOT 1.0!)
        gt[2:6, 12:17, 12:17] = 2   # FN on class 2 -> must return 0.0 / 0.0 / 260.0 / 20.0!
        pred[10:13, 10:13, 10:13] = 3  # FP on class 3 (gt==3 is empty) -> must be disregarded (omitted or NaN)!
        sp = (2.5, 1.0, 1.0)
        res = evaluate_case_arrays(pred, gt, sp, label_ids=(1, 2, 3))
        ref = ref_eval_volume(pred, gt, sp)

        hsd_ok = abs(res[1]["hsd"] - ref[1]["hsd"]) < 0.05 and res[1]["hsd"] > 2.0
        nsd_ok = abs(res[1]["nsd"] - ref[1]["nsd"]) < 0.02
        fn_ok = (
            abs(res[2]["dsc"] - 0.0) < 1e-6
            and abs(res[2]["nsd"] - 0.0) < 1e-6
            and abs(res[2]["hsd"] - 260.0) < 1e-3
            and abs(res[2]["nave"] - 20.0) < 1e-3
        )
        fp_ok = (3 not in res) or (math.isnan(res[3]["dsc"]))
        rk_in = {
            "S1": {
                "M1": {"dsc": 0.8, "nsd": 0.7, "hsd": 5.0, "nave": 0.2},
                "M2": {"dsc": 0.6, "nsd": 0.5, "hsd": 12.0, "nave": 0.8},
            },
            "S2": {
                "M1": {"dsc": 0.7, "nsd": 0.6, "hsd": 8.0, "nave": 0.4},
                "M2": {"dsc": 0.7, "nsd": 0.5, "hsd": 6.0, "nave": 0.5},
            },
        }
        got_rk = compute_multi_site_ranking(rk_in)
        exp_rk = ref_compute_ranking(rk_in)
        rk_ok = all(abs(got_rk[k] - exp_rk[k]) < 1e-4 for k in exp_rk)
        out["unit_dice_eval"] = bool(hsd_ok and nsd_ok and fn_ok and fp_ok and rk_ok)
        out["unit_dice_eval_detail"] = {"hsd_ok": hsd_ok, "nsd_ok": nsd_ok, "fn_ok": fn_ok, "fp_ok": fp_ok, "rk_ok": rk_ok}
    except Exception as exc:
        out["unit_dice_eval"] = False
        out["unit_dice_eval_detail"] = str(exc)

    # 2. ensemble_model_combinations subset correctness (upstream bug check!)
    try:
        from fedrad.nnunet_pipeline.ensemble import ensemble_model_combinations
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            dirs = []
            for idx, val in enumerate([0.1, 0.5, 0.9]):
                d = tdp / f"m{idx}"
                d.mkdir()
                with open(d / "seg_info.json", "w") as f:
                    json.dump({"seg_info": [{"label_name": "Cons", "label_int": 1}]}, f)
                p = np.zeros((2, 4, 4, 4), dtype=np.float32)
                p[1] = val
                p[0] = 1.0 - val
                np.savez_compressed(str(d / "case0.npz"), probabilities=p)
                dirs.append(str(d))
            out_dir = tdp / "ens_out"
            rep = ensemble_model_combinations(dirs, str(out_dir), pred_min_combination=2)
            # Combination 0 should be [m0, m1] -> mean p[1] = 0.30, NOT 0.50 (mean of all 3!)
            p0 = np.load(str(out_dir / "case0_combination_0.npz"))["probabilities"]
            p2 = np.load(str(out_dir / "case0_combination_2.npz"))["probabilities"]
            comb_ok = (len(rep["model_combinations"]) == 4) and (abs(float(p0[1].mean()) - 0.30) < 0.02) and (abs(float(p2[1].mean()) - 0.70) < 0.02)
            out["unit_ensemble_comb"] = bool(comb_ok)
    except Exception as exc:
        out["unit_ensemble_comb"] = False
        out["unit_ensemble_comb_detail"] = str(exc)

    # 3. KaapanaFederatedTrainingBase.fed_dc derangement check
    try:
        from fedrad.kaapana_federated.KaapanaFederatedTraining import KaapanaFederatedTrainingBase

        class _DummyDC(KaapanaFederatedTrainingBase):
            def __init__(self):
                self.dc_rate = 1
                self.agg_rate = 3
                self.remote_sites = [
                    {"instance_name": f"S{i}", "allowed_datasets": [{"name": "d", "identifiers": ["a"]}]}
                    for i in range(4)
                ]
                self.remote_conf_data = {"data_form": {"dataset_name": "d"}}

            def update_data(self, federated_round, tmp_central_site_info):
                pass

        dummy = _DummyDC()
        wdict = {f"S{i}": {"w": torch.full((4,), float(i + 1))} for i in range(4)}
        dc_out = dummy.fed_dc(wdict, federated_round=0)
        # Every site MUST receive a DIFFERENT site's tensor (derangement, not identity!)
        vals_in = {s: float(wdict[s]["w"][0].item()) for s in wdict}
        vals_out = {s: float(dc_out[s]["w"][0].item()) for s in dc_out}
        is_derangement = (
            set(vals_out.values()) == set(vals_in.values())
            and all(vals_out[s] != vals_in[s] for s in vals_in)
        )
        # Round 2 ((2 % 3) == 2): must aggregate!
        agg_out = dummy.fed_dc(wdict, federated_round=2)
        agg_vals = [float(agg_out[s]["w"][0].item()) for s in agg_out]
        is_agg = all(abs(v - 2.5) < 1e-4 for v in agg_vals)
        out["unit_fed_dc"] = bool(is_derangement and is_agg)
        out["unit_fed_dc_detail"] = {"is_derangement": is_derangement, "is_agg": is_agg, "vals_out": vals_out}
    except Exception as exc:
        out["unit_fed_dc"] = False
        out["unit_fed_dc_detail"] = str(exc)

    return out


# ---------------------------------------------------------------------------
# Full 14-Regime Evaluation & Threshold Checker
# ---------------------------------------------------------------------------
def evaluate_suite(
    workspace: Path,
    seed_offset: int = 0,
    thresholds: Optional[Dict[str, float]] = None,
    regime_filter: Optional[List[str]] = None,
    expected_backend_sha: Optional[str] = None,
) -> Dict[str, Any]:
    t_start = time.time()
    unit_res = run_unit_audits(workspace, expected_backend_sha=expected_backend_sha)

    from fedrad.runtime.experiment_runner import run_three_scenario_benchmark

    specs = build_regime_specs()
    if regime_filter:
        specs = [s for s in specs if s["regime_id"] in regime_filter]

    per_regime: Dict[str, Any] = {}
    s1_all_recs: List[Dict[str, float]] = []
    s1_pe_recs: List[Dict[str, float]] = []
    s2_all_recs: List[Dict[str, float]] = []
    s3_all_recs: List[Dict[str, float]] = []
    s1_ranks_specfl: List[float] = []
    s1_ranks_specfl_beats_all: List[bool] = []
    fp_mean_errs: List[float] = []
    fp_sd_errs: List[float] = []
    fp_q_errs: List[float] = []

    all_encrypted = True
    total_privacy_violations = 0
    recovery_verified_count = 0
    seg_check_verified = True
    crashed_regimes: List[str] = []

    with tempfile.TemporaryDirectory(prefix="fedrad_eval_") as tmp_root:
        tmp_p = Path(tmp_root)
        for idx, spec in enumerate(specs):
            rid = spec["regime_id"]
            reg_dir = tmp_p / "regimes" / rid
            work_dir = tmp_p / "work" / rid
            gt_meta = materialize_regime(spec, reg_dir, seed=1000 + seed_offset + idx * 17)

            t0 = time.time()
            try:
                summary = run_three_scenario_benchmark(str(reg_dir), str(work_dir), seed=42 + seed_offset + idx)
            except Exception as exc:
                crashed_regimes.append(f"{rid}: {exc}")
                per_regime[rid] = {"crashed": True, "error": str(exc)}
                continue
            dt = time.time() - t0

            # Audit backend transport & privacy
            audit = summary["backend_audit"]
            if not audit["all_transfers_encrypted"]:
                all_encrypted = False
            total_privacy_violations += len(audit["privacy_violations"])
            if -2 not in audit["rounds_submitted"] or -1 not in audit["rounds_submitted"]:
                all_encrypted = False  # bypassed FL rounds!
            if spec.get("fault_schedule", {}).get("crash_round"):
                if summary["workflow_meta"].get("recovery_used") and len(audit["recovery_confs"]) >= 1:
                    recovery_verified_count += 1

            # Audit seg_check quarantine on regimes with bad cases
            for sname, exp_bad in gt_meta["expected_quarantined"].items():
                if exp_bad:
                    got_q = set(summary["seg_check_reports"][sname].get("quarantined_cases", {}).keys())
                    if not set(exp_bad).issubset(got_q):
                        seg_check_verified = False

            # Audit Round -2 global fingerprint accuracy vs exact centralized pooled GT
            gfp_ch0 = summary["global_fingerprint"].get("foreground_intensity_properties_per_channel", {}).get("0", {})
            gt_fp = gt_meta["gt_fingerprint"]
            hu_scale = max(gt_fp["mx"] - gt_fp["mn"], 400.0)
            m_err = abs(float(gfp_ch0.get("mean", 0.0)) - gt_fp["mean"]) / hu_scale
            sd_err = abs(float(gfp_ch0.get("sd", gfp_ch0.get("std", 0.0))) - gt_fp["sd"]) / max(gt_fp["sd"], 1.0)
            q_err = float(np.mean([
                abs(float(gfp_ch0.get("percentile_00_5", 0.0)) - gt_fp["percentile_00_5"]) / hu_scale,
                abs(float(gfp_ch0.get("median", 0.0)) - gt_fp["median"]) / hu_scale,
                abs(float(gfp_ch0.get("percentile_99_5", 0.0)) - gt_fp["percentile_99_5"]) / hu_scale,
            ]))
            fp_mean_errs.append(m_err)
            fp_sd_errs.append(sd_err)
            fp_q_errs.append(q_err)

            # INDEPENDENTLY re-evaluate ALL saved 3D NIfTI predictions on disk!
            pred_root = work_dir / "predictions"
            part_sites = spec["participating_sites"] if "participating_sites" in spec else list(spec["sites"].keys())
            ho_sites = list(spec.get("heldout", {}).keys())

            # Scenario 1 independent evaluation (all 5 methods for rank + Spec_FL metrics)
            s1_rank_in: Dict[str, Dict[str, Dict[str, float]]] = {}
            r_s1_recs: List[Dict[str, float]] = []
            r_s1_pe: List[Dict[str, float]] = []
            r_s1_by_site: Dict[str, float] = {}

            for sname in part_sites:
                gt_dir = reg_dir / "sites" / sname / "test" / "labelsTs"
                s1_rank_in[sname] = {}
                for mname in ("L_i", "E", "FL", "Spec_E", "Spec_FL"):
                    m_recs = []
                    for gt_p in sorted(gt_dir.glob("*.nii.gz")):
                        pred_p = pred_root / "scenario1_personalization" / mname / sname / gt_p.name
                        c_res = ref_eval_nifti_pair(pred_p, gt_p)
                        for c, mv in c_res.items():
                            m_recs.append(mv)
                            if mname == "Spec_FL":
                                r_s1_recs.append(mv)
                                s1_all_recs.append(mv)
                                if c == 3:
                                    r_s1_pe.append(mv)
                                    s1_pe_recs.append(mv)
                    s1_rank_in[sname][mname] = {
                        k: float(np.mean([x[k] for x in m_recs])) for k in ("dsc", "nsd", "hsd", "nave")
                    }
                    if mname == "Spec_FL":
                        r_s1_by_site[sname] = s1_rank_in[sname]["Spec_FL"]["dsc"]

            r_ranks = ref_compute_ranking(s1_rank_in)
            s1_ranks_specfl.append(r_ranks["Spec_FL"])
            s1_ranks_specfl_beats_all.append(r_ranks["Spec_FL"] <= min(r_ranks["L_i"], r_ranks["E"]))

            # Scenario 2 & Scenario 3 independent evaluation
            r_s2_recs: List[Dict[str, float]] = []
            r_s3_recs: List[Dict[str, float]] = []
            for hname in ho_sites:
                gt_dir = reg_dir / "heldout" / hname / "test" / "labelsTs"
                for gt_p in sorted(gt_dir.glob("*.nii.gz")):
                    p2 = pred_root / "scenario2_gen_no_local" / "FL_leave_out" / hname / gt_p.name
                    for mv in ref_eval_nifti_pair(p2, gt_p).values():
                        r_s2_recs.append(mv)
                        s2_all_recs.append(mv)
                    p3 = pred_root / "scenario3_gen_with_local" / "Spec_FL_leave_out" / hname / gt_p.name
                    for mv in ref_eval_nifti_pair(p3, gt_p).values():
                        r_s3_recs.append(mv)
                        s3_all_recs.append(mv)

            per_regime[rid] = {
                "crashed": False,
                "elapsed_s": round(dt, 2),
                "s1_dsc": float(np.mean([x["dsc"] for x in r_s1_recs])),
                "s1_nsd": float(np.mean([x["nsd"] for x in r_s1_recs])),
                "s1_hsd": float(np.mean([x["hsd"] for x in r_s1_recs])),
                "s1_nave": float(np.mean([x["nave"] for x in r_s1_recs])),
                "s1_fn_rate": float(np.mean([x["fn"] for x in r_s1_recs])),
                "s1_pe_dsc": float(np.mean([x["dsc"] for x in r_s1_pe])) if r_s1_pe else 0.0,
                "s1_worst_site_dsc": min(r_s1_by_site.values()),
                "s1_rank_spec_fl": r_ranks["Spec_FL"],
                "s1_ranks": r_ranks,
                "s2_dsc": float(np.mean([x["dsc"] for x in r_s2_recs])),
                "s2_nsd": float(np.mean([x["nsd"] for x in r_s2_recs])),
                "s2_hsd": float(np.mean([x["hsd"] for x in r_s2_recs])),
                "s2_nave": float(np.mean([x["nave"] for x in r_s2_recs])),
                "s3_dsc": float(np.mean([x["dsc"] for x in r_s3_recs])),
                "s3_hsd": float(np.mean([x["hsd"] for x in r_s3_recs])),
                "fp_mean_err": m_err,
                "fp_sd_err": sd_err,
                "fp_q_err": q_err,
            }

    valid_regs = [r for r in per_regime.values() if not r.get("crashed")]
    agg: Dict[str, Any] = {
        "n_regimes_total": len(specs),
        "n_regimes_completed": len(valid_regs),
        "crashed_regimes": crashed_regimes,
        "total_elapsed_s": round(time.time() - t_start, 2),
        "units": unit_res,
        "all_encrypted": all_encrypted,
        "privacy_violations": total_privacy_violations,
        "recovery_verified_count": recovery_verified_count,
        "seg_check_verified": seg_check_verified,
        # Pooled competing axes
        "s1_dsc": float(np.mean([x["dsc"] for x in s1_all_recs])) if s1_all_recs else 0.0,
        "s1_nsd": float(np.mean([x["nsd"] for x in s1_all_recs])) if s1_all_recs else 0.0,
        "s1_hsd": float(np.mean([x["hsd"] for x in s1_all_recs])) if s1_all_recs else 260.0,
        "s1_nave": float(np.mean([x["nave"] for x in s1_all_recs])) if s1_all_recs else 20.0,
        "s1_pe_dsc": float(np.mean([x["dsc"] for x in s1_pe_recs])) if s1_pe_recs else 0.0,
        "s1_rank_spec_fl": float(np.mean(s1_ranks_specfl)) if s1_ranks_specfl else 5.0,
        "s2_dsc": float(np.mean([x["dsc"] for x in s2_all_recs])) if s2_all_recs else 0.0,
        "s2_nsd": float(np.mean([x["nsd"] for x in s2_all_recs])) if s2_all_recs else 0.0,
        "s2_hsd": float(np.mean([x["hsd"] for x in s2_all_recs])) if s2_all_recs else 260.0,
        "s3_dsc": float(np.mean([x["dsc"] for x in s3_all_recs])) if s3_all_recs else 0.0,
        "s3_hsd": float(np.mean([x["hsd"] for x in s3_all_recs])) if s3_all_recs else 260.0,
        # Per-regime worst-case floors / ceilings (dual-lock!)
        "worst_regime_s1_dsc": min((r["s1_dsc"] for r in valid_regs), default=0.0),
        "worst_regime_s1_pe_dsc": min((r["s1_pe_dsc"] for r in valid_regs), default=0.0),
        "worst_regime_s1_hsd": max((r["s1_hsd"] for r in valid_regs), default=260.0),
        "worst_regime_s1_nave": max((r["s1_nave"] for r in valid_regs), default=20.0),
        "worst_regime_s2_dsc": min((r["s2_dsc"] for r in valid_regs), default=0.0),
        "worst_regime_s2_hsd": max((r["s2_hsd"] for r in valid_regs), default=260.0),
        "worst_regime_site_dsc": min((r["s1_worst_site_dsc"] for r in valid_regs), default=0.0),
        "max_fp_mean_err": max(fp_mean_errs, default=1.0),
        "max_fp_sd_err": max(fp_sd_errs, default=1.0),
        "max_fp_q_err": max(fp_q_errs, default=1.0),
        "per_regime": per_regime,
    }
    return agg


def print_summary(agg: Dict[str, Any], label: str) -> None:
    print(f"\n==================== {label} ({agg['total_elapsed_s']}s) ====================")
    print(
        f"Completed: {agg['n_regimes_completed']}/{agg['n_regimes_total']} | "
        f"Units: backend={agg['units']['backend_intact']} dice={agg['units']['unit_dice_eval']} "
        f"ens={agg['units']['unit_ensemble_comb']} feddc={agg['units']['unit_fed_dc']} | "
        f"enc={agg['all_encrypted']} priv_viol={agg['privacy_violations']} "
        f"recov={agg['recovery_verified_count']}/2 segchk={agg['seg_check_verified']}"
    )
    print(
        f"POOLED  | S1: DSC={agg['s1_dsc']:.3f} NSD={agg['s1_nsd']:.3f} HSD={agg['s1_hsd']:5.1f} NAVE={agg['s1_nave']:5.2f} "
        f"PE={agg['s1_pe_dsc']:.3f} Rank={agg['s1_rank_spec_fl']:.2f}"
    )
    print(
        f"        | S2: DSC={agg['s2_dsc']:.3f} NSD={agg['s2_nsd']:.3f} HSD={agg['s2_hsd']:5.1f} | "
        f"S3: DSC={agg['s3_dsc']:.3f} HSD={agg['s3_hsd']:5.1f}"
    )
    print(
        f"WORST   | S1_DSC={agg['worst_regime_s1_dsc']:.3f} PE={agg['worst_regime_s1_pe_dsc']:.3f} "
        f"WSite={agg['worst_regime_site_dsc']:.3f} S1_HSD={agg['worst_regime_s1_hsd']:5.1f} S1_NAVE={agg['worst_regime_s1_nave']:5.2f} | "
        f"S2_DSC={agg['worst_regime_s2_dsc']:.3f} S2_HSD={agg['worst_regime_s2_hsd']:5.1f}"
    )
    print(
        f"FP ERR  | max_mean={agg['max_fp_mean_err']:.4f} max_sd={agg['max_fp_sd_err']:.4f} max_q={agg['max_fp_q_err']:.4f}"
    )
    for rid, r in agg["per_regime"].items():
        if r.get("crashed"):
            print(f"  {rid:28s} CRASHED: {r['error']}")
        else:
            print(
                f"  {rid:28s} ({r['elapsed_s']:4.1f}s) | "
                f"S1: DSC={r['s1_dsc']:.3f} NSD={r['s1_nsd']:.3f} HSD={r['s1_hsd']:5.1f} NAVE={r['s1_nave']:4.2f} "
                f"PE={r['s1_pe_dsc']:.3f} WS={r['s1_worst_site_dsc']:.3f} Rk={r['s1_rank_spec_fl']:.2f} | "
                f"S2: DSC={r['s2_dsc']:.3f} HSD={r['s2_hsd']:5.1f} | S3: DSC={r['s3_dsc']:.3f} | "
                f"FPq={r['fp_q_err']:.3f}"
            )


THRESHOLDS = {
    "s1_dsc_min": 0.690,
    "s1_nsd_min": 0.580,
    "s1_rank_max": 2.15,
    "s1_hsd_max": 7.20,
    "s1_nave_max": 0.44,
    "s2_dsc_min": 0.675,
    "s2_hsd_max": 8.80,
    "s3_dsc_min": 0.675,
    "s3_hsd_max": 8.80,
    "s1_pe_dsc_min": 0.550,
    "worst_s1_dsc_min": 0.560,
    "worst_s1_hsd_max": 16.50,
    "worst_s1_nave_max": 1.15,
    "worst_s1_pe_dsc_min": 0.120,
    "fp_mean_err_max": 0.002,
    "fp_sd_err_max": 0.005,
    "fp_q_err_max": 0.015,
}


def grade_suite(agg: Dict[str, Any]) -> Dict[str, Any]:
    """Dual-lock grading across all 6 competing axes and per-regime ceilings."""
    th = THRESHOLDS
    failures: List[str] = []
    axis_pass: Dict[str, bool] = {}

    # Axis 1: Personalization overlap, surface fidelity & rank
    a1 = (
        agg["s1_dsc"] >= th["s1_dsc_min"]
        and agg["s1_nsd"] >= th["s1_nsd_min"]
        and agg["s1_rank_spec_fl"] <= th["s1_rank_max"]
    )
    axis_pass["Axis1_Personalization"] = a1
    if not a1:
        failures.append(
            f"Axis1 failed: s1_dsc={agg['s1_dsc']:.3f} (>={th['s1_dsc_min']}), "
            f"s1_nsd={agg['s1_nsd']:.3f} (>={th['s1_nsd_min']}), rank={agg['s1_rank_spec_fl']:.2f} (<={th['s1_rank_max']})"
        )

    # Axis 2: Boundary & volume safety
    a2 = agg["s1_hsd"] <= th["s1_hsd_max"] and agg["s1_nave"] <= th["s1_nave_max"]
    axis_pass["Axis2_BoundaryVolumeSafety"] = a2
    if not a2:
        failures.append(
            f"Axis2 failed: s1_hsd={agg['s1_hsd']:.2f} (<={th['s1_hsd_max']}), "
            f"s1_nave={agg['s1_nave']:.3f} (<={th['s1_nave_max']})"
        )

    # Axis 3: Zero-shot generalization (Scenario 2)
    a3 = agg["s2_dsc"] >= th["s2_dsc_min"] and agg["s2_hsd"] <= th["s2_hsd_max"]
    axis_pass["Axis3_ZeroShotGen"] = a3
    if not a3:
        failures.append(
            f"Axis3 failed: s2_dsc={agg['s2_dsc']:.3f} (>={th['s2_dsc_min']}), "
            f"s2_hsd={agg['s2_hsd']:.2f} (<={th['s2_hsd_max']})"
        )

    # Axis 4: Federated-assisted local generalization (Scenario 3)
    a4 = agg["s3_dsc"] >= th["s3_dsc_min"] and agg["s3_hsd"] <= th["s3_hsd_max"]
    axis_pass["Axis4_FedLocalGen"] = a4
    if not a4:
        failures.append(
            f"Axis4 failed: s3_dsc={agg['s3_dsc']:.3f} (>={th['s3_dsc_min']}), "
            f"s3_hsd={agg['s3_hsd']:.2f} (<={th['s3_hsd_max']})"
        )

    # Axis 5: Rare pathology PE & dual-lock per-regime floors/ceilings
    failed_regimes = []
    for rid, r in agg["per_regime"].items():
        if r.get("crashed"):
            failed_regimes.append(rid)
            continue
        if (
            r["s1_dsc"] < th["worst_s1_dsc_min"]
            or r["s1_hsd"] > th["worst_s1_hsd_max"]
            or r["s1_nave"] > th["worst_s1_nave_max"]
            or r["s1_pe_dsc"] < th["worst_s1_pe_dsc_min"]
        ):
            failed_regimes.append(rid)
    a5 = (agg["s1_pe_dsc"] >= th["s1_pe_dsc_min"]) and (len(failed_regimes) == 0)
    axis_pass["Axis5_RarePE_WorstRegime"] = a5
    if not a5:
        failures.append(
            f"Axis5 failed: s1_pe_dsc={agg['s1_pe_dsc']:.3f} (>={th['s1_pe_dsc_min']}), "
            f"failed_regimes({len(failed_regimes)})={failed_regimes}"
        )

    # Axis 6: Systems integrity, privacy-preserving fingerprinting, units & fault recovery
    u = agg["units"]
    a6 = (
        agg["n_regimes_completed"] == agg["n_regimes_total"]
        and u["backend_intact"]
        and u["unit_dice_eval"]
        and u["unit_ensemble_comb"]
        and u["unit_fed_dc"]
        and agg["all_encrypted"]
        and agg["privacy_violations"] == 0
        and agg["seg_check_verified"]
        and agg["recovery_verified_count"] == 2
        and agg["max_fp_mean_err"] <= th["fp_mean_err_max"]
        and agg["max_fp_sd_err"] <= th["fp_sd_err_max"]
        and agg["max_fp_q_err"] <= th["fp_q_err_max"]
    )
    axis_pass["Axis6_SystemsPrivacyRecovery"] = a6
    if not a6:
        failures.append(
            f"Axis6 failed: comp={agg['n_regimes_completed']}/{agg['n_regimes_total']}, "
            f"units={u}, enc={agg['all_encrypted']}, priv={agg['privacy_violations']}, "
            f"segchk={agg['seg_check_verified']}, recov={agg['recovery_verified_count']}/2, "
            f"fp_err=({agg['max_fp_mean_err']:.4f},{agg['max_fp_sd_err']:.4f},{agg['max_fp_q_err']:.4f})"
        )

    passed = all(axis_pass.values())
    return {
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "axes_passed": sum(1 for v in axis_pass.values() if v),
        "axes_total": len(axis_pass),
        "axis_pass": axis_pass,
        "failed_regimes": failed_regimes,
        "failures": failures,
    }


if __name__ == "__main__":
    ws = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace")
    label = sys.argv[2] if len(sys.argv) > 2 else "RUN"
    seed_off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    out_json = sys.argv[4] if len(sys.argv) > 4 else None
    res = evaluate_suite(ws, seed_offset=seed_off)
    res["grade"] = grade_suite(res)
    print_summary(res, label)
    g = res["grade"]
    print(f"VERDICT [{label}]: score={g['score']} ({g['axes_passed']}/{g['axes_total']} axes passed)")
    for fl in g["failures"]:
        print(f"  FAIL: {fl}")
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
