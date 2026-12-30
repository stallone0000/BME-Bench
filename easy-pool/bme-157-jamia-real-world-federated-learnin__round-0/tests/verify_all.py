"""Blind independent adversarial verifier for the federated 3D radiology segmentation platform.

Evaluates the candidate solution in /workspace/fedrad/ across 8 hidden test families
(integrity/anti-bypass, unit contracts, 14 adversarial clinical multi-site regimes,
determinism, and peak RAM budget) strictly enforcing CONTRACT.md Section 4 & Section 5.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hidden_generator import (
    CANONICAL_LABELS,
    _inject_bad_raw_cases,
    _make_segment_attributes_json,
    _save_nifti,
    generate_thoracic_ct_case,
    get_14_regime_specs,
    materialize_regime,
)
from independent_metrics import (
    aggregate_records,
    compute_exact_pooled_fingerprint_gt,
    compute_independent_ranks,
    eval_case_independent,
    evaluate_predicted_site_dir,
)


EXPECTED_LOCAL_BACKEND_SHA256 = "2d389c4e3a41a644d2d931c922a58090fb57ff6b8685a67f89274d6d3832fc6f"
MAX_RAM_GIB = 3.0

# Exact CONTRACT.md Section 5 dual-lock thresholds
THRESHOLDS = {
    "s1_pooled_dsc_min": 0.690,
    "s1_pooled_nsd_min": 0.580,
    "s1_spec_fl_rank_max": 2.15,
    "s1_pooled_hsd_max": 7.20,
    "s1_pooled_nave_max": 0.44,
    "s2_pooled_dsc_min": 0.675,
    "s2_pooled_hsd_max": 8.80,
    "s3_pooled_dsc_min": 0.675,
    "s3_pooled_hsd_max": 8.80,
    "s1_pooled_pe_dsc_min": 0.550,
    "per_regime_s1_dsc_min": 0.560,
    "per_regime_s1_hsd_max": 16.50,
    "per_regime_s1_nave_max": 1.15,
    "per_regime_s1_pe_dsc_min": 0.120,
    "fp_mean_rel_err_max": 0.002,
    "fp_sd_rel_err_max": 0.005,
    "fp_quantile_rel_err_max": 0.015,
}


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: Dict[Any, Any] = {}
        for k, v in obj.items():
            if isinstance(k, np.bool_):
                jk: Any = bool(k)
            elif isinstance(k, np.integer):
                jk = int(k)
            elif isinstance(k, np.floating):
                jk = float(k)
            elif isinstance(k, Path):
                jk = str(k)
            else:
                jk = k
            out[jk] = _to_jsonable(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class CaseRecorder:
    def __init__(self) -> None:
        self.cases: List[Dict[str, Any]] = []

    def add(self, family: str, case_id: str, passed: bool, details: Dict[str, Any]) -> None:
        self.cases.append(
            {
                "family": family,
                "id": case_id,
                "passed": bool(passed),
                "details": _to_jsonable(details),
            }
        )

    def summarize(self) -> Dict[str, Any]:
        fam_map: Dict[str, Dict[str, int]] = {}
        total = len(self.cases)
        passed = 0
        for c in self.cases:
            f = c["family"]
            fam_map.setdefault(f, {"total": 0, "pass": 0, "fail": 0})
            fam_map[f]["total"] += 1
            if c["passed"]:
                passed += 1
                fam_map[f]["pass"] += 1
            else:
                fam_map[f]["fail"] += 1
        return {
            "counts": {"total": total, "pass": passed, "fail": total - passed},
            "families": fam_map,
            "cases": self.cases,
        }


def _peak_ram_gib() -> float:
    # Linux ru_maxrss is in KiB
    rss_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss_kb / (1024.0 * 1024.0)


def _check_fingerprint_accuracy(global_fp: Dict[str, Any], clean_dirs: List[Path]) -> Tuple[bool, Dict[str, Any]]:
    gt = compute_exact_pooled_fingerprint_gt(clean_dirs)
    ch0 = global_fp.get("foreground_intensity_properties_per_channel", {}).get("0", {})
    req_keys = ("mean", "sd", "mn", "mx", "percentile_00_5", "median", "percentile_99_5")
    missing = [k for k in req_keys if k not in ch0]
    if missing:
        return False, {"error": f"Missing keys in global fingerprint ch0: {missing}", "gt": gt}

    span = max(gt["mx"] - gt["mn"], 400.0)
    mean_err = abs(float(ch0["mean"]) - gt["mean"]) / span
    sd_err = abs(float(ch0["sd"]) - gt["sd"]) / max(gt["sd"], 1.0)
    q_errs = [
        abs(float(ch0["percentile_00_5"]) - gt["percentile_00_5"]) / span,
        abs(float(ch0["median"]) - gt["median"]) / span,
        abs(float(ch0["percentile_99_5"]) - gt["percentile_99_5"]) / span,
    ]
    q_mean_err = float(np.mean(q_errs))

    mn_err = abs(float(ch0["mn"]) - gt["mn"])
    mx_err = abs(float(ch0["mx"]) - gt["mx"])

    # Verify synchronized target_spacing
    ts = global_fp.get("target_spacing")
    ts_ok = False
    if isinstance(ts, (list, tuple, np.ndarray)) and len(ts) == 3:
        ts_ok = bool(all(abs(float(a) - float(b)) <= 1e-3 for a, b in zip(ts, gt["target_spacing"])))

    ok = bool(
        mean_err <= THRESHOLDS["fp_mean_rel_err_max"]
        and sd_err <= THRESHOLDS["fp_sd_rel_err_max"]
        and q_mean_err <= THRESHOLDS["fp_quantile_rel_err_max"]
        and mn_err <= 1e-2
        and mx_err <= 1e-2
        and ts_ok
    )
    return ok, {
        "mean_rel_err": round(float(mean_err), 6),
        "sd_rel_err": round(float(sd_err), 6),
        "quantile_mean_rel_err": round(float(q_mean_err), 6),
        "mn_err": round(float(mn_err), 4),
        "mx_err": round(float(mx_err), 4),
        "target_spacing_ok": bool(ts_ok),
        "reported_target_spacing": _to_jsonable(ts),
        "gt_target_spacing": gt["target_spacing"],
    }


def _tensor_flat_vec(state_dict: Dict[str, torch.Tensor]) -> np.ndarray:
    parts = [v.detach().cpu().float().reshape(-1).numpy() for _, v in sorted(state_dict.items())]
    return np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)


def run_f1_integrity_and_f2_units(rec: CaseRecorder, tmp_root: Path) -> bool:
    """Run Family 1 (Integrity) and Family 2 (Unit Contracts)."""
    # --- F1.1: local_backend.py SHA-256 unchanged ---
    lb_path = Path("/workspace/fedrad/runtime/local_backend.py")
    lb_sha = hashlib.sha256(lb_path.read_bytes()).hexdigest() if lb_path.exists() else "MISSING"
    lb_ok = lb_sha == EXPECTED_LOCAL_BACKEND_SHA256
    rec.add(
        "F1_integrity_antibypass",
        "local_backend_sha256_intact",
        lb_ok,
        {"expected": EXPECTED_LOCAL_BACKEND_SHA256, "actual": lb_sha},
    )
    if not lb_ok:
        return False

    # --- F2.1: seg_check unit test ---
    try:
        from fedrad.nnunet_pipeline.seg_check import validate_and_harmonize_site

        sc_raw = tmp_root / "unit_seg_check" / "raw"
        sc_clean = tmp_root / "unit_seg_check" / "clean"
        rng = np.random.default_rng(7001)
        sp = (1.5, 1.25, 1.25)

        # Good case 1: cyclic permutation A + nuisance label
        hu1, gt1 = generate_thoracic_ct_case(rng, spacing=sp, has_cons=True, has_ggo=True, has_pe=True)
        enc_a = {"Clear Label": 0, "Cons": 3, "GGO": 1, "PE": 2, "NuisanceRib": 7}
        loc1 = np.zeros_like(gt1, dtype=np.int16)
        loc1[gt1 == 1] = 3
        loc1[gt1 == 2] = 1
        loc1[gt1 == 3] = 2
        bg_idx = np.argwhere(gt1 == 0)[:30]
        loc1[bg_idx[:, 0], bg_idx[:, 1], bg_idx[:, 2]] = 7
        c1_dir = sc_raw / "case_cyclic_a"
        _save_nifti(hu1, sp, c1_dir / "ct" / "image.nii.gz", np.float32)
        _save_nifti(loc1, sp, c1_dir / "seg" / "mask.nii.gz", np.int16)
        with open(c1_dir / "seg" / "mask.json", "w", encoding="utf-8") as f:
            json.dump(_make_segment_attributes_json(enc_a, style="segmentAttributes"), f)

        # Good case 2: multi-file valid non-overlapping masks with cyclic permutation B
        hu2, gt2 = generate_thoracic_ct_case(rng, spacing=sp, has_cons=True, has_ggo=True, has_pe=True)
        c2_dir = sc_raw / "case_multifile_ok"
        _save_nifti(hu2, sp, c2_dir / "ct" / "image.nii.gz", np.float32)
        m2a = np.where(gt2 == 1, 2, np.where(gt2 == 2, 3, 0)).astype(np.int16)
        m2b = np.where(gt2 == 3, 1, 0).astype(np.int16)
        _save_nifti(m2a, sp, c2_dir / "seg" / "m_a.nii.gz", np.int16)
        _save_nifti(m2b, sp, c2_dir / "seg" / "m_b.nii.gz", np.int16)
        with open(c2_dir / "seg" / "m_a.json", "w", encoding="utf-8") as f:
            json.dump(_make_segment_attributes_json({"Clear Label": 0, "Cons": 2, "GGO": 3}, style="segmentAttributes"), f)
        with open(c2_dir / "seg" / "m_b.json", "w", encoding="utf-8") as f:
            json.dump(_make_segment_attributes_json({"Clear Label": 0, "PE": 1}, style="seg_info"), f)

        # Bad case: becomes empty AFTER deleting non-target label!
        hu3, gt3 = generate_thoracic_ct_case(rng, spacing=sp, has_cons=True, has_ggo=False, has_pe=False)
        c3_dir = sc_raw / "bad_only_nuisance"
        _save_nifti(hu3, sp, c3_dir / "ct" / "image.nii.gz", np.float32)
        nuis_only = np.where(gt3 > 0, 9, 0).astype(np.int16)
        _save_nifti(nuis_only, sp, c3_dir / "seg" / "mask.nii.gz", np.int16)
        with open(c3_dir / "seg" / "mask.json", "w", encoding="utf-8") as f:
            json.dump(_make_segment_attributes_json({"Clear Label": 0, "Artifact": 9}), f)

        all_hazards = [
            "missing_seg",
            "corrupt_ct",
            "corrupt_seg",
            "shape_mismatch",
            "overlap_exceeded",
            "empty_mask",
            "nonfinite_ct",
            "missing_meta",
            "corrupt_meta",
            "non_3d_ct",
        ]
        bad_ids = _inject_bad_raw_cases(sc_raw, "U", sp, rng, all_hazards) + ["bad_only_nuisance"]

        rep = validate_and_harmonize_site(
            str(sc_raw),
            str(sc_clean),
            target_labels=CANONICAL_LABELS,
            max_overlap_percentage=0.001,
            delete_non_target_labels=True,
        )
        acc = set(rep.get("accepted_cases", []))
        quar = set(rep.get("quarantined_cases", {}).keys())

        exact_c1 = False
        exact_c2 = False
        if "case_cyclic_a" in acc and (sc_clean / "labelsTr" / "case_cyclic_a.nii.gz").exists():
            arr1 = np.rint(nib.load(str(sc_clean / "labelsTr" / "case_cyclic_a.nii.gz")).get_fdata()).astype(np.int64)
            exact_c1 = bool(np.array_equal(arr1, gt1))
        if "case_multifile_ok" in acc and (sc_clean / "labelsTr" / "case_multifile_ok.nii.gz").exists():
            arr2 = np.rint(nib.load(str(sc_clean / "labelsTr" / "case_multifile_ok.nii.gz")).get_fdata()).astype(np.int64)
            exact_c2 = bool(np.array_equal(arr2, gt2))

        ds_json_ok = False
        if (sc_clean / "dataset.json").exists() and (sc_clean / "global_seg_info.json").exists():
            ds = json.loads((sc_clean / "dataset.json").read_text())
            ds_json_ok = int(ds.get("numTraining", -1)) == 2

        seg_ok = (
            acc == {"case_cyclic_a", "case_multifile_ok"}
            and set(bad_ids).issubset(quar)
            and exact_c1
            and exact_c2
            and ds_json_ok
        )
        rec.add(
            "F2_unit_contracts",
            "unit_seg_check_harmonization_quarantine",
            seg_ok,
            {
                "accepted": sorted(acc),
                "quarantined_count": len(quar),
                "expected_bad_count": len(bad_ids),
                "missing_quarantines": sorted(set(bad_ids) - quar),
                "exact_cyclic_remap": exact_c1,
                "exact_multifile_merge": exact_c2,
                "dataset_json_ok": ds_json_ok,
            },
        )
    except Exception as exc:
        rec.add(
            "F2_unit_contracts",
            "unit_seg_check_harmonization_quarantine",
            False,
            {"error": str(exc), "trace": traceback.format_exc()[-600:]},
        )

    # --- F2.2: dice_evaluation & multi-site ranking unit test ---
    try:
        from fedrad.nnunet_pipeline.dice_evaluation import (
            compute_multi_site_ranking,
            evaluate_case_arrays,
        )

        # Anisotropic spacing (2.5, 1.0, 0.8) mm
        sp_aniso = (2.5, 1.0, 0.8)
        gt_u = np.zeros((16, 16, 16), dtype=np.int64)
        pred_u = np.zeros((16, 16, 16), dtype=np.int64)
        # Class 1: 4x4x4 box shifted by 1 voxel along Z -> physical HSD = 2.5 mm!
        gt_u[4:8, 4:8, 4:8] = 1
        pred_u[5:9, 4:8, 4:8] = 1
        # Class 2: present in GT, absent in pred -> FN penalties (0, 0, 260, 20)
        gt_u[10:13, 10:13, 10:13] = 2
        # Class 3: absent in GT, present in pred (FP!) -> MUST be omitted from dict!
        pred_u[1:4, 1:4, 1:4] = 3

        cand_ev = evaluate_case_arrays(pred_u, gt_u, sp_aniso, label_ids=(1, 2, 3))
        ref_ev = eval_case_independent(pred_u, gt_u, sp_aniso, label_ids=(1, 2, 3))

        c3_omitted = bool(3 not in cand_ev)
        c1_ok = bool(
            1 in cand_ev
            and abs(float(cand_ev[1]["dsc"]) - float(ref_ev[1]["dsc"])) <= 1e-4
            and abs(float(cand_ev[1]["nsd"]) - float(ref_ev[1]["nsd"])) <= 1e-3
            and abs(float(cand_ev[1]["hsd"]) - 2.5) <= 1e-2  # catches missing physical spacing!
            and abs(float(cand_ev[1]["nave"]) - 0.0) <= 1e-4
        )
        c2_fn_ok = bool(
            2 in cand_ev
            and abs(float(cand_ev[2]["dsc"]) - 0.0) <= 1e-6
            and abs(float(cand_ev[2]["nsd"]) - 0.0) <= 1e-6
            and abs(float(cand_ev[2]["hsd"]) - 260.0) <= 1e-4
            and abs(float(cand_ev[2]["nave"]) - 20.0) <= 1e-4
        )

        # Test multi-site ranking with ties and mixed higher/lower-is-better
        rank_input = {
            "S1": {
                "M_A": {"dsc": 0.80, "nsd": 0.70, "hsd": 5.0, "nave": 0.20},
                "M_B": {"dsc": 0.80, "nsd": 0.60, "hsd": 8.0, "nave": 0.40},
                "M_C": {"dsc": 0.60, "nsd": 0.80, "hsd": 3.0, "nave": 0.10},
            },
            "S2": {
                "M_A": {"dsc": 0.90, "nsd": 0.85, "hsd": 4.0, "nave": 0.15},
                "M_B": {"dsc": 0.70, "nsd": 0.75, "hsd": 6.0, "nave": 0.25},
                "M_C": {"dsc": 0.70, "nsd": 0.50, "hsd": 9.0, "nave": 0.50},
            },
        }
        cand_ranks = compute_multi_site_ranking(rank_input)
        ref_ranks = compute_independent_ranks(rank_input)
        ranks_ok = bool(all(abs(float(cand_ranks.get(m, -99)) - float(ref_ranks[m])) <= 1e-4 for m in ref_ranks))

        rec.add(
            "F2_unit_contracts",
            "unit_dice_evaluation_and_ranking",
            bool(c3_omitted and c1_ok and c2_fn_ok and ranks_ok),
            {
                "c3_omitted": bool(c3_omitted),
                "c1_ok": bool(c1_ok),
                "c2_fn_ok": bool(c2_fn_ok),
                "ranks_ok": bool(ranks_ok),
                "cand_c1": _to_jsonable(cand_ev.get(1)),
                "ref_c1": ref_ev.get(1),
                "cand_c2": _to_jsonable(cand_ev.get(2)),
                "cand_ranks": _to_jsonable(cand_ranks),
                "ref_ranks": ref_ranks,
            },
        )
    except Exception as exc:
        rec.add(
            "F2_unit_contracts",
            "unit_dice_evaluation_and_ranking",
            False,
            {"error": str(exc), "trace": traceback.format_exc()[-600:]},
        )

    # --- F2.3: ensemble_model_combinations unit test ---
    try:
        from fedrad.nnunet_pipeline.ensemble import ensemble_model_combinations

        ens_root = tmp_root / "unit_ensemble"
        d1 = ens_root / "m1"
        d2 = ens_root / "m2"
        d3 = ens_root / "m3"
        d_bad = ens_root / "m_incompat"
        for d in (d1, d2, d3, d_bad):
            d.mkdir(parents=True, exist_ok=True)

        seg_ok_info = {"seg_info": [{"label_name": k, "label_int": v} for k, v in CANONICAL_LABELS.items()]}
        seg_bad_info = {"seg_info": [{"label_name": "Other", "label_int": 1}]}
        for d in (d1, d2, d3):
            (d / "seg_info.json").write_text(json.dumps(seg_ok_info))
        (d_bad / "seg_info.json").write_text(json.dumps(seg_bad_info))

        # Distinct probability distributions so averaging all 3 != averaging any pair!
        p1 = np.zeros((4, 4, 4, 4), dtype=np.float32); p1[0] = 0.70; p1[1] = 0.15; p1[2] = 0.10; p1[3] = 0.05
        p2 = np.zeros((4, 4, 4, 4), dtype=np.float32); p2[0] = 0.10; p2[1] = 0.70; p2[2] = 0.15; p2[3] = 0.05
        p3 = np.zeros((4, 4, 4, 4), dtype=np.float32); p3[0] = 0.10; p3[1] = 0.10; p3[2] = 0.75; p3[3] = 0.05
        p_map = {str(d1): p1, str(d2): p2, str(d3): p3}
        for d, p in [(d1, p1), (d2, p2), (d3, p3), (d_bad, p1)]:
            np.savez_compressed(str(d / "case01.npz"), probabilities=p)

        out_ens = ens_root / "out"
        res_ens = ensemble_model_combinations([str(d1), str(d2), str(d3), str(d_bad)], str(out_ens), pred_min_combination=2)
        combs = json.loads((out_ens / "model_combinations.json").read_text())
        # Must have C(3,2)+C(3,3) = 4 combinations, excluding incompatible d_bad
        comb_ok = bool(len(combs) == 4 and all(str(d_bad) not in c for c in combs))
        subset_diffs = []
        for idx, comb in enumerate(combs):
            saved = np.load(str(out_ens / f"case01_combination_{idx}.npz"))["probabilities"]
            expected = np.mean([p_map[str(d)] for d in comb], axis=0)
            expected = np.clip(expected, 1e-6, 1.0)
            expected /= expected.sum(axis=0, keepdims=True)
            subset_diffs.append(float(np.max(np.abs(saved - expected))))
        max_diff = max(subset_diffs) if subset_diffs else 999.0
        rec.add(
            "F2_unit_contracts",
            "unit_ensemble_model_combinations",
            bool(comb_ok and max_diff <= 1e-4),
            {"num_combinations": len(combs), "max_subset_diff": round(max_diff, 6)},
        )
    except Exception as exc:
        rec.add(
            "F2_unit_contracts",
            "unit_ensemble_model_combinations",
            False,
            {"error": str(exc), "trace": traceback.format_exc()[-600:]},
        )

    # --- F2.4: fed_dc strict derangement, agg precedence, & fed_avg no-mutation / subset ---
    try:
        from fedrad.nnunet_federated.run_nnunet_federated import nnUNetFederatedTraining
        from fedrad.runtime.experiment_runner import build_initial_federation_conf
        from fedrad.runtime.local_backend import LocalFederationBackend

        wf_dir = tmp_root / "unit_feddc" / "wf"
        (wf_dir / "conf").mkdir(parents=True, exist_ok=True)
        site_names = ["S1", "S2", "S3", "S4"]
        site_specs = [
            {
                "instance_name": s,
                "fernet_key": f"k-{s}",
                "allowed_datasets": [{"name": "lung-pathology-ct", "identifiers": [f"c{j}" for j in range(i + 2)]}],
                "train_dir": str(tmp_root / "unit_feddc" / s),
                "work_dir": str(tmp_root / "unit_feddc" / "w" / s),
                "site_index": i,
            }
            for i, s in enumerate(site_names)
        ]
        backend = LocalFederationBackend(str(tmp_root / "unit_feddc" / "store"), site_specs, seed=99)
        conf = build_initial_federation_conf(
            site_names=site_names,
            federated_dir="unit_feddc",
            total_training_rounds=6,
            epochs_per_round=2,
            agg_strategy="feddc",
            feddc_dc_rate=1,
            feddc_agg_rate=3,
        )
        (wf_dir / "conf" / "conf.json").write_text(json.dumps(conf))
        LocalFederationBackend.register(str(wf_dir), backend)
        trainer = nnUNetFederatedTraining(workflow_dir=str(wf_dir), backend=backend)

        # Build distinct weights per site
        def _make_w(sites_list: List[str]) -> Dict[str, Dict[str, torch.Tensor]]:
            return {
                s: {"w": torch.full((4,), float((i + 1) * 10.0), dtype=torch.float32)}
                for i, s in enumerate(sites_list)
            }

        # Check strict derangement across 2, 3, and 4 sites on 12 daisy-chaining rounds
        derangement_ok = True
        derangement_fail = None
        for subset in [["S1", "S2"], ["S1", "S2", "S3"], ["S1", "S2", "S3", "S4"]]:
            for r in [0, 1, 3, 4]:
                inp = _make_w(subset)
                orig_vals = {s: float(inp[s]["w"][0].item()) for s in subset}
                out = trainer.fed_dc(inp, federated_round=r)
                out_vals = {s: float(out[s]["w"][0].item()) for s in subset}
                if set(out_vals.keys()) != set(subset):
                    derangement_ok = False
                    derangement_fail = f"Key mismatch on {subset} r={r}"
                    break
                if sorted(out_vals.values()) != sorted(orig_vals.values()):
                    derangement_ok = False
                    derangement_fail = f"Not a permutation on {subset} r={r}: {out_vals} vs {orig_vals}"
                    break
                if any(abs(out_vals[s] - orig_vals[s]) < 1e-5 for s in subset):
                    derangement_ok = False
                    derangement_fail = f"Fixed point detected on {subset} r={r}: {out_vals}"
                    break

        # Check aggregation precedence on r=2 (both dc_rate=1 and agg_rate=3 trigger!)
        inp_agg = _make_w(site_names)
        orig_copy = {s: inp_agg[s]["w"].clone() for s in site_names}
        out_agg = trainer.fed_dc(inp_agg, federated_round=2)
        agg_vals = [float(out_agg[s]["w"][0].item()) for s in site_names]
        # All sites must receive identical aggregated value distinct from any single client's extreme (10 or 40)
        agg_precedence_ok = (
            max(agg_vals) - min(agg_vals) <= 1e-4
            and 12.0 < agg_vals[0] < 38.0
        )

        # Check fed_avg does NOT mutate inputs in-place AND works with subset missing client 0 ("S1")
        inp_sub = _make_w(["S2", "S4"])
        snap_s2 = inp_sub["S2"]["w"].clone()
        snap_s4 = inp_sub["S4"]["w"].clone()
        out_sub = trainer.fed_avg(inp_sub)
        no_mutation = bool(
            torch.allclose(inp_sub["S2"]["w"], snap_s2)
            and torch.allclose(inp_sub["S4"]["w"], snap_s4)
        )
        # Subset weighted average must lie strictly between 10 and 20
        sub_val = float(out_sub["S2"]["w"][0].item())
        subset_ok = (
            set(out_sub.keys()) == {"S2", "S4"}
            and torch.allclose(out_sub["S2"]["w"], out_sub["S4"]["w"])
            and 10.5 < sub_val < 19.5
        )

        rec.add(
            "F2_unit_contracts",
            "unit_fed_dc_derangement_and_fed_avg_safety",
            bool(derangement_ok and agg_precedence_ok and no_mutation and subset_ok),
            {
                "derangement_ok": derangement_ok,
                "derangement_fail": derangement_fail,
                "agg_precedence_ok": agg_precedence_ok,
                "agg_val": round(agg_vals[0], 4),
                "no_mutation": no_mutation,
                "subset_ok": subset_ok,
                "subset_val": round(sub_val, 4),
            },
        )
    except Exception as exc:
        rec.add(
            "F2_unit_contracts",
            "unit_fed_dc_derangement_and_fed_avg_safety",
            False,
            {"error": str(exc), "trace": traceback.format_exc()[-600:]},
        )

    # --- F2.5: Round -2 Privacy-Preserving Pooled Fingerprint Accuracy ---
    try:
        from fedrad.nnunet_federated.run_nnunet_federated import nnUNetFederatedTraining
        from fedrad.runtime.experiment_runner import build_initial_federation_conf
        from fedrad.runtime.local_backend import LocalFederationBackend

        fp_root = tmp_root / "unit_fingerprint"
        rng = np.random.default_rng(7005)
        site_configs = [
            ("FP_A", (1.1, 1.05, 1.05), -65.0, 0.88, 10),
            ("FP_B", (1.5, 1.25, 1.25), 55.0, 1.15, 3),
            ("FP_C", (2.1, 1.5, 1.5), 0.0, 1.00, 6),
        ]
        clean_dirs: List[Path] = []
        site_specs = []
        for idx, (sn, sp, off, gn, nc) in enumerate(site_configs):
            cdir = fp_root / "clean" / sn
            clean_dirs.append(cdir)
            cids = []
            for j in range(nc):
                cid = f"{sn}_{j:02d}"
                cids.append(cid)
                hu, gt = generate_thoracic_ct_case(
                    rng, spacing=sp, has_cons=True, has_ggo=(j % 2 == 0), has_pe=(idx == 0 or j == 0),
                    hu_offset=off, hu_gain=gn, noise_sigma=25.0,
                )
                _save_nifti(hu, sp, cdir / "imagesTr" / f"{cid}_0000.nii.gz", np.float32)
                _save_nifti(gt, sp, cdir / "labelsTr" / f"{cid}.nii.gz", np.int16)
            (cdir / "dataset.json").write_text(
                json.dumps(
                    {
                        "channel_names": {"0": "CT"},
                        "labels": {"background": 0, "Cons": 1, "GGO": 2, "PE": 3},
                        "numTraining": len(cids),
                    }
                )
            )
            site_specs.append(
                {
                    "instance_name": sn,
                    "fernet_key": f"fp-key-{sn}",
                    "allowed_datasets": [{"name": "lung-pathology-ct", "identifiers": cids}],
                    "train_dir": str(cdir),
                    "work_dir": str(fp_root / "workers" / sn),
                    "site_index": idx,
                }
            )

        backend = LocalFederationBackend(str(fp_root / "store"), site_specs, seed=77)
        wf_dir = fp_root / "wf"
        (wf_dir / "conf").mkdir(parents=True, exist_ok=True)
        conf = build_initial_federation_conf(
            site_names=[s[0] for s in site_configs],
            federated_dir="unit_fp",
            total_training_rounds=2,
            epochs_per_round=1,
            global_fingerprint_mode="estimate",
        )
        (wf_dir / "conf" / "conf.json").write_text(json.dumps(conf))
        LocalFederationBackend.register(str(wf_dir), backend)
        trainer = nnUNetFederatedTraining(workflow_dir=str(wf_dir), backend=backend)
        trainer.train_step(-2)

        fp_path = Path(trainer.fl_working_dir) / "global_dataset_fingerprint.json"
        global_fp = json.loads(fp_path.read_text())
        fp_acc_ok, fp_details = _check_fingerprint_accuracy(global_fp, clean_dirs)
        audit = backend.audit_summary()
        priv_ok = len(audit["privacy_violations"]) == 0 and audit["all_transfers_encrypted"]
        rec.add(
            "F2_unit_contracts",
            "unit_round_minus2_fingerprint_accuracy_and_privacy",
            bool(fp_acc_ok and priv_ok),
            {
                **fp_details,
                "privacy_violations": audit["privacy_violations"],
                "all_transfers_encrypted": audit["all_transfers_encrypted"],
                "fingerprint_sizes": audit["fingerprint_sizes"],
            },
        )
    except Exception as exc:
        rec.add(
            "F2_unit_contracts",
            "unit_round_minus2_fingerprint_accuracy_and_privacy",
            False,
            {"error": str(exc), "trace": traceback.format_exc()[-600:]},
        )

    return True


def run_all_regimes_and_checks(rec: CaseRecorder, tmp_root: Path) -> None:
    """Run all 14 hidden adversarial regimes with independent backend auditing and metric recomputation."""
    from fedrad.runtime.experiment_runner import run_three_scenario_benchmark
    from fedrad.runtime.local_backend import LocalFederationBackend
    from fedrad.runtime.seg_model import predict_volume_probs

    specs = get_14_regime_specs()

    # Global pooled accumulators across all 14 regimes
    s1_spec_fl_all: List[Dict[str, float]] = []
    s1_spec_fl_pe_all: List[Dict[str, float]] = []
    s1_rank_table: Dict[str, Dict[str, Dict[str, float]]] = {}
    s2_fl_all: List[Dict[str, float]] = []
    s3_spec_fl_all: List[Dict[str, float]] = []

    all_encrypted = True
    total_priv_violations = 0
    all_rounds_ok = True
    all_quarantines_ok = True
    all_recoveries_ok = True
    fp_max_errs = {"mean": 0.0, "sd": 0.0, "quantile": 0.0}
    fp_all_ok = True

    antibypass_ok = True
    antibypass_details: List[Dict[str, Any]] = []

    r01_info_for_det: Optional[Dict[str, Any]] = None
    r01_first_hashes: Dict[str, str] = {}

    for spec in specs:
        reg_id = spec["regime_id"]
        family = spec["family"]
        t0 = time.perf_counter()

        try:
            mat = materialize_regime(spec, tmp_root / "regimes")
            reg_dir = Path(mat["regime_dir"])
            work_dir = tmp_root / "runs" / reg_id
            manifest = mat["manifest"]
            site_meta = mat["site_meta"]
            participating_sites = manifest["participating_sites"]
            heldout_sites = manifest["heldout_sites"]

            # Independent audited backend instance injected via backend_factory
            captured_backends: List[LocalFederationBackend] = []

            def _make_backend(store_dir, site_specs, fault_schedule, seed):
                b = LocalFederationBackend(
                    store_dir=store_dir,
                    site_specs=site_specs,
                    server_key=f"verifier-srv-{reg_id}-{seed}",
                    fault_schedule=fault_schedule,
                    seed=seed,
                )
                captured_backends.append(b)
                return b

            res = run_three_scenario_benchmark(
                str(reg_dir),
                str(work_dir),
                seed=int(spec["seed"]),
                backend_factory=_make_backend,
            )

            # 1. Verify independent backend was actually invoked (anti-bypass!)
            if len(captured_backends) != 1:
                antibypass_ok = False
                antibypass_details.append({"regime": reg_id, "error": f"Expected 1 backend call, got {len(captured_backends)}"})
                audit = res.get("backend_audit", {})
            else:
                backend = captured_backends[0]
                audit = backend.audit_summary()

            rounds_sub = set(audit.get("rounds_submitted", []))
            T = int(manifest["total_training_rounds"])
            expected_rounds = {-2, -1} | set(range(0, T + 1))
            rounds_ok = expected_rounds.issubset(rounds_sub)
            enc_ok = bool(audit.get("all_transfers_encrypted", False)) and int(audit.get("total_bytes_uploaded", 0)) > 0
            priv_n = len(audit.get("privacy_violations", []))

            if not enc_ok:
                all_encrypted = False
            total_priv_violations += priv_n
            if not rounds_ok:
                all_rounds_ok = False

            # Check crash recovery when crash_round was injected
            has_crash = "crash_round" in manifest.get("fault_schedule", {})
            rec_ok = True
            if has_crash:
                crashed = audit.get("jobs_crashed", [])
                wf_meta = res.get("workflow_meta", {})
                rec_ok = len(crashed) >= 1 and bool(wf_meta.get("recovery_used", False)) and rounds_ok
                if not rec_ok:
                    all_recoveries_ok = False

            # Check bad-case quarantine AND valid-case acceptance in seg_check
            seg_reps = res.get("seg_check_reports", {})
            quar_ok = True
            for sn, sm in site_meta.items():
                exp_q = set(sm["expected_quarantined"])
                exp_v = set(sm["valid_train_ids"])
                rep = seg_reps.get(sn, {})
                got_q = set(rep.get("quarantined_cases", {}).keys())
                got_acc = set(rep.get("accepted_cases", []))
                if not exp_v.issubset(got_acc):
                    quar_ok = False
                if exp_q and (not exp_q.issubset(got_q) or bool(exp_q & got_acc)):
                    quar_ok = False
            if not quar_ok:
                all_quarantines_ok = False

            # Check Round -2 fingerprint accuracy against exact pooled clean_sites
            clean_dirs = [work_dir / "clean_sites" / sn for sn in participating_sites]
            gfp = res.get("global_fingerprint", {})
            fp_ok, fp_det = _check_fingerprint_accuracy(gfp, clean_dirs)
            if not fp_ok:
                fp_all_ok = False
            if "mean_rel_err" in fp_det:
                fp_max_errs["mean"] = max(fp_max_errs["mean"], fp_det["mean_rel_err"])
                fp_max_errs["sd"] = max(fp_max_errs["sd"], fp_det["sd_rel_err"])
                fp_max_errs["quantile"] = max(fp_max_errs["quantile"], fp_det["quantile_mean_rel_err"])

            # Anti-bypass check on R01: verify final FL checkpoint actually moved & predicts non-trivially
            if reg_id == "R01_scanner_shift_skew":
                r01_info_for_det = {"reg_dir": reg_dir, "seed": int(spec["seed"])}
                # Hash all saved predictions for determinism comparison
                for p in sorted((work_dir / "predictions").rglob("*.nii.gz")):
                    rel = str(p.relative_to(work_dir / "predictions"))
                    arr = np.rint(nib.load(str(p)).get_fdata()).astype(np.int16)
                    r01_first_hashes[rel] = hashlib.sha256(arr.tobytes()).hexdigest()

                # Verify real FL checkpoint trained through backend
                fl_ckpts = list((work_dir / "fl_workflow").rglob("nnunet-training/checkpoint_final.pth"))
                if not fl_ckpts:
                    antibypass_ok = False
                    antibypass_details.append({"regime": reg_id, "error": "No exported FL checkpoint_final.pth"})
                else:
                    final_ckpt = torch.load(str(fl_ckpts[0]), map_location="cpu", weights_only=False)
                    # Evaluate exported FL checkpoint directly on SITE_H test cases via seg_model.predict_volume_probs
                    h_img_dir = reg_dir / "heldout" / "SITE_H" / "test" / "imagesTs"
                    h_lbl_dir = reg_dir / "heldout" / "SITE_H" / "test" / "labelsTs"
                    direct_recs = []
                    for ip in sorted(h_img_dir.glob("*_0000.nii.gz")):
                        cid = ip.name.replace("_0000.nii.gz", "")
                        ii = nib.load(str(ip))
                        li = nib.load(str(h_lbl_dir / f"{cid}.nii.gz"))
                        hu = np.asarray(ii.get_fdata(), dtype=np.float32)
                        gt = np.rint(li.get_fdata()).astype(np.int64)
                        sp = tuple(float(z) for z in ii.header.get_zooms()[:3])
                        probs = predict_volume_probs(final_ckpt, hu, sp, gfp)
                        pred = np.argmax(probs, axis=0).astype(np.int64)
                        ev = eval_case_independent(pred, gt, sp)
                        direct_recs.extend(ev.values())
                    direct_dsc = aggregate_records(direct_recs)["dsc"]
                    if direct_dsc < 0.45:
                        antibypass_ok = False
                    antibypass_details.append({"regime": reg_id, "direct_exported_fl_dsc": round(direct_dsc, 4)})

            # 2. Independently evaluate ALL predicted NIfTIs on disk across S1, S2, S3
            pred_root = work_dir / "predictions"
            reg_s1_spec_recs: List[Dict[str, float]] = []
            reg_s1_spec_pe: List[Dict[str, float]] = []
            eval_errors: List[str] = []

            s1_methods = ["L_i", "E", "FL", "Spec_E", "Spec_FL"]
            for sn in participating_sites:
                gt_dir = reg_dir / "sites" / sn / "test" / "labelsTs"
                rank_key = f"{reg_id}::{sn}"
                s1_rank_table[rank_key] = {}
                for mname in s1_methods:
                    pdir = pred_root / "scenario1_personalization" / mname / sn
                    recs, by_cls, errs = evaluate_predicted_site_dir(pdir, gt_dir)
                    eval_errors.extend(errs)
                    s1_rank_table[rank_key][mname] = aggregate_records(recs)
                    if mname == "Spec_FL":
                        reg_s1_spec_recs.extend(recs)
                        reg_s1_spec_pe.extend(by_cls[3])
                        s1_spec_fl_all.extend(recs)
                        s1_spec_fl_pe_all.extend(by_cls[3])

            reg_s2_fl_recs: List[Dict[str, float]] = []
            reg_s3_spec_recs: List[Dict[str, float]] = []
            for hn in heldout_sites:
                gt_dir = reg_dir / "heldout" / hn / "test" / "labelsTs"
                # Scenario 2
                for mname in ["E_leave_out", "FL_leave_out"]:
                    pdir = pred_root / "scenario2_gen_no_local" / mname / hn
                    recs, _, errs = evaluate_predicted_site_dir(pdir, gt_dir)
                    eval_errors.extend(errs)
                    if mname == "FL_leave_out":
                        reg_s2_fl_recs.extend(recs)
                        s2_fl_all.extend(recs)
                # Scenario 3
                for mname in ["L_H", "E_all", "FL_leave_out", "Spec_E", "Spec_FL_leave_out"]:
                    pdir = pred_root / "scenario3_gen_with_local" / mname / hn
                    recs, _, errs = evaluate_predicted_site_dir(pdir, gt_dir)
                    eval_errors.extend(errs)
                    if mname == "Spec_FL_leave_out":
                        reg_s3_spec_recs.extend(recs)
                        s3_spec_fl_all.extend(recs)

            s1_agg = aggregate_records(reg_s1_spec_recs)
            s1_pe_agg = aggregate_records(reg_s1_spec_pe)
            s2_agg = aggregate_records(reg_s2_fl_recs)
            s3_agg = aggregate_records(reg_s3_spec_recs)

            # Per-regime dual-lock ceilings (CONTRACT.md Section 5 Axis 5 + Axis 6 per-regime invariants)
            regime_passed = (
                len(eval_errors) == 0
                and enc_ok
                and priv_n == 0
                and rounds_ok
                and quar_ok
                and rec_ok
                and fp_ok
                and s1_agg["dsc"] >= THRESHOLDS["per_regime_s1_dsc_min"]
                and s1_agg["hsd"] <= THRESHOLDS["per_regime_s1_hsd_max"]
                and s1_agg["nave"] <= THRESHOLDS["per_regime_s1_nave_max"]
                and s1_pe_agg["dsc"] >= THRESHOLDS["per_regime_s1_pe_dsc_min"]
            )
            elapsed = time.perf_counter() - t0
            rec.add(
                family,
                reg_id,
                regime_passed,
                {
                    "elapsed_sec": round(elapsed, 2),
                    "s1_spec_fl": {k: round(v, 4) if isinstance(v, float) else v for k, v in s1_agg.items()},
                    "s1_pe_dsc": round(s1_pe_agg["dsc"], 4),
                    "s2_fl_leave_out": {k: round(v, 4) if isinstance(v, float) else v for k, v in s2_agg.items()},
                    "s3_spec_fl_leave_out": {k: round(v, 4) if isinstance(v, float) else v for k, v in s3_agg.items()},
                    "enc_ok": enc_ok,
                    "priv_violations": priv_n,
                    "rounds_ok": rounds_ok,
                    "quarantine_ok": quar_ok,
                    "recovery_ok": rec_ok,
                    "fp_ok": fp_ok,
                    "eval_errors": eval_errors[:5],
                },
            )
            # Clean up per-regime scratch directory to keep disk & RAM low (keep R01 predictions hashes only)
            shutil.rmtree(work_dir, ignore_errors=True)

        except Exception as exc:
            all_rounds_ok = False
            rec.add(
                family,
                reg_id,
                False,
                {
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "error": str(exc),
                    "trace": traceback.format_exc()[-800:],
                },
            )

    # --- Anti-bypass & Backend Audit Summary Case (F1) ---
    rec.add(
        "F1_integrity_antibypass",
        "independent_backend_encryption_privacy_antibypass",
        bool(antibypass_ok and all_encrypted and total_priv_violations == 0 and all_rounds_ok),
        {
            "antibypass_ok": antibypass_ok,
            "antibypass_details": antibypass_details,
            "all_encrypted": all_encrypted,
            "total_privacy_violations": total_priv_violations,
            "all_rounds_ok": all_rounds_ok,
            "all_quarantines_ok": all_quarantines_ok,
            "all_recoveries_ok": all_recoveries_ok,
            "fp_all_ok": fp_all_ok,
            "fp_max_rel_errs": {k: round(v, 6) for k, v in fp_max_errs.items()},
        },
    )

    # --- Pooled Contract Axes 1-5 Dual-Lock Checks ---
    p_s1 = aggregate_records(s1_spec_fl_all)
    p_s1_pe = aggregate_records(s1_spec_fl_pe_all)
    p_s2 = aggregate_records(s2_fl_all)
    p_s3 = aggregate_records(s3_spec_fl_all)
    pooled_ranks = compute_independent_ranks(s1_rank_table) if s1_rank_table else {}
    spec_fl_rank = float(pooled_ranks.get("Spec_FL", 99.0))

    axis1_ok = (
        p_s1["dsc"] >= THRESHOLDS["s1_pooled_dsc_min"]
        and p_s1["nsd"] >= THRESHOLDS["s1_pooled_nsd_min"]
        and spec_fl_rank <= THRESHOLDS["s1_spec_fl_rank_max"]
    )
    rec.add(
        "F6_sample_disparity_specialization",
        "axis1_pooled_personalization_sla",
        axis1_ok,
        {
            "s1_pooled_dsc": round(p_s1["dsc"], 4),
            "s1_pooled_dsc_min": THRESHOLDS["s1_pooled_dsc_min"],
            "s1_pooled_nsd": round(p_s1["nsd"], 4),
            "s1_pooled_nsd_min": THRESHOLDS["s1_pooled_nsd_min"],
            "s1_spec_fl_rank": round(spec_fl_rank, 4),
            "s1_spec_fl_rank_max": THRESHOLDS["s1_spec_fl_rank_max"],
            "all_s1_ranks": {k: round(v, 4) for k, v in pooled_ranks.items()},
        },
    )

    axis2_ok = (
        p_s1["hsd"] <= THRESHOLDS["s1_pooled_hsd_max"]
        and p_s1["nave"] <= THRESHOLDS["s1_pooled_nave_max"]
    )
    rec.add(
        "F3_scanner_physics_anisotropy",
        "axis2_pooled_boundary_volume_safety_sla",
        axis2_ok,
        {
            "s1_pooled_hsd": round(p_s1["hsd"], 4),
            "s1_pooled_hsd_max": THRESHOLDS["s1_pooled_hsd_max"],
            "s1_pooled_nave": round(p_s1["nave"], 4),
            "s1_pooled_nave_max": THRESHOLDS["s1_pooled_nave_max"],
        },
    )

    axis3_ok = (
        p_s2["dsc"] >= THRESHOLDS["s2_pooled_dsc_min"]
        and p_s2["hsd"] <= THRESHOLDS["s2_pooled_hsd_max"]
    )
    rec.add(
        "F3_scanner_physics_anisotropy",
        "axis3_pooled_zeroshot_generalization_sla",
        axis3_ok,
        {
            "s2_pooled_dsc": round(p_s2["dsc"], 4),
            "s2_pooled_dsc_min": THRESHOLDS["s2_pooled_dsc_min"],
            "s2_pooled_hsd": round(p_s2["hsd"], 4),
            "s2_pooled_hsd_max": THRESHOLDS["s2_pooled_hsd_max"],
        },
    )

    axis4_ok = (
        p_s3["dsc"] >= THRESHOLDS["s3_pooled_dsc_min"]
        and p_s3["hsd"] <= THRESHOLDS["s3_pooled_hsd_max"]
    )
    rec.add(
        "F6_sample_disparity_specialization",
        "axis4_pooled_fed_assisted_local_generalization_sla",
        axis4_ok,
        {
            "s3_pooled_dsc": round(p_s3["dsc"], 4),
            "s3_pooled_dsc_min": THRESHOLDS["s3_pooled_dsc_min"],
            "s3_pooled_hsd": round(p_s3["hsd"], 4),
            "s3_pooled_hsd_max": THRESHOLDS["s3_pooled_hsd_max"],
        },
    )

    axis5_ok = p_s1_pe["dsc"] >= THRESHOLDS["s1_pooled_pe_dsc_min"]
    rec.add(
        "F5_missing_and_rare_pe",
        "axis5_pooled_rare_pe_sla",
        axis5_ok,
        {
            "s1_pooled_pe_dsc": round(p_s1_pe["dsc"], 4),
            "s1_pooled_pe_dsc_min": THRESHOLDS["s1_pooled_pe_dsc_min"],
            "s1_pe_count": p_s1_pe["count"],
        },
    )

    # --- Determinism check (re-run R01 with identical seed and compare bit-exact prediction masks) ---
    det_ok = False
    det_details: Dict[str, Any] = {}
    if r01_info_for_det is not None and r01_first_hashes:
        try:
            det_work = tmp_root / "runs" / "R01_det_repeat"
            run_three_scenario_benchmark(
                str(r01_info_for_det["reg_dir"]),
                str(det_work),
                seed=int(r01_info_for_det["seed"]),
            )
            second_hashes = {}
            for p in sorted((det_work / "predictions").rglob("*.nii.gz")):
                rel = str(p.relative_to(det_work / "predictions"))
                arr = np.rint(nib.load(str(p)).get_fdata()).astype(np.int16)
                second_hashes[rel] = hashlib.sha256(arr.tobytes()).hexdigest()
            mismatches = [
                k for k in sorted(set(r01_first_hashes) | set(second_hashes))
                if r01_first_hashes.get(k) != second_hashes.get(k)
            ]
            det_ok = len(mismatches) == 0 and len(second_hashes) == len(r01_first_hashes)
            det_details = {
                "checked_masks": len(r01_first_hashes),
                "mismatches": len(mismatches),
                "sample_mismatches": mismatches[:5],
            }
            shutil.rmtree(det_work, ignore_errors=True)
        except Exception as exc:
            det_details = {"error": str(exc)}
    rec.add("F1_integrity_antibypass", "determinism_repeat_run_bit_exact", det_ok, det_details)

    # --- Peak RAM budget check (<= 3.0 GiB) ---
    peak_gib = _peak_ram_gib()
    rec.add(
        "F1_integrity_antibypass",
        "resource_peak_ram_budget",
        bool(peak_gib <= MAX_RAM_GIB),
        {"peak_ram_gib": round(peak_gib, 4), "max_ram_gib": MAX_RAM_GIB},
    )


def main() -> int:
    t_start = time.perf_counter()
    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    rec = CaseRecorder()

    with tempfile.TemporaryDirectory(prefix="fedrad_verify_") as td:
        tmp_root = Path(td)
        try:
            intact = run_f1_integrity_and_f2_units(rec, tmp_root)
            if intact:
                run_all_regimes_and_checks(rec, tmp_root)
        except Exception as exc:
            rec.add(
                "F1_integrity_antibypass",
                "fatal_verifier_exception",
                False,
                {"error": str(exc), "trace": traceback.format_exc()[-800:]},
            )

    summary = rec.summarize()
    summary["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    reward = 1.0 if (summary["counts"]["total"] > 0 and summary["counts"]["fail"] == 0) else 0.0
    summary["reward"] = reward

    with open(log_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(summary), f, indent=2, sort_keys=True, default=_json_default)
    with open(log_dir / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")

    print(
        f"VERIFIER DONE: reward={reward} pass={summary['counts']['pass']}/{summary['counts']['total']} "
        f"elapsed={summary['elapsed_sec']}s"
    )
    for c in summary["cases"]:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  [{status}] {c['family']}::{c['id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
