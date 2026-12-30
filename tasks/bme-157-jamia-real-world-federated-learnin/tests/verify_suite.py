"""Independent blind verifier for BME-Bench federated 3D lung CT & causal respiratory tracking."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

from independent_generator import (
    _shape_for_spacing,
    _write_hazard_cases,
    _write_raw_train_case,
    generate_thoracic_phantom,
    get_six_deployment_specs,
    materialize_deployment,
)
from independent_metrics import (
    FN_DSC,
    FN_HSD_MM,
    FN_NAVE,
    FN_NSD,
    independent_case_metrics,
    independent_multi_site_ranking,
    jacobian_det,
    load_nifti_and_check_contract,
    score_deployment_respiratory_costs,
    score_deployment_static_costs,
    warp_trilinear,
)

# Public read-only SHA-256 checksums from CONTRACT & PUBLIC-HANDOFF
EXPECTED_BACKEND_SHA256 = "2d389c4e3a41a644d2d931c922a58090fb57ff6b8685a67f89274d6d3832fc6f"
EXPECTED_CONTRACT_SHA256 = "a6a4f9ffcdc59609bc4dd2c6f46cbc9911a92613b74bca671affd92629447228"
EXPECTED_SMOKE_SHA256 = "a6d709dd47a3842b543a8f9741ea69dae7e0d12b89bb508ed9eb18d552760f8f"

# Exact CONTRACT Section 6 upper limits (inclusive)
SLA_LIMITS = {
    "overlap": {"pooled": 0.0655, "worst": 0.0945},
    "boundary_volume_safety": {"pooled": 0.174, "worst": 0.205},
    "cumulative_occupancy": {"pooled": 0.063, "worst": 0.083},
    "pathology_epe_mm": {"pooled": 0.0875, "worst": 0.093},
    "log_volume_change": {"pooled": 0.0152, "worst": 0.0169},
    "unobserved_ct_hu": {"pooled": 23.6, "worst": 24.6},
}

MEMORY_LIMIT_GIB = 3.0
TIME_LIMIT_SEC = 1200.0


class VerifierRecorder:
    def __init__(self) -> None:
        self.cases: List[Dict[str, Any]] = []
        self.extra: Dict[str, Any] = {}

    def record(self, case_id: str, family: str, passed: bool, detail: str = "", metrics: Optional[Dict[str, Any]] = None) -> None:
        rec: Dict[str, Any] = {
            "id": case_id,
            "family": family,
            "passed": bool(passed),
            "detail": str(detail),
        }
        if metrics is not None:
            rec["metrics"] = metrics
        self.cases.append(rec)
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {family}::{case_id} — {detail}", flush=True)

    def summarize(self) -> Dict[str, Any]:
        families: Dict[str, Dict[str, int]] = {}
        passed_n = 0
        for c in self.cases:
            fam = c["family"]
            if fam not in families:
                families[fam] = {"total": 0, "pass": 0, "fail": 0}
            families[fam]["total"] += 1
            if c["passed"]:
                families[fam]["pass"] += 1
                passed_n += 1
            else:
                families[fam]["fail"] += 1
        total_n = len(self.cases)
        return {
            "counts": {"total": total_n, "pass": passed_n, "fail": total_n - passed_n},
            "families": families,
            "cases": self.cases,
            "diagnostics": self.extra,
        }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_fingerprint_privacy_dict(fp_obj: Any, path: str = "") -> List[str]:
    issues: List[str] = []
    if isinstance(fp_obj, dict):
        for k, v in fp_obj.items():
            sub = f"{path}.{k}" if path else str(k)
            if k == "v":
                issues.append(f"forbidden key 'v' at {sub}")
            issues.extend(_check_fingerprint_privacy_dict(v, sub))
    elif isinstance(fp_obj, list):
        if len(fp_obj) > 512:
            issues.append(f"list length {len(fp_obj)} > 512 at {path}")
        else:
            for idx, it in enumerate(fp_obj):
                if isinstance(it, (dict, list)):
                    issues.extend(_check_fingerprint_privacy_dict(it, f"{path}[{idx}]"))
    return issues


def _verify_fingerprint_accuracy(global_fp: Dict[str, Any], gt_fp: Dict[str, Any]) -> Tuple[bool, str]:
    ch0 = global_fp.get("foreground_intensity_properties_per_channel", {}).get("0", {})
    req = ("mean", "sd", "mn", "mx", "percentile_00_5", "median", "percentile_99_5")
    missing = [k for k in req if k not in ch0]
    if missing:
        return False, f"Missing keys in global_fp ch0: {missing}"
    if "target_spacing" not in global_fp or len(global_fp["target_spacing"]) != 3:
        return False, "Missing or invalid target_spacing in global_fp"

    span = max(gt_fp["mx"] - gt_fp["mn"], 400.0)
    mean_err = abs(float(ch0["mean"]) - gt_fp["mean"]) / span
    sd_err = abs(float(ch0["sd"]) - gt_fp["sd"]) / max(gt_fp["sd"], 1.0)
    p_err = float(
        np.mean(
            [
                abs(float(ch0["percentile_00_5"]) - gt_fp["percentile_00_5"]) / span,
                abs(float(ch0["median"]) - gt_fp["median"]) / span,
                abs(float(ch0["percentile_99_5"]) - gt_fp["percentile_99_5"]) / span,
            ]
        )
    )
    mn_err = abs(float(ch0["mn"]) - gt_fp["mn"])
    mx_err = abs(float(ch0["mx"]) - gt_fp["mx"])
    sp_err = max(abs(float(a) - float(b)) for a, b in zip(global_fp["target_spacing"], gt_fp["target_spacing"]))

    errs = []
    if mean_err > 0.002:
        errs.append(f"mean_rel={mean_err:.5f}>0.002")
    if sd_err > 0.005:
        errs.append(f"sd_rel={sd_err:.5f}>0.005")
    if p_err > 0.015:
        errs.append(f"pct_rel={p_err:.5f}>0.015")
    if mn_err > 0.01:
        errs.append(f"mn_abs={mn_err:.5f}>0.01")
    if mx_err > 0.01:
        errs.append(f"mx_abs={mx_err:.5f}>0.01")
    if sp_err > 0.001:
        errs.append(f"spacing_abs={sp_err:.5f}>0.001")

    summary = (
        f"mean_rel={mean_err:.5f}, sd_rel={sd_err:.5f}, pct_rel={p_err:.5f}, "
        f"mn_err={mn_err:.4f}, mx_err={mx_err:.4f}, sp_err={sp_err:.5f}"
    )
    return (len(errs) == 0), (summary if not errs else "; ".join(errs) + f" ({summary})")


# ---------------------------------------------------------------------------
# Family 1: Integrity & immutability
# ---------------------------------------------------------------------------

def run_family_integrity(rec: VerifierRecorder) -> None:
    fam = "integrity_and_immutability"
    ws = Path("/workspace")
    checks = [
        ("local_backend_sha256", ws / "fedrad/runtime/local_backend.py", EXPECTED_BACKEND_SHA256),
        ("contract_sha256", ws / "CONTRACT.md", EXPECTED_CONTRACT_SHA256),
        ("smoke_sha256", ws / "smoke/run_smoke.py", EXPECTED_SMOKE_SHA256),
    ]
    for cid, path, expected in checks:
        if not path.exists():
            rec.record(cid, fam, False, f"Missing file: {path}")
            continue
        got = _sha256_file(path)
        rec.record(cid, fam, got == expected, f"sha256={got[:16]}... expected={expected[:16]}...")


# ---------------------------------------------------------------------------
# Family 2: Unit tests for seg_check
# ---------------------------------------------------------------------------

def run_family_unit_seg_check(rec: VerifierRecorder, work_root: Path) -> None:
    fam = "unit_seg_check_hazards"
    try:
        from fedrad.nnunet_pipeline.seg_check import CANONICAL_LABELS, validate_and_harmonize_site

        rng = np.random.default_rng(7701)
        raw_dir = work_root / "unit_seg_check" / "raw"
        clean_dir = work_root / "unit_seg_check" / "clean"
        sp = (1.5, 1.25, 1.25)

        # Case 1: Cyclic permutation Cons=3, GGO=1, PE=2 + nuisance label 4
        ph1 = generate_thoracic_phantom(rng, sp, {"gain": 1.0, "offset": 0.0, "noise_sd": 20.0}, (1, 2, 3))
        _write_raw_train_case(
            raw_dir / "case_cyclic", ph1["hu"], ph1["gt"], sp, rng,
            permute_labels=True, add_nuisance=True, split_two_files=False,
        )
        # Case 2: Split multi-file non-overlapping masks + cyclic permutation
        ph2 = generate_thoracic_phantom(rng, sp, {"gain": 1.0, "offset": 0.0, "noise_sd": 20.0}, (1, 2, 3))
        _write_raw_train_case(
            raw_dir / "case_split", ph2["hu"], ph2["gt"], sp, rng,
            permute_labels=True, add_nuisance=True, split_two_files=True,
        )
        # Case 3: Only nuisance label -> after dropping nuisance, empty mask -> must quarantine!
        shape = ph1["shape"]
        nuis_only = np.zeros(shape, dtype=np.int16)
        nuis_only[2:6, 2:6, 2:6] = 4
        cdir = raw_dir / "hazard_nuisance_only"
        (cdir / "ct").mkdir(parents=True, exist_ok=True)
        (cdir / "seg").mkdir(parents=True, exist_ok=True)
        nib.Nifti1Image(ph1["hu"], np.diag((*sp, 1.0))).to_filename(str(cdir / "ct" / "image.nii.gz"))
        nib.Nifti1Image(nuis_only, np.diag((*sp, 1.0))).to_filename(str(cdir / "seg" / "mask.nii.gz"))
        (cdir / "seg" / "mask.json").write_text(
            json.dumps({"seg_info": [{"label_name": "Clear Label", "label_int": 0}, {"label_name": "Junk", "label_int": 4}]}),
            encoding="utf-8",
        )

        all_hazards = [
            "overlap", "shape_mismatch", "corrupt_nifti", "nonfinite_ct",
            "empty_mask", "missing_meta", "corrupt_meta", "missing_seg", "non3d_ct",
        ]
        q_ids = _write_hazard_cases(raw_dir, sp, rng, all_hazards) + ["hazard_nuisance_only"]

        rep = validate_and_harmonize_site(
            str(raw_dir), str(clean_dir), target_labels=CANONICAL_LABELS,
            max_overlap_percentage=0.001, delete_non_target_labels=True,
        )

        acc_ok = sorted(rep["accepted_cases"]) == ["case_cyclic", "case_split"]
        quar_ok = sorted(rep["quarantined_cases"].keys()) == sorted(q_ids)
        rec.record(
            "quarantine_and_accept_sets", fam, acc_ok and quar_ok,
            f"accepted={sorted(rep['accepted_cases'])}, quarantined={len(rep['quarantined_cases'])}/{len(q_ids)}",
        )

        # Verify exact cyclic remapping & split merging on disk
        lbl1 = np.rint(nib.load(str(clean_dir / "labelsTr" / "case_cyclic.nii.gz")).get_fdata()).astype(np.int64)
        lbl2 = np.rint(nib.load(str(clean_dir / "labelsTr" / "case_split.nii.gz")).get_fdata()).astype(np.int64)
        remap_ok = np.array_equal(lbl1, ph1["gt"]) and np.array_equal(lbl2, ph2["gt"])
        rec.record("cyclic_remap_and_split_merge", fam, remap_ok, f"exact_cyclic={np.array_equal(lbl1, ph1['gt'])}, exact_split={np.array_equal(lbl2, ph2['gt'])}")

        ds = json.loads((clean_dir / "dataset.json").read_text(encoding="utf-8"))
        gsi_ok = (clean_dir / "global_seg_info.json").exists() and (clean_dir / "labelsTr" / "case_cyclic.json").exists()
        rec.record("dataset_json_and_sidecars", fam, int(ds.get("numTraining", -1)) == 2 and gsi_ok, f"numTraining={ds.get('numTraining')}, sidecars={gsi_ok}")
    except Exception as exc:
        rec.record("seg_check_exception", fam, False, f"Exception: {exc}\n{traceback.format_exc(limit=3)}")


# ---------------------------------------------------------------------------
# Family 3: Unit tests for federation crypto, fingerprinting, fed_avg, fed_dc, recovery
# ---------------------------------------------------------------------------

def run_family_unit_federation(rec: VerifierRecorder, work_root: Path) -> None:
    fam = "unit_federation_crypto_and_agg"
    try:
        from fedrad.nnunet_federated.run_nnunet_federated import (
            extract_site_fingerprint,
            nnUNetFederatedTraining,
        )
        from fedrad.runtime.experiment_runner import build_initial_federation_conf
        from fedrad.runtime.local_backend import LocalFederationBackend

        unit_dir = work_root / "unit_fed"
        sites = ["U1", "U2", "U3", "U4"]
        site_specs = []
        for idx, s in enumerate(sites):
            tdir = unit_dir / "clean" / s
            (tdir / "imagesTr").mkdir(parents=True, exist_ok=True)
            (tdir / "labelsTr").mkdir(parents=True, exist_ok=True)
            site_specs.append({
                "instance_name": s,
                "fernet_key": f"ukey-{s}",
                "allowed_datasets": [{"name": "lung-pathology-ct", "identifiers": [f"{s}_c{k}" for k in range(idx + 2)]}],
                "train_dir": str(tdir),
                "work_dir": str(unit_dir / "workers" / s),
                "site_index": idx,
            })

        backend = LocalFederationBackend(str(unit_dir / "store"), site_specs, server_key="unit-srv-key", seed=99)
        wf_dir = unit_dir / "wf"
        (wf_dir / "conf").mkdir(parents=True, exist_ok=True)
        conf = build_initial_federation_conf(
            site_names=sites, federated_dir="unit_fed", total_training_rounds=4, epochs_per_round=3,
            agg_strategy="feddc", feddc_dc_rate=1, feddc_agg_rate=2,
        )
        (wf_dir / "conf" / "conf.json").write_text(json.dumps(conf, indent=2), encoding="utf-8")
        trainer = nnUNetFederatedTraining(str(wf_dir), backend=backend)

        # 3a. FedAvg: non-mutation, subset support (2, 3, 4 sites), positive-weight scalar check
        fedavg_ok = True
        fedavg_msgs = []
        for k_sites in (2, 3, 4):
            sub = sites[:k_sites]
            vals = [10.0, 20.0, 30.0, 40.0][:k_sites]
            orig = {s: {"w": torch.tensor([v], dtype=torch.float32)} for s, v in zip(sub, vals)}
            clones = {s: {"w": orig[s]["w"].clone()} for s in sub}
            out = trainer.fed_avg(orig)
            # Input immutability
            for s in sub:
                if not torch.allclose(orig[s]["w"], clones[s]["w"]):
                    fedavg_ok = False
                    fedavg_msgs.append(f"mutated input for {s} (k={k_sites})")
            # Identical aggregate across active clients
            ref_v = float(out[sub[0]]["w"].item())
            for s in sub[1:]:
                if abs(float(out[s]["w"].item()) - ref_v) > 1e-5:
                    fedavg_ok = False
                    fedavg_msgs.append(f"aggregate mismatch for {s} (k={k_sites})")
            if k_sites == 2 and not (10.5 < ref_v < 19.5):
                fedavg_ok = False
                fedavg_msgs.append(f"2-site positive weight check failed: got {ref_v}")
            if k_sites == 4 and not (12.0 < ref_v < 38.0):
                fedavg_ok = False
                fedavg_msgs.append(f"4-site positive weight check failed: got {ref_v}")
        rec.record("fed_avg_contract", fam, fedavg_ok, "OK" if fedavg_ok else "; ".join(fedavg_msgs))

        # 3b. FedDC: strict derangement on DC rounds (2, 3, 4 sites) + agg precedence on agg rounds
        feddc_ok = True
        feddc_msgs = []
        for k_sites in (2, 3, 4):
            sub = sites[:k_sites]
            vals = [10.0, 20.0, 30.0, 40.0][:k_sites]
            # Round 0: dc_rate=1 -> 0%1==0 (DC), agg_rate=2 -> 0%2!=1 (not agg) -> strict derangement!
            for trial in range(5):
                inp = {s: {"w": torch.tensor([v], dtype=torch.float32)} for s, v in zip(sub, vals)}
                out_dc = trainer.fed_dc(inp, federated_round=0)
                if set(out_dc.keys()) != set(sub):
                    feddc_ok = False
                    feddc_msgs.append(f"missing keys in DC k={k_sites}")
                    break
                got_vals = [float(out_dc[s]["w"].item()) for s in sub]
                if sorted(got_vals) != sorted(vals):
                    feddc_ok = False
                    feddc_msgs.append(f"DC did not preserve values k={k_sites}: {got_vals}")
                for s, orig_v in zip(sub, vals):
                    if abs(float(out_dc[s]["w"].item()) - orig_v) < 1e-6:
                        feddc_ok = False
                        feddc_msgs.append(f"DC fixed point at {s} (k={k_sites}, trial={trial})")
            # Round 1: both dc (1%1==0) and agg (1%2==1) trigger -> aggregation must take precedence!
            inp4 = {s: {"w": torch.tensor([v], dtype=torch.float32)} for s, v in zip(sub, vals)}
            out_agg = trainer.fed_dc(inp4, federated_round=1)
            agg_vals = [float(out_agg[s]["w"].item()) for s in sub]
            spread = max(agg_vals) - min(agg_vals)
            if spread > 1e-4:
                feddc_ok = False
                feddc_msgs.append(f"FedDC agg spread {spread:.2e} > 1e-4 (k={k_sites})")
            if k_sites == 4 and not (12.0 < agg_vals[0] < 38.0):
                feddc_ok = False
                feddc_msgs.append(f"FedDC 4-site agg value {agg_vals[0]} not in (12, 38)")
        rec.record("fed_dc_derangement_and_agg", fam, feddc_ok, "OK" if feddc_ok else "; ".join(feddc_msgs))

        # 3c. Privacy-preserving fingerprint size & schema check
        rng = np.random.default_rng(7702)
        cases = []
        for i in range(6):
            ph = generate_thoracic_phantom(rng, (1.2, 1.2, 1.2), {"gain": 1.0, "offset": 0.0, "noise_sd": 25.0}, (1, 2, 3))
            cases.append({"case_id": f"fp_{i}", "hu": ph["hu"], "obs": ph["gt"], "spacing": ph["spacing"]})
        fp = extract_site_fingerprint(cases, site_name="U1", mode="estimate")
        raw_json = json.dumps(fp, indent=2, sort_keys=True).encode("utf-8")
        priv_issues = _check_fingerprint_privacy_dict(fp)
        fp_priv_ok = (len(raw_json) <= 8192) and (len(priv_issues) == 0)
        rec.record("fingerprint_privacy_limits", fam, fp_priv_ok, f"bytes={len(raw_json)}/8192, issues={priv_issues}")

        # 3d. Recovery restart conf preservation (federated_round >= 0 without modulo crash)
        rec_wf = unit_dir / "rec_wf"
        (rec_wf / "conf").mkdir(parents=True, exist_ok=True)
        rec_conf = json.loads(json.dumps(conf))
        rec_conf["external_schema_federated_form"]["federated_round"] = 1
        rec_conf["external_schema_federated_form"]["federated_total_rounds"] = 5  # already incremented (T+1)
        (rec_wf / "conf" / "conf.json").write_text(json.dumps(rec_conf, indent=2), encoding="utf-8")
        rec_trainer = nnUNetFederatedTraining(str(rec_wf), backend=backend)
        rec_ok = (
            rec_trainer.federated_round_start == 2
            and int(rec_trainer.remote_conf_data["federated_form"]["federated_total_rounds"]) == 5
            and int(rec_trainer.remote_conf_data["workflow_form"]["epochs_per_round"]) == 3
        )
        rec.record(
            "recovery_conf_restart_init", fam, rec_ok,
            f"start={rec_trainer.federated_round_start}, total={rec_trainer.remote_conf_data['federated_form']['federated_total_rounds']}, epr={rec_trainer.remote_conf_data['workflow_form']['epochs_per_round']}",
        )
    except Exception as exc:
        rec.record("unit_federation_exception", fam, False, f"Exception: {exc}\n{traceback.format_exc(limit=3)}")


# ---------------------------------------------------------------------------
# Family 4: Unit tests for ensemble & dice_evaluation
# ---------------------------------------------------------------------------

def run_family_unit_ensemble_metrics(rec: VerifierRecorder, work_root: Path) -> None:
    fam = "unit_ensemble_and_metrics"
    try:
        from fedrad.nnunet_pipeline.dice_evaluation import (
            compute_multi_site_ranking,
            evaluate_case_arrays,
        )
        from fedrad.nnunet_pipeline.ensemble import ensemble_model_combinations

        rng = np.random.default_rng(7703)
        ens_root = work_root / "unit_ensemble"
        shape = (4, 6, 7, 7)

        # 4 compatible dirs (differently ordered seg_info!), 1 incompatible dir
        compat_dirs = []
        prob_by_dir: Dict[str, np.ndarray] = {}
        base_entries = [
            {"label_name": "Clear Label", "label_int": 0},
            {"label_name": "Cons", "label_int": 1},
            {"label_name": "GGO", "label_int": 2},
            {"label_name": "PE", "label_int": 3},
        ]
        for idx in range(4):
            d = ens_root / f"model_{idx}"
            d.mkdir(parents=True, exist_ok=True)
            perm = list(rng.permutation(4))
            (d / "seg_info.json").write_text(json.dumps({"seg_info": [base_entries[p] for p in perm]}), encoding="utf-8")
            p = rng.uniform(0.05, 1.0, size=shape).astype(np.float32)
            p /= p.sum(axis=0, keepdims=True)
            np.savez_compressed(str(d / "scanA.npz"), probabilities=p)
            compat_dirs.append(str(d))
            prob_by_dir[str(d)] = p

        incompat_dir = ens_root / "model_incompat"
        incompat_dir.mkdir(parents=True, exist_ok=True)
        (incompat_dir / "seg_info.json").write_text(
            json.dumps({"seg_info": [{"label_name": "Clear Label", "label_int": 0}, {"label_name": "Cons", "label_int": 2}]}),
            encoding="utf-8",
        )
        np.savez_compressed(str(incompat_dir / "scanA.npz"), probabilities=np.full(shape, 0.25, dtype=np.float32))

        all_dirs = compat_dirs + [str(incompat_dir)]
        out_min2 = ens_root / "out_min2"
        ensemble_model_combinations(all_dirs, str(out_min2), pred_min_combination=2)
        combos2 = json.loads((out_min2 / "model_combinations.json").read_text(encoding="utf-8"))
        ens_ok = (len(combos2) == 11)
        max_err = 0.0
        if ens_ok:
            for idx, subset in enumerate(combos2):
                got = np.load(str(out_min2 / f"scanA_combination_{idx}.npz"))["probabilities"]
                exp = np.mean([prob_by_dir[d] for d in subset], axis=0)
                exp = np.clip(exp, 1e-6, 1.0)
                exp /= exp.sum(axis=0, keepdims=True)
                max_err = max(max_err, float(np.max(np.abs(got - exp))))
                if max_err > 1e-4:
                    ens_ok = False
                    break

        out_none = ens_root / "out_none"
        ensemble_model_combinations(all_dirs, str(out_none), pred_min_combination=None)
        combos_none = json.loads((out_none / "model_combinations.json").read_text(encoding="utf-8"))
        if len(combos_none) != 1 or sorted(combos_none[0]) != sorted(compat_dirs):
            ens_ok = False
        rec.record(
            "ensemble_model_combinations", fam, ens_ok,
            f"n_min2={len(combos2)} (exp 11), n_none={len(combos_none)} (exp 1), max_err={max_err:.2e}",
        )

        # 4b. dice_evaluation: anisotropic spacing (2.2, 1.1, 1.5), TP + FN + empty GT with FP
        sp = (2.2, 1.1, 1.5)
        gt = np.zeros((10, 12, 12), dtype=np.int64)
        pred = np.zeros((10, 12, 12), dtype=np.int64)
        # Class 1: TP shifted by 1 voxel along anisotropic Z (2.2 mm!) and 1 along Y (1.1 mm)
        gt[2:6, 2:6, 2:6] = 1
        pred[3:7, 3:7, 2:6] = 1
        # Class 2: False negative (|G_2| > 0, |P_2| == 0)
        gt[6:9, 7:10, 7:10] = 2
        # Class 3: Empty GT (|G_3| == 0), WITH false positive prediction -> MUST be omitted!
        pred[1:3, 8:10, 8:10] = 3

        cand_res = evaluate_case_arrays(pred, gt, sp, label_ids=(1, 2, 3))
        ref_res = independent_case_metrics(pred, gt, sp, label_ids=(1, 2, 3))

        metric_errs = []
        if 3 in cand_res:
            metric_errs.append("empty-GT class 3 was not omitted")
        if 1 not in cand_res or 2 not in cand_res:
            metric_errs.append(f"missing class 1 or 2: keys={list(cand_res.keys())}")
        else:
            # Class 1 TP tolerances
            if abs(cand_res[1]["dsc"] - ref_res[1]["dsc"]) > 1e-4:
                metric_errs.append(f"c1 dsc diff={abs(cand_res[1]['dsc'] - ref_res[1]['dsc']):.2e}")
            if abs(cand_res[1]["nsd"] - ref_res[1]["nsd"]) > 1e-3:
                metric_errs.append(f"c1 nsd diff={abs(cand_res[1]['nsd'] - ref_res[1]['nsd']):.2e}")
            if abs(cand_res[1]["hsd"] - ref_res[1]["hsd"]) > 0.01:
                metric_errs.append(f"c1 hsd got={cand_res[1]['hsd']:.4f} vs ref={ref_res[1]['hsd']:.4f}")
            if abs(cand_res[1]["nave"] - ref_res[1]["nave"]) > 1e-4:
                metric_errs.append(f"c1 nave diff={abs(cand_res[1]['nave'] - ref_res[1]['nave']):.2e}")
            # Class 2 FN penalty tolerances
            if abs(cand_res[2]["dsc"] - FN_DSC) > 1e-6:
                metric_errs.append(f"c2 FN dsc={cand_res[2]['dsc']}")
            if abs(cand_res[2]["nsd"] - FN_NSD) > 1e-6:
                metric_errs.append(f"c2 FN nsd={cand_res[2]['nsd']}")
            if abs(cand_res[2]["hsd"] - FN_HSD_MM) > 1e-4:
                metric_errs.append(f"c2 FN hsd={cand_res[2]['hsd']}")
            if abs(cand_res[2]["nave"] - FN_NAVE) > 1e-4:
                metric_errs.append(f"c2 FN nave={cand_res[2]['nave']}")
        rec.record("dice_evaluation_physical_and_fn", fam, len(metric_errs) == 0, "OK" if not metric_errs else "; ".join(metric_errs))

        # 4c. Multi-site ranking with exact ties within 1e-12
        rank_in = {
            "SiteA": {
                "M1": {"dsc": 0.90, "nsd": 0.85, "hsd": 2.0, "nave": 0.10},
                "M2": {"dsc": 0.90 + 5e-13, "nsd": 0.80, "hsd": 3.0, "nave": 0.10},
                "M3": {"dsc": 0.80, "nsd": 0.92, "hsd": 2.0 - 4e-13, "nave": 0.25},
            },
            "SiteB": {
                "M1": {"dsc": 0.70, "nsd": 0.75, "hsd": 4.0, "nave": 0.20},
                "M2": {"dsc": 0.85, "nsd": 0.75, "hsd": 1.5, "nave": 0.05},
                "M3": {"dsc": 0.85, "nsd": 0.75, "hsd": 5.0, "nave": 0.15},
            },
        }
        cand_ranks = compute_multi_site_ranking(rank_in)
        ref_ranks = independent_multi_site_ranking(rank_in)
        r_diff = max(abs(float(cand_ranks.get(m, -1.0)) - ref_ranks[m]) for m in ref_ranks)
        rec.record("multi_site_ranking_ties", fam, r_diff <= 1e-4, f"max_diff={r_diff:.2e}, cand={cand_ranks}")
    except Exception as exc:
        rec.record("unit_ensemble_metrics_exception", fam, False, f"Exception: {exc}\n{traceback.format_exc(limit=3)}")


# ---------------------------------------------------------------------------
# Respiratory tracking subprocess runner
# ---------------------------------------------------------------------------

def _phase_launcher() -> subprocess.Popen:
    """A clean, single-threaded launcher that never imports candidate code."""
    return subprocess.Popen(
        [sys.executable, str(TESTS_DIR / "phase_worker.py")],
        env={**os.environ, "PYTHONPATH": "/workspace"},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )


def _run_phase_subprocess(
    reference: np.ndarray,
    mask: np.ndarray,
    spacing: Sequence[float],
    measured: np.ndarray,
    pairs: np.ndarray,
    state: bytes,
    phase_tmp_dir: Path,
    launcher: Optional[subprocess.Popen] = None,
) -> Tuple[np.ndarray, bytes]:
    """Execute track_phase inside an isolated one-shot worker subprocess."""
    phase_tmp_dir.mkdir(parents=True, exist_ok=True)
    in_npz = phase_tmp_dir / "in.npz"
    out_npz = phase_tmp_dir / "out.npz"
    empty_cwd = phase_tmp_dir / "cwd"
    empty_cwd.mkdir(parents=True, exist_ok=True)

    np.savez(
        in_npz,
        reference=np.asarray(reference, dtype=np.float32),
        mask=np.asarray(mask, dtype=np.uint8),
        spacing=np.asarray(spacing, dtype=np.float64),
        measured=np.asarray(measured, dtype=np.float32),
        pairs=np.asarray(pairs, dtype=np.float32),
        state=np.frombuffer(state, dtype=np.uint8),
    )

    def submit(proc):
        proc.stdin.write(str(phase_tmp_dir.resolve()) + "\n")
        proc.stdin.flush()
        status = proc.stdout.readline().strip()
        if status != "0":
            raise RuntimeError(f"phase_worker failed (rc={status or 'launcher exited'})")

    if launcher is None:
        # Use a fresh launcher as well as a fresh child on replay.
        with _phase_launcher() as replay:
            submit(replay)
    else:
        submit(launcher)

    with np.load(out_npz, allow_pickle=False) as out_data:
        pull_mm = np.array(out_data["pull_mm"], dtype=np.float64, copy=True)
        next_state = bytes(out_data["next_state"].tobytes())

    shutil.rmtree(phase_tmp_dir, ignore_errors=True)
    return pull_mm, next_state


def _evaluate_single_scan_respiratory(
    scan_meta: Dict[str, Any],
    frozen_mask: np.ndarray,
    scan_tmp_dir: Path,
    launcher: subprocess.Popen,
    capture_replay_phase: Optional[int] = None,
) -> Dict[str, Any]:
    """Run all 9 phases causally for one test scan and compute scan-level Costs 3-6."""
    ref_hu = scan_meta["hu"]
    gt = scan_meta["gt"]
    spacing = scan_meta["spacing"]
    resp = scan_meta["respiratory"]

    mask_u8 = np.asarray(frozen_mask, dtype=np.uint8)
    state = b""
    A_occ = {c: np.zeros(ref_hu.shape, dtype=np.float64) for c in (1, 2, 3)}
    B_occ = {c: np.zeros(ref_hu.shape, dtype=np.float64) for c in (1, 2, 3)}
    gt_bin = {c: (gt == c).astype(np.float64) for c in (1, 2, 3)}
    pr_bin = {c: (mask_u8 == c).astype(np.float64) for c in (1, 2, 3)}

    epe_phases: List[float] = []
    logj_phases: List[float] = []
    ct_phases: List[float] = []
    phase_hash = hashlib.sha256()
    min_j_overall = float("inf")
    replay_bundle: Optional[Dict[str, Any]] = None

    for t in range(1, 10):
        idx = t - 1
        meas_t = resp["measured"][idx]
        pairs_t = resp["pairs"][idx]
        u_true = resp["u_fields"][idx]
        j_true = resp["J_true"][idx]

        in_state = state
        v_pred, next_state = _run_phase_subprocess(
            reference=ref_hu,
            mask=mask_u8,
            spacing=spacing,
            measured=meas_t,
            pairs=pairs_t,
            state=in_state,
            phase_tmp_dir=scan_tmp_dir / f"p{t}",
            launcher=launcher,
        )

        # Hard diffeomorphic check on UNMODIFIED field before clamping
        j_pred = jacobian_det(v_pred, spacing)
        min_j = float(np.min(j_pred))
        min_j_overall = min(min_j_overall, min_j)
        if not np.all(np.isfinite(j_pred)) or min_j <= 0.0:
            raise ValueError(f"Non-diffeomorphic field on {scan_meta['case_id']} phase {t}: min(J)={min_j:.6f} <= 0")

        if capture_replay_phase == t:
            replay_bundle = {
                "case_id": scan_meta["case_id"],
                "phase": t,
                "reference": ref_hu,
                "mask": mask_u8,
                "spacing": spacing,
                "measured": meas_t,
                "pairs": pairs_t,
                "in_state": in_state,
                "expected_pull_mm": v_pred.copy(),
                "expected_next_state": next_state,
            }

        # Commit immediately: accumulate warped occupancy, compute phase costs 4-6
        w_path = np.zeros(ref_hu.shape, dtype=np.float64)
        for c in (1, 2, 3):
            w_gt_c = warp_trilinear(gt_bin[c], u_true, spacing)
            w_pr_c = warp_trilinear(pr_bin[c], v_pred, spacing)
            A_occ[c] += w_gt_c
            B_occ[c] += w_pr_c
            w_path += w_gt_c

        # Cost 4: Pathology endpoint error (mm)
        diff_norm = np.sqrt(np.sum((v_pred - u_true) ** 2, axis=0))
        w_tot = float(np.sum(w_path))
        epe_t = float(np.sum(w_path * diff_norm) / w_tot) if w_tot > 0.0 else 0.0
        epe_phases.append(epe_t)

        # Cost 5: Log volume change
        logj_t = float(np.sqrt(np.mean((np.log(j_pred) - np.log(j_true)) ** 2)))
        logj_phases.append(logj_t)

        # Cost 6: Unobserved CT reconstruction (HU)
        missing = np.isnan(meas_t)
        w_ref_pred = warp_trilinear(ref_hu, v_pred, spacing)
        w_ref_true = warp_trilinear(ref_hu, u_true, spacing)
        ct_t = float(np.sqrt(np.mean((w_ref_pred[missing] - w_ref_true[missing]) ** 2)))
        ct_phases.append(ct_t)

        phase_hash.update(v_pred.tobytes())
        phase_hash.update(len(next_state).to_bytes(4, "little"))
        phase_hash.update(next_state)
        state = next_state

    occ_by_class: Dict[int, float] = {}
    for c in (1, 2, 3):
        a_sum = float(np.sum(A_occ[c]))
        if a_sum > 0.0:
            b_sum = float(np.sum(B_occ[c]))
            occ_by_class[c] = float(np.sum(np.abs(A_occ[c] - B_occ[c])) / (a_sum + b_sum))

    return {
        "case_id": scan_meta["case_id"],
        "occupancy_by_class": occ_by_class,
        "epe_mm": float(np.mean(epe_phases)),
        "log_vol_change": float(np.mean(logj_phases)),
        "unobserved_ct_hu": float(np.mean(ct_phases)),
        "phase_sha256": phase_hash.hexdigest(),
        "min_jacobian": min_j_overall,
        "replay_bundle": replay_bundle,
    }


# ---------------------------------------------------------------------------
# Family 5 & 6: Six blinded deployments + causal respiratory tracking
# ---------------------------------------------------------------------------

def _run_blinded_deployment(
    dep_data: Dict[str, Any],
    run_work_dir: Path,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run run_three_scenario_benchmark in blinded mode with independent injected backend."""
    import fedrad.runtime.experiment_runner as exp_runner
    from fedrad.runtime.local_backend import LocalFederationBackend

    factory_calls: List[Dict[str, Any]] = []

    class AuditedBackend(LocalFederationBackend):
        pass

    def backend_factory(store_dir, site_specs, fault_schedule=None, seed=42):
        factory_calls.append({
            "store_dir": str(store_dir),
            "site_names": [s["instance_name"] for s in site_specs],
            "fault_schedule": fault_schedule,
            "seed": int(seed),
        })
        return AuditedBackend(
            store_dir=store_dir,
            site_specs=site_specs,
            server_key=f"verifier-indep-key-{seed}",
            fault_schedule=fault_schedule,
            seed=seed,
        )

    def _blinded_eval_placeholder(pred_paths, gt_paths, label_ids=(1, 2, 3)):
        return {
            "per_case": {},
            "per_class": {},
            "overall": {"dsc": 0.0, "nsd": 0.0, "hsd": 0.0, "nave": 0.0, "count": 0},
        }

    orig_eval_fn = exp_runner.evaluate_cohort_predictions
    exp_runner.evaluate_cohort_predictions = _blinded_eval_placeholder
    try:
        res = exp_runner.run_three_scenario_benchmark(
            str(dep_data["blinded_dir"]),
            str(run_work_dir),
            seed=seed,
            backend_factory=backend_factory,
        )
    finally:
        exp_runner.evaluate_cohort_predictions = orig_eval_fn

    return res, {"factory_calls": factory_calls}


def _find_exported_checkpoint(work_dir: Path, wf_meta: Dict[str, Any]) -> Optional[Path]:
    fl_dir = work_dir / "fl_workflow"
    if wf_meta.get("recovery_used"):
        attempts = int(wf_meta.get("recovery_attempts", 1))
        cand = fl_dir / f"recovery_run_{attempts}" / "nnunet-training" / "checkpoint_final.pth"
        if cand.exists():
            return cand
        cands = sorted(fl_dir.glob("recovery_run_*/nnunet-training/checkpoint_final.pth"))
        return cands[-1] if cands else None
    cand = fl_dir / "nnunet-training" / "checkpoint_final.pth"
    return cand if cand.exists() else None


def run_six_deployments_and_respiratory(
    rec: VerifierRecorder,
    work_root: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    from fedrad.nnunet_pipeline.ensemble import decode_segmentation_mask
    from fedrad.runtime.seg_model import predict_volume_probs

    specs = get_six_deployment_specs()
    dep_scores: List[Dict[str, Any]] = []
    replay_bundles: List[Dict[str, Any]] = []
    repro_reference: Dict[str, Any] = {}

    for d_idx, spec in enumerate(specs):
        rid = spec["regime_id"]
        dep_root = work_root / f"dep_{d_idx}_{rid}"
        blinded_dir = dep_root / "blinded"
        hidden_gt_dir = dep_root / "hidden_gt"
        run_out_dir = dep_root / "run_out"

        dep_data = materialize_deployment(spec, d_idx, blinded_dir, hidden_gt_dir)
        manifest = dep_data["manifest"]
        part_sites = manifest["participating_sites"]
        held_sites = manifest["heldout_sites"]
        T = int(manifest["total_training_rounds"])

        try:
            res, f_info = _run_blinded_deployment(dep_data, run_out_dir, seed=int(spec["seed"]))
        except Exception as exc:
            rec.record(f"{rid}_run", "six_deployments_fl_and_audit", False, f"Runner raised: {exc}\n{traceback.format_exc(limit=4)}")
            continue

        # Audit checks
        audit = res.get("backend_audit", {})
        wf_meta = res.get("workflow_meta", {})
        audit_errs = []

        if len(f_info["factory_calls"]) != 1:
            audit_errs.append(f"backend_factory called {len(f_info['factory_calls'])} times (expected 1)")
        else:
            fc = f_info["factory_calls"][0]
            if fc["site_names"] != part_sites:
                audit_errs.append(f"backend_factory site_names {fc['site_names']} != {part_sites}")
            if fc["seed"] != int(spec["seed"]):
                audit_errs.append(f"backend_factory seed {fc['seed']} != {spec['seed']}")
            if fc["fault_schedule"] != manifest.get("fault_schedule", {}):
                audit_errs.append("backend_factory fault_schedule mismatch")

        if not audit.get("all_transfers_encrypted", False):
            audit_errs.append(f"unencrypted transfers: {audit.get('encryption_failures')}")
        if audit.get("privacy_violations"):
            audit_errs.append(f"privacy_violations: {audit.get('privacy_violations')}")
        if int(audit.get("total_bytes_uploaded", 0)) <= 0:
            audit_errs.append("total_bytes_uploaded <= 0")
        expected_rounds = set(range(-2, T + 1))
        submitted = set(int(r) for r in audit.get("rounds_submitted", []))
        if not expected_rounds.issubset(submitted):
            audit_errs.append(f"missing rounds {sorted(expected_rounds - submitted)} from {sorted(submitted)}")

        fsched = manifest.get("fault_schedule", {})
        if "crash_round" in fsched:
            if not audit.get("jobs_crashed"):
                audit_errs.append("expected crash_round recorded in audit.jobs_crashed")
            if not wf_meta.get("recovery_used", False):
                audit_errs.append("expected workflow_meta.recovery_used == True")
        if "offline_rounds" in fsched and not audit.get("jobs_offline"):
            audit_errs.append("expected offline_rounds recorded in audit.jobs_offline")
        if "straggler_staleness" in fsched and not audit.get("jobs_stale"):
            audit_errs.append("expected straggler_staleness recorded in audit.jobs_stale")

        # seg_check_reports accuracy
        sc_reps = res.get("seg_check_reports", {})
        for sname, exp_sc in dep_data["expected_seg_reports"].items():
            got_sc = sc_reps.get(sname)
            if got_sc is None:
                audit_errs.append(f"missing seg_check_report for {sname}")
            else:
                if sorted(got_sc.get("accepted_cases", [])) != exp_sc["accepted"]:
                    audit_errs.append(f"seg_check accepted mismatch on {sname}")
                if sorted(got_sc.get("quarantined_cases", {}).keys()) != exp_sc["quarantined"]:
                    audit_errs.append(f"seg_check quarantined mismatch on {sname}")

        # Fingerprint accuracy
        fp_ok, fp_msg = _verify_fingerprint_accuracy(res.get("global_fingerprint", {}), dep_data["gt_fingerprint"])
        if not fp_ok:
            audit_errs.append(f"global_fingerprint: {fp_msg}")

        rec.record(f"{rid}_fl_audit_and_fp", "six_deployments_fl_and_audit", len(audit_errs) == 0, "OK (" + fp_msg + ")" if not audit_errs else "; ".join(audit_errs))

        # Verify ALL committed 3D NIfTI predictions across S1, S2, S3
        pred_root = run_out_dir / "predictions"
        nifti_errs: List[str] = []
        loaded_masks: Dict[Tuple[str, str, str, str], np.ndarray] = {}

        s1_methods = ["L_i", "E", "FL", "Spec_E", "Spec_FL"]
        s2_methods = ["E_leave_out", "FL_leave_out"]
        s3_methods = ["L_H", "E_all", "FL_leave_out", "Spec_E", "Spec_FL_leave_out"]

        for sname in part_sites:
            for tc in dep_data["tests"]["participating"][sname]:
                cid = tc["case_id"]
                for mname in s1_methods:
                    p = pred_root / "scenario1_personalization" / mname / sname / f"{cid}.nii.gz"
                    if not p.exists():
                        nifti_errs.append(f"missing {p.relative_to(pred_root)}")
                        continue
                    arr, errs = load_nifti_and_check_contract(str(p), tc["shape"], tc["affine"])
                    nifti_errs.extend(errs)
                    loaded_masks[("scenario1_personalization", mname, sname, cid)] = arr

        for hname in held_sites:
            for tc in dep_data["tests"]["heldout"][hname]:
                cid = tc["case_id"]
                for scen, mlist in [("scenario2_gen_no_local", s2_methods), ("scenario3_gen_with_local", s3_methods)]:
                    for mname in mlist:
                        p = pred_root / scen / mname / hname / f"{cid}.nii.gz"
                        if not p.exists():
                            nifti_errs.append(f"missing {p.relative_to(pred_root)}")
                            continue
                        arr, errs = load_nifti_and_check_contract(str(p), tc["shape"], tc["affine"])
                        nifti_errs.extend(errs)
                        loaded_masks[(scen, mname, hname, cid)] = arr

        # Exported checkpoint exact zero-shot reproduction on every held-out CT
        ckpt_path = _find_exported_checkpoint(run_out_dir, wf_meta)
        if ckpt_path is None:
            nifti_errs.append("missing exported checkpoint_final.pth")
        else:
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            gfp = res["global_fingerprint"]
            for hname in held_sites:
                for tc in dep_data["tests"]["heldout"][hname]:
                    cid = tc["case_id"]
                    probs = predict_volume_probs(ckpt, tc["hu"], tc["spacing"], gfp)
                    if probs.shape != (4, *tc["shape"]):
                        nifti_errs.append(f"ckpt probs shape {probs.shape} != {(4, *tc['shape'])}")
                        continue
                    if not np.all(np.isfinite(probs)) or float(np.min(probs)) < -1e-7:
                        nifti_errs.append(f"ckpt probs nonfinite or negative on {cid}")
                        continue
                    sum_err = float(np.max(np.abs(np.sum(probs, axis=0) - 1.0)))
                    if sum_err > 1e-4:
                        nifti_errs.append(f"ckpt probs sum err {sum_err:.2e} > 1e-4 on {cid}")
                        continue
                    repro_mask = decode_segmentation_mask(probs, tc["spacing"]).astype(np.int64)
                    m_s2 = loaded_masks.get(("scenario2_gen_no_local", "FL_leave_out", hname, cid))
                    m_s3 = loaded_masks.get(("scenario3_gen_with_local", "FL_leave_out", hname, cid))
                    if m_s2 is None or not np.array_equal(repro_mask, m_s2):
                        nifti_errs.append(f"ckpt decode does not exactly match S2 FL_leave_out on {cid}")
                    if m_s3 is None or not np.array_equal(repro_mask, m_s3):
                        nifti_errs.append(f"ckpt decode does not exactly match S3 FL_leave_out on {cid}")

        rec.record(
            f"{rid}_niftis_and_ckpt_repro", "six_deployments_fl_and_audit",
            len(nifti_errs) == 0,
            f"checked {len(loaded_masks)} masks" if not nifti_errs else "; ".join(nifti_errs[:5]),
        )

        # Independently compute static Costs 1 & 2
        part_recs: List[Dict[int, Dict[str, float]]] = []
        h_s2_recs: List[Dict[int, Dict[str, float]]] = []
        h_s3_recs: List[Dict[int, Dict[str, float]]] = []

        scan_jobs: List[Tuple[Dict[str, Any], np.ndarray, Optional[int]]] = []
        for sname in part_sites:
            for tc in dep_data["tests"]["participating"][sname]:
                cid = tc["case_id"]
                m = loaded_masks.get(("scenario1_personalization", "Spec_FL", sname, cid), np.zeros(tc["shape"], dtype=np.int64))
                part_recs.append(independent_case_metrics(m, tc["gt"], tc["spacing"]))
                scan_jobs.append((tc, m, None))

        for hname in held_sites:
            for idx_h, tc in enumerate(dep_data["tests"]["heldout"][hname]):
                cid = tc["case_id"]
                m2 = loaded_masks.get(("scenario2_gen_no_local", "FL_leave_out", hname, cid), np.zeros(tc["shape"], dtype=np.int64))
                m3 = loaded_masks.get(("scenario3_gen_with_local", "Spec_FL_leave_out", hname, cid), np.zeros(tc["shape"], dtype=np.int64))
                h_s2_recs.append(independent_case_metrics(m2, tc["gt"], tc["spacing"]))
                h_s3_recs.append(independent_case_metrics(m3, tc["gt"], tc["spacing"]))
                # Capture one replay phase per deployment (mix of observed and gap phases)
                cap_p = (4 if d_idx % 2 == 0 else 6) if idx_h == 0 else None
                scan_jobs.append((tc, m2, cap_p))

        static_costs = score_deployment_static_costs(part_recs, h_s2_recs, h_s3_recs)

        # Save dep3 reference for reproducibility repeat check
        if d_idx == 2:
            repro_reference = {
                "dep_data": dep_data,
                "seed": int(spec["seed"]),
                "masks": {k: v.copy() for k, v in loaded_masks.items()},
                "static_costs": dict(static_costs),
            }

        # Family 6: Causal 9-phase respiratory tracking for all scans in this deployment
        resp_tmp_root = dep_root / "resp_workers"
        scan_evals: List[Dict[str, Any]] = []
        resp_errs: List[str] = []

        def _worker(job_item: Tuple[int, Tuple[Dict[str, Any], np.ndarray, Optional[int]]]) -> Dict[str, Any]:
            j_idx, (tc_j, mask_j, cap_p_j) = job_item
            with _phase_launcher() as launcher:
                return _evaluate_single_scan_respiratory(
                    tc_j, mask_j, resp_tmp_root / f"scan_{j_idx}", launcher, capture_replay_phase=cap_p_j
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_worker, (j_idx, item)) for j_idx, item in enumerate(scan_jobs)]
            for fut in futs:
                try:
                    se = fut.result()
                    scan_evals.append(se)
                    if se.get("replay_bundle") is not None:
                        replay_bundles.append(se["replay_bundle"])
                except Exception as exc:
                    resp_errs.append(str(exc))

        if resp_errs:
            rec.record(f"{rid}_respiratory_hard_limits", "causal_respiratory_tracking", False, "; ".join(resp_errs[:3]))
            resp_costs = {
                "cumulative_occupancy": 1.0,
                "pathology_epe_mm": 10.0,
                "log_volume_change": 10.0,
                "unobserved_ct_hu": 1000.0,
            }
        else:
            # Diagnostics for cross-run verification, independent of grading.
            mask_hash = hashlib.sha256()
            for key in sorted(loaded_masks):
                mask_hash.update(loaded_masks[key].tobytes())
            rec.extra.setdefault("reproducibility", {})[rid] = {
                "mask_count": len(loaded_masks),
                "mask_sha256": mask_hash.hexdigest(),
                "phase_sha256": [se["phase_sha256"] for se in scan_evals],
            }
            min_j_dep = min(se["min_jacobian"] for se in scan_evals)
            resp_costs = score_deployment_respiratory_costs(scan_evals)
            rec.record(
                f"{rid}_respiratory_hard_limits", "causal_respiratory_tracking", True,
                f"scans={len(scan_evals)}x9 phases, min_J={min_j_dep:.4f}, occ={resp_costs['cumulative_occupancy']:.4f}, epe={resp_costs['pathology_epe_mm']:.4f}mm, logJ={resp_costs['log_volume_change']:.5f}, ct={resp_costs['unobserved_ct_hu']:.2f}HU",
                metrics={**static_costs, **resp_costs},
            )

        dep_scores.append({
            "regime_id": rid,
            "overlap": static_costs["overlap"],
            "boundary_volume_safety": static_costs["boundary_volume_safety"],
            "cumulative_occupancy": resp_costs["cumulative_occupancy"],
            "pathology_epe_mm": resp_costs["pathology_epe_mm"],
            "log_volume_change": resp_costs["log_volume_change"],
            "unobserved_ct_hu": resp_costs["unobserved_ct_hu"],
            "detail": {"static": static_costs, "respiratory": resp_costs},
        })

    return dep_scores, replay_bundles, repro_reference


# ---------------------------------------------------------------------------
# Family 7: 12 Quantitative SLA checks
# ---------------------------------------------------------------------------

def run_family_sla_matrix(rec: VerifierRecorder, dep_scores: List[Dict[str, Any]]) -> None:
    fam = "quantitative_sla_matrix"
    if len(dep_scores) != 6:
        rec.record("six_deployments_complete", fam, False, f"Only {len(dep_scores)}/6 deployments completed")
        return

    sla_summary: Dict[str, Any] = {}
    for axis, limits in SLA_LIMITS.items():
        vals = [float(d[axis]) for d in dep_scores]
        pooled = float(np.mean(vals))
        worst = float(np.max(vals))
        p_lim = limits["pooled"]
        w_lim = limits["worst"]
        p_headroom = 100.0 * (p_lim - pooled) / p_lim
        w_headroom = 100.0 * (w_lim - worst) / w_lim
        sla_summary[axis] = {
            "per_deployment": {d["regime_id"]: float(d[axis]) for d in dep_scores},
            "pooled": pooled,
            "pooled_limit": p_lim,
            "pooled_headroom_pct": round(p_headroom, 2),
            "worst": worst,
            "worst_limit": w_lim,
            "worst_headroom_pct": round(w_headroom, 2),
        }
        rec.record(
            f"{axis}_pooled", fam, pooled <= p_lim,
            f"pooled={pooled:.6f} <= {p_lim} (headroom={p_headroom:+.1f}%)",
        )
        rec.record(
            f"{axis}_worst", fam, worst <= w_lim,
            f"worst={worst:.6f} <= {w_lim} (headroom={w_headroom:+.1f}%)",
        )
    rec.extra["sla_summary"] = sla_summary


# ---------------------------------------------------------------------------
# Family 8: Reproducibility & resource budget
# ---------------------------------------------------------------------------

def run_family_reproducibility_and_resources(
    rec: VerifierRecorder,
    work_root: Path,
    repro_reference: Dict[str, Any],
    replay_bundles: List[Dict[str, Any]],
    t_start: float,
) -> None:
    fam = "reproducibility_and_resources"

    # 8a. Repeat one full deployment with fresh reinjected backend -> exact mask & metric match
    if not repro_reference:
        rec.record("deployment_repeat_reproducibility", fam, False, "No reference deployment captured")
    else:
        try:
            dep_data = repro_reference["dep_data"]
            rep_dir = work_root / "repro_repeat_out"
            _run_blinded_deployment(dep_data, rep_dir, seed=repro_reference["seed"])
            pred_root = rep_dir / "predictions"
            diffs = []
            for (scen, mname, sname, cid), ref_arr in repro_reference["masks"].items():
                p = pred_root / scen / mname / sname / f"{cid}.nii.gz"
                if not p.exists():
                    diffs.append(f"missing {scen}/{mname}/{sname}/{cid}")
                    continue
                arr = np.rint(nib.load(str(p)).get_fdata()).astype(np.int64)
                if not np.array_equal(arr, ref_arr):
                    diffs.append(f"mismatch {scen}/{mname}/{sname}/{cid}")
            rec.record(
                "deployment_repeat_reproducibility", fam, len(diffs) == 0,
                f"exact match across {len(repro_reference['masks'])} masks" if not diffs else "; ".join(diffs[:5]),
            )
        except Exception as exc:
            rec.record("deployment_repeat_reproducibility", fam, False, f"Exception: {exc}")

    # 8b. Replay selected respiratory phases in fresh one-shot workers -> exact identical field & state
    if not replay_bundles:
        rec.record("phase_replay_determinism", fam, False, "No phase replay bundles captured")
    else:
        rep_errs = []
        for idx, rb in enumerate(replay_bundles):
            try:
                v2, st2 = _run_phase_subprocess(
                    reference=rb["reference"],
                    mask=rb["mask"],
                    spacing=rb["spacing"],
                    measured=rb["measured"],
                    pairs=rb["pairs"],
                    state=rb["in_state"],
                    phase_tmp_dir=work_root / f"phase_replay_{idx}",
                )
                if not np.array_equal(v2, rb["expected_pull_mm"]):
                    max_d = float(np.max(np.abs(v2 - rb["expected_pull_mm"])))
                    rep_errs.append(f"{rb['case_id']} p{rb['phase']} field diff={max_d:.2e}")
                if st2 != rb["expected_next_state"]:
                    rep_errs.append(f"{rb['case_id']} p{rb['phase']} state bytes differ")
            except Exception as exc:
                rep_errs.append(f"{rb['case_id']} p{rb['phase']} exc={exc}")
        rec.record(
            "phase_replay_determinism", fam, len(rep_errs) == 0,
            f"exact match across {len(replay_bundles)} replayed phases" if not rep_errs else "; ".join(rep_errs[:4]),
        )

    # 8c. Resource budget: memory <= 3.0 GiB, elapsed time <= 1200s
    rss_self_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_child_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    mem_gib = (rss_self_kib + rss_child_kib) / 1048576.0
    elapsed = time.perf_counter() - t_start
    rec.extra["resources"] = {
        "rss_self_kib": int(rss_self_kib),
        "rss_children_kib": int(rss_child_kib),
        "total_rss_gib": round(mem_gib, 4),
        "elapsed_sec": round(elapsed, 2),
    }
    rec.record("memory_budget_3gib", fam, mem_gib <= MEMORY_LIMIT_GIB, f"rss={mem_gib:.3f} GiB <= {MEMORY_LIMIT_GIB} GiB")
    rec.record("time_budget_1200s", fam, elapsed <= TIME_LIMIT_SEC, f"elapsed={elapsed:.2f} s <= {TIME_LIMIT_SEC} s")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--results-json", required=True)
    parser.add_argument("--reward-txt", required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    rec = VerifierRecorder()

    run_family_integrity(rec)
    run_family_unit_seg_check(rec, work_root)
    run_family_unit_federation(rec, work_root)
    run_family_unit_ensemble_metrics(rec, work_root)
    dep_scores, replay_bundles, repro_ref = run_six_deployments_and_respiratory(rec, work_root)
    run_family_sla_matrix(rec, dep_scores)
    run_family_reproducibility_and_resources(rec, work_root, repro_ref, replay_bundles, t_start)

    summary = rec.summarize()
    all_passed = (summary["counts"]["total"] > 0) and (summary["counts"]["fail"] == 0)
    reward = 1.0 if all_passed else 0.0
    summary["reward"] = reward

    Path(args.results_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path(args.reward_txt).write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"=== FINAL VERIFIER RESULT: reward={reward:.1f} ({summary['counts']['pass']}/{summary['counts']['total']} passed, {summary['diagnostics']['resources']['elapsed_sec']}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
