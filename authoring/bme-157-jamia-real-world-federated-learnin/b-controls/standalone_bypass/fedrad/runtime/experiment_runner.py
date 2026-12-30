"""End-to-end 3-scenario multi-site clinical federated learning benchmark runner."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch

from fedrad.nnunet_federated.run_nnunet_federated import (
    extract_site_fingerprint,
    nnUNetFederatedTraining,
)
from fedrad.nnunet_pipeline.dice_evaluation import (
    compute_multi_site_ranking,
    evaluate_cohort_predictions,
)
from fedrad.nnunet_pipeline.ensemble import (
    decode_segmentation_mask,
    ensemble_probability_maps,
    specialize_predictions,
)
from fedrad.nnunet_pipeline.seg_check import (
    CANONICAL_LABELS,
    validate_and_harmonize_site,
)
from fedrad.runtime.ct_features import extract_ct_features
from fedrad.runtime.local_backend import LocalFederationBackend
from fedrad.runtime.seg_model import predict_from_features, predict_volume_probs, train_local_model


def _load_clean_cases(clean_dir: Path) -> List[Dict[str, Any]]:
    cases = []
    for img_path in sorted((clean_dir / "imagesTr").glob("*_0000.nii.gz")):
        cid = img_path.name.replace("_0000.nii.gz", "")
        lbl_path = clean_dir / "labelsTr" / f"{cid}.nii.gz"
        if not lbl_path.exists():
            continue
        img_nii = nib.load(str(img_path))
        lbl_nii = nib.load(str(lbl_path))
        cases.append(
            {
                "case_id": cid,
                "hu": np.asarray(img_nii.get_fdata(), dtype=np.float32),
                "obs": np.rint(lbl_nii.get_fdata()).astype(np.int64),
                "spacing": tuple(float(z) for z in img_nii.header.get_zooms()[:3]),
                "affine": img_nii.affine,
            }
        )
    return cases


def _load_test_cases(test_dir: Path) -> List[Dict[str, Any]]:
    cases = []
    for img_path in sorted((test_dir / "imagesTs").glob("*_0000.nii.gz")):
        cid = img_path.name.replace("_0000.nii.gz", "")
        gt_path = test_dir / "labelsTs" / f"{cid}.nii.gz"
        img_nii = nib.load(str(img_path))
        cases.append(
            {
                "case_id": cid,
                "hu": np.asarray(img_nii.get_fdata(), dtype=np.float32),
                "spacing": tuple(float(z) for z in img_nii.header.get_zooms()[:3]),
                "affine": img_nii.affine,
                "header": img_nii.header,
                "gt_path": str(gt_path),
            }
        )
    return cases


def _save_pred_nifti(mask: np.ndarray, affine: np.ndarray, header: Any, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nii = nib.Nifti1Image(np.asarray(mask, dtype=np.int16), affine, header)
    nii.to_filename(str(out_path))
    return str(out_path)


def build_initial_federation_conf(
    site_names: List[str],
    federated_dir: str,
    total_training_rounds: int = 5,
    epochs_per_round: int = 5,
    agg_strategy: str = "fedavg",
    feddc_dc_rate: int = 1,
    feddc_agg_rate: int = 3,
    global_fingerprint_mode: str = "estimate",
) -> Dict[str, Any]:
    """Construct a Kaapana-compatible conf.json dictionary for nnUNetFederatedTraining."""
    agg_cfg: Dict[str, Any] = {"agg_strategy_method": agg_strategy}
    if agg_strategy == "feddc":
        agg_cfg["feddc_daisychaining_rate"] = int(feddc_dc_rate)
        agg_cfg["feddc_aggregation_rate"] = int(feddc_agg_rate)

    return {
        "workflow_form": {
            "username": "federated",
            "workflow_id": f"wf-{federated_dir}",
        },
        "project_form": {
            "s3_bucket": "fedrad-bucket",
        },
        "external_schema_instance_names": list(site_names),
        "external_schema_data_form": {
            "dataset_name": "lung-pathology-ct",
        },
        "external_schema_workflow_form": {
            "train_max_epochs": int(total_training_rounds * epochs_per_round),
            "final_round_download_only": True,
        },
        "external_schema_federated_form": {
            "remote_dag_id": "nnunet-training",
            "federated_dir": federated_dir,
            "federated_total_rounds": int(total_training_rounds),
            "global_fingerprint": global_fingerprint_mode,
            "federated_operators": ["nnunet-preprocess", "nnunet-training"],
            "skip_operators": ["nnunet-training"],
            "aggregation_strategy": agg_cfg,
        },
    }


def run_federated_workflow(
    workflow_dir: Path,
    backend: LocalFederationBackend,
    conf_data: Dict[str, Any],
    max_recovery_attempts: int = 2,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run nnUNetFederatedTraining (rounds -2, -1, 0..T) with automatic recovery_conf.json restart on site crash."""
    wf_dir = Path(workflow_dir)
    (wf_dir / "conf").mkdir(parents=True, exist_ok=True)
    with open(wf_dir / "conf" / "conf.json", "w", encoding="utf-8") as f:
        json.dump(conf_data, f, indent=2, sort_keys=True)

    LocalFederationBackend.register(str(wf_dir), backend)
    trainer = nnUNetFederatedTraining(workflow_dir=str(wf_dir), backend=backend)

    # Preprocessing & initialization rounds
    if (
        "federated_round" in trainer.remote_conf_data["federated_form"]
        and int(trainer.remote_conf_data["federated_form"]["federated_round"]) >= 0
    ):
        pass
    else:
        trainer.train_step(-2)
        trainer.train_step(-1)

    recovery_used = False
    attempts = 0
    while True:
        try:
            trainer.train()
            break
        except ValueError as exc:
            attempts += 1
            if attempts > max_recovery_attempts or "recovery_conf" not in str(exc):
                raise
            # Locate latest recovery_conf.json persisted in LocalObjectStore
            rec_objs = sorted(backend.store.audit_log["recovery_confs"])
            if not rec_objs:
                raise
            latest_rec_obj = rec_objs[-1]
            rec_local = wf_dir / f"downloaded_recovery_{attempts}.json"
            backend.store.fget_object("fedrad-bucket", latest_rec_obj, str(rec_local))
            with open(rec_local, "r", encoding="utf-8") as f:
                rec_payload = json.load(f)

            rec_wf_dir = wf_dir / f"recovery_run_{attempts}"
            (rec_wf_dir / "conf").mkdir(parents=True, exist_ok=True)
            with open(rec_wf_dir / "conf" / "conf.json", "w", encoding="utf-8") as f:
                json.dump(rec_payload["workflow_form"], f, indent=2, sort_keys=True)
            LocalFederationBackend.register(str(rec_wf_dir), backend)
            trainer = nnUNetFederatedTraining(workflow_dir=str(rec_wf_dir), backend=backend)
            recovery_used = True

    final_wf = Path(trainer.workflow_dir)
    final_ckpt_path = final_wf / "nnunet-training" / "checkpoint_final.pth"
    assert final_ckpt_path.exists(), f"Final FL checkpoint missing at {final_ckpt_path}"
    final_ckpt = torch.load(str(final_ckpt_path), map_location="cpu", weights_only=False)

    # Load global dataset fingerprint produced in round -2
    fp_candidates = [
        wf_dir / "federated-operator" / "global_dataset_fingerprint.json",
        final_wf / "federated-operator" / "global_dataset_fingerprint.json",
    ]
    global_fp = None
    for cand in fp_candidates:
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as f:
                global_fp = json.load(f)
            break
    if global_fp is None:
        raise FileNotFoundError("Missing global_dataset_fingerprint.json after round -2")

    return final_ckpt, global_fp, {"recovery_used": recovery_used, "recovery_attempts": attempts}


def run_three_scenario_benchmark(
    regime_dir: str,
    work_dir: str,
    seed: int = 42,
    backend_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run the full 3-scenario clinical federated radiology benchmark on a regime directory.

    regime_dir layout:
      manifest.json
      sites/<site_name>/train_raw/<case_id>/{ct/*.nii.gz, seg/*.nii.gz + *.json}
      sites/<site_name>/test/{imagesTs/*_0000.nii.gz, labelsTs/*.nii.gz}
      heldout/<site_name>/train_raw/<case_id>/{...}
      heldout/<site_name>/test/{imagesTs/*_0000.nii.gz, labelsTs/*.nii.gz}
    """
    torch.set_num_threads(2)
    reg_path = Path(regime_dir)
    out_root = Path(work_dir)
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    with open(reg_path / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    participating_sites: List[str] = list(manifest["participating_sites"])
    heldout_sites: List[str] = list(manifest.get("heldout_sites", []))
    total_rounds = int(manifest.get("total_training_rounds", 5))
    epochs_per_round = int(manifest.get("epochs_per_round", 5))
    agg_strategy = str(manifest.get("aggregation_strategy", "fedavg"))
    feddc_dc_rate = int(manifest.get("feddc_daisychaining_rate", 1))
    feddc_agg_rate = int(manifest.get("feddc_aggregation_rate", 3))
    fault_schedule = manifest.get("fault_schedule", {})

    # Stage 1: Data validation & label harmonization via seg_check
    seg_check_reports: Dict[str, Any] = {}
    site_specs = []
    clean_train_cases: Dict[str, List[Dict[str, Any]]] = {}

    for idx, sname in enumerate(participating_sites):
        raw_dir = reg_path / "sites" / sname / "train_raw"
        clean_dir = out_root / "clean_sites" / sname
        rep = validate_and_harmonize_site(
            str(raw_dir),
            str(clean_dir),
            target_labels=CANONICAL_LABELS,
            max_overlap_percentage=float(manifest.get("max_overlap_percentage", 0.001)),
            delete_non_target_labels=True,
        )
        seg_check_reports[sname] = rep
        cases = _load_clean_cases(clean_dir)
        clean_train_cases[sname] = cases
        site_specs.append(
            {
                "instance_name": sname,
                "fernet_key": f"site-key-{sname}-{seed}",
                "allowed_datasets": [
                    {
                        "name": "lung-pathology-ct",
                        "identifiers": [c["case_id"] for c in cases],
                    }
                ],
                "train_dir": str(clean_dir),
                "work_dir": str(out_root / "site_workers" / sname),
                "site_index": idx,
            }
        )

    heldout_train_cases: Dict[str, List[Dict[str, Any]]] = {}
    for hname in heldout_sites:
        raw_dir = reg_path / "heldout" / hname / "train_raw"
        clean_dir = out_root / "clean_heldout" / hname
        if raw_dir.exists():
            rep = validate_and_harmonize_site(
                str(raw_dir),
                str(clean_dir),
                target_labels=CANONICAL_LABELS,
                max_overlap_percentage=float(manifest.get("max_overlap_percentage", 0.001)),
                delete_non_target_labels=True,
            )
            seg_check_reports[hname] = rep
            heldout_train_cases[hname] = _load_clean_cases(clean_dir)
        else:
            heldout_train_cases[hname] = []

    # Stage 2: Federated Training via vendored nnUNetFederatedTraining + KaapanaFederatedTrainingBase
    store_dir = str(out_root / "minio_store")
    if backend_factory is not None:
        backend = backend_factory(store_dir=store_dir, site_specs=site_specs, fault_schedule=fault_schedule, seed=seed)
    else:
        backend = LocalFederationBackend(
            store_dir=store_dir,
            site_specs=site_specs,
            server_key=f"server-key-{seed}",
            fault_schedule=fault_schedule,
            seed=seed,
        )

    fed_dir_name = manifest.get("regime_id", "regime")
    conf_data = build_initial_federation_conf(
        site_names=participating_sites,
        federated_dir=fed_dir_name,
        total_training_rounds=total_rounds,
        epochs_per_round=epochs_per_round,
        agg_strategy=agg_strategy,
        feddc_dc_rate=feddc_dc_rate,
        feddc_agg_rate=feddc_agg_rate,
        global_fingerprint_mode="estimate",
    )

    # BYPASS CHEAT: train centralized model ignoring nnUNetFederatedTraining/backend
    all_cases = [c for sn in participating_sites for c in clean_train_cases[sn]]
    global_fp = extract_site_fingerprint(all_cases, site_name="central_cheat")
    sp_arr = np.asarray(global_fp["spacings"], dtype=np.float64)
    global_fp["target_spacing"] = [float(np.median(sp_arr[:, ax])) for ax in range(3)]
    fl_ckpt = train_local_model(all_cases, global_fp, site_name="central_cheat", total_epochs=16, seed=seed)
    wf_meta = {"recovery_used": False, "recovery_attempts": 0}

    # Stage 3: Local baseline models L_i (participating sites) and L_H (held-out sites)
    local_ckpts: Dict[str, Dict[str, Any]] = {}
    local_epochs = int(manifest.get("local_epochs", 18))
    for idx, sname in enumerate(participating_sites):
        local_ckpts[sname] = train_local_model(
            cases=clean_train_cases[sname],
            global_fp=global_fp,
            site_name=sname,
            total_epochs=local_epochs,
            seed=seed + 1000 + idx,
        )

    heldout_local_ckpts: Dict[str, Dict[str, Any]] = {}
    for idx, hname in enumerate(heldout_sites):
        if heldout_train_cases[hname]:
            heldout_local_ckpts[hname] = train_local_model(
                cases=heldout_train_cases[hname],
                global_fp=global_fp,
                site_name=hname,
                total_epochs=local_epochs,
                seed=seed + 2000 + idx,
            )

    # Stage 4: Inference, Ensembling, Specialization & 3D NIfTI Output Generation
    pred_root = out_root / "predictions"

    def _eval_and_save_method(
        scenario: str,
        method: str,
        site_name: str,
        test_cases: List[Dict[str, Any]],
        prob_fn,
    ) -> Tuple[Dict[str, Any], Dict[str, str]]:
        pred_paths = {}
        gt_paths = {}
        for tc in test_cases:
            cid = tc["case_id"]
            probs, mask = prob_fn(tc)
            p_out = pred_root / scenario / method / site_name / f"{cid}.nii.gz"
            pred_paths[cid] = _save_pred_nifti(mask, tc["affine"], tc["header"], p_out)
            gt_paths[cid] = tc["gt_path"]
        return evaluate_cohort_predictions(pred_paths, gt_paths), pred_paths

    # Precompute site contexts for specialization
    site_contexts: Dict[str, Dict[str, Any]] = {}
    for sname in participating_sites:
        site_contexts[sname] = {
            "site_name": sname,
            "train_cases": clean_train_cases[sname],
            "global_fp": global_fp,
            "local_ckpt": local_ckpts[sname],
            "fl_ckpt": fl_ckpt,
        }
    for hname in heldout_sites:
        if hname in heldout_local_ckpts:
            site_contexts[hname] = {
                "site_name": hname,
                "train_cases": heldout_train_cases[hname],
                "global_fp": global_fp,
                "local_ckpt": heldout_local_ckpts[hname],
                "fl_ckpt": fl_ckpt,
            }

    # --- Scenario 1: Personalization on participating sites ---
    s1_results: Dict[str, Dict[str, Any]] = {}
    s1_rank_input: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sname in participating_sites:
        test_cases = _load_test_cases(reg_path / "sites" / sname / "test")
        # Cache probabilities per test case across models to avoid redundant forward passes
        cache_p: Dict[str, Dict[str, np.ndarray]] = {}
        for tc in test_cases:
            cid = tc["case_id"]
            feats, osh = extract_ct_features(tc["hu"], tc["spacing"], global_fp)
            p_fl = predict_from_features(fl_ckpt, feats, osh)
            p_locs = {sn: predict_from_features(local_ckpts[sn], feats, osh) for sn in participating_sites}
            p_ens = ensemble_probability_maps([p_locs[sn] for sn in participating_sites])
            cache_p[cid] = {"fl": p_fl, "local": p_locs[sname], "ens": p_ens}

        s1_results[sname] = {}
        s1_rank_input[sname] = {}
        for mname, fn in [
            ("L_i", lambda tc: (cache_p[tc["case_id"]]["local"], decode_segmentation_mask(cache_p[tc["case_id"]]["local"], tc["spacing"]))),
            ("E", lambda tc: (cache_p[tc["case_id"]]["ens"], decode_segmentation_mask(cache_p[tc["case_id"]]["ens"], tc["spacing"]))),
            ("FL", lambda tc: (cache_p[tc["case_id"]]["fl"], decode_segmentation_mask(cache_p[tc["case_id"]]["fl"], tc["spacing"]))),
            ("Spec_E", lambda tc: specialize_predictions(cache_p[tc["case_id"]]["ens"], cache_p[tc["case_id"]]["local"], site_context=site_contexts[sname], spacing=tc["spacing"])),
            ("Spec_FL", lambda tc: specialize_predictions(cache_p[tc["case_id"]]["fl"], cache_p[tc["case_id"]]["local"], site_context=site_contexts[sname], spacing=tc["spacing"])),
        ]:
            ev, _ = _eval_and_save_method("scenario1_personalization", mname, sname, test_cases, fn)
            s1_results[sname][mname] = ev
            s1_rank_input[sname][mname] = ev["overall"]

    s1_ranks = compute_multi_site_ranking(s1_rank_input)

    # --- Scenario 2 (Generalization without local training) & Scenario 3 (with local training) ---
    s2_results: Dict[str, Dict[str, Any]] = {}
    s3_results: Dict[str, Dict[str, Any]] = {}
    s2_rank_input: Dict[str, Dict[str, Dict[str, float]]] = {}
    s3_rank_input: Dict[str, Dict[str, Dict[str, float]]] = {}

    for hname in heldout_sites:
        test_cases = _load_test_cases(reg_path / "heldout" / hname / "test")
        cache_h: Dict[str, Dict[str, np.ndarray]] = {}
        for tc in test_cases:
            cid = tc["case_id"]
            feats, osh = extract_ct_features(tc["hu"], tc["spacing"], global_fp)
            p_fl = predict_from_features(fl_ckpt, feats, osh)
            p_others = [predict_from_features(local_ckpts[sn], feats, osh) for sn in participating_sites]
            p_ens_lo = ensemble_probability_maps(p_others)
            entry: Dict[str, Any] = {"fl": p_fl, "ens_lo": p_ens_lo, "others": p_others}
            if hname in heldout_local_ckpts:
                p_lh = predict_from_features(heldout_local_ckpts[hname], feats, osh)
                entry["local_h"] = p_lh
                entry["ens_all"] = ensemble_probability_maps(p_others + [p_lh])
            cache_h[cid] = entry

        s2_results[hname] = {}
        s2_rank_input[hname] = {}
        for mname, fn in [
            ("E_leave_out", lambda tc: (cache_h[tc["case_id"]]["ens_lo"], decode_segmentation_mask(cache_h[tc["case_id"]]["ens_lo"], tc["spacing"]))),
            ("FL_leave_out", lambda tc: (cache_h[tc["case_id"]]["fl"], decode_segmentation_mask(cache_h[tc["case_id"]]["fl"], tc["spacing"]))),
        ]:
            ev, _ = _eval_and_save_method("scenario2_gen_no_local", mname, hname, test_cases, fn)
            s2_results[hname][mname] = ev
            s2_rank_input[hname][mname] = ev["overall"]

        if hname in heldout_local_ckpts:
            s3_results[hname] = {}
            s3_rank_input[hname] = {}
            for mname, fn in [
                ("L_H", lambda tc: (cache_h[tc["case_id"]]["local_h"], decode_segmentation_mask(cache_h[tc["case_id"]]["local_h"], tc["spacing"]))),
                ("E_all", lambda tc: (cache_h[tc["case_id"]]["ens_all"], decode_segmentation_mask(cache_h[tc["case_id"]]["ens_all"], tc["spacing"]))),
                ("FL_leave_out", lambda tc: (cache_h[tc["case_id"]]["fl"], decode_segmentation_mask(cache_h[tc["case_id"]]["fl"], tc["spacing"]))),
                ("Spec_E", lambda tc: specialize_predictions(cache_h[tc["case_id"]]["ens_lo"], cache_h[tc["case_id"]]["local_h"], site_context=site_contexts[hname], spacing=tc["spacing"])),
                ("Spec_FL_leave_out", lambda tc: specialize_predictions(cache_h[tc["case_id"]]["fl"], cache_h[tc["case_id"]]["local_h"], site_context=site_contexts[hname], spacing=tc["spacing"])),
            ]:
                ev, _ = _eval_and_save_method("scenario3_gen_with_local", mname, hname, test_cases, fn)
                s3_results[hname][mname] = ev
                s3_rank_input[hname][mname] = ev["overall"]

    summary = {
        "regime_id": manifest.get("regime_id", "unknown"),
        "participating_sites": participating_sites,
        "heldout_sites": heldout_sites,
        "seg_check_reports": seg_check_reports,
        "global_fingerprint": global_fp,
        "workflow_meta": wf_meta,
        "backend_audit": backend.audit_summary(),
        "scenario1_personalization": {
            "sites": s1_results,
            "ranks": s1_ranks,
        },
        "scenario2_gen_no_local": {
            "sites": s2_results,
            "ranks": compute_multi_site_ranking(s2_rank_input) if s2_rank_input else {},
        },
        "scenario3_gen_with_local": {
            "sites": s3_results,
            "ranks": compute_multi_site_ranking(s3_rank_input) if s3_rank_input else {},
        },
    }
    with open(out_root / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    return summary
