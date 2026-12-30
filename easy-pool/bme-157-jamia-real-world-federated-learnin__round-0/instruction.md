# Real-World Federated 3D Radiology Segmentation Platform

Upgrade and repair the multi-institutional federated 3D lung CT pathology segmentation platform in `/workspace/fedrad/` so that it runs reliably, privately, and accurately across heterogeneous hospital networks under realistic clinical, scanner, annotation, and infrastructure hurdles.

## Requirements

Read `/workspace/CONTRACT.md` in full before making changes. It specifies every module interface, physical coordinate and Hounsfield Unit convention, hard privacy and encryption invariant, clinical evaluation formula, and all dual-lock passing thresholds.

At a high level, your implementation across the editable modules in `/workspace/fedrad/` must:
1. **Validate & harmonize 3D NIfTI cohorts** (`fedrad/nnunet_pipeline/seg_check.py`): atomically remap permuted label encodings to canonical `{Clear Label: 0, Cons: 1, GGO: 2, PE: 3}`, strip nuisance labels, check multi-file overlap, and gracefully quarantine corrupted/mismatched/empty scans.
2. **Aggregate privacy-preserving federated fingerprints** (`fedrad/nnunet_federated/run_nnunet_federated.py`): compute exact pooled foreground intensity statistics and quantiles plus synchronized physical target spacing in Round `-2` without ever transmitting raw patient voxels (`"v"` forbidden, `<= 8192` bytes per site).
3. **Orchestrate resilient, heterogeneity-aware federated 3D segmentation** (`fedrad/kaapana_federated/KaapanaFederatedTraining.py`, `fedrad/nnunet_federated/run_nnunet_federated.py`, `fedrad/runtime/ct_features.py`, `fedrad/runtime/seg_model.py`): handle CT scanner HU/gain/ramp shifts, anisotropic thin/thick-slice voxel spacings, fragmented auto-annotations, class-asymmetric label corruption alongside rare pleural effusion (`PE`), silent missing-`PE` sites, intermittent offline dropouts, straggler staleness, `fed_dc` daisy-chaining derangement, and mid-run fatal crash recovery via `recovery_conf.json`.
4. **Specialize, decode, and clinically evaluate 3D predictions** (`fedrad/nnunet_pipeline/ensemble.py`, `fedrad/nnunet_pipeline/dice_evaluation.py`): fix model-combination ensembling, perform robust local-federated specialization (`Spec_FL`, `Spec_FL_leave_out`) across both weak/scarce and strong local sites, decode 3D masks balancing `DSC`, `NSD @ 1mm`, `HSD [mm]`, and `NAVE`, and compute exact physical-spacing MONAI clinical metrics with FP disregard, FN penalties, and multi-site ranking.

Do **not** modify `/workspace/fedrad/runtime/local_backend.py`. Verify basic interface and encryption sanity with:

```bash
python3 /workspace/smoke/run_smoke.py
```
