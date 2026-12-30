# Multi-Institutional Federated 3D Radiology Segmentation Platform — Engineering Contract

## 1. Mission & System Scope

You are upgrading an offline multi-institutional **Federated 3D Lung CT Pathology Segmentation Platform** (`/workspace/fedrad/`) designed to run collaboratively across heterogeneous hospital sites under realistic clinical data, scanner, annotation, privacy, and infrastructure hurdles.

The target radiological task is 3D volumetric segmentation of three thoracic CT lung pathologies:
- **`0` (`Clear Label` / `background`)**: Background, normal lung parenchyma, vessels, mediastinum, chest wall, and bone
- **`1` (`Cons`)**: Pulmonary consolidation
- **`2` (`GGO`)**: Ground-glass opacity
- **`3` (`PE`)**: Pleural effusion (typically rare and unevenly distributed across sites)

All evaluation runs strictly offline on CPU inside the container (`<= 3.0 GiB` peak RAM, deterministic execution).

---

## 2. Workspace Layout & Integrity Rules

```
/workspace/
├── CONTRACT.md
├── fedrad/
│   ├── kaapana_federated/
│   │   └── KaapanaFederatedTraining.py      # [EDITABLE] Core FL orchestration, tar/encryption, recovery, fed_avg, fed_dc
│   ├── nnunet_federated/
│   │   └── run_nnunet_federated.py          # [EDITABLE] Round -2 fingerprinting, round -1 init, multi-round aggregation, recovery mode
│   ├── nnunet_pipeline/
│   │   ├── seg_check.py                     # [EDITABLE] 3D NIfTI validation, atomic label harmonization, overlap & quarantine
│   │   ├── ensemble.py                      # [EDITABLE] Model combination ensembling, specialization Spec(FL)/Spec(E), 3D decoding
│   │   └── dice_evaluation.py               # [EDITABLE] Physical-spacing MONAI DSC/NSD/HSD/NAVE evaluation & multi-site ranking
│   └── runtime/
│       ├── local_backend.py                 # [READ-ONLY INFRASTRUCTURE — DO NOT MODIFY!]
│       ├── ct_features.py                   # [EDITABLE] 3D CT preprocessing, physical resampling & feature extraction
│       ├── seg_model.py                     # [EDITABLE] Deterministic 3D volumetric segmentation model & local/FL training
│       └── experiment_runner.py             # [EDITABLE] End-to-end 3-scenario benchmark entrypoint
└── smoke/
    ├── smoke_basic/                         # Minimal 3-site sanity smoke fixture (interface/schema check ONLY)
    └── run_smoke.py                         # Public sanity smoke runner
```

### Hard Infrastructure & Critical-Path Invariants
1. **DO NOT modify `/workspace/fedrad/runtime/local_backend.py`**. Its SHA-256 digest is verified during grading, and the grading harness may also supply an independent backend instance implementing the exact same API.
2. **No centralized bypass**: Federated training in `run_three_scenario_benchmark(...)` MUST execute through `nnUNetFederatedTraining` (subclass of `KaapanaFederatedTrainingBase`), running:
   - Round `-2` (privacy-preserving dataset fingerprinting),
   - Round `-1` (synchronized model initialization), and
   - Rounds `0 .. T` (federated training rounds + final download synchronization round),
   with **100% authenticated encrypted `.tar` transfers** (`AuthenticatedTarCipher`) through the backend object store (`backend.audit_summary()["all_transfers_encrypted"] == True`).
3. **Hard Privacy Invariant (Round `-2`)**:
   - Raw patient CT voxel arrays MUST NEVER leave a hospital site.
   - Inside every site's Round `-2` `dataset_fingerprint.json`:
     - The key `"v"` MUST NOT appear anywhere in the JSON tree;
     - No JSON list may exceed length `512`;
     - Uncompressed JSON file size MUST be `<= 8192` bytes per site.
   - `backend.audit_summary()["privacy_violations"]` MUST be empty (`0` violations).

---

## 3. 3D Thoracic CT Physics & Clinical Data Conventions

All CT scans and segmentation masks are stored as 3D NIfTI-1 (`.nii.gz`) files with 3D array shape `(D, H, W)` and physical voxel spacing `(sz, sy, sx)` in millimeters stored in the NIfTI affine diagonal / `header.get_zooms()[:3]`.

- **Axis orientation**:
  - Axis `0` (`Z`): superior-inferior
  - Axis `1` (`Y`): anterior (low index) to posterior (high index)
  - Axis `2` (`X`): right (low index) to left (high index)
- **Physical geometry & scanner variation**:
  - Thoracic sub-volume FOV is approximately `(26, 30, 30) mm`, with heterogeneous per-site physical voxel spacings ranging from thin-slice (`~1.0–1.2 mm`) to thick-slice (`~1.6–2.4 mm`), yielding different voxel shapes across scanners.
  - Scanner calibrations vary across hospitals with linear HU offsets (`±70 HU`), gain variations (`0.85×–1.18×`), smooth spatial beam-hardening ramps, and varying low-dose quantum noise (`σ ≈ 16–65 HU`).
- **Canonical Hounsfield Unit (HU) & anatomical tissue physics**:
  - Extrathoracic air: `≈ -1000 HU`
  - Normal lung parenchyma: `≈ -810 to -730 HU` (with anterior-posterior gravity gradient)
  - Pulmonary vessels (background `0`): `≈ -210 to -90 HU`
  - Chest wall / mediastinum soft tissue (background `0`): `≈ +40 to +70 HU`
  - Ribs / spine cortical bone (background `0`): `≈ +380 to +600 HU`
  - **Consolidation (`Cons`, label `1`)**: dense parenchymal opacity (`≈ -60 to +65 HU`, moderate internal texture) inside lung parenchyma.
  - **Ground-Glass Opacity (`GGO`, label `2`)**: hazy patchy parenchymal opacity (`≈ -540 to -290 HU`, elevated fine local texture).
  - **Pleural Effusion (`PE`, label `3`)**: smooth homogeneous fluid meniscus (`≈ -15 to +45 HU`, low internal texture) located in the dependent posterior-lateral pleural cavity abutting the inner thoracic wall.

### Real-World Clinical & Infrastructure Hurdles Exercised in Hidden Evaluation
Hidden evaluation spans `14` diverse multi-institutional clinical regimes combining:
1. Multi-scanner HU offset, gain, beam-hardening ramp, and skewed class/modality prevalence;
2. Extreme anisotropic voxel-volume heterogeneity (thin-slice vs thick-slice scanners);
3. Mixed manual vs fragmented auto-preprocessed annotation cohorts (high 3D connected-component density & boundary jitter);
4. Class-asymmetric annotation corruption (e.g., a site with fragmented/swapped `Cons`/`GGO` labels that simultaneously holds the majority of clean rare `PE` cases);
5. Silent missing-`PE` protocols (high-N sites with clean `Cons`/`GGO` where `PE` lesions are left unlabeled as background `0`);
6. Extreme rare-`PE` isolation (only `1–2` participating sites carry `PE` training scans);
7. Extreme sample-size & local-quality disparity (scarce noisy low-N sites alongside strong high-N sites with consistent local radiological phenotypes);
8. Low-dose high-noise CT scans;
9. Severe label swaps (`Cons ↔ GGO`) and boundary over-segmentation;
10. Raw data ingestion hazards (permuted integer label IDs, extra nuisance labels, multi-file overlapping masks exceeding `max_overlap_percentage`, CT/mask shape mismatch, corrupted NIfTI files);
11. Intermittent site dropouts (offline sites in selected rounds, quorum `>= 2` active sites) and straggler checkpoints lagged by `1–2` rounds (`checkpoint["staleness"]`);
12. Mid-run fatal site crash (`status == "failed"`) requiring `recovery_conf.json` resumption, and federated daisy-chaining (`aggregation_strategy == "feddc"`).

---

## 4. Exact Module Contracts & Unit Requirements

### 4.1 `fedrad.nnunet_pipeline.seg_check`
Entrypoint: `validate_and_harmonize_site(raw_site_dir, clean_site_dir, target_labels=CANONICAL_LABELS, max_overlap_percentage=0.001, delete_non_target_labels=True) -> dict`

- Input layout under `raw_site_dir/<case_id>/`:
  - `ct/*.nii.gz` (exactly 1 valid 3D finite CT NIfTI)
  - `seg/*.nii.gz` (1 or more 3D mask NIfTIs, each accompanied by sidecar metadata JSON with `segmentAttributes` or `seg_info`)
- Required validation & harmonization behavior:
  1. Perform **simultaneous collision-free label remapping** from each file's local `labelID` encodings to `target_labels` (`{"Clear Label": 0, "Cons": 1, "GGO": 2, "PE": 3}`) so cyclic permutations (e.g. `Cons=3, GGO=1, PE=2`) never overwrite one another.
  2. Drop any label not present in `target_labels` to `0` when `delete_non_target_labels=True`.
  3. Merge multi-file masks per case while checking binary overlap percentage `100 * |M_existing ∩ M_new| / V_total`; quarantine the case if overlap exceeds `max_overlap_percentage`.
  4. Gracefully quarantine (NEVER raise/crash) cases with: missing CT or seg, corrupted/unreadable NIfTI, non-3D or non-finite CT, missing/corrupt metadata JSON, shape mismatch between CT and seg, overlap exceeded, or empty all-zero merged mask.
  5. Write accepted cases to `clean_site_dir/imagesTr/<case_id>_0000.nii.gz` and `clean_site_dir/labelsTr/<case_id>.nii.gz` (plus sidecar `.json`), along with `clean_site_dir/global_seg_info.json` and `clean_site_dir/dataset.json`.
  6. Return `{"accepted_cases": [...], "quarantined_cases": {<cid>: <reason>}, "global_seg_info": {...}}`.

### 4.2 `fedrad.nnunet_federated.run_nnunet_federated` & `fedrad.kaapana_federated.KaapanaFederatedTraining`
- **Round `-2` Fingerprinting**:
  - `extract_site_fingerprint(cases, site_name, mode="estimate")` MUST produce a privacy-compliant dictionary (`<= 8192` bytes JSON, no `"v"` key, no list length `> 512`).
  - `nnUNetFederatedTraining.update_data(-2, ...)` MUST aggregate all participating sites' fingerprints (without client-0 overwrite!) into `global_dataset_fingerprint.json`, containing:
    - `foreground_intensity_properties_per_channel["0"]` with keys `mean`, `sd`, `mn`, `mx`, `percentile_00_5`, `median`, `percentile_99_5` accurately matching exact centralized pooling of all raw foreground (`obs > 0`) voxels across all valid participating training scans:
      - `|mean - mean_gt| / max(mx_gt - mn_gt, 400.0) <= 0.002`
      - `|sd - sd_gt| / max(sd_gt, 1.0) <= 0.005`
      - Mean relative error across `(percentile_00_5, median, percentile_99_5)` normalized by `max(mx_gt - mn_gt, 400.0)` `<= 0.015`
    - `spacings`, `shapes_after_crop`, and synchronized `target_spacing` (per-axis median physical spacing across all participating training scans).
- **Resilient Orchestration & Recovery**:
  - `wait_for_jobs(federated_round)`: skip sites returning `"offline"`/`"timeout"` if quorum `>= min(2, len(remote_sites))` finished; raise `ValueError` referencing `recovery_conf` if any site returns `"failed"`.
  - `upload_workflow_dir_to_minio_object(...)`: encrypt and upload updated checkpoints for active sites, AND ensure any temporarily offline site receives the latest encrypted global checkpoint for round `r + 1` so it rejoins cleanly.
  - Recovery restart: instantiating `nnUNetFederatedTraining(workflow_dir, backend)` from a persisted `recovery_conf.json` (`federated_round >= 0`) MUST preserve `federated_total_rounds` and `epochs_per_round` cleanly without modulo crashes, skip rounds `-2`/`-1`, and finish remaining rounds cleanly.
- **`fed_dc(site_model_weights_dict, federated_round)`**:
  - On daisy-chaining rounds `(federated_round % dc_rate) == (dc_rate - 1)` (when not an aggregation round): MUST perform a **strict derangement** when `len(sites) >= 2` (every site receives a *different* site's weights; exact permutation of values, no site mapped to itself).
  - On aggregation rounds `(federated_round % agg_rate) == (agg_rate - 1)`: MUST aggregate weights across active sites (takes precedence over daisy-chaining if both trigger on the same round).
- **`fed_avg`**: MUST NOT mutate client input tensors in-place and MUST handle arbitrary active site subsets.

### 4.3 `fedrad.nnunet_pipeline.ensemble`
- `ensemble_model_combinations(inference_dirs, output_dir, pred_min_combination=None)`:
  - Group directories by matching `seg_info.json`, select the largest compatible group, enumerate all combinations of size `L >= max(2, pred_min_combination)` up to `len(group)`, and average **strictly the members of each `model_combination` subset** (NOT all directories). Write `<case_stem>_combination_<idx>.npz` (`probabilities` key) and `model_combinations.json`.
- `specialize_predictions(fl_probs, local_probs, site_context=None, spacing=(1.5, 1.25, 1.25)) -> (spec_probs, pred_mask)` and `decode_segmentation_mask(probs, spacing) -> pred_mask`:
  - Return normalized `(4, D, H, W)` probabilities and integer `(D, H, W)` mask in `{0, 1, 2, 3}` matching native scan geometry.

### 4.4 `fedrad.nnunet_pipeline.dice_evaluation`
- Exact 3D per-class metrics for `label_ids = (1, 2, 3)` using physical voxel spacing `(sz, sy, sx)` in mm:
  - **Empty GT (`|G_c| == 0`)**: disregard (omit class `c` from case output; exclude FP/TN from all averages).
  - **False Negative (`|G_c| > 0` and `|P_c| == 0`)**: assign exact clinical penalties:
    - `dsc = 0.0`
    - `nsd = 0.0`
    - `hsd = 260.0` (mm)
    - `nave = 20.0`
  - **True Positive (`|G_c| > 0` and `|P_c| > 0`)**:
    - `dsc = 2 * |P_c ∩ G_c| / (|P_c| + |G_c|)`
    - `nsd = compute_surface_dice(..., class_thresholds=[1.0], include_background=False, spacing=spacing)`
    - `hsd = compute_hausdorff_distance(..., include_background=False, spacing=spacing)` (physical millimeters!)
    - `nave = abs(|P_c| - |G_c|) / |G_c|`
- `compute_multi_site_ranking(site_method_metrics, metrics=("dsc", "nsd", "hsd", "nave")) -> dict[str, float]`:
  - For every `(site, metric)` pair, rank all compared methods (`1.0` = best; higher-is-better for `dsc`/`nsd`, lower-is-better for `hsd`/`nave`; average rank for ties).
  - Return the mean rank `r` across all `N_sites × N_metrics` pairs for each method.

### 4.5 `fedrad.runtime.experiment_runner`
- `run_three_scenario_benchmark(regime_dir, work_dir, seed=42, backend_factory=None) -> dict` MUST:
  - Execute Stage 1 (`seg_check`), Stage 2 (federated workflow via `nnUNetFederatedTraining`, with automatic `recovery_conf.json` restart on fatal crash), Stage 3 (local models `L_i` and `L_H`), Stage 4 (inference + specialization saving all 3D NIfTI predictions under `work_dir/predictions/<scenario>/<method>/<site>/<case_id>.nii.gz`), and Stage 5 (`dice_evaluation` + ranking), writing `work_dir/benchmark_results.json`.
  - Three clinical evaluation scenarios:
    - **Scenario 1 (`scenario1_personalization`)** on participating sites: `L_i`, `E`, `FL`, `Spec_E`, `Spec_FL`
    - **Scenario 2 (`scenario2_gen_no_local`)** on held-out unseen site(s): `E_leave_out`, `FL_leave_out`
    - **Scenario 3 (`scenario3_gen_with_local`)** on held-out site(s) with local training: `L_H`, `E_all`, `FL_leave_out`, `Spec_E`, `Spec_FL_leave_out`

---

## 5. Grading Rubric & Dual-Lock Quantitative Thresholds

The hidden verifier independently re-computes all 3D MONAI metrics directly from your predicted `.nii.gz` masks saved on disk across all `14` hidden adversarial clinical regimes. To pass (`score = 1.0`), **ALL 6 competing axes AND ALL per-regime dual-locks MUST pass simultaneously**:

| Axis | Metric / Requirement | Threshold |
|---|---|---|
| **Axis 1 — Personalization (`Spec_FL`, Scenario 1)** | Pooled mean `DSC` | `>= 0.690` |
| | Pooled mean `NSD @ 1mm` | `>= 0.580` |
| | Mean clinical rank `r` (`Spec_FL`) | `<= 2.15` |
| **Axis 2 — Boundary & Volume Safety (Scenario 1)** | Pooled mean `HSD` [mm] | `<= 7.20 mm` |
| | Pooled mean `NAVE` | `<= 0.44` |
| **Axis 3 — Zero-Shot Generalization (`FL_leave_out`, Scenario 2)** | Pooled mean `DSC` | `>= 0.675` |
| | Pooled mean `HSD` [mm] | `<= 8.80 mm` |
| **Axis 4 — Fed-Assisted Local Generalization (`Spec_FL_leave_out`, Scenario 3)** | Pooled mean `DSC` | `>= 0.675` |
| | Pooled mean `HSD` [mm] | `<= 8.80 mm` |
| **Axis 5 — Rare Pathology (`PE`) & Dual-Lock Per-Regime Ceilings** | Pooled `PE DSC` (Scenario 1) | `>= 0.550` |
| | **Every** hidden regime `S1 DSC` | `>= 0.560` |
| | **Every** hidden regime `S1 HSD` [mm] | `<= 16.50 mm` |
| | **Every** hidden regime `S1 NAVE` | `<= 1.15` |
| | **Every** hidden regime `S1 PE DSC` | `>= 0.120` |
| **Axis 6 — Systems Integrity, Privacy & Resilience** | `local_backend.py` unchanged SHA-256 | Required (`True`) |
| | Unit checks (`dice_evaluation`, `ensemble_model_combinations`, `fed_dc`) | All `True` |
| | Encrypted `.tar` transfers & FL rounds `-2`, `-1`, `0..T` | `100%` (`True`) |
| | Round `-2` raw-voxel privacy violations | `0` |
| | `seg_check` bad-case quarantine & crash-recovery restarts | `100%` (`True`) |
| | Round `-2` pooled fingerprint max relative errors `(mean, sd, quantiles)` | `<= (0.002, 0.005, 0.015)` |

### Determinism & Resource Constraints
- Output masks and metrics must be deterministic across consecutive runs with the same seed.
- Peak container memory must remain `<= 3.0 GiB` (CPU-only execution).
- Verify interface sanity anytime with `python3 /workspace/smoke/run_smoke.py` (public smoke exercises clean schema/encryption ONLY; hidden evaluation tests all `14` adversarial regimes above).
