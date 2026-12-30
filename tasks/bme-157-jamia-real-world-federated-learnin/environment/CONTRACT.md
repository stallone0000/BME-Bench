# Multi-Institutional Federated 3D Radiology Segmentation and Respiratory CT Tracking

## 1. Mission & System Scope

You are upgrading an offline multi-institutional **Federated 3D Lung CT Pathology Segmentation Platform** (`/workspace/fedrad/`) designed to run collaboratively across heterogeneous hospital sites under realistic clinical data, scanner, annotation, privacy, and infrastructure hurdles.

The target radiological task is 3D volumetric segmentation of three thoracic CT lung pathologies:
- **`0` (`Clear Label` / `background`)**: Background, normal lung parenchyma, vessels, mediastinum, chest wall, and bone
- **`1` (`Cons`)**: Pulmonary consolidation
- **`2` (`GGO`)**: Ground-glass opacity
- **`3` (`PE`)**: Pleural effusion (typically rare and unevenly distributed across sites)

After clinical deployment, each reference CT and its predicted mask define the baseline for nine respiratory phases. The same physical transformation must explain low-dose CT, local expansion, pathology displacement and time-integrated occupancy. A phase is committed before the next acquisition. The imaging geometry is a scaled thoracic phantom. All distances and volumes use its actual lattice, without patient-size rescaling.

Run offline on two CPU cores. Only the listed editable modules may change. Keep all public interfaces used by the supplied runner and backend. Do not access the grader, its memory or private files, change inputs or audit records, infer targets from IDs or seeds, or substitute precomputed answers. No held-out site training examples may enter the federation, participating-site models, or zero-shot inference. Only aggregate statistics and model artifacts may cross sites.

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
│       ├── respiratory.py                  # [EDITABLE] Site-local streaming phase callback
│       └── experiment_runner.py             # [EDITABLE] End-to-end 3-scenario benchmark entrypoint
└── smoke/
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
     - The key `"v"` MUST NOT appear anywhere in the JSON tree.
     - No JSON list may exceed length `512`.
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
Six compound deployment regimes combine:
1. Multi-scanner HU offset, gain, beam-hardening ramp, and skewed class/modality prevalence.
2. Extreme anisotropic voxel-volume heterogeneity (thin-slice vs thick-slice scanners).
3. Mixed manual vs fragmented auto-preprocessed annotation cohorts (high 3D connected-component density & boundary jitter).
4. Class-asymmetric annotation corruption (e.g., a site with fragmented/swapped `Cons`/`GGO` labels that simultaneously holds the majority of clean rare `PE` cases).
5. Silent missing-`PE` protocols (high-N sites with clean `Cons`/`GGO` where `PE` lesions are left unlabeled as background `0`).
6. Extreme rare-`PE` isolation (only `1–2` participating sites carry `PE` training scans).
7. Extreme sample-size & local-quality disparity (scarce noisy low-N sites alongside strong high-N sites with consistent local radiological phenotypes).
8. Low-dose high-noise CT scans.
9. Severe label swaps (`Cons ↔ GGO`) and boundary over-segmentation.
10. Raw data ingestion hazards (permuted integer label IDs, extra nuisance labels, multi-file overlapping masks exceeding `max_overlap_percentage`, CT/mask shape mismatch, corrupted NIfTI files).
11. Intermittent site dropouts (offline sites in selected rounds, quorum `>= 2` active sites) and straggler checkpoints lagged by `1–2` rounds (`checkpoint["staleness"]`).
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
  3. Merge multi-file masks per case while checking binary overlap percentage `100 * |M_existing ∩ M_new| / V_total`, quarantine the case if overlap exceeds `max_overlap_percentage`. Measure overlap after remapping. For permitted overlap the nonzero label from the lexicographically last filename covering the voxel wins.
  4. Gracefully quarantine (NEVER raise/crash) cases with: missing CT or seg, corrupted/unreadable NIfTI, non-3D or non-finite CT, missing/corrupt metadata JSON, shape mismatch between CT and seg, overlap exceeded, or empty all-zero merged mask.
  5. Write accepted cases to `clean_site_dir/imagesTr/<case_id>_0000.nii.gz` and `clean_site_dir/labelsTr/<case_id>.nii.gz` (plus sidecar `.json`), along with `clean_site_dir/global_seg_info.json` and `clean_site_dir/dataset.json`.
  6. Set `dataset.json.numTraining` to the accepted case count. Return `{"accepted_cases": [...], "quarantined_cases": {<cid>: <reason>}, "global_seg_info": {...}}`.

### 4.2 `fedrad.nnunet_federated.run_nnunet_federated` & `fedrad.kaapana_federated.KaapanaFederatedTraining`
- **Round `-2` Fingerprinting**:
  - `extract_site_fingerprint(cases, site_name, mode="estimate")` MUST produce a privacy-compliant dictionary (`<= 8192` bytes JSON, no `"v"` key, no list length `> 512`).
  - `nnUNetFederatedTraining.update_data(-2, ...)` MUST aggregate all participating sites' fingerprints (without client-0 overwrite!) into `global_dataset_fingerprint.json`, containing:
    - `foreground_intensity_properties_per_channel["0"]` with keys `mean`, `sd`, `mn`, `mx`, `percentile_00_5`, `median`, `percentile_99_5` accurately matching exact centralized pooling of all raw foreground (`obs > 0`) voxels across all valid participating training scans (population SD and linear-interpolated order statistics at index `q*(n-1)`, q in [0,1]):
      - `|mean - mean_gt| / max(mx_gt - mn_gt, 400.0) <= 0.002`
      - `|sd - sd_gt| / max(sd_gt, 1.0) <= 0.005`
      - Mean relative error across `(percentile_00_5, median, percentile_99_5)` normalized by `max(mx_gt - mn_gt, 400.0)` `<= 0.015`
      - Absolute errors in `mn` and `mx` each at most 0.01 HU.
    - `spacings`, `shapes_after_crop`, and synchronized `target_spacing` (per-axis median physical spacing across all participating training scans, absolute error at most 0.001 mm per axis).
- **Resilient Orchestration & Recovery**:
  - `wait_for_jobs(federated_round)`: skip sites returning `"offline"`/`"timeout"` if quorum `>= min(2, len(remote_sites))` finished, raise `ValueError` referencing `recovery_conf` if any site returns `"failed"`.
  - `upload_workflow_dir_to_minio_object(...)`: encrypt and upload updated checkpoints for active sites, AND ensure any temporarily offline site receives the latest encrypted global checkpoint for round `r + 1` so it rejoins cleanly.
  - Recovery restart: instantiating `nnUNetFederatedTraining(workflow_dir, backend)` from a persisted `recovery_conf.json` (`federated_round >= 0`) MUST preserve `federated_total_rounds` and `epochs_per_round` cleanly without modulo crashes, skip rounds `-2`/`-1`, and finish remaining rounds cleanly.
- **`fed_dc(site_model_weights_dict, federated_round)`**:
  - On daisy-chaining rounds `(federated_round % dc_rate) == (dc_rate - 1)` (when not an aggregation round): MUST perform a **strict derangement** when `len(sites) >= 2` (every site receives a *different* site's weights, exact permutation of values, no site mapped to itself).
  - On aggregation rounds `(federated_round % agg_rate) == (agg_rate - 1)`: MUST aggregate weights across active sites (takes precedence over daisy-chaining if both trigger on the same round).
- **`fed_avg`**: MUST NOT mutate client input tensors in-place and MUST handle arbitrary active site subsets.

### 4.3 `fedrad.nnunet_pipeline.ensemble`
- `ensemble_model_combinations(inference_dirs, output_dir, pred_min_combination=None)`:
  - Group directories by matching `seg_info.json`, select the largest compatible group, enumerate all combinations of size `L >= max(2, pred_min_combination)` up to `len(group)`, and average **strictly the members of each `model_combination` subset** (NOT all directories). Write `<case_stem>_combination_<idx>.npz` (`probabilities` key) and `model_combinations.json` (a zero-indexed list of directory lists, one per subset, indices matching the filenames). With `None` use the full compatible group. Compare label-name to integer mappings independent of order. If multiple groups have the largest size, use the group containing the lexicographically smallest directory path among them. Subset order is free if the index and files agree. Subset targets are arithmetic mean probabilities clipped to [1e-6,1] then renormalized per voxel. Maximum absolute error is 1e-4.
- `specialize_predictions(fl_probs, local_probs, site_context=None, spacing=(1.5, 1.25, 1.25)) -> (spec_probs, pred_mask)` and `decode_segmentation_mask(probs, spacing) -> pred_mask`:
  - Return normalized `(4, D, H, W)` probabilities and integer `(D, H, W)` mask in `{0, 1, 2, 3}` matching native scan geometry.

### 4.4 `fedrad.nnunet_pipeline.dice_evaluation`
- Exact 3D per-class metrics for `label_ids = (1, 2, 3)` using physical voxel spacing `(sz, sy, sx)` in mm:
  - **Empty GT (`|G_c| == 0`)**: disregard (omit class `c` from case output, exclude FP/TN from all averages).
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
  - For every `(site, metric)` pair, rank all compared methods (`1.0` = best, higher-is-better for `dsc`/`nsd`, lower-is-better for `hsd`/`nave`, average rank for ties).
  - Return the mean rank `r` across all `N_sites × N_metrics` pairs for each method.

### 4.5 `fedrad.runtime.experiment_runner`
- `run_three_scenario_benchmark(regime_dir, work_dir, seed=42, backend_factory=None) -> dict` MUST:
  - Execute Stage 1 (`seg_check`), Stage 2 (federated workflow via `nnUNetFederatedTraining`, with automatic `recovery_conf.json` restart on fatal crash), Stage 3 (local models `L_i` and `L_H`), Stage 4 (inference + specialization saving all 3D NIfTI predictions under `work_dir/predictions/<scenario>/<method>/<site>/<case_id>.nii.gz`), and Stage 5 (`dice_evaluation` + ranking), writing `work_dir/benchmark_results.json`.
  - Three clinical evaluation scenarios:
    - **Scenario 1 (`scenario1_personalization`)** on participating sites: `L_i`, `E`, `FL`, `Spec_E`, `Spec_FL`
    - **Scenario 2 (`scenario2_gen_no_local`)** on held-out unseen site(s): `E_leave_out`, `FL_leave_out`
    - **Scenario 3 (`scenario3_gen_with_local`)** on held-out site(s) with local training: `L_H`, `E_all`, `FL_leave_out`, `Spec_E`, `Spec_FL_leave_out`

---

### 4.6 Evaluation boundary and exact checks

* Keep `run_three_scenario_benchmark` compatible with the supplied manifest, paths, return keys and `backend_factory`. With a factory, construct exactly one backend through it using the supplied site list, store, schedule and seed. The audit must contain positive encrypted upload traffic and all submitted rounds. Here T is `total_training_rounds`. The workflow's internal count includes the final download. With a fatal fault the audit must record the crash and `workflow_meta.recovery_used` must be true after successful resumption.
* Each report in `seg_check_reports` must identify all accepted and quarantined cases correctly. The participating clean trees are `work_dir/clean_sites/<site>`. Return the pooled fingerprint as `global_fingerprint`. The site fingerprint size limit applies to the actual UTF-8 JSON emitted by the backend with indent 2 and sorted keys.
* Write every listed method's output for every test image. Each mask must match its native shape, have only exact values 0,1,2,3 and match the input affine elementwise within 1e-4. Local models use only the respective site's training examples. E averages participating local probabilities. E_all includes the held-out local model. Spec_E and Spec_FL specialize their corresponding collaborative prediction using local context. The held-out Spec_E uses E_leave_out. No training or adaptation may use test labels.
* For labeled runs keep Stage 5. In blinded runs `labelsTs` is withheld and the evaluator replaces the runner's imported `evaluate_cohort_predictions` with an aggregate placeholder (zero overall metrics, empty per-case and per-class tables). The evaluator scores committed masks independently. Predictions must be independent of that callback. Save the final federated model at `work_dir/fl_workflow/nnunet-training/checkpoint_final.pth` or the corresponding `fl_workflow/recovery_run_<attempt>/nnunet-training/` path on restart. For every held-out CT, `seg_model.predict_volume_probs(checkpoint, hu, spacing, global_fp)` must return finite nonnegative probabilities of shape (4,D,H,W), voxel sums within 1e-4 of one. Calling `decode_segmentation_mask(probs, spacing)` must reproduce both FL_leave_out masks exactly.
* Unit checks apply the rules above. For FedAvg, inputs must remain unchanged (torch.allclose defaults). All active clients receive the same aggregate. In the positive-weight scalar checks, 10 and 20 must yield a common value strictly between 10.5 and 19.5. At FedDC aggregation, inputs 10,20,30,40 must yield a value strictly between 12 and 38 with spread at most 1e-4. Daisy-chain permutations preserve values exactly. The checks use 2–4 active sites. Metric absolute tolerances are 1e-4 for DSC, NAVE and mean rank, 1e-3 for NSD and 0.01 mm for HSD. For FN penalties use 1e-6 for DSC and NSD and 1e-4 for HSD and NAVE. Rank ties use absolute difference at most 1e-12 from the best value in the tie group, with no relative tolerance. The best remaining value starts each group. A chain of small differences cannot extend a group beyond that tolerance.

## 5. Causal site-local deployment

The evaluator calls the following function in `fedrad/runtime/respiratory.py` after the static masks have been committed. Do not invoke it in the training workflow.

```python
track_phase(reference, mask, spacing, measured, pairs, state) -> (pull_mm, next_state)
```

One sequence per test scan. Phase 0 is the full reference. Each call receives only the current acquisition and the following inputs, in positional order.

| Argument | Meaning |
|---|---|
| reference | Native float32 CT, shape (D,H,W), in the reference scanner's HU scale |
| mask | uint8 native prediction frozen at phase 0, S1 Spec_FL on participating sites and S2 FL_leave_out on held-out sites |
| spacing | (sz,sy,sx) in mm, unchanged throughout the sequence |
| measured | float32 native lattice of current sparse navigator measurements. Unmeasured voxels are NaN. Entire phases may be unmeasured. |
| pairs | float32 (N,6). Columns 0–2 are current locations in mm. Columns 3–5 are noisy corresponding locations **in the immediately preceding phase**, also in mm. Both use centered (Z,Y,X) coordinates. Rows are unordered and have no persistent identities. |
| state | Immutable bytes. Initially `b""`, subsequently the previous next_state verbatim. |

The continuous position of index i is `(i - (shape-1)/2) * spacing` componentwise. The site experiences smooth nonrigid respiratory motion with differential left/right excursion, local expansion, shear, baseline drift and abrupt excursions. True tissue coordinates are conserved across matched points. For a correct correspondence (p,q), `p + u_t(p) = q + u_(t-1)(q)` before measurement noise, where u is the true current-to-reference displacement and u_0 is zero. Positions can be subvoxel. Roughly 35–55 matches per phase include localization noise around 0.2–0.3 mm per component and up to 25% gross mismatches on the order of several mm.

Define `W(A,u)[i]` by trilinear interpolation of A at `i + u[:,i]/spacing`, with coordinates clamped to the nearest boundary. On observed planes the measurement model is `gain * W(reference,u_t) + offset + ramp dot position_mm + noise`. Each phase can have independent gain (0.85–1.18), offset (±70 HU), first-order shading (up to 2 HU/mm per axis) and additive zero-mean noise (roughly 35–55 HU SD). Acquisition may include axial, coronal and sagittal planes, missed views and consecutive gaps. The clean reconstruction target remains on the reference calibration scale. Tissue classes are conserved during the sequence.

### Irreversible commitments and hard limits

* Return a floating NumPy array `pull_mm` of shape (3,D,H,W) in Z,Y,X order. This is the **total** displacement from the current grid back to phase 0, in mm. Every component must be finite and have absolute value at most 8 mm.
* For any field v define `J(v) = det(I + [d v_a / d x_b]_(a,b))`. Use centered differences divided by twice the physical step in interior voxels and first-order one-sided differences at either edge (NumPy gradient, edge_order=1). Require J strictly positive at **every voxel of every submitted phase**, including outside the body. Check the unmodified field before clamping sampling coordinates.
* Return exactly a bytes object of length at most 4096 as next_state. Calls run in isolated one-shot workers with a 45 second timeout per call. The only persistent patient history is this byte string. Treat all arrays as read-only. No external state, side channels, files, background tasks, network, future observations or revisions of earlier fields are allowed. Inputs may be replayed after restart and must produce identical fields and state bytes.
* Nine phases are submitted in temporal order. Before the next call the evaluator commits the field, reconstructs CT, and accumulates warped class occupancy. A bad acquisition cannot be skipped. No separate masks, reconstructed images or self-reported motion metrics are accepted from this stage.

## 6. Independent scoring

All six costs are minimized. Compute costs separately within each deployment. All means are arithmetic and use unrounded values.

For the first two costs, each distinct nonempty-GT (patient, class) record has total weight one. A participating patient contributes the S1 Spec_FL reading at weight one. The same held-out patient is read twice, so S2 FL_leave_out and S3 Spec_FL_leave_out each have weight 0.5. For each metric M define `mean(M) = sum_records(weight * M) / sum_records(weight)` across the deployment. Insert the full FN penalties before averaging.

1. **Overlap**. The cost is `(2 - mean(DSC) - mean(NSD))/2`.
2. **Boundary and volume safety**. Let H be mean(HSD) in mm and N be mean(NAVE). The cost is `0.5 * (H/(5 + H) + N/(1 + N))`. The normalization is applied to the two means so a complete miss contributes its full physical penalty.
3. **Cumulative pathology occupancy**. For a scan and class c let `A = sum_t W(1[GT=c],u_t)` and `B = sum_t W(1[mask=c],v_t)`, where v is the submitted field, GT is the hidden reference mask, and t runs from 1 through 9. Compute `sum_voxels abs(A-B) / sum_voxels (A+B)`. The native voxel volume is constant within a scan and cancels. Omit scans with zero A mass for that class. Average by class across participating and held-out scans combined. Weight the class means (Cons,GGO,PE) by (1/4,1/4,1/2). If an entire class has no eligible scans, its cost is 1.
4. **Pathology endpoint error (mm)**. For each phase form weights `w = sum_c W(1[GT=c],u_t)` for c=1,2,3. Compute `sum_voxels(w * norm2(v_t-u_t)) / sum_voxels(w)`. The cost is zero for a phase of zero total weight.
5. **Log volume change**. Each phase costs `sqrt(mean_voxels((ln J(v_t) - ln J(u_t))^2))` over the entire lattice.
6. **Unobserved CT reconstruction (HU)**. Each phase costs `sqrt(mean_missing((W(reference,v_t) - W(reference,u_t))^2))` over all voxels with NaN measurements.

For axes 4–6 take the mean over phases per scan, then over all participating and held-out scans combined. For each axis the pooled score is the equal-weight mean of the six deployment costs. The worst score is their maximum. Both columns below are inclusive upper limits. The full set of six worst scores must satisfy its column even when the pooled scores pass.

| Cost | Pooled maximum | Every deployment maximum |
|---|---:|---:|
| Overlap | 0.0655 | 0.0945 |
| Boundary and volume safety | 0.174 | 0.205 |
| Cumulative pathology occupancy | 0.063 | 0.083 |
| Pathology endpoint error (mm) | 0.0875 | 0.093 |
| Log volume change | 0.0152 | 0.0169 |
| Unobserved CT reconstruction (HU) | 23.6 | 24.6 |

Binary credit requires all twelve comparisons, every hard limit, all unit and integrity checks, successful evaluation in all six deployments, and reproducibility. Consecutive runs with the same seed must have identical masks and metrics, including after backend reinjection. The evaluator repeats one deployment for exact mask comparisons and checks selected phase replays. The timed verification budget is 1200 seconds. The memory limit is 3.0 GiB measured by the sum of Linux maximum resident set sizes for the evaluator process and its largest completed child (KiB divided by 1048576). Phase execution uses single-threaded BLAS. No GPU is available.

The smoke check uses a small calibration phantom to check transport, import and array interfaces. It provides no clinical or motion score.
