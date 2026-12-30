# Provenance Record — `bme-157-jamia-real-world-federated-learnin`

> **PRIVATE AUTHORING ARTIFACT — NEVER COPY INTO `tasks/`!**

## Paper Citation
- **Title**: Real-world federated learning in radiology: hurdles to overcome and benefits to gain
- **Authors**: Markus R. Bujotzek, Ünal Akünal, Stefan Denner, Peter Neher, Maximilian Zenk, Eric Frodl, Astha Jaiswal, Moon Kim, Nicolai R. Krekiehn, Manuel Nickel, Richard Ruppel, Marcus Both, Felix Döllinger, Marcel Opitz, Thorsten Persigehl, Jens Kleesiek, Tobias Penzkofer, Klaus Maier-Hein, Rickmer Braren, Andreas Bucher
- **Venue**: Journal of the American Medical Informatics Association (JAMIA), 2025
- **DOI**: `10.1093/jamia/ocae259`
- **Preprint URL**: `https://arxiv.org/pdf/2405.09409.pdf`
- **IEEE EMBC 2025 Theme**: `T11_BHI` (`Theme 11: Biomedical and Health Informatics and Clinical Decision Support Systems`)

## Official Upstream Repository
- **Repository URL**: `https://github.com/kaapana/kaapana`
- **Pinned Commit SHA**: `0e968a059c4d4087ba6557bc528ee18b843acd4d`
- **License**: Apache-2.0 (see `upstream-repo/LICENSE`)

## Paper Sections / Equations / Algorithms ↔ Upstream Repo Files Mapping

| Paper Section / Equation / Table | Core Biomedical / Systems Mechanism | Official Upstream Repo File(s) | Vendored & Cleaned Task File |
|---|---|---|---|
| Materials & Methods — *FL infrastructure* (Fig. 1) & Table 2 Phase 5 Steps 1–4 (*Running FL, Handling stragglers, Managing failing FL experiments, Restarting failed FL experiments*) | Multi-round federated orchestration (`distribute_jobs`, `wait_for_jobs`, tar + authenticated encryption, checkpoint download/upload, `create_recovery_conf`, `load_model_weights`, `fed_avg`, `fed_dc`, `save_model_weights`) | `data-processing/base-images/base-python-cpu/files/kaapana_federated/kaapana_federated/KaapanaFederatedTraining.py` (L1–L697); `data-processing/kaapana-plugin/extension/docker/files/plugin/kaapana/operators/HelperFederated.py` | `environment/fedrad/kaapana_federated/KaapanaFederatedTraining.py` |
| Materials & Methods — *Training details* (p. 5, Eq. 1) & Table A.1 (*nnU-Net federated self-configuration & dataset fingerprinting*) | Round `-2` federated dataset fingerprinting (`collect_intensity_properties`, `estimate_global_intensity_properties`, channel/label consistency checks, spacing/shape aggregation), round `-1` shared model init, multi-round training & recovery mode, final model export | `data-processing/processing-pipelines/nnunet-federated/processing-containers/nnunet-federated/files/run_nnunet_federated.py` (L1–L425); `data-processing/base-images/base-nnunet-v2/files/patches_262/fingerprint_extractor_262.patch`; `nnUNetTrainer_262.patch` | `environment/fedrad/nnunet_federated/run_nnunet_federated.py` |
| Table 2 Phase 4 Step 3 (*Data filtering and ensuring DL-readiness*, H3.1–H3.3) & Results — *Data characteristics* (Fig. 3) | 3D NIfTI segmentation metadata validation, label harmonization to `global_seg_info.json`, dimension/shape alignment, overlap detection, CCA / voxel-volume / HU heterogeneity profiling | `data-processing/processing-pipelines/nnunet/processing-containers/seg-check/files/start.py` (L1–L1019); `data-processing/processing-pipelines/nnunet/processing-containers/nnunet/files/create_dataset.py` | `environment/fedrad/nnunet_pipeline/seg_check.py` |
| Materials & Methods — *Study design* (Table 1: `L_i`, `E`, `FL`, `Spec(E)`, `Spec(FL)`, `E_{leave-i-out}`, `FL_{leave-i-out}`, `Spec(FL_{leave-i-out})`) & Results (Tables A.2–A.7) | Multi-model probability ensembling, model combination enumeration, local-federated specialization (`Spec(FL)` / `Spec(E)`) | `data-processing/processing-pipelines/nnunet/processing-containers/nnunet/files/ensemble.py` (L1–L342) | `environment/fedrad/nnunet_pipeline/ensemble.py` |
| Materials & Methods — *Evaluation metrics and ranking* (p. 6, Eq. 2: `DSC`, `NSD @ 1mm`, `HSD [mm]`, `NAVE`, FP disregard, FN penalties `0/0/260/20`, average rank `r`) | 3D NIfTI volumetric clinical evaluation using MONAI (`DiceMetric`, `compute_surface_dice`, `compute_hausdorff_distance`, `compute_normalized_average_volume_error`) with physical voxel spacing | `data-processing/processing-pipelines/nnunet/processing-containers/dice-evaluation/files/start.py` (L1–L612); `data-processing/kaapana-plugin/processing-containers/seg-eval/files/eval_nnunet_predict.py` | `environment/fedrad/nnunet_pipeline/dice_evaluation.py` |

## Upstream behavior and benchmark stress cases
1. **`run_nnunet_federated.py` L84–106 (`estimate_global_intensity_properties`)**: Uses running mean `(total_mean / total_samples)` inside the loop instead of exact final pooled mean (Chan/parallel variance formula bug), and weights by scan count `len(spacings)` rather than foreground voxel counts; weighted mean of site percentiles fails on skewed multi-scanner bimodal HU distributions.
2. **`run_nnunet_federated.py` L274–282 (`update_data`, round `-2`)**: Copies `concat_dataset_fingerprints` (client 0's intensity stats) instead of `dataset_fingerprints` (client `idx`'s intensity stats) when `fed_global_fingerprint == "estimate"`.
3. **`run_nnunet_federated.py` L135–167 (`__init__` recovery mode)**: Recovery subtracts one and later restores the final synchronization round. The benchmark checks the persisted T+1 convention and the epoch divisor across restart.
4. **`KaapanaFederatedTraining.py` L511–550 (`fed_dc`)**: Zips `shuffled_site_keys` with `[site_model_weights_dict[key] for key in shuffled_site_keys]`, producing an identity map instead of cyclic/deranged daisy-chaining.
5. **`KaapanaFederatedTraining.py` L304–339 and L436–509 (`wait_for_jobs`, `fed_avg`)**: Hard-fails on single offline/crashed site, ignores straggler checkpoint staleness, mutates client-0 weights in-place via pointer aliasing, and applies blind sample-count averaging that degrades under class-asymmetric annotation heterogeneity (Paper Table A.5 & Discussion p. 14–15: heterogeneous auto-preprocessed sites vs manual sites. Rare PE starvation and silent omissions are benchmark stressors).
6. **`ensemble.py` L270–284 (`main`)**: Passes all `ensemble_dirs` instead of the current `model_combination` subset; naive equal-weight `Spec(FL)` degrades weak/scarce-PE sites (Paper Table A.3 `UKK` paradox: `FL=0.39 -> Spec(FL)=0.27`).
7. **`dice-evaluation/files/start.py` L190–230 (`compute_metric`)**: Omits physical `spacing` in `compute_hausdorff_distance`, lacks exact paper FP disregard and FN penalties (`DSC=0, NSD=0, HSD=260.0mm, NAVE=20.0`), and omits Eq. 2 multi-site ranking.


## Scope of the adaptation

The paper's Eq. 1 uses unweighted synchronous updates. The repaired platform extends these updates with class reliability, stale checkpoints and offline clients. The on-disk backend simulates site boundaries, object storage and failure schedules. The experiment runs on synthetic NIfTI phantoms with a small trainable volumetric network in place of the paper's full 1000-epoch training budget. No hospital records or pretrained parameters are included.

The local runner calls the clinical evaluation and site ranking functions for the three Table 1 scenarios. Eq. 2 specifies averaging ranks over sites and metrics. The benchmark defines the additional absolute tie tolerance and best-in-group convention. The hidden verifier uses its own metric implementation. Respiratory registration, sparse navigators, restart bytes, Jacobian limits and occupancy scoring are task extensions applied to the committed site masks. They are outside the paper's experimental claims.
