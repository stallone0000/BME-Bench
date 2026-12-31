# Private source record

Hugo Miccinilli and Theo Di Piazza (equal contribution), “ChronoSurv: A Clinical Pathway-Guided Graph Framework for Multimodal Survival Analysis”, International Conference on Medical Image Computing and Computer-Assisted Intervention (MICCAI), 2026 (venue per seed and repository citation). arXiv:2606.19140v1, 17 June 2026. https://arxiv.org/pdf/2606.19140v1.pdf . Seed has no DOI.

https://github.com/mics-lab/chronosurv at 430a02247fff50048474f984e9da622f0bb8f315 (checked with git rev-parse HEAD). The three local links reference prefetched originals. No license file or source license headers found in this checkout. No external weights or patient data used.

|Paper|Official implementation|Benchmark boundary|
|---|---|---|
|§2 survival setup, §2.4 (6)–(7)|src/training/lightning_module/logistic_hazard_module.py predict_step, _shared_step, _transform_torch and src/utils/xcal.py d_calibration|Retain sigmoid and cumulative survival, right censoring inclusive in discrete risk set. Replace deep training and optional X-CAL by site recalibration. No interpolation between reporting dates.|
|§2.1 (1), Fig. 1|src/model/chrono_surv.py leaf_encoders and forward, src/data/preprocessors/unified_hnc/feature_columns.py|Use structured background, diagnostic, blood and pathology vectors and two slide streams at a frozen feature boundary. Drop optional text branch. Phantom projections and fixed head replace learned checkpoints.|
|§2.2 (2)|src/data/dataset/chrono_surv_unified_hnc.py _create_hetero_graph, src/model/chrono_surv.py conv1_dict and master initialization|Same three steps and master, omit unavailable relations per patient, mean pool patches for master. Dense masked batch avoids sparse image index gaps.|
|§2.3 (3)–(5)|src/model/chrono_surv.py conv1/2/3, layer_norms_conv2 and forward, src/model/modules/temperature_gatv2.py edge_update|Use repository mean relations, explicit self edges, temporal pre-normalization and residual, master self message as in code (paper writes sums, post-normalization and explicit global residual). Dense native torch attention for paired patches, exact singleton attention reduction for others.|
|§3, Tables 1–4 and Fig. 2|config/chrono_surv.yaml, src/eval/survival_eval.py _compute_c_ipcw_multi, _compute_ibs, _compute_d_calibration|Paper compares HANCOCK, TCGA-HNSC and combined cohort with 5 folds, 100 bins, discrimination, IBS, D-calibration and stage/direction ablations. Synthetic test measures clean embedding, temporal state, early/late conditional survival and ordering errors directly, without censoring noise in targets. No claims of patient validation or treatment safety.|

The mixed protocol bridge, site effects, sampling model, frozen numerical parameters and performance limits are benchmark extensions. The original models assume conditionally independent censoring and use no explicit therapy controller or safety limits.
