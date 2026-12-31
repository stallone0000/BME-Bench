# Stage 0 source audit

Mayang Zhao, Tao Peng, Zhi Chen, Tianyu Xiong, Bing Li, Xiaoli Zheng, Yuhua Huang, Liming Song, Yao Pu, Zihan Li, Jing Cai and Ge Ren (2026). “Functional-based multi-omics early prediction of radiation pneumonitis in NSCLC using AI-generated perfusion and ventilation from planning CT”. *Physics in Medicine & Biology* 71, 065013. Published 27 March 2026. [DOI 10.1088/1361-6560/ae5209](https://doi.org/10.1088/1361-6560/ae5209). [Full text](https://ira.lib.polyu.edu.hk/bitstream/10397/118928/1/Zhao_2026_Phys._Med._Biol._71_065013.pdf).

- repo_url = https://github.com/mamayang/functional-based-radiation-pneumonitis-prediction
- head_sha = 9ed6daa3a6af68e6b0f28a52fa20b8da7eddd503
- Section 1 links this repository. Local HEAD matches the seed. Its tracked tree contains one README and 26 Python files. The three local links point to the prefetched originals.

## Paper to source mapping

| Paper | Upstream implementation and gaps |
| --- | --- |
| §§2.1–2.3, Fig. 1, Table 1 | 121 stage III NSCLC cases, 6 MV IMRT, 50–70 Gy in 1.8–2.2 Gy fractions, endpoint CTCAE v4.0 grade ≥2 after at least six months of follow-up. Clinical table ingestion and filtering in `s1_read_clinical_xlsx.py`, `s2_set_clinical_condition.py`. No cohort in tree. Data availability statement restricts distribution. |
| §§2.3–2.4 | Planning CT spacing 1.152 × 1.152 × 3 mm, 3 mm dose grid, common 1 mm isotropic grid and CT window −1000 to 400 HU. `preprocessing/s1_get_lung_CT.py`, `s3_CT_preprocessing.py`, `s4_get_dose.py` and `s6_CT_Dose_Crop.py` cover parts of grid resampling and cropping. |
| §2.4, Fig. S1 description | CT-to-Q attention residual encoder-decoder and CT-to-V Gaussian interpolation of supervoxel mean density with 3D smoothing are absent. `preprocessing/s8_get_perfusion.py` reads an existing function.nii and resamples it. `preprocessing/s11_function_preprocessing.py` expects moved_back_perfusion.nii and calls undefined get_crop_info and crop_image methods. |
| §2.5, Fig. 3 | `preprocessing/s7_grow_mask.py` dilates GTV by nominal 3 mm. Paper excludes PTV from lung and defines high function by Q > 0.3 or V > 0.3. `preprocessing/s9_get_low_funtion_mask.py` and `s10_get_high_funtion_mask.py` threshold Ven_1500_7.mha and moved_back_perfusion.nii separately relative to each maximum. Low masks also exclude values ≤0.001 times maximum. No PTV exclusion or high-mask union in these scripts. The imported options module is missing. |
| §2.5, Fig. 4 and §3.5 Eq. (1), Fig. 10 | 3,372 CT and 1,041 dose features including texture and dose statistics. Eq. (1) gives size-zone nonuniformity as the sum over zone sizes j of the squared sum over gray levels i of P(i,j). No extractor, PyRadiomics invocation or implementation of Eq. (1) in tree. `s3_mullti_feature_combine_parallel.py` lines 19–63 load precomputed ROI tables, then process_modality joins feature groups. |
| §2.6, Fig. 5a | `s4_combine_features_parallel.py` and `utils/feature_selection.py` implement subsampling, variance and ANOVA filters, LASSO, F-score, mutual information, frequency ranking and correlation pruning. Paper specifies 100 draws of 70% of the majority class plus minority cases, p < 0.05, top 10% or at least 40 and correlation cutoff 0.5. Code samples 70% of all rows without a fixed seed. |
| §§2.7–2.8, §§3.2–3.6, Tables 2–6, Figs. 5b–9 | `s5_radiomics_classifier_parallel.py` performs downstream classifier comparison on tabular inputs. The paper evaluates nine region/modality combinations with 13 classifiers and ten folds using AUC, accuracy, precision, recall and F1. Best reported high-function combined model has AUC 0.8795 ± 0.1053. Section 4 notes limited external validation and no direct planning evaluation. |

## Gate decision

SKIP_NON_FIT under the missing-core-source rule. The tree supplies useful image preparation and downstream statistical selection. Both substantive image inference and extraction stages between planning volumes and predictive features are missing. Phantom inputs can replace private scans but cannot supply the missing upstream operators. Recreating those stages independently would put newly authored code at the center of the benchmark. No Docker or performance claim was made.
