# Private grounding

Yuxiang Wei, Anees Abrol, and Vince D. Calhoun. “Hierarchical Spatio-Temporal State-Space Modeling for fMRI Analysis.” RECOMB 2025. Full text arXiv:2408.13074v3, 20 March 2025, https://arxiv.org/pdf/2408.13074v3.pdf. No DOI in seed. Local paper.pdf and paper.txt link to the prefetched version. Official repo https://github.com/yuxiangwei0808/functionalmamba at f228c5b1ed92466d2a6ddc8c78f9a354dba9364c (verified HEAD). Paths below use F = FunctionalMamba/functional_mamba and S = FunctionalMamba/mamba/mamba_ssm.

| Paper location | Repository at that commit | Scope |
|---|---|---|
| §2.2 Eqs 1–2 | S/ops/selective_scan_interface.py selective_scan_ref lines 85–151, S/modules/mamba_simple.py _forward_feature | Exponential state transition. The reference code uses delta times B for the input. The port specializes to real scalar states, with gates chosen for normalized input, and evaluates the same recurrence in parallel. |
| Fig 1, §3 stage transitions | F/model_hub.py mambaf_multi_st_base_v1_004, F/patch_embed.py PatchEmbedSpatioTemporal, F/models_mamba.py FunctionalMambaMultiLayerST.forward_features | Channel expansion and strided 3D patch merge. Two frozen scales for inverse experiments in place of four trained classification stages. |
| §3.1 Eq 3 and CVA | F/models_mamba.py lines 675–767 _forward_stage and 849–898 component_window_partition, component_window_reverse, component_roll | Retain paired encoders, positional transforms, regrouping, inverse regrouping and residual fusion. Paper's axis folding preserves every frame and edge. Repo averages over complementary axes before broadcast addition, which would lose local dynamics. Use paper folding here. |
| §3.2 Fig 2 | S/modules/mamba_simple.py forward lines 378–394 and 434–456, F/models_mamba.py Block.forward | Reversed branch and component row reset, batched with shared coefficients. |
| §3.3 Eqs 4–10 | F/rotary_embedding_torch.py lines 29–68 and get_axial_freqs, F/models_mamba.py _forward_stage | Symmetric spatial involution in repository cosine/sine convention, sorted endpoints ensure identical phases of mirrored edges. Temporal inverse fixes reverse sign on second half rotation in the original. |
| §4.1 | dataset.py DfncDataset.__getitem__ 2DT; engine.py | Upstream loads precomputed Pearson dFNC. Here synthetic BOLD draws replace protected data. Full subjects in paper use 53 components and seven networks. |
| §§4.2–4.4 Tables 1–3, Figs 3–4 | main.py, engine.py, model_hub.py | Sex and dementia ACC/AUC, age and fluid MAE/MSE on HCP/UKB/ADNI, branch/position ablations and connectivity and temporal spectrum interpretation. No clinical treatment limits. We test recoverability of dynamic network structure from the intermediate representation. No patient inference, weights, training or replication of cohort results. |

The inverse problem, acquisition calibration, erasures, readout coefficients, metrics and safety constraints are benchmark extensions. Only code from F is vendored. The scalar gate implementation is newly written to avoid importing third-party extension code or redistributing named notices. See the report for implementation checks.

## Repair extension

The paired sign uncertainty is a synthetic stress model of the arbitrary polarity of local component maps. It acts on the scanner correlations immediately before §3.1 axis folding. The benchmark pairs adjacent components to share a sign and retains the connectivity convention of §4.1 for clean and canonical targets. The stronger temporal coefficient 1.40 in the §3.1 residual fusion is a frozen benchmark calibration. Neither the polarity distribution nor the numerical coefficients are claimed as paper results. The official repository and upstream code paths above are unchanged.

## Burst-motion revision

The same paper sections, repository and CPU specialization apply. The §4.1 Pearson measurements now pass through a calibrated covariance model with a distinct rank-one transient motion source before normalization and local polarity changes. This is an artificial stress test of overlapping windows and temporal propagation in §3.1–3.3. The Gaussian burst, dropout model and square-root power score are engineering choices for this benchmark. They imply no clinical cutoff. The oracle uses the upstream spatial and temporal layers both for small-signal perturbations and for full chronological replays when comparing neighboring windows.

## Independent review repair

The same paper, upstream SHA and operators remain on the execution path. In the inverse, the within-system covariance estimate uses the system grouping motivated by §3.1 and §4.1. Estimation from whitened means, conditional covariance projection onto packet constraints and the numerical thresholds are benchmark design choices. The independent acquisition generator stays unchanged, as documented by comparison to blind-NvEHnM/frozen.sha256. The local checkout and prefetched full text were rechecked for this revision.
