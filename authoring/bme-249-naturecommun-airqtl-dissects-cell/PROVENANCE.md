# Private provenance and redistribution notice

Lingfei Wang. Airqtl dissects cell state-specific causal gene regulatory networks with efficient single-cell eQTL mapping. Nature Communications (2025). DOI 10.1038/s41467-025-66214-9 (journal metadata from seed). The supplied 44-page full text is the January 17, 2025 bioRxiv version, DOI 10.1101/2025.01.15.633041, https://www.biorxiv.org/content/biorxiv/early/2025/01/17/2025.01.15.633041.full.pdf. Sections and equation numbers below refer to that text. The three local links point directly at the prefetched originals.

Official repository https://github.com/grnlab/airqtl at 5f75fb76f855ba6019f0a67a8a3d308990d8d47e (verified git HEAD). Paths below relative to src/airqtl. Retain UPSTREAM-LICENSE verbatim with the source distribution, outside the blind agent view. The named copyright notice must accompany any redistribution. Do not distribute the anonymized subtree on its own.

|Paper location in paper.txt|Repository|Use and boundary|
|---|---|---|
|Methods, Array of Interleaved Repeats and algorithmic accelerations, 1793–1844 and 1982–2060. Supplementary Note 1.4.2–3, Eqs. 7–9|air.py class air, kinship.py eigen, heritability.py estimate|Use the original count-rescaled SVD in eigen. Compress sums by donor and state as in estimate, using NumPy instead of the general torch tensor wrapper.|
|Methods, linear mixed model, 1845–1892 and Eq. 2|heritability.py prod, nll2, nll3_est, estimate and op.py mmatmul, mmmatmul|Use original prod for the precision correction. Replace null variance optimization with solver-supplied group covariance in cell-noise units. Generalize the covariate projection to a whole cis panel.|
|Methods, state specificity, Eq. 1, 1893–1981|association.py multi, multi_gxc_f0, multi_gxc_f1, multi_gxc|Two state slopes span the main and genotype-by-state effects. Here the estimand is joint additive, conditional on other variants in a block. No dominance term or fixed paper P-value procedure.|
|Methods, simulation, Eqs. 3–4 and cell type-specific extension, 2363–2669|sim.py sim1_b and sim1|Generate at normalized log expression level with both donor and cell noise. Extend to retained LD, latent programs and imbalanced states. No read-count resampling, external data or normalization package needed.|
|Methods, statistical performance and Type I error evaluations, Eq. 6, 2940–3060|association.py multi and fmt1, pipeline/eqtl.py|Test signed effect recovery and false effects separately by truth class. RMSE and challenge thresholds are benchmark choices.|
|Methods, cGRN inference, 2150–2280|pipeline/cgrn.py mr, merge|Downstream motivation only. No trans-network, ratio estimate or causal intervention claim.|

The paper flags confounding, expression-dependent attenuation and null miscalibration. This is a statistical simulation of post-QC expression. Paper QC exclusions and clinical treatment constraints do not apply to the synthetic panel. It does not represent a patient decision system.

## Round 1 benchmark extensions

The same revision and the two protected kernel excerpts were rechecked locally. The added sample-sheet permutations, shifts in library precision, quality response drift, latent expression scoring and regime-level limits are synthetic benchmark design choices. They extend the normalized expression simulation and paired-state analysis described above. No real samples, identities or linkage records enter the task. The fixed transport, kernels and extension signatures are unchanged. See the Round 1 report for isolation checks and the paired donor inference design.
