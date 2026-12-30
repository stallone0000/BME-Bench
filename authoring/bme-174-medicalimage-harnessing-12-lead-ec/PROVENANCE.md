# Private source and scope record

Julia Camps, Zhinuo Jenny Wang, Ruben Doste, Lucas Arantes Berg, Maxx Holmes, Brodie Lawson, Jakub Tomek, Kevin Burrage, Alfonso Bueno-Orovio, Blanca Rodriguez. “Harnessing 12-lead ECG and MRI data to personalise repolarisation profiles in cardiac digital twin models for enhanced virtual drug testing.” Medical Image Analysis 100 (2025), 103361. DOI 10.1016/j.media.2024.103361. Prefetched article https://ora.ox.ac.uk/objects/uuid:385b81b0-0539-47dd-a04f-c3f9c1c6c5b2/files/snp193c53f

Official repo https://github.com/juliacamps/cardiac-digital-twin pinned and checked at 816d51fab0837cfe9e20c7d3a318429e9acf0733. Local symlinks paper.pdf, paper.txt, upstream-repo point to the prefetched sources. MIT notice preserved verbatim in the non-agent task distribution at tests/LICENSE. Always distribute with the notice. The anonymous environment alone is an internal evaluation view.

## Source crosswalk

All paths below are relative to src/. Paper numbering follows the extracted full article. The online supplementary appendices are referenced by the article but are not printed in its 16 pages.

| Article | Implementation and benchmark boundary |
|---|---|
| §2.1, Fig 2, §2.5.2, Eq 5 | geometry_functions.py SimulationGeometry, propagation_models.py EikonalDjikstraTet and PrescribedLAT, personalise_to_Twave.py:371. Use fixed activation as in the second inference stage. Replace MRI and first-stage QRS fitting with synthetic ventricular coordinates, fibre triads and prescribed arrivals on a tetrahedral wall. |
| §§2.2–2.2.2, Eqs 1–16 | The split approximation in electrophysiology_functions.py ElectrophysiologyAPDmap.simulate_electrophysiology decouples local reaction from later spatial smoothing. The full PDE and foot-current comparison are background. The upstream torordland/model_ToRORd_diffusion_current_rescaled_IKs_50_percent_GKr.m and related MATLAB population scripts are offline table builders. They are not required to consume a table. |
| §§2.2.2, 2.2.4, Eqs 17–18, 24–25 | cellular_models.py:179–193, electrophysiology_functions.py:271–324. Retain the real parameter unpacking and normalized four-coordinate template including 1e-8. Extend the nearest table entry to a continuous interpolant of supplied action potentials aligned by local activation. Synthetic voltage tables with a plateau and late decay replace subject-specific ionic populations. |
| §2.2.3 Eqs 19–23, Fig 6 | geometry_functions.py:655–734 SimulationGeometry, electrophysiology_functions.py:351–390 apply_spatiotemporal_smoothing and personalise_to_Twave.py:328–419. Source-node fibre projection, inverse anisotropic distances including self, normalized adjacent averages, cumulative suffix updates starting at 100 every 20 ms before 450. The smoothing schedule runs on absolute milliseconds even with subsampled tail data. |
| §2.3, Appendix A.2 reference | ecg_functions.py PseudoEcgTetFromVM:805–891,1022–1076. Use real element volume normalization, inverse transpose and electrode vectors. Recover I, II and Wilson-referenced chest leads. Replace clinical R scaling by a supplied calibration. |
| §§2.4, 2.5.1–3, 2.8, Eq 27, Fig 3 | SA_to_Twave.py, inference_functions.py ContinuousSMCABC, discrepancy_functions.py calculate_ecg_pcc and calculate_ecg_rmse, personalise_to_Twave.py. Retain the inverse task, use deterministic multi-beat estimation and clean held-out waveform and tissue errors in place of stochastic sampling and the weighted clinical discrepancy. |
| §§2.6–2.7, Eqs 28–29, Fig 7, §§3.3–4.2 | translate_Twave_personalisation_to_MonoAlg3D.py, visualise_Twave_drug_effects.py, ecg_functions.py correct_qt_interval. Monodomain and pharmacology are outside the Python forward solver. Use a synthetic graded duration challenge with heterogeneous reserve, motivated by spatial heterogeneity discussed in §§3.3,4.2. No actual dose, QTc claim or drug safety prediction. |

The paper evaluated three healthy subjects (48, 66, 74 bpm), morphology and amplitude, activation and recovery patterns, translated models and seven exposure levels. It notes electrode uncertainty and non-specificity of T-peak to end. The benchmark tests the tractable repolarisation inversion stage with known geometry and registration. It does not require private records, a proprietary runtime, a high-resolution PDE solver, or the reported 18-hour full inference. Its positivity and duration bounds are synthetic model constraints only.

## Vendoring record

The extraction script selects lines from upstream-repo/src, trims comments and unused dependencies, and supplies in-memory adapters. It preserves the parameter dictionary and duration normalization, the per-node oriented edge distance calculation, the inverse-transpose gradient construction, and the volume-weighted electrode vectors. Geometry exposes a CSR version of its normalized rows. The ECG and duration classes provide the two editable regions. No full upstream copy is made.

| Upstream file and lines | SHA-256 of full original file |
|---|---|
| src/electrophysiology_functions.py 271–298 | f493eb2bb70bb5d9ccc70d7975be7aeec032a375b431510fd1fe0341fcd1a883 |
| src/geometry_functions.py 689–734 | 8a842fde2614da248d2f2bf6a92a6fd76f2e4f01de9c1867e0c295977c3bb7e6 |
| src/ecg_functions.py 1022–1076 | 9eb55e432367315f68774c307c8a79be314b96ff13c7876d9351c51831ec04e2 |
