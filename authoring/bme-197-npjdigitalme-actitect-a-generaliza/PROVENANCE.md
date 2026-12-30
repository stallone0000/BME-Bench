# Private source record

David Bertram, Anja Ophey, Sinah Röttgen, Konstantin Kufer, Nele Merten, Gereon R. Fink, Elke Kalbe, Clint Hansen, Walter Maetzler, Maximilian Kapsecker, Lara M. Reimer, Stephan Jonas, Andreas T. Damgaard, Natasha B. Bertelsen, Casper Skjaerbaek, Per Borghammer, Karolien Groenewald, Pietro-Luca Ratti, Michele T. Hu, Noémie Moreau, Michael Sommerauer and Katarzyna Bozek. “ActiTect: a generalizable machine learning pipeline for REM sleep behavior disorder screening through standardized actigraphy.” *npj Digital Medicine* (2026). DOI [10.1038/s41746-026-02738-8](https://doi.org/10.1038/s41746-026-02738-8).

Journal metadata comes from the supplied seed. The actual full text used for section and line references is [arXiv 2511.05221v3](https://arxiv.org/pdf/2511.05221.pdf), dated 17 June 2026, 37 pages. The PDF and text and the read-only repository are symlinks into the prefetch store. Git HEAD verified at `a088d8e97ac324c40755c8c28fa7a7227664c7f5` in [bozeklab/actitect](https://github.com/bozeklab/actitect), identified in the paper's Code availability statement. No model artifacts or recordings were copied.

| Symlink | SHA-256 |
| --- | --- |
| paper.pdf | ef37261f05197a7d313b33e0c0eb4e60c9920376a130dffb8381754fadad26cd |
| paper.txt | 79d28aecd98b991637b2cb720a3f91c62368d9fa400eccfa19804e3c6ffccd05 |

## Traceability

Paths below use P = `libs/actitect/src/actitect/` and R = `libs/actitect-rbdisco/src/actitect/rbdisco/`. Text line numbers refer to the prefetched extraction.

| Paper | Pinned implementation | Benchmark scope |
| --- | --- | --- |
| §1, Fig. 1a–b, §§2.1, 4.1, 4.2 (1728–1803) | P/actimeter/basedevice.py 161–214, P/processing/file_processor.py 269–325 | Front end and local features separable from disease prediction. Replace binary I/O by timestamped arrays, thermal channel and field summaries. |
| §2.2, Fig. 2a, §4.2, §2.6 (1481–1524) | P/processing/resampling.py 11–45, P/actimeter/basedevice.py 216–283 | Nearest-neighbor union/reindex retained as starter. Extend for irregular sampling and a second synchronized measurement. |
| §2.2 (655–676), Fig. 2b, §4.2 | P/processing/calibration.py 17–179 | Source uses per-axis 10 s SD <15 mg, checks sphere coverage, reweights radial discrepancies and regresses per-axis gain, offset and optional temperature against unit projections. Adapted CalibParams, stationary selection and zero rejection to summaries. The task extends the diagonal sensor to symmetric cross-axis gains. The solution estimates the entire thermal affine correction from robust radial errors. |
| Fig. 2c (785–790), §4.2 | P/processing/filter.py 72–96 | Vendored butterworth_bandpass_array is applied to both traces at 100 Hz, degree 4, 0.8–20 Hz. This uses the array bandpass helper, while BaseDevice also supports sequential low and high passes around unfiltered orientation analysis. |
| §2.2 and Fig. 2d, §4.2 | P/processing/nonwear.py 15–55, P/processing/sleep.py 60–109, 249–289 and 378–469 | Source identifies long stationary runs (>60 min), tracks change in z angle, and selects overnight windows. Paper specifies >4 h with ≥2 h overlapping 22:00–09:00. Task supplies excerpts after window and wear selection. No attempt to infer sleep or nonwear from short traces. |
| §4.2 Eq. (1), Fig. 1a | P/processing/movements.py 16–83, P/utils/data_utils.py 57–58, P/processing/file_processor.py 309–323, P/features/features.py 277–278 and 462–470 | Actual segment_nocturnal_movements and dtype helper run on each result and reference. Strict norm > max(mean + population SD, 0.1 g). Use source hit-to-hit separation ≤1 s, span includes both endpoint samples, local duration gate 0.5–50 s. Edge zeros protect upstream first/last indexing. |
| §§2.7, 4.3, Supplement B Table S2, Supplement F Table S5 | P/features/local_.py 93–114 (energy_features), P/features/features.py 317–339, P/features/global_.py | Use upstream RMS magnitude in reference bouts. Evaluate extent separately on predicted bouts. The full feature bank also includes spectral, peak, autocorrelation and distributional statistics. |
| §§2.3–2.6, 4.3–4.5, Eqs. (2)–(5), Tables S3–S4 | R/blocks/nested_cv.py, R/blocks/hp_optimizers.py, R/processing/feature_ranking.py, R/processing/probability_calibration.py and R/processing/aggregation.py | Context only. Grouped nested validation, held-out cohorts, classifier and patient aggregation are outside this task. Eqs. (2)–(5) summarize selected hyperparameter dispersion by CV, median relative MAD, search-range-normalized IQR and relative range. These are analysis of model selection outputs, never used as waveform operators. |

## Scientific and use boundaries

The paper validates sleep windows against diaries and PSG, and compares predictive performance on the development, local, OPDC and PACE cohorts and a limited single-night external device set. Its private human recordings are unavailable. PSG remains the paper's diagnostic reference. Prevalence shift, incomplete sleep coverage, motor-affecting medications, comorbidities and night-to-night variation limit clinical interpretation. Sections 2.6 and 3 even give different counts in the small cross-device classification example. No clinical operating point is inferred here.

This experiment extends the preprocessing subsystem with a paired bed shaker, moving gravity projection, contact modulation, thermal cross-axis correction, clock irregularity, packet loss, digitization and impulse artifacts. Those details and the error budgets are benchmark design choices. They are neither claims about the clinical cohorts nor metrics reported in the paper.

The repository LICENSE contains separate terms for source and models. Its Section A explicitly says “You may not distribute the software.” The complete code terms are preserved verbatim in environment/LICENSE. This local authoring and testing work does not authorize redistribution, external release, or commercial use. Resolve rights with the licensor before any such reuse. No public upload was made.

## Repair verification

Rechecked both full-text file digests and the pinned repository HEAD for this repair. Section 4.2 and Figure 2c support the 100 Hz target and movement passband. The 16-tap paired reference, matching high-pass operator during fitting, contact interpolation across bursts, correction of irregular spline sampling and dual-window spectral denoising are engineering extensions. They do not alter the source movement or feature definitions. The functional path continues through the stationary selector, the protected array filter, the original grouping routine and the local RMS operator. The independent operator audit and grader measurements are in A-REPORT.md.
