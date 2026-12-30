# Private source record

Yi-Chen Lee and Peirong Liu. “HemoPIC: A Physics-Informed Cerebral Hemodynamics Digital Twin for Brain Perfusion.” MICCAI 2026, oral per repository README. Full text read from paper.txt (11-page linked PDF, arXiv:2607.08799v1, 8 July 2026, https://arxiv.org/pdf/2607.08799.pdf). No DOI supplied. Official repository https://github.com/jhuldr/hemopic at 771c25bea63457ec9bb53e37e1c31a7c3f157e16, verified with git rev-parse. MIT, institutional copyright retained. Prefetch links only.

| Paper | Official implementation | Benchmark correspondence |
|---|---|---|
| §2.1 regional boundary fluxes, Eq (1) | HemoPIC/models/models_windkessel.py, windkessel_outflow_from_r_tau | Constant inflow, initial outflow p0/R, relaxation time RC. Both reset pressures are prescribed as ratios of steady flow. No attempt to identify R and C separately. |
| §2.1 Eqs (2–4) | HemoPIC/models/models_tracer.py, tracer_update | Regional integration, negligible boundary diffusion, mixed outlet, exponential step with left-held drive and floored discharge. The PDE is motivation, not an implemented spatial PDE solver. |
| §2.2 Eq (5), §3 setup | HemoPIC/core/roi_fit.py fit_roi_curve, core/preprocessing.py, config.py, core_pipeline.py lines 83–109, 236–301 | Positive parameters, shared peak-normalized proxy, concentration scale, flow and volume priors, time weights. Original uses log-space Powell, data-derived medians, regularization 0.06/0.04/0.04/0.002 and Gaussian smoothing 1.8 frames. Extend the regional fitting and preprocessing modules for simultaneous inverse imaging. |
| §3.1 Figs 2–4 | HemoPIC/core_pipeline.py lines 326 onward, Eval/summary_maps/run_eval_summary_stats.py, Eval/cvt_check/run_eval_cvt.py | Last fifth outflow scale, volume and MTT identity. Evaluate regions directly, no voxel redistribution. |
| §3.2 Fig 5 and Table 1 | Eval/utils/tracer_estimation/main.py weighted_errors and Eval/Windkessel/run_eval_tau_report.py | Full passage error and relaxation dynamics. Benchmark uses phantom truth including a response to a new reset instead of cohort summaries. |

Original evaluation uses 44 ISLES 2017 subjects, GM/WM subclusters, lesion and contralateral comparisons. The source does not specify treatment safety thresholds. Here all positivity, closure, consistency and error gates are engineering constraints for simulated acquisitions. No patient data, third-party segmentation, model downloads or clinical validation. Calibrated paired resets, branch delays, moving spatial response and nuisance processes are benchmark extensions. Use per-second flows internally to match seconds and mL, explicitly converting the reported per-minute scale. CPU path uses the shipped NumPy/SciPy stack.

## Integration audit

The starter vendors the original core/preprocessing.py and core/roi_fit.py with whitespace/import cleanup and new hooks. Fixed models/models_windkessel.py and models/models_tracer.py broadcast across regions and resets, with the scalar update order preserved. In the solution, fit_scan replaces the single-ROI objective on the paired data path. Its analytic derivatives accelerate inverse estimation. The public reporting layer always calls both adapted upstream forward functions for the actual estimates. The private vectorized phantom computes truth and checks replay independently. The optional private validation script under a-controls/ reads the two original implementation files through a read-only mount and compares 480 scalar trajectories with the batched path, including partial frames and varied reset pressures. See validation.log. The initial discharge in this benchmark can differ between resets while the same steady inflow, volume, transport and relaxation parameters persist.

## Repair audit

Rechecked the linked full text and read-only checkout at the recorded commit. The tracer update in models_tracer.py clamps the effective discharge before calculating both decay and drive. The fitted derivative now treats that branch as constant in log relaxation time. The map continues to use the unfloored relaxation output. The joint conversion uses the feasible interval of scales at fixed V/F. Moving two optional imports into the original scalar routines affects only startup. Role B's replacement generator and independent replay are retained. The pressure floor regression includes the zero reset and a short-step derivative test. See a-controls/validate.py and validation.log.

## Motion repair

The additional acquisition model is a benchmark extension to the observation term of §2.2 Eq. (5). A detector offset persists across three consecutive samples in each run. Partial elimination of the offset preserves time contrasts even when the block mean is unreliable. The same projection is applied to the derivative products across both neighboring regions. The forward states and maps still come from the two upstream models, with no change to reset timing, discharge flooring or pressure-response evaluation. The original independent generator and replay remain in tests/experiment.py. The public contract now identifies the acquisition clock for the offset without prescribing an inverse algorithm.

## Low-noise repair

Rechecked the linked full text and checkout HEAD against the seed. The paired fit extends §2.2 Eq. (5) by separating early mismatch due to unknown transport and baseline parameters from the instrument variance. The fit retains the measured variance in its prior precision. The pressure and tracer operators, time weighting, tail maps and independent phantom replay are unchanged. The solver and detector robustness schedule are benchmark adaptations. Neither schedule is claimed as a result of the paper.
