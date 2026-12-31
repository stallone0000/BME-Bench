# Role A repair and verification

## Scope and source

The pinned upstream source and paper are mapped in PROVENANCE.md. The task uses registered 1 mm synthetic MRI, four ordered contrasts, the fifteen nonempty acquisition subsets and pre-blur WT, TC and ET definitions. Both inference hooks sit on the extracted operators' execution path. The full training pipeline and clinical performance claims are outside this benchmark. The authorized ARM64 imaging image supports the entire reduced graph on two CPU threads. There is no GPU reservation, extra installation, model download or patient data.

The starter and frozen operators retain their original hashes. The private verify-source.py check found identical executable statement trees for all three extracted operator bodies at the pinned commit. In engine.infer, the calibrated residuals and their uncertainties determine the per-contrast log compatibilities. GaussianBank.forward fuses the observed experts and prior. The native posterior and the context from six directional matrix-memory line scans both enter the tissue prior. PairedGate.forward then recalibrates both decoder outputs using the channel and spatial branches before the fixed segmentation and reconstruction projections. The isolated worker checks byte and syntax integrity, traces these calls on smoke, tests immutability and deterministic repeats on real crops, and evaluates only engine outputs. These are functional checks within a shared runtime, with no claim of hostile-code isolation.

## Changes after the blind failure

* Removed the lesion centroid, fitted ellipsoids, radius clamp and compartment shells. Support now comes from coherent multichannel change, including disconnected components. Local departures from edema, proximity to probable necrotic tissue and signal cancellation at fluid interfaces influence class evidence. Cavity can occur on either side of any boundary. The receive field and biological variability remain latent.
* Fit the complete quadratic log gain on peripheral normal tissue with iterated spatial outlier rejection. Independent squared terms span isotropic falloff too. Compare signed single and symmetric circular y replicas after projecting out field variation, refine amplitude, invert the mixing and refit the field. Estimate local quadrature variance from high-frequency residuals. The amplitude correction retains one real-noise variance for a noisy sample. Subtracting twice the variance would debias squared magnitude, a different estimand.
* The compiled mean-field sweeps update a backprojected multicontrast residual with a truncated PSF autocorrelation and six-neighbor regularization. The reconstruction branch refits blurred fractions on the probability simplex. This approximate inverse trades off sharp labels, absent-contrast prediction and gradient fidelity. It cannot recover unobserved biological variation exactly.
* Retained B's default seed, all 262 original draws, contrast masks, nuisance distributions, float64 metric definitions and 120 checks, including the 2% per-exam false-positive limit. The second worker now generates only its two independently seeded repeats by their global indices 0 and 587. These refer to the same first contrast-enhanced T1 case and fourth all-sequence case as indices 0 and 255 before expansion. The grader also has updated cohort counts and ten recalibrated loss limits. The contract states acquisition order, coordinate and wrap conventions, tissue priority, noise interpretation, boundary rules and checks. The smoke fixture remains interface-only.

## Why expand the cohort

The first repaired inverse passed all 120 checks twice on each original 262-exam run, including the randomly drawn 968481110 seed. On that draw, the worst ET margin was only 5.015% and the worst WT margin reached 31.1%. A fixed ceiling cannot put losses 0.30029 and 0.37519 within 15–24% simultaneously. The 24-exam single-sequence strata were especially sensitive to lesion mix. The historical JSON, frozen thresholds, seed and summary are retained in repair/original262. That seed now serves as a regression cohort.

The revised test increases replication within the existing regimes. It keeps every previous exam, every safety gate and equal regime weighting. The independently seeded generation function, anatomical variation, receive, noise, ghost and biological distributions and within-regime stress cycle remain unchanged. The first 80, 24, 24, 24 and 10 cases respectively are identical to the original suite for any given master seed. Further cases follow the original seed rule, without filtering outcomes or choosing easier scans. The extra cases make the regime means more stable. The headroom claims below apply to measured suites, with no guarantee for arbitrary future samples.

The expanded original seed exposed a native T1 case at 2.0093% false positives. The revised segmentation decision applies a higher false-positive cost to low-contrast tissue boundaries after probability estimation, leaving the synthesis fit intact. The limit stays at 2%. In a separate paired normal-tissue ablation on 36 complete exams, mean per-channel RMSE decreased from 0.028239 without deghosting to 0.026910 with it. Errors decreased in 81 of 144 channels. The improvement is an average, with noise amplification possible on individual channels. Reproduce with ./run.sh physical physical.

The interim frozen 596-case build passed all checks twice on both the development seed and 972969472. Its worst WT ceiling of 0.0787 yielded 14.90% on the latter. Only that ceiling changed to 0.0827, which gives approximately 20% margin on the development mean of 0.066165. The interim draw is now a calibration result. Its ten margins against the revised limits span 19.02–22.03%. The files in repair/interim preserve the previous thresholds, seed, repeated runs and Harbor outputs. The final holdout was drawn after this change.

The expanded diagnostic run on 7563011 gives 19.22–23.93% under the final ceilings. The earlier 968481110 calibration sample still has unusually low WT error, equivalent to 27.59% worst-WT margin under the final ceilings. That diagnostic lies outside the target band. Its other nine margins span 17.49–21.75%. These are retrospective calculations from repair/revised2 and repair/revised1 respectively. Neither is treated as an independent final holdout.

## Calibration and holdout

Development includes B’s original master seed 20260300 and two diagnostic seeds 7563011 and 47913091. The final-freeze.sha256 manifest covers the whole task tree. After freezing, the private authoring script sampled independent master seed 750847174. The container copies the verifier to a temporary layer and varies only its master seed for that run. Each suite uses 192 contrast-enhanced T1, 160 native T1, 32 FLAIR, 80 T2 and 12 per multi-contrast subset. The pooled means give each subset equal weight. The worst column takes its maximum separately for each loss. Headroom is 100 × (1 − loss / ceiling), using unrounded values.

| Scope | Axis | Ceiling | B seed | Margin | Fresh | Margin | Worst subset B / fresh |
|---|---|---:|---:|---:|---:|---:|---|
| Pooled | WT | 0.01935 | 0.0155804 | 19.48% | 0.0151177 | 21.87% | — |
| Pooled | TC | 0.08835 | 0.0722141 | 18.26% | 0.0698826 | 20.90% | — |
| Pooled | ET | 0.1144 | 0.0918617 | 19.70% | 0.0907235 | 20.70% | — |
| Pooled | Completion | 0.0281 | 0.0223062 | 20.62% | 0.0221650 | 21.12% | — |
| Pooled | Gradient | 0.0184 | 0.0146067 | 20.62% | 0.0146025 | 20.64% | — |
| Worst | WT | 0.0827 | 0.0661652 | 19.99% | 0.0646507 | 21.83% | R01 / R01 |
| Worst | TC | 0.27 | 0.2133637 | 20.98% | 0.2179675 | 19.27% | R02 / R02 |
| Worst | ET | 0.411 | 0.3252976 | 20.85% | 0.3258712 | 20.71% | R02 / R02 |
| Worst | Completion | 0.057 | 0.0451344 | 20.82% | 0.0449278 | 21.18% | R02 / R02 |
| Worst | Gradient | 0.0301 | 0.0239854 | 20.31% | 0.0236136 | 21.55% | R02 / R02 |

## Determinism and hard gates

All regime summaries and floating losses match exactly across the two runs for each seed. Each execution also checks reversed repeat order and independent-process tensor digests. Both verification paths retain 19 integrity checks, 90 regime checks and 11 aggregate checks. The safety column counts exams with valid output, nested masks, all true intersections and normal-tissue false positives within 2%.

| Run | Reward | Checks | Safety | Maximum FP | Wall seconds | 600 s / wall | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 120/120 | 596/596 | 1.704% | 80.184 | 7.48× | 1499.96 |
| dev2 | 1.0 | 120/120 | 596/596 | 1.704% | 88.724 | 6.76× | 1503.1 |
| blind1 | 1.0 | 120/120 | 596/596 | 1.263% | 67.731 | 8.86× | 1510.86 |
| blind2 | 1.0 | 120/120 | 596/596 | 1.263% | 76.813 | 7.81× | 1511.56 |
| nop | 0.0 | 20/120 | 71/596 | 93.829% | 36.957 | 16.24× | 1499.74 |
| standalone_bypass | 0.0 | 20/120 | 71/596 | 93.829% | 43.956 | 13.65× | 1498.89 |
| decoupled_or_static | 0.0 | 26/120 | 42/596 | 49.559% | 36.361 | 16.50× | 1497.7 |
| strong_competent_baseline | 0.0 | 86/120 | 546/596 | 2.426% | 58.066 | 10.33× | 1502.73 |

## Mechanical controls

The untouched workspace and a detached nearest-signature predictor both leave the required hooks unchanged. Only the fixed engine is scored. Static calibration fits scalar median gain and reuses local evidence for both outputs. The strong classical solver shares the complete receive and ghost correction. It uses regularized Landweber deconvolution, noise-weighted Gaussian tissue costs, contextual evidence, six mean-field Potts iterations, PSF resynthesis and channel gate compensation. It does not alternate tissue updates with the PSF backprojection.

| Control | Integrity | WT | TC | ET | Completion | Gradient | Regimes failing ≥2 continuous caps |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 17/19 | 0.401217 | 0.694876 | 0.699053 | 0.115048 | 0.069504 | 15/15 |
| standalone_bypass | 17/19 | 0.401217 | 0.694876 | 0.699053 | 0.115048 | 0.069504 | 15/15 |
| decoupled_or_static | 19/19 | 0.294724 | 0.619636 | 0.554868 | 0.112310 | 0.075513 | 15/15 |
| strong_competent_baseline | 19/19 | 0.036285 | 0.289413 | 0.307616 | 0.044256 | 0.021698 | 7/15 |

Strong baseline failures by subset, counting only continuous regime caps

* R01_T1ce_only exceeded WT, TC, Completion.
* R02_T1_only exceeded TC, ET, Completion.
* R03_FLAIR_only exceeded TC, ET, Completion, Gradient.
* R04_T2_only exceeded TC, ET.
* R08_T1_FLAIR exceeded TC, ET, Completion.
* R09_T1_T2 exceeded TC, ET.
* R10_FLAIR_T2 exceeded TC.
* R14_T1_FLAIR_T2 exceeded TC, ET, Completion.

## Native Harbor 0.28.0 and historical regression

* oracle earned 1.0 with 120/120 checks and zero exceptions. Verifier wall time was 76.027 s and peak worker RSS was 1504.19 MiB. The complete metric object matches dev1.
* nop earned 0.0 with 20/120 checks and zero exceptions. Verifier wall time was 46.327 s and peak worker RSS was 1496.54 MiB. The complete metric object matches nop.
* Replaying the original 262 cases separately under the revised thresholds earned 1.0 with 120/120 checks. This regression is outside the final 596-case calibration. Its losses in table order were 0.014930, 0.071231, 0.090925, 0.022212, 0.014750, 0.064510, 0.213551, 0.297715, 0.043548, 0.024945.

## Reproduction

From this private directory run build.sh, check.sh, blind.sh and ./run.sh regression regression. Native jobs are archived under synth/a-repair-jobs/sql-300-{oracle,nop}-750847174 and were launched with harbor-check.sh. The run.sh wrapper uses the authorized image tag, --rm, no network, two CPUs, the four two-thread caps, and a 3 GiB memory limit. The frozen seed is recorded in repair/holdout.seed. Raw evidence is in repair/<run>/results.json and reward.txt. Diagnostics from before the freeze used provisional limits. The old B report and archived A report describe the superseded solution. See PUBLIC-HANDOFF.md for public hashes and final-freeze.sha256 for all private and public task hashes.
