# Role A verification report

## System and critical path

A subject wears a 20-electrode cap over the motor strip. Twelve sessions each contain six chronological four-second, 256 Hz trials. Eight orthonormal spatial modes come from displaced softened radial sources. The phantom combines colored background, changing mu and beta rhythms, lateralized suppression and rebound. A known out-of-band calibration signal shares the electrode gain. Eye and muscle witnesses couple after gain. Their coefficients and contact gains vary within each window. Unmarked bursts, decaying transients, heteroscedastic noise, grouped erasures and censoring challenge both signal recovery and calibration. No labels enter the solver.

An erroneous reconstruction affects both the current trial and future normalization. Smoothing attenuates some outliers at the cost of oscillatory detail and temporal features. Interpolation that ignores the spatial modes changes the relative electrode contributions. Aggressive rejection also weakens contact calibration. The oracle jointly fits band-limited sources and contact curves. It uses a robust local residual statistic, linearizes the gain interaction, eliminates local nuisance coefficients, and solves the remaining system with spectrally conditioned conjugate gradients. Its prior retains the entire specified band. Neither case numbers nor hidden signals are used.

Stream calls the upstream online covariance update. Both calibrated encoder stacks, the electrode scorer and the classifier execute in Monitor. The worker traces all seven calls and the parent separately reconstructs the reference state and replays the model from the submitted signal. Both editable files must change. The base graph and checkpoint are digest-locked. A separate process exchanges fixed-size numerical arrays one trial at a time, without passing labels, clean targets or future samples. The two processes share the Harbor environment. Integration checks assume compliance with the rules against tampering with the test process.

The checkpoint was prepared on distinct phantom sessions. Clean inference gave 70/72 correct phantom labels with 61 confident margins. In a separate clean audit, zeroing the temporal or spatial feature changed the decision margin by RMS 5.612 or 0.270 respectively. Uniform electrode weights alone moved the margin by only 1.79e-5 RMS. The electrode distribution has its own fidelity lock because logits are relatively insensitive to this change. See audit.py and results/audit.log. These are bench observations only. No patient performance or treatment safety is inferred.

## Quantitative gates

All values are upper bounds. The session lock uses the maximum across the twelve sessions independently for each axis. Headroom is 100 × (limit − value) / limit. The last column gives the alternative denominator of oracle value. Every binding lock is between 15% and 24% under either convention.

| Lock | Axis | Oracle | Limit | Headroom | Relative to oracle |
|---|---|---:|---:|---:|---:|
| Pooled | Scalp | 0.07581158406 | 0.092 | 17.60% | 21.35% |
| Pooled | Erased | 0.1232053141 | 0.15 | 17.86% | 21.75% |
| Pooled | Gain | 0.01618477771 | 0.0196 | 17.42% | 21.10% |
| Pooled | Time states | 0.0687312502 | 0.083 | 17.19% | 20.76% |
| Pooled | Electrode TV | 2.638856257e-05 | 3.2e-05 | 17.54% | 21.26% |
| Pooled | Logit margin | 0.1331414595 | 0.162 | 17.81% | 21.68% |
| Worst session | Scalp | 0.09935162318 | 0.12 | 17.21% | 20.78% |
| Worst session | Erased | 0.1606614405 | 0.195 | 17.61% | 21.37% |
| Worst session | Gain | 0.03054327406 | 0.037 | 17.45% | 21.14% |
| Worst session | Time states | 0.1083817134 | 0.131 | 17.27% | 20.87% |
| Worst session | Electrode TV | 3.220324827e-05 | 3.9e-05 | 17.43% | 21.11% |
| Worst session | Logit margin | 0.253948425 | 0.308 | 17.55% | 21.28% |

Hard checks are exact pass/fail conditions. Percentage slack does not apply.

| Invariant | Requirement | Oracle 1 and 2 |
|---|---|---|
| Integrity and schema | Two changed files, frozen digests, finite arrays and tensors | Pass |
| Traced calls | One update and six component calls per trial | 72/72 each |
| Physical support | Absolute field ≤100 µV, gain within [0.45,1.60], spatial, frequency and gain projection residuals ≤1e-6 | 72/72 |
| Normalization | Symmetric online transform within 1e-6 | 72/72 |
| Network replay | Temporal and logit errors ≤2e-5, weight error ≤1e-7, nonnegative simplex within 1e-6 | 72/72 |
| Confident clean decision | No reversal or tie for absolute clean margin ≥3 | 0 violations out of 61 |

## Controls and evidence

The first two controls leave the integration points untouched. The standalone control implements and runs independent least-squares witness and pilot correction, gap interpolation, spectral projection and lateral power readout. The static control uses robust but constant coefficients and a separate gap filter. Cauchy uses 20 rounds of alternating robust calibration and masked preconditioned source inversion. The strongest control adds a colored spectral prior, smoother annealing and 32 rounds with 14 inner iterations. All three integrated controls use the specified online state, temporal and spatial branches, electrode normalization and classifier. They complete every regime. These are engineered controls. No model-agent trial was run.

| Run | Reward | Pooled axes failed | Sessions failing any axis | Sessions failing ≥2 axes | Reversals | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | integration failure | — | — | — | 293.77 |
| standalone_bypass | 0.0 | integration failure | — | — | — | 287.74 |
| decoupled_or_static | 0.0 | 6 | 12 | 12 | 5 | 745.54 |
| cauchy | 0.0 | 6 | 10 | 9 | 0 | 767.58 |
| strong_competent_baseline | 0.0 | 6 | 10 | 6 | 0 | 760.46 |
| oracle1 | 1.0 | 0 | 0 | 0 | 0 | 783.11 |
| oracle2 | 1.0 | 0 | 0 | 0 | 0 | 785.32 |

### Strong control by regime

| Session | Distinct stress | Scalp | Erased | Gain | Temporal | Attention | Margin | Misses |
|---|---|---:|---:|---:|---:|---:|---:|---|
| R01 | Sweat drift | 0.07319756721 | 0.120345164 | 0.01570704951 | 0.0732827769 | 3.256662313e-05 | 0.1564749591 | - |
| R02 | Chewing | 0.08144611065 | 0.1158683564 | 0.01310771867 | 0.05493135053 | 2.870150194e-05 | 0.122773686 | - |
| R03 | Packet outages | 0.1097502969 | 0.1628365717 | 0.01203217452 | 0.07261902244 | 4.108478407e-05 | 0.1072097162 | attention |
| R04 | Contact pops | 0.1480548584 | 0.2147247355 | 0.02023385848 | 0.04815206008 | 6.644742098e-05 | 0.04645705157 | scalp,erased,attention |
| R05 | Weak pilot | 0.1027395058 | 0.1593414866 | 0.02604011656 | 0.0739512366 | 4.121477948e-05 | 0.07276805145 | attention |
| R06 | Cap displacement | 0.1214917339 | 0.1879762197 | 0.01567217164 | 0.09175276183 | 4.643090388e-05 | 0.2106926685 | scalp,attention |
| R07 | Blink train | 0.163074176 | 0.3011515909 | 0.02041415914 | 0.1223216058 | 6.310871572e-05 | 0.22657166 | scalp,erased,attention |
| R08 | Low rhythm power | 0.1584878611 | 0.1826140287 | 0.02160984065 | 0.4074427407 | 7.849833102e-05 | 0.6645553 | scalp,temporal,attention,margin |
| R09 | High impedance noise | 0.1140119816 | 0.1779113914 | 0.01485687728 | 0.1031152362 | 4.79186136e-05 | 0.1139116844 | attention |
| R10 | Cable swing | 0.1614725401 | 0.2298060784 | 0.019099225 | 0.08617116431 | 7.920405306e-05 | 0.1782066631 | scalp,erased,attention |
| R11 | Lateral dropout | 0.1366743637 | 0.219409075 | 0.03233387292 | 0.06297227798 | 4.444976694e-05 | 0.06702799719 | scalp,erased,attention |
| R12 | Fatigue slowing | 0.09142147684 | 0.1516747649 | 0.01871577696 | 0.03705783383 | 4.266066927e-05 | 0.04902417518 | attention |
| ALL | Pooled | 0.1255301555 | 0.1916821809 | 0.01991942212 | 0.1397129471 | 5.350385911e-05 | 0.2322883686 | scalp,erased,gain,temporal,attention,margin |

## Reproduction

Run `bash benchmark.sh nop standalone_bypass decoupled_or_static cauchy strong_competent_baseline oracle1 oracle2` in this directory. Each control or oracle gets a fresh ARM64 container with two CPUs, 2800 MiB hard memory limit, swap disabled, no network, no GPU and automatic removal. The logs in results/ include the cgroup memory peak. The frozen checkpoint and one numerical thread per process remove evaluation-time training and scheduling variance. CPU speed made GPU reservation unnecessary despite the seed default.

The consecutive oracle verifications took 13.480 and 12.858 s, with identical reported scores in every session. The larger peak was 823,468,032 bytes (0.767 GiB) with zero VRAM. The 600 s verifier budget gives 44.5× the slower run, and even the inner 540 s guard gives 40.1×. A separate local Harbor 0.28.0 Docker oracle job also returned 1.0 with zero errors and identical metrics. Its verification took 13.036 s and its overall job took 27 s. See harbor/local-oracle/result.json and the trial verifier output.

The strongest control misses multiple limits in R04, R06, R07, R08, R10, R11. The status count uses that stricter definition. Cleaning and licensing details are in PROVENANCE.md. Public hashes are in PUBLIC-HANDOFF.md.
