# Round 1 engineering and verification report

## Scope

The longitudinal model, checkpoint and two Python entry points remain intact. The paper and repository mapping is in PROVENANCE.md. The added analyzer and reporting workflow are synthetic engineering assumptions. The results describe performance on the simulator only.

The previously solved study gave one patient’s whole record at once. Here a study has 10 cohorts, each with 72 independent pairs, 12 visits and 60 reported assays per patient. Each port observes specimens from both patients through concentration pooling, a separate retained-fluid chamber for each lab, and an equal-volume two-port split. Chamber contents persist across releases. The paired instrument has 36 shared bridges, each with six balanced states. Common reference loads couple each bank of six bridges. The instrument response depends on log concentration. Each later release also carries sensitivity to earlier bridge states. These effects interact with the prior on correlated edits and the neural response of the unedited labs.

The generator releases four visits at a time. The verifier constructs no future data until it has copied the current decision out of the worker process. The latest four edits per channel and 48 state coordinates become permanent, even if later assays clarify a previous state. The scorer reconstructs both paths from these immutable blocks, retaining feedback through earlier estimates. A copy of the model compiled from the checked immutable regions performs independent replay. It never imports the submission extensions. Each scored cohort requires 1,728 activation rows per simulation on the actual submitted instance. The scorer checks both branches, parameter snapshots, input integrity, shape, dtype, finiteness, bounds, repeatability and memory. Process separation prevents ordinary lookahead. The evaluation assumes compliance with the contract’s no-tampering rules.

The 10 regimes cover a retention surge, reversed context pulses, sparse baseline panels, alternating withholding, a channel crossover, increased exchange, long specimen lags with delayed washout, mixed analytical precision, clustered clocks with long gaps and delayed withdrawal. Context and innovation covariance change between releases. Both within-cohort and pooled limits are mandatory. Standard and higher fluid carryover ceilings depend only on the observed design. A distinct contrast limit applies to widespread withholding. The public smoke example is a single two-visit placeholder.

## Reference and calibration

The solver uses the original encoder, date handling, condition fusion, masked mean and rate decoder. It obtains local window derivatives by autograd and propagates them through visits, chamber contents and both ports. It accounts for the concentration dependence of the calibration at every linearization. The paired Gaussian edit field is marginalized using both covariance factors. Each balanced quartet has a three-dimensional zero-sum representation. In those coordinates the solver scores joint bridge configurations by partial triangular distances, retains up to 72 paths and averages their likelihoods. Two bridge updates and three continuous updates are performed per released prefix. The verifier stores the irrevocable reports.

A pilot with more independent anchor readings and weaker shared responses allowed the strong group optimizer to come close to the oracle. The final design gives each visit one indirect assay among five, with common reference responses shared by six bridges per bank. The 24-start estimator then missed multiple axes. In development the small probe also exposed an invalid six-position sample on short panels. The generator now limits the probe draw to the available positions.

The first independent resample passed but one nonbinding offset margin was 28.50%. The cohort offset limit moved from 0.00426 to 0.00418. The original resample, 1280904182776735014, is retained as pilot evidence. The new stress seed was drawn after the final manifest was recorded. Neither final set was filtered or resampled. The same design families are used on new independent streams. This checks numerical generalization across seeds within the simulator.

The auxiliary Docker audit on seed 51091 checked every release prefix, equality of both neural branches and conservation of the paired outlet sum. The maximum outlet sum residual was 4.45e−16 or smaller. The maximum discrepancy between the paired instrument Jacobian and independent centered directional differences was 4.05e−10. The two-bridge estimate matched direct enumeration within 3.56e−15. The smoke check passed after installation.

## Oracle evidence

Margins are 100 × (1 − error / applicable limit). Each binding cohort is selected by the smallest margin among all ten, allowing for design-specific ceilings. Every margin and pass decision is computed from unrounded values. Repeats were launched in clean containers. Wall time covers the complete verifier shell, including imports, generation and worker startup. Peak memory is the container cgroup peak, including both Python processes.

### dev seed 713927 

| Metric | Pooled | Limit | Margin | Tightest cohort | Score | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|
| increment | 0.02239277 | 0.02770 | 19.16% | lagged_sampling | 0.02412794 | 0.02955 | 18.35% |
| direct | 0.01501603 | 0.01860 | 19.27% | lagged_sampling | 0.01639170 | 0.01990 | 17.63% |
| indirect | 0.00121010 | 0.00150 | 19.33% | alternating | 0.00124186 | 0.00153 | 18.83% |
| contrast | 0.00695687 | 0.00860 | 19.11% | lagged_sampling | 0.00758403 | 0.00922 | 17.74% |
| offset | 0.00332081 | 0.00408 | 18.61% | late_crossover | 0.00348953 | 0.00418 | 16.52% |

All 55 individual margins span 16.52% to 27.04%.

### fresh seed 1963843123094093489 

| Metric | Pooled | Limit | Margin | Tightest cohort | Score | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|
| increment | 0.02233582 | 0.02770 | 19.37% | delayed_withdrawal | 0.02247241 | 0.02790 | 19.45% |
| direct | 0.01497627 | 0.01860 | 19.48% | lagged_sampling | 0.01607451 | 0.01990 | 19.22% |
| indirect | 0.00122198 | 0.00150 | 18.53% | high_exchange | 0.00132803 | 0.00164 | 19.02% |
| contrast | 0.00699874 | 0.00860 | 18.62% | lagged_sampling | 0.00755781 | 0.00922 | 18.03% |
| offset | 0.00334689 | 0.00408 | 17.97% | washout | 0.00349158 | 0.00418 | 16.47% |

All 55 individual margins span 16.47% to 26.17%.

| Oracle | Pass | Wall seconds | Budget / wall | Peak MiB |
|---|---:|---:|---:|---:|
| dev final | 68/68 | 33.140 | 18.10× | 902.0 |
| dev repeat | 68/68 | 27.477 | 21.84× | 904.2 |
| fresh final | 68/68 | 31.039 | 19.33× | 899.7 |
| fresh repeat | 68/68 | 32.068 | 18.71× | 904.3 |

## Discrimination on dev

| Candidate | Checks passed | Reward | Regimes with ≥2 misses | Pooled misses | Seconds |
|---|---:|---:|---:|---:|---:|
| `r0_winner` | 4/9 | 0.0 | 1/1 | — | 149.584 |
| `strong_competent_baseline` | 13/68 | 0.0 | 10/10 | 5/5 | 37.996 |
| `decoupled_or_static` | 4/9 | 0.0 | 1/1 | — | 5.451 |
| `standalone_bypass` | 1/2 | 0.0 | — | — | 5.605 |
| `nop` | 1/2 | 0.0 | — | — | 2.393 |

| Run | Increment | Direct | Indirect | Contrast | Offset |
|---|---:|---:|---:|---:|---:|
| r0_winner washout | 0.05839578 | 0.04993546 | 0.00550340 | 0.02236784 | 0.02966721 |
| washout limits | 0.02955 | 0.01990 | 0.00164 | 0.00922 | 0.00418 |
| strong_competent_baseline washout | 0.03375317 | 0.02317739 | 0.00195800 | 0.01049985 | 0.00948942 |
| strong_competent_baseline pooled | 0.03417385 | 0.02395630 | 0.00200893 | 0.01110318 | 0.01051579 |
| pooled limits | 0.02770 | 0.01860 | 0.00150 | 0.00860 | 0.00408 |
| decoupled_or_static washout | 0.04614388 | 0.03241104 | 0.00282179 | 0.01496731 | 0.02502025 |

### Interpretation

* The original Harbor workspace was recovered by replaying all five source edits recorded in the winning session against the Round 0 starter. The two restored files are in `a-controls/r0_winner/` with checksums and a restoration script. The installer copies those files verbatim. The original solver integrates each patient's Gaussian edits, samples independent binary calibration sources by parallel tempering, reweights nonlinear samples and projects trajectories onto their constraints. It passes the repeatability and integration probes. Its single-patient model misses reservoir memory, paired exchange, bridge balance and signal-dependent response. Its numerical failure occurs on the first committed course, with both replay checks passing. The published early-stop rule also applies to the static estimator. Neither received a timeout or interface penalty.
* The strong control uses the full paired neural Jacobian, reservoir dynamics, exchange, concentration-dependent calibration and exact correlated prior. It marginalizes the continuous field. It uses a balanced Gaussian initialization, 24 starts, up to 25 randomized block sweeps, all six states for each conditional minimization, likelihood averaging over distinct terminal modes and three nonlinear updates. Its largest errors occur on mixed precision. This control passed every integration check but failed all five limits in every regime and all pooled limits.
* The static control uses the paired response at the initial expansion and solves the Gaussian relaxation with the correct zero-sum covariance. The bypass control runs the complete inverse and simulation on a separate simulator instance during replay. The activation hook counted zero of the required eight rows on the first probe. The starter raised NotImplementedError. The verifier converted both exceptions into zero rewards.

## Reproduction and boundaries

From the benchmark root build `tasks/bme-185-iclr-controllable-sequence-editing/environment` with tag `bmebench-a-bme-185-iclr-controllable-sequence-editing:r1`. In this authoring directory, `check.sh oracle dev final` and `check.sh oracle fresh final` run the two suites. Use suffix `repeat` for replicates. Substitute a listed control name for `oracle` on dev with suffix `final`. The script sets two CPUs and all four requested thread limits, disables networking, imposes the 3 GiB cgroup limit and removes its named container on exit. `check.sh validate dev smoke` runs the private operator checks and public smoke. `python3 summary.py` checks the final manifest and unrounded receipts. `runs/` holds raw JSON within each Docker log, memory and wall times. Pilot files are separate from the final evidence. The public hash manifest is in PUBLIC-HANDOFF.md.

These are Role A Docker results for the frozen verifier. Role B still has to perform blind independent verification. The measured controls establish discrimination against these implementations. No claim is made about the success probability of a new frontier solver.
