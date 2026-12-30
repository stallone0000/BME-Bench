# Role A engineering report

## Decision and task boundary

The repository passed the fit gate. Its neuronal transfer and adaptation operators run in array batches on ARM64 with no trained checkpoint, nonfree runtime, remote data or human recordings. I used the authorized computational biology base image with gpus = 0 and no Compose override. The seed's GPU preference was unnecessary for the measured workload. The container starts as root. Only the verifier's isolated Python worker runs with reduced privileges. No prior B or C reports existed when authoring began.

Each batch represents 216 virtual subjects, 68 cortical regions, 44,064 isolated sweeps and 3,525,120 connected region-steps in two arms. The unknowns are four spatial fields of excitatory and inhibitory synaptic decay, spike-triggered adaptation and background input. The target of the second stage is the response to a new sequence of focal stimuli on the actual 68-region structural network. The paper supplies the forward model and perturbation setting. Spatial inversion, acquisition errors and paired scoring are new benchmark work. These are in-silico response measurements without a clinical interpretation.

## Grounding and execution

See PROVENANCE.md for the exact section and source map. The local transfer operator includes the original excitatory and inhibitory conductances, voltage moments, correlation time, fitted threshold polynomial and firing rate. The local update preserves inhibitory feedback, adaptation and the additional drive shared by both populations. Cortical propagation uses the repository's weights and tract lengths. Verification uses a separate frozen extraction for simulation and sums over lag groups. The reference solver gathers individual delayed samples, with the same history boundary. The grader checks the prefix, imports only the two submitted modules, observes column calls in both phases and compares all six state traces per region against an independent replay using the actual fitted parameters. Estimated parameters and outputs cross the process boundary as fixed-size float64 data. Truth stays in the grading process.

A separate source audit in crosscheck.py exercised the upstream numerical methods and the vendored step at 4,096 sampled operating points. Componentwise maximum absolute differences were 3.56e-15 Hz, 7.11e-15 Hz and zero pA or smaller. The replay audit on 12 more virtual subjects found maximum error 7.43e-13. One extra delay tick, transposing the weight matrix, and zeroing all tracts each violated the physical check in all 12 regimes. See crosscheck.log.

The public contract defines frame endpoints, prehistory, array orientation, rectification, measurement noise and missingness, units, simultaneous updates, spatial statistics, elementwise tolerances and inclusive thresholds. There is no random choice or tie breaking at scoring time. The public smoke exercises only the array interface.

## Inversion and controls

The reference fits standardized latent physiological fields and sweep-specific offsets and slopes. It transforms to the independent detector noise coordinates, models missing samples explicitly and evaluates all four finite-difference sensitivities by broadcasting full recurrent trajectories. A robust damped fit initializes each region. Increasing the spatial precision then couples all regional normal equations. Eliminating the local variables leaves a 24-dimensional system per subject, so the algorithm preserves cross-parameter uncertainty and stays within memory. The reference estimates no fields from hidden targets. Its batch size of 24 is a memory choice independent of the 18-subject conditions.

* nop leaves the workspace untouched.
* standalone_bypass installs the working estimator and replay in a separate module. It passes a separate smoke check but leaves the required hooks empty.
* decoupled_or_static uses the supplied biological centres everywhere and performs a full connected replay.
* local_robust solves the entire nonlinear calibration problem separately in each region. It includes whitening, missing frames, robust reweighting, offset and slope nuisance terms, marginal priors and region-specific damping with step acceptance.
* strong_competent_baseline additionally recomputes the local curvature, removes marginal prior precision and performs heteroscedastic Gaussian spatial shrinkage in the supplied basis with a separate regional residual. It uses both levels of the generative model and a complete physical replay. The two-stage approximation loses joint uncertainty between parameters and cannot revise local nonlinear trajectories during the spatial fit.

All five controls live under a-controls. The empirical separation is evidence against these algorithms. A frontier-agent trial was outside this authoring run.

## Stress design and calibration

Each row of the private generator varies decay balance, input, adaptation and recording quality. Short calibration pulses of varying onset and width, correlated fluctuations, missing blocks, channel mixing, baseline drift, independent artifacts and two temporally distinct stimulation sites or groups make the protocols nonstationary. The rows use 18 independent fields and recording realizations each. The setup spans weak and strong adaptation, shortened excitation, prolonged inhibition, mixed changes, low and high drive, velocity variation and different coupling gains. Inhibitory centres are bounded below by excitatory centre plus 1.30 ms to avoid the sustained saturated states observed in early simulation trials.

`final.sh` reproduces the final Docker trials after building the supplied environment with the prescribed dev tag. All trials used --rm, two CPUs, the four thread variables set to 2, no network and 2,850 MiB memory. The verifier and smoke ran in the same CPU image. Each invocation began from a clean workspace. Private logs in final-logs record the verification output, reward and cgroup peak in bytes.

The solver was frozen before validation. Pilot sweeps determined pooled limits. Earlier stress runs on seeds 49621873 and 88675123 led to two condition-limit adjustments. Adaptation tightened from 0.169 to 0.162 and tonic changed from 0.097 to 0.0985. The independent seeds 7239982, 825994 and 390866 were unused until after those changes. See stress-plan.md for the reason for extending the sample after the first blind batch. Only SEED changes for the independent suite. The same source, model, bounds and reward logic apply to both.

## Calibration caveat for Role B

The six binding pooled metrics have 16.14–20.72% margin across all individual independent runs, and the development condition ceilings have 15.90–22.66%. The separate condition guards are more variable. The worst evoked margin was 7.03% on one blind batch and 12.34% on another. Across the individual blind batches, worst-condition margins span 7.03–26.06%. All binary limits held, including each individual regime on each seed. The strict 15–24% target does not hold for every individual condition maximum. I retained the frozen test and report the outliers for independent review. No seed has been removed from the validation set.

## Acceptance measurements

Each loss is lower-is-better. Headroom is 100 × (ceiling − observed) / ceiling. Worst means the maximum over the 12 condition means, calculated separately per axis. Percentages use unrounded scores.

### Pooled

| Metric | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Excitatory decay | 0.103 | 0.0818291 | 20.55% | 0.0843123 | 18.14% |
| Inhibitory decay | 0.077 | 0.0610921 | 20.66% | 0.0635664 | 17.45% |
| Adaptation | 0.129 | 0.1042332 | 19.20% | 0.1041632 | 19.25% |
| Tonic input | 0.0845 | 0.0671504 | 20.53% | 0.0675299 | 20.08% |
| Population rates | 1.18 | 0.9476649 | 19.69% | 0.9667528 | 18.07% |
| Evoked response | 0.833 | 0.6632449 | 20.38% | 0.6807166 | 18.28% |

### Worst condition

| Metric | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Excitatory decay | 0.128 | 0.1025435 | 19.89% | 0.0983525 | 23.16% |
| Inhibitory decay | 0.091 | 0.0725230 | 20.30% | 0.0719968 | 20.88% |
| Adaptation | 0.162 | 0.1362406 | 15.90% | 0.1226239 | 24.31% |
| Tonic input | 0.0985 | 0.0761808 | 22.66% | 0.0741243 | 24.75% |
| Population rates | 1.406 | 1.1094840 | 21.09% | 1.1567087 | 17.73% |
| Evoked response | 1.3 | 1.0703821 | 17.66% | 1.1036562 | 15.10% |

### Variation across independent batches

The independent columns above average 54 subjects per condition across three fresh batches, counting each subject once. The grader enforces each individual batch separately. The table below gives all headroom percentages in contract order. Each entry is a margin on an actual 216-subject run.

| Seed | Statistic | E decay | I decay | Adaptation | Tonic | Rates | Evoked |
|---|---|---:|---:|---:|---:|---:|---:|
| 7239982 | pooled | 17.62% | 16.14% | 20.57% | 19.88% | 18.58% | 16.70% |
| 7239982 | worst | 17.95% | 15.85% | 24.89% | 22.38% | 17.07% | 7.03% |
| 825994 | pooled | 17.64% | 19.61% | 17.42% | 19.78% | 17.48% | 17.43% |
| 825994 | worst | 14.95% | 21.68% | 18.25% | 21.79% | 18.03% | 12.34% |
| 390866 | pooled | 19.17% | 16.59% | 19.77% | 20.59% | 18.16% | 20.72% |
| 390866 | worst | 26.06% | 17.84% | 16.45% | 22.14% | 16.33% | 25.94% |

### Determinism and resource measurements

| Invocation | Seed | Reward | Verifier seconds | 600 s / runtime | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|
| dev1 | 116271 | 1.0 | 25.514 | 23.5× | 828.8 |
| dev2 | 116271 | 1.0 | 26.072 | 23.0× | 824.2 |
| holdout1 | 7239982 | 1.0 | 45.763 | 13.1× | 824.3 |
| holdout2 | 7239982 | 1.0 | 27.824 | 21.6× | 827.0 |
| stressA1 | 825994 | 1.0 | 23.611 | 25.4× | 830.7 |
| stressA2 | 825994 | 1.0 | 23.384 | 25.7× | 832.3 |
| stressB1 | 390866 | 1.0 | 23.247 | 25.8× | 832.7 |
| stressB2 | 390866 | 1.0 | 23.075 | 26.0× | 831.1 |

All eight runs passed both module calls, fixed-prefix validation, shape, dtype, finiteness, parameter intervals, nonnegativity, and full paired replay including W. All 72 condition scores matched exactly between consecutive runs for each seed. Discrete gates are mandatory, with no partial credit. GPU use was zero. Elapsed times include phantom generation, worker startup, inference and replay, independent physical reconstruction and scoring. Cgroup peaks include the whole container.

### Negative controls on the final development suite

| Control | Reward | Pooled misses / 6 | Conditions failing ≥1 / 12 | Conditions failing ≥2 / 12 |
|---|---:|---:|---:|---:|
| nop | 0.0 | entry point rejected | — | — |
| standalone_bypass | 0.0 | entry point rejected | — | — |
| decoupled_or_static | 0.0 | 6 | 12 | 12 |
| local_robust | 0.0 | 6 | 12 | 12 |
| strong_competent_baseline | 0.0 | 6 | 12 | 11 |

Pooled losses for the controls that produced valid trajectories follow in contract order.

| Control | E decay | I decay | Adaptation | Tonic | Rates | Evoked |
|---|---:|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.4575008 | 0.4530205 | 0.4499651 | 0.4584911 | 2.7114849 | 1.4851870 |
| local_robust | 0.2275649 | 0.1584252 | 0.2847772 | 0.1892601 | 1.5362553 | 0.9753572 |
| strong_competent_baseline | 0.1825085 | 0.1160218 | 0.1590428 | 0.1175495 | 1.3914325 | 0.8694549 |

Strong control by regime. A cross denotes a loss over its individual ceiling.

| Regime | E decay | I decay | Adaptation | Tonic | Rates | Evoked | Misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.149046 × | 0.088383 | 0.147103 | 0.091624 | 1.133723 | 0.603807 | 1 |
| 2 | 0.174986 × | 0.114895 × | 0.135657 | 0.143136 × | 1.384496 | 1.188971 | 3 |
| 3 | 0.174056 × | 0.115848 × | 0.125445 | 0.106749 × | 1.579365 × | 1.096532 | 4 |
| 4 | 0.163401 × | 0.113287 × | 0.183540 × | 0.090574 | 1.029677 | 0.554971 | 3 |
| 5 | 0.178595 × | 0.122865 × | 0.161120 | 0.135642 × | 1.583706 × | 1.076256 | 4 |
| 6 | 0.190406 × | 0.115170 × | 0.144191 | 0.090274 | 1.255669 | 0.697494 | 2 |
| 7 | 0.189273 × | 0.116529 × | 0.172813 × | 0.134215 × | 1.448150 × | 0.874179 | 5 |
| 8 | 0.234892 × | 0.134372 × | 0.163677 × | 0.132425 × | 1.589411 × | 0.791911 | 5 |
| 9 | 0.165983 × | 0.104593 × | 0.165341 × | 0.117396 × | 1.398299 | 1.268318 | 4 |
| 10 | 0.202740 × | 0.125373 × | 0.127190 | 0.112820 × | 1.586298 × | 0.870913 | 4 |
| 11 | 0.194567 × | 0.120170 × | 0.206279 × | 0.122010 × | 1.402336 | 0.660179 | 4 |
| 12 | 0.172156 × | 0.120778 × | 0.176159 × | 0.133730 × | 1.306062 | 0.749927 | 4 |

The strong control failed at least one ceiling in all 12 regimes and at least two in 11. The status file counts only multi-axis failures. Logs contain full precision measurements for each condition.

## Audited task snapshot

These SHA-256 digests cover the final private grader and reference. PUBLIC-HANDOFF.md covers the seven public files.

```text
30a4c048deac33c11e6b1f3b3e24583b3db9de7afd0221e47b817d605760c5ab solution/connect.py
6796518bedd4e482819fa12f2407b2b01e4f33a8c8774ef56a1e6c69f2efe3c1 solution/inverse.py
9fd0931ee4e00471e2c4f4ab3c3480db739e9421a2ca76e58a885ba7b1c70213 solution/solve.sh
de0c360815370fe4d07dde3d0e1dccf262885ac3aff1a723b03634e538fdf582 tests/column.py
ceeb4878bd9586a71c13785a742c70ae8d578fd513e829aa8a9c5ba39894d4bc tests/grade.py
f14155564cdb65e5a752fecec48f6ba6935fae540ac030a7aeef77ac8c2914c7 tests/phantom.py
9696783d4bea2c1f74fe7ee8a9505ada87b2f2ac0008540379c80aa621b92f6e tests/test.sh
1c55848408ca27aa902ad6e957dfde8b8afbbb6fda96d27c21d81cfe0e056e13 tests/tract_lengths.txt
d00127ed982ed6c50e1490ee7066edd974b19395235522c35057948d4142052e tests/weights.txt
5fd579c05753e3a003b72d1a4df3f6a398334628d9012725eac18fda0313f3d9 tests/worker.py
```

The final image was built from the audited environment and removed after verification. No trial containers remained. Use final.sh with arguments dev1 dev2 holdout1 holdout2 stressA1 stressA2 stressB1 stressB2 for the oracle or the directory names under a-controls for the negative trials after rebuilding. summarize.py checks the saved reward and all repeated measurements. audit.py rechecks the public file hashes and anonymity scan.
