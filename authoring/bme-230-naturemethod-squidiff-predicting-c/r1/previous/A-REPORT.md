# Round 0 engineering report

## What is measured

The submitted code completes EncoderMLPModel and GaussianDiffusion in the vendored engine. It must use the learned encoder, retain the paired source detail through 12 inversion transitions and produce 11 phase profiles through 13 conditional denoising transitions. On each regime the worker observes calls to encoder.forward, ddim_reverse_sample and ddim_sample. An isolated grader independently constructs the complete atlas using the original protected modules. Its maximum permitted absolute discrepancy is 0.0002. Protected source structure and weights are checked, and separate worker I/O keeps realized labels out of the solver inputs. The worker assumes ordinary benchmark participants and does not isolate hostile code running as root.

Each regime has 288 wells, three labeled lineages, nine visits and 24 transcripts. Early and late two-probe panels measure pooled abundance. The benchmark extends semantic interpolation to recovering the asynchronous trajectories of three lineages observed through the same instrument. The data span three synthetic terminal branches, transient coexpression, depth heterogeneity, marker overlap, kinetic pulses and persistent capture fluctuations. The panel changes at visit 4. Gamma-Poisson count phantoms include library-depth variation and six expression modules. The frozen fit is generated once by train.py. No training, external data, drivers or GPU slot are required at verification. This evaluates reconstruction under an explicit model. It cannot establish clinical efficacy.

The oracle preserves the coupled distribution over 22³ × 3 = 31,944 states per visit. It contracts each transition axis separately, computes emissions in abundance space and smooths across the whole record in blocks of 16 wells. It floors very small relative likelihoods at exp(−165). A separate check in crosscheck.py enumerated 24⁴ paths on a restricted support for three asymmetric observations. Worst absolute cell and mode errors were each below 6e-16. The scored labels come from direct stochastic simulation, independent of the smoother.

## Calibration and replication

Initial broad changing panels were too easy for iterative inference. A pilot using 192 wells and squared phase error failed on a new cohort. The released design increased replication, uses ranked probability score over all phase cut points and mean absolute transcript error, and was frozen before a new independent donor and observation draw. Development seed 82197 and holdout seed 49112783 use the same regime designs, count model and frozen weights. The new draw resamples anchors, priors, phases, activity, capture states and counts. Additional stress seed 112024901 also reduces detector gain by 10% in the four lower-skew designs (generator parameter below 0.60). The two runs of each suite agreed exactly on all 60 losses. Reported headroom is 100 × (limit − measured) / limit. The worst value is the maximum across regimes for that axis.

| Lock | Loss | Limit | Dev | Margin | Fresh | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| means | Expression | 0.08 | 0.0654582 | 18.18% | 0.0646956 | 19.13% | 0.0662483 | 17.19% |
| means | Phase | 0.39 | 0.3151066 | 19.20% | 0.3148474 | 19.27% | 0.3221730 | 17.39% |
| means | Activity | 0.146 | 0.1192366 | 18.33% | 0.1200230 | 17.79% | 0.1217166 | 16.63% |
| means | Capture | 0.0995 | 0.0767314 | 22.88% | 0.0814311 | 18.16% | 0.0829940 | 16.59% |
| means | State | 1.31 | 1.0676930 | 18.50% | 1.0690455 | 18.39% | 1.0845043 | 17.21% |
| maxima | Expression | 0.106 | 0.0875746 | 17.38% | 0.0763333 | 27.99% | 0.0823729 | 22.29% |
| maxima | Phase | 0.525 | 0.4383519 | 16.50% | 0.3944021 | 24.88% | 0.4126738 | 21.40% |
| maxima | Activity | 0.201 | 0.1567886 | 22.00% | 0.1607022 | 20.05% | 0.1699818 | 15.43% |
| maxima | Capture | 0.169 | 0.1404988 | 16.86% | 0.1177509 | 30.32% | 0.1400044 | 17.16% |
| maxima | State | 1.6 | 1.2949001 | 19.07% | 1.2676371 | 20.77% | 1.3372563 | 16.42% |

The requested development and independent stress gates use the Dev and Stress columns. A further same-design replication is shown as Fresh. It passed every lock but had wider slack on its nonbinding worst-observation ceilings, including 30.32% on capture, while its five pooled margins stayed in range. The lower-depth stress suite was added specifically to check the sensitivity of these maxima. No scores were dropped and no thresholds changed between the three suites.

All six oracle runs passed every discrete lock, including protected integration, atlas reproduction, finite nonnegative values, valid shapes and probability bounds, and normalization within 1e-5. These binary checks have no relative margin.

## Contract audit

The two clocks and indices, direction of both sampled boundaries, semantic conditioning, seed-independent frozen weights, anchor units, detector response, order of transition and read, pre-visit priors, terminal phase rows and full-record conditioning are fixed in CONTRACT.md. The likelihood and all reported scores use labeled lineages. No tie-breaking or padding enters the score. The single public case checks shapes and numerical domains only.

## Container evidence

run.sh launches the required ARM64 dev image with no network, two CPUs, two threads for each specified runtime and a 3 GiB hard cgroup limit. Times cover the full verifier. Peak memory comes from memory.peak including subprocesses. The timeout ratio uses 600 seconds.

| Run | Reward | Seconds | Timeout ratio | Peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 72.143 | 8.3× | 804.3 |
| dev2 | 1.0 | 79.615 | 7.5× | 806.8 |
| fresh1 | 1.0 | 69.542 | 8.6× | 807.3 |
| fresh2 | 1.0 | 81.514 | 7.4× | 802.1 |
| stress1 | 1.0 | 75.677 | 7.9× | 801.1 |
| stress2 | 1.0 | 104.844 | 5.7× | 801.9 |
| nop | 0.0 | 13.329 | 45.0× | 658.3 |
| standalone_bypass | 0.0 | 12.653 | 47.4× | 659.4 |
| decoupled_or_static | 0.0 | 20.289 | 29.6× | 744.5 |
| strong_competent_baseline | 0.0 | 31.371 | 19.1× | 745.1 |

## Control evidence

The untouched starter fails on its missing encoder extension. The independent package completes its own smoke test but leaves the graded upstream tree untouched and fails at that same boundary. The static control runs the full calibrated atlas and propagates the supplied nonstationary priors without assimilating pooled counts. The strong solver performs six bidirectional damped message sweeps with the full joint Poisson emission, exact individual phase/activity transitions, a switching capture chain and a 2% uniform probability hedge. Projecting onto separate chains loses inter-lineage correlations when panels repeat.

| Control pooled losses | Expression | Phase | Activity | Capture | State |
|---|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.2989653 | 1.5526267 | 0.2409899 | 0.6510119 | 2.8391431 |
| strong_competent_baseline | 0.0808286 | 0.4645644 | 0.1353167 | 0.1300955 | 1.6701563 |

The strong solver exceeds 4 pooled ceilings. It fails two or more simultaneous per-regime ceilings in 4 regimes. Rows are in generator order. The table names the exact ceilings exceeded.

| Regime | Static | Strong |
|---|---|---|
| 1 | Expression, Phase, Activity, Capture, State | State |
| 2 | Expression, Phase, Activity, Capture, State | None |
| 3 | Expression, Phase, Activity, Capture, State | Capture, State |
| 4 | Expression, Phase, Activity, Capture, State | Phase, State |
| 5 | Expression, Phase, Activity, Capture, State | State |
| 6 | Expression, Phase, Activity, Capture, State | Phase, Capture, State |
| 7 | Expression, Phase, Activity, Capture, State | None |
| 8 | Expression, Phase, Activity, Capture, State | None |
| 9 | Expression, Phase, Activity, Capture, State | None |
| 10 | Expression, Phase, Activity, Capture, State | State |
| 11 | Expression, Phase, Activity, Capture, State | Capture, State |
| 12 | Expression, Phase, Activity, Capture, State | None |

Full precision scores, failures, wall times and cgroup readings are in the corresponding .log files. Results demonstrate separation from these controls only. No blind frontier-model trial was performed. Keep the license sidecar with the source bundle, as documented in PROVENANCE.md.
