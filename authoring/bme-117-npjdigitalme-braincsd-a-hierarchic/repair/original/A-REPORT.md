# Role A · Round 1 engineering report

## Outcome

Two fresh ARM64 Docker runs earned **1.0**. Each passed 24 acquisition and output checks, the mandatory exact replay and all 78 numerical limits. The recovered Round 0 submission earned **0.0** after passing the interface and all 24 integrity checks. It missed every pooled limit and failed all 12 regimes. The upgraded baseline failed five numerical axes per regime while meeting all cohort ceilings. All seven negative controls earned **0.0**.

## Source and physical model

The task remains fMRI-only atlas extraction and connectome synthesis. See PROVENANCE.md for the paper and pinned repository. The locked temporal/check and network routers match the upstream forward methods by Python AST. The acquisition interface and both starter modules retain the archived bytes. Echo slope, polarity cancellation and network calibration execute at the full 200 positions and 160 parcels. The worker verifies both scanner digests and traces extraction, both temporal correlation calls and refinement. The parent independently checks the calibrated masked signal to absolute error below 1e-10.

The simulated network sizes follow the six original intra-network banks. The phantom uses permuted memberships and synthetic processes. These results concern the inverse problem only. No patient scans, diagnosis, learned weights or downstream clinical performance are claimed.

* Unknown slice-packet displacement redistributes volume between neighboring contributions, preserving nonnegative weights and unit total. Motion increments drive a decaying history state even when a complete frame is censored. The packet shares the disturbance across rows with different sensitivities.
* Unknown parcel transit precedes slice timing. The two sampled interpolations do not collapse to a single shift. A motion-dependent mixture acts on these delayed sources before readout nuisance, spikes and censoring.
* Two hidden, distinct spatial modes contribute in different proportions to each network. Event amplitudes carry into subsequent blocks. Overlapping temporal tails cross windows. Cohort FC pools 24 independent repeats with the same recruitment schedule. Each run is centered within each reported time range. Subject FC is specific to the individual realization.
* All frames in a scan are available offline. A mandatory response-space check excludes time courses inconsistent with the common-grid profiles. The numerical bottlenecks include the two-core and 3 GiB limits. The hidden conditions separately stress motion, long gaps, thermal noise, slow recovery, through-plane disturbance, event memory, sparse retention, weaker coupling, impulses, transit spread, overlap and combined stress. Each has two fresh scans.

## Reference and controls

The reference expands the event recurrence into network-dependent innovation profiles. A matrix-free robust Gauss–Newton system couples the amplitudes, nuisance coefficients, transit times and displacement trajectories. Its derivatives include both the spatial transfer and the full packet relaxation history. Block-preconditioned conjugate gradients solve the linearized updates. Burst likelihoods on dominant networks identify the ordered covariance pair, with a penalty for uncertain amplitudes. The refinement propagates profile overlaps across networks after range-specific centering and uses an approximate posterior power correction for the subject. This is a deterministic estimator with finite iterations. It has no access to hidden draws or labels.

On the first scan of every regime, maximum relative adjoint discrepancy was 3.56e-14 and relative directional finite-difference error was 1.07e-11. A separate forward impulse recurrence yielded a maximum absolute discrepancy of 1.11e-15 for the normalized cohort moments. See results/adjoint.log. A literal time-domain simulation on fresh latent states for each of the 24 scans matched the reference forward operator to maximum error 4.17e-14. It also checked volume conservation at both displacement extrema, covariance positivity and network counts. See results/physics.log.

The archived submission was reconstructed by replaying the three file writes and four patch steps recorded in the successful session. The helper recover_winner.py processes only those source edits. The installation script copies the recovered Python files verbatim. The archival Docker replay passed **102/102**, reward **1.0**, and r0-record/replay.json is byte-identical to the original Harbor results.json (SHA-256 `1b75b668721e291023ddc87775e03d12179946bc2b5a2317838061c7c668f0ab`). The same submission then used the unchanged interface on Round 1. Its dense posterior inference uses nominal mixing, the single known slice offset and a single pattern per block. These assumptions leave persistent artifacts and incorrect repeat covariance. It fails by measured errors under the published criteria. Even substituting the original, looser Round 0 limits on these new measurements would leave 6 of 6 pooled errors over the limit and 12 of 12 regimes failing. This counterfactual uses the same six error definitions.

The upgraded baseline estimates each trajectory from robust packet projections with the full history operator and displacement prior. It propagates uncertainty into noise weights and then fits transit, paired routing, recurrent responses, mixed rows, nuisance and FC conditional on those trajectories. Freezing the first calibration still permits accurate cohort identification while losing individual fidelity. The static control performs masked weighted parcel ridge with network fallback and static covariance shrinkage. Two extra ablations retain the joint reference except for using one fitted pattern per block or fixing transit to its prior mean. The standalone script computes and saves a separate regression result. Its file cannot replace the required model calls. Both that control and the untouched starter fail at the legacy atlas mask interface. Dashes mark unscored numerical tests.

| Run | Reward | Pass / 102 | Failed regimes | Pooled failures | Seconds | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| r0_winner | 0.0 | 24 | 12 | 6 | 405.387 | 1564.9 |
| strong_competent_baseline | 0.0 | 37 | 12 | 5 | 58.476 | 714.6 |
| decoupled_or_static | 0.0 | 24 | 12 | 6 | 10.806 | 521.7 |
| standalone_bypass | 0.0 | 0 | — | — | 4.363 | 460.0 |
| nop | 0.0 | 0 | — | — | 2.957 | 457.7 |
| single_pattern | 0.0 | 24 | 12 | 6 | 63.514 | 716.1 |
| fixed_transit | 0.0 | 39 | 12 | 5 | 51.816 | 710.7 |
| oracle1 | 1.0 | 102 | 0 | 0 | 56.994 | 716.5 |
| oracle2 | 1.0 | 102 | 0 | 0 | 53.118 | 710.0 |

## Acceptance and reproducibility

| Method | Retained | Censored | Run | Windows | Change | Cohort |
| --- | --- | --- | --- | --- | --- | --- |
| r0_winner | 0.569993 | 0.766190 | 0.143501 | 0.297849 | 0.105529 | 0.140704 |
| strong_competent_baseline | 0.160989 | 0.214844 | 0.040313 | 0.087501 | 0.024324 | 0.064488 |
| decoupled_or_static | 0.678487 | 1.042765 | 0.168090 | 0.325728 | 0.095510 | 0.120616 |
| single_pattern | 0.281673 | 0.566092 | 0.082393 | 0.178678 | 0.056339 | 0.138167 |
| fixed_transit | 0.136790 | 0.191720 | 0.031040 | 0.070929 | 0.018300 | 0.064488 |
| oracle1 | 0.087138 | 0.142325 | 0.021097 | 0.048264 | 0.010729 | 0.064488 |
| Ceiling | 0.105 | 0.1715 | 0.0254 | 0.0581 | 0.0129 | 0.0777 |

All thresholds were frozen before negative-control scoring from the full-precision pilot (pilot/r1.log and calibrate.py). Divide the per-regime RMS by 0.79 or pooled RMS by 0.83, then round the limit to four decimal places. No rounding applies to errors. The pooled bound on each axis lies strictly below the RMS of its 12 regime ceilings. Every regime ceiling also lies below √12 times the pooled bound. Either constraint can independently reject a candidate. The dual locks require all six metrics on both levels.

Headroom is 100 × (1 − error / limit). The observed range is **16.827% to 21.183%**. The two reference results files have identical SHA-256 `caefea24a4de3c8ff74ac2e8c6e95a7e2f2e8ac59da9928c5d69d09e3e7c22fa`. The slowest reference verification took 56.994 s, leaving **10.00×** against the 570 s internal limit and 10.53× against the 600 s outer timeout. Times exclude installation and smoke. Logs include container cgroup memory peaks. Docker used a 3 GiB hard memory and swap total, two CPUs, no network and no GPU. The archived solver's Round 1 replay used performance-core affinity during part of the run with the same two-CPU quota. The image ID and platform are in build.log.

The parent scorer holds all clean draws and transmits only acquisition and scan arrays to its worker. This assumes compliant submissions in the shared container. It does not sandbox hostile root code. The verifier samples anonymous plus shared memory at 0.2 s intervals and can miss short peaks. The solution and controls were checked in Docker, with no new Harbor solver trial. The miniature image example checks only the interface and finiteness.

Run archive-check.sh to repeat source recovery and the archived comparison. Run check.sh to build the Round 1 image and execute all controls and both reference runs. Run `validate.sh > results/adjoint.log` for the derivative checks and `physics.sh > results/physics.log` for independent time-domain checks. The audit.py script checks source identity, the task-wide anonymity scan and agreement of all published thresholds. The report.py script verifies the freeze, archived byte match, control failures, independent RMS calculations, numerical headroom and timing before emitting status. The public handoff lists the nine solver-facing files. r1-freeze.sha256 covers the entire task. evidence.sha256 covers the private controls and receipts. Earlier B/C receipts apply to Round 0.

## Reference headroom in percent

| Regime | Retained | Censored | Run | Windows | Change | Cohort |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 21.018 | 21.021 | 21.151 | 21.049 | 20.952 | 20.973 |
| R02 | 21.032 | 21.000 | 21.088 | 20.978 | 21.117 | 21.027 |
| R03 | 20.986 | 21.018 | 20.895 | 21.033 | 20.954 | 21.035 |
| R04 | 21.005 | 20.986 | 21.001 | 20.962 | 21.117 | 20.986 |
| R05 | 21.001 | 20.992 | 20.879 | 21.050 | 21.102 | 21.007 |
| R06 | 20.984 | 20.997 | 21.071 | 20.939 | 20.872 | 21.041 |
| R07 | 21.032 | 20.978 | 21.142 | 20.996 | 20.834 | 21.007 |
| R08 | 20.994 | 21.003 | 20.980 | 21.026 | 20.823 | 20.966 |
| R09 | 21.003 | 21.001 | 20.922 | 20.971 | 21.180 | 20.965 |
| R10 | 21.022 | 21.005 | 20.877 | 20.981 | 21.183 | 21.027 |
| R11 | 21.035 | 20.983 | 20.926 | 21.002 | 21.081 | 21.041 |
| R12 | 20.989 | 20.986 | 21.113 | 20.973 | 21.120 | 20.988 |
| Pooled | 17.011 | 17.012 | 16.939 | 16.930 | 16.827 | 17.004 |

## Exact submission replay errors on Round 1

| Regime | Retained | Censored | Run | Windows | Change | Cohort |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 0.568970 | 0.797981 | 0.146904 | 0.305989 | 0.125889 | 0.140450 |
| R02 | 0.598722 | 0.832158 | 0.147516 | 0.304254 | 0.123045 | 0.137322 |
| R03 | 0.535915 | 0.709902 | 0.136501 | 0.280607 | 0.090618 | 0.141198 |
| R04 | 0.618862 | 0.825413 | 0.149938 | 0.309726 | 0.092666 | 0.141479 |
| R05 | 0.599225 | 0.829017 | 0.143790 | 0.303036 | 0.108133 | 0.142896 |
| R06 | 0.526248 | 0.676205 | 0.148025 | 0.296284 | 0.095896 | 0.134739 |
| R07 | 0.555887 | 0.720982 | 0.147345 | 0.295076 | 0.104427 | 0.151417 |
| R08 | 0.534901 | 0.788647 | 0.117610 | 0.257741 | 0.075413 | 0.140512 |
| R09 | 0.551537 | 0.695932 | 0.139733 | 0.292258 | 0.101730 | 0.140119 |
| R10 | 0.567590 | 0.728020 | 0.135290 | 0.296085 | 0.098893 | 0.138469 |
| R11 | 0.595081 | 0.822470 | 0.157814 | 0.314709 | 0.108583 | 0.139866 |
| R12 | 0.578532 | 0.743605 | 0.147620 | 0.313788 | 0.128253 | 0.139352 |
| Pooled | 0.569993 | 0.766190 | 0.143501 | 0.297849 | 0.105529 | 0.140704 |

## Strong baseline errors

| Regime | Retained | Censored | Run | Windows | Change | Cohort |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 0.139468 | 0.186207 | 0.036142 | 0.077548 | 0.023972 | 0.064012 |
| R02 | 0.156708 | 0.226159 | 0.036175 | 0.083129 | 0.024197 | 0.062704 |
| R03 | 0.158548 | 0.206415 | 0.038415 | 0.084391 | 0.024581 | 0.063725 |
| R04 | 0.170616 | 0.218420 | 0.040173 | 0.085701 | 0.024108 | 0.065503 |
| R05 | 0.146325 | 0.188334 | 0.035813 | 0.078486 | 0.020890 | 0.061852 |
| R06 | 0.139384 | 0.180830 | 0.038515 | 0.083898 | 0.016934 | 0.067273 |
| R07 | 0.159192 | 0.215006 | 0.041173 | 0.089342 | 0.024020 | 0.063590 |
| R08 | 0.201071 | 0.280560 | 0.047203 | 0.101806 | 0.024026 | 0.063780 |
| R09 | 0.150702 | 0.187439 | 0.037803 | 0.082064 | 0.024379 | 0.063307 |
| R10 | 0.155074 | 0.232348 | 0.040520 | 0.089153 | 0.022784 | 0.061836 |
| R11 | 0.168124 | 0.225509 | 0.043506 | 0.092569 | 0.028350 | 0.071221 |
| R12 | 0.176400 | 0.211372 | 0.046306 | 0.098431 | 0.030981 | 0.064473 |
| Pooled | 0.160989 | 0.214844 | 0.040313 | 0.087501 | 0.024324 | 0.064488 |

## Reference errors

| Regime | Retained | Censored | Run | Windows | Change | Cohort |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 0.078034 | 0.126524 | 0.019160 | 0.042634 | 0.011304 | 0.064012 |
| R02 | 0.082126 | 0.142754 | 0.019412 | 0.045358 | 0.011280 | 0.062704 |
| R03 | 0.101375 | 0.147460 | 0.023178 | 0.053461 | 0.013122 | 0.063725 |
| R04 | 0.084367 | 0.133139 | 0.019671 | 0.044024 | 0.008283 | 0.065503 |
| R05 | 0.084134 | 0.134077 | 0.019939 | 0.046028 | 0.010257 | 0.061852 |
| R06 | 0.077435 | 0.126247 | 0.020916 | 0.046567 | 0.009179 | 0.067273 |
| R07 | 0.087102 | 0.128173 | 0.020661 | 0.047718 | 0.011162 | 0.063590 |
| R08 | 0.100575 | 0.196782 | 0.023390 | 0.054729 | 0.010610 | 0.063780 |
| R09 | 0.081525 | 0.124423 | 0.019453 | 0.044493 | 0.009931 | 0.063307 |
| R10 | 0.080873 | 0.149064 | 0.020572 | 0.048201 | 0.010010 | 0.061836 |
| R11 | 0.080544 | 0.133222 | 0.020717 | 0.044713 | 0.009944 | 0.071221 |
| R12 | 0.102161 | 0.150679 | 0.025165 | 0.058480 | 0.012700 | 0.064473 |
| Pooled | 0.087138 | 0.142325 | 0.021097 | 0.048264 | 0.010729 | 0.064488 |
