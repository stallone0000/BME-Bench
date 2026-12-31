# Role A engineering report, Round 2

## Scope and source

This is a single causal scalp telemetry task in T01_BSP on the neuro-signal stack. I checked local upstream HEAD at 8fcefeda3d5021148376ac82599f6219a6f5f732 and retained the six vendored modules byte for byte. See PROVENANCE.md for the operator map and UPSTREAM-LICENSE.txt for distribution requirements. The calibrated PairwiseLegendreBias produces original and moving fields. The fixed teacher uses the divided and full attention blocks, Legendre anchors and pair bias. The verifier measures masked teacher targets and the off-diagonal spectral relations built from compute_logspec_view. This round uses Hellinger distance on those row distributions to bound the effect of individual spectral outliers. The small frozen teacher and instrument phantom are for synthetic testing. These results give no evidence of clinical efficacy.

## Instrument and causal boundary

Each active differential tree has a continuous bank and a multiplexed distal subtree. A fault increases the chance of switching programs. The noisy program indicator, switched reference pickup, changed high-pass retention and coupling of route changes to fault and clock renewal make a wrong route affect all subsequent state estimates. A continuously evolving narrowband interferer enters the electrodes before the baseline circuit. The amplifier clips after adding noise, and only the burst window is stored. Clipping loses information about charge entering the next gate. The original head grid remains the output reference.

A generator advances only after the three outputs have been copied. There are 7,680 scored decisions across 192 recordings, plus boundary, distractor and replay probes. The four populations stress moving geometry, frontal ocular contamination, missing electrodes with rewiring, and cable pickup. Scores constrain voltage, masked latent fidelity, spectral neighbors, log-power CRPS, timing and physical contact localization independently in all four regimes and pooled. Physical limits cover subspace residual, average reference, amplitude and simplex validity. The same-process verifier assumes the contract's prohibition on introspection. It checks fixed bytes, forward use, negative scale, replay, frozen state and read-only packet contents. CPU and RSS checks include generation and scoring.

## Inference and calibration

The private filter retains a joint distribution over program, burst timing and electrode identity and approximates the continuous state by its first two moments. It propagates both quadratures of each rhythm and the shared line oscillator, motion gains and individual electrode baselines. It uses a broad tail approximation at the rails, prunes negligible components for continuous moments and draws 32 centered realizations per gate. This is an approximation to a censored switching process. Exact inference and cross-gate posterior sampling are unnecessary for these limits.

The independent dense lag-covariance check in a-controls/physics_r2.py compares first-gate posteriors at interior measurements and sums all renewal paths literally on the next gate. Across four regimes the maximum differences were below 1.2e-10 and 2.8e-17 respectively. This test covers the unclipped likelihood and the discrete prior. The end-to-end suites exercise the rail approximation.

In early pilots the uninterrupted bank alone identified routing when all trees differed. The final design shares those leads. Timing was also too easily identified from a strong coherent reference in long bursts. The scored workload uses shorter bursts and larger burst noise. Calibration grew from 32 to 48 independent recordings per population to reduce between-seed variability. Boundary probes cover both extremes of the dimensions and gaps. The initial ceilings used development and a separate calibration draw (135593271). The first independent run (95802493349319) scored 61/61 but mobile clock headroom was 24.243%. I retained it as additional calibration evidence under logs/r2/initial and reduced just that ceiling from 0.504 to 0.500. After that freeze the next draw (275413177638719) also scored 61/61, with mobile relation at 24.297% and sparse contact at 24.348%. Its artifacts are in logs/r2/second. I recalibrated against the envelope across all four corpora, keeping the 0.500 cap on mobile timing. The final validation seed was drawn after hashing the frozen task. No recordings were selected by score. The workload, solver and scoring formulas remained unchanged throughout these freezes.

Across the four calibration corpora, applying the final limits gives the following headroom ranges. The per-cell percentages and seed history are in logs/r2/calibration.log.

| Calibration draw | Minimum | Maximum |
|---|---:|---:|
| 184031295 | 16.21% | 22.55% |
| 135593271 | 16.72% | 21.36% |
| 95802493349319 | 16.39% | 23.64% |
| 275413177638719 | 16.26% | 23.38% |

## Controls and reproduction

- The original winner was recovered by replaying all successful edits from the supplied Harbor trajectory, including the later interacting state and ensemble revisions. The final three byte counts match the transcript. See a-controls/r1_winner for the source, edits, digests and limits of this reconstruction. No adapter is used.
- The stronger heuristic uses the same physical forward model and uncertainty propagation as the oracle. It integrates contact evidence on the fully timed bank, combines this with the hint and route history and fixes the most probable route before joint burst and contact inference. It tests a plausible early decision under a packet deadline.
- The static control retains the full joint filter and fixes cap registration at the reference grid.
- The bypass retains the filter and substitutes a standalone NumPy recurrence for the supplied spatial forward method. The untouched starter is the no-op control.

Docker cleanup removed the build tag and left no containers from these runs. See logs/r2/cleanup.log and the evidence.sha256 manifest.

Build from environment with tag bmebench-a-bme-208-neurips-spera-spherical-prior-eeg:r2. Use run-r2.sh with a control directory name or oracle and the suite dev, fresh, dev-repeat or fresh-repeat. The runner uses ephemeral network-disabled ARM64 containers with two CPUs and the requested four thread caps. The frozen verifier and solution are mounted read-only. Final JSON, reward files and logs are under logs/r2 in the run directories below. Entries with pilot, estimate, calibration, tune or devcal in the name are development history. Run report-r2.py to check the task hashes, exact contract table, holdout diff, control outcomes, replay equality and headroom.

## Frozen verification

Development seed 184031295 and fresh validation seed 75274609006163 differ only in the seed assignment. Replays reproduced all unrounded population scores and every non-resource check. The strictest headroom was 16.213% and the largest was 22.629%, using 100 × (1 − value / ceiling). The slowest complete verification took 95 seconds including interpreter startup, giving 6.32× margin on the 600 s external timeout.

| Run | Reward | Checks | Main seconds | Shell seconds | Peak RSS MiB | Failed performance cells |
|---|---:|---:|---:|---:|---:|---:|
| dev-oracle | 1.0 | 61/61 | 73.181 | 75 | 581.95 | 0 |
| fresh-oracle | 1.0 | 61/61 | 74.205 | 77 | 577.98 | 0 |
| dev-repeat-oracle | 1.0 | 61/61 | 92.326 | 95 | 581.57 | 0 |
| fresh-repeat-oracle | 1.0 | 61/61 | 87.838 | 91 | 576.89 | 0 |
| dev-r1_winner | 0.0 | 42/61 | 120.32 | 122 | 575.25 | 19 |
| dev-strong_competent_baseline | 0.0 | 51/61 | 86.723 | 89 | 572.44 | 10 |
| dev-decoupled_or_static | 0.0 | 53/61 | 84.849 | 87 | 580.41 | 8 |
| dev-standalone_bypass | 0.0 | 60/61 | 56.879 | 59 | 580.77 | 0 |
| dev-nop | 0.0 | 11/61 | 0.051 | 2 | 513.44 | incomplete |

### Oracle values and headroom

Each cell gives the score and percentage headroom. The contract holds the exact ceilings.

| Run | Population | Voltage | Latent | Relation | Power | Clock | Contact |
|---|---|---:|---:|---:|---:|---:|---:|
| dev-oracle | mobile | 0.64025 (18.96%) | 0.39251 (17.54%) | 0.20863 (16.21%) | 0.65822 (19.14%) | 0.41872 (16.26%) | 0.55780 (19.74%) |
| dev-oracle | frontal | 0.74070 (20.01%) | 0.43263 (20.33%) | 0.18576 (22.28%) | 0.72399 (18.93%) | 0.50700 (20.78%) | 0.66820 (18.01%) |
| dev-oracle | sparse | 0.61986 (19.08%) | 0.38858 (19.05%) | 0.19745 (18.41%) | 0.64734 (19.18%) | 0.40566 (21.69%) | 0.53768 (16.38%) |
| dev-oracle | traction | 0.63109 (21.60%) | 0.37950 (22.55%) | 0.18933 (22.09%) | 0.65663 (20.22%) | 0.42161 (20.30%) | 0.60602 (21.50%) |
| dev-oracle | pooled | 0.65797 (19.95%) | 0.39830 (20.18%) | 0.19529 (19.63%) | 0.67155 (19.38%) | 0.44008 (19.10%) | 0.59456 (18.89%) |
| fresh-oracle | mobile | 0.64382 (18.50%) | 0.39386 (17.26%) | 0.19276 (22.59%) | 0.65818 (19.14%) | 0.41700 (16.60%) | 0.55630 (19.96%) |
| fresh-oracle | frontal | 0.75035 (18.97%) | 0.42013 (22.63%) | 0.19199 (19.67%) | 0.72777 (18.50%) | 0.50650 (20.86%) | 0.65287 (19.89%) |
| fresh-oracle | sparse | 0.61825 (19.29%) | 0.39011 (18.73%) | 0.19215 (20.60%) | 0.64359 (19.65%) | 0.43223 (16.56%) | 0.50641 (21.24%) |
| fresh-oracle | traction | 0.64711 (19.61%) | 0.39199 (20.00%) | 0.19307 (20.55%) | 0.65601 (20.29%) | 0.41848 (20.89%) | 0.63101 (18.26%) |
| fresh-oracle | pooled | 0.66488 (19.11%) | 0.39902 (20.04%) | 0.19249 (20.78%) | 0.67139 (19.40%) | 0.44508 (18.18%) | 0.58956 (19.57%) |

### Failure localization

| Control | Population | Failed axes | Clock | Contact |
|---|---|---|---:|---:|
| r1_winner | mobile | voltage, latent, clock, contact | 1.06401 | 1.24225 |
| r1_winner | frontal | voltage, clock, contact | 1.04796 | 1.19790 |
| r1_winner | sparse | voltage, latent, clock, contact | 1.03607 | 1.24053 |
| r1_winner | traction | voltage, latent, clock, contact | 1.04486 | 1.22071 |
| r1_winner | pooled | voltage, latent, clock, contact | 1.04827 | 1.22548 |
| strong_competent_baseline | mobile | clock, contact | 0.78208 | 0.83772 |
| strong_competent_baseline | frontal | clock, contact | 0.80323 | 0.86014 |
| strong_competent_baseline | sparse | clock, contact | 0.74235 | 0.79182 |
| strong_competent_baseline | traction | clock, contact | 0.76882 | 0.83318 |
| strong_competent_baseline | pooled | clock, contact | 0.77443 | 0.83108 |
| decoupled_or_static | mobile | voltage, latent, clock, contact | 0.50885 | 0.70645 |
| decoupled_or_static | frontal | none | 0.55852 | 0.73414 |
| decoupled_or_static | sparse | contact | 0.48161 | 0.68768 |
| decoupled_or_static | traction | voltage, latent, contact | 0.51826 | 0.79418 |
| decoupled_or_static | pooled | none | 0.51755 | 0.73172 |
| standalone_bypass | mobile | none | 0.41872 | 0.55780 |
| standalone_bypass | frontal | none | 0.50700 | 0.66820 |
| standalone_bypass | sparse | none | 0.40566 | 0.53768 |
| standalone_bypass | traction | none | 0.42161 | 0.60602 |
| standalone_bypass | pooled | none | 0.44008 | 0.59456 |

Other failures for standalone_bypass include lead_field_uses_upstream_forward.

Other failures for nop include unimplemented extension methods, populations incomplete.
