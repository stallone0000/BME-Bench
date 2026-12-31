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
