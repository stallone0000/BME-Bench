# Role A repair and verification

The shipped system infers four simultaneous proportional hand coordinates from a causal, two-column EMG bracelet. All inputs are simulated and the drive limits apply to this exercise. These measurements do not establish safety or efficacy on a patient.

## Execution path and grounding

The pinned paper and checkout, license and method crosswalk are recorded in PROVENANCE.md. The simulator supplies sample-major, signed big-endian int16 frames. The verifier creates a pipeline.Session for each wearer. It calls the upstream decoder, extracts 32 channels in mV and runs the stateful five-line notch cascade. The manuscript's Eq. (1) uses circular rows and zero exterior columns. Each tick passes through the 360-sample queue, upstream RMS and the feature callback. Calibration builds one controller. Every prediction is a bounded command, followed by the upstream GaussianFilter with width three and sigma one. The grader separately reconstructs the normalized impulse response and scores the resulting pose. No network, model weights, GPU or participant recordings are needed.

The immutable acquisition, conditioning, pipeline and protected prefixes are unchanged. The reference adds 1,056 values beneath the first marker and implements estimation and control beneath the second. The original blind simulator, seeds, score masks, 12 regimes, all 27 checks and rejection rules remain in place. The verifier diff is confined to the contract digest, numeric ceilings and a matching comment. The verifier and solution run in one interpreter. Integrity probes and the code contract are the boundary for this evaluation, without process isolation against hostile Python.

## Response to the review

1. The front end separates physical electrodes using the known stencil and removes smooth motion by fitting a cubic on the current 72 samples. It reports signed spatial covariance plus high-frequency power for contact screening. This avoids frequency-weighting the recruitment estimate with a first difference.
2. Isolated recruitment and neutral records determine the signed fields. Each digit retains as many directions as its measured eigenvalues support above noise and relative fit error. All later operations group modes by digit.
3. High-frequency excess and lost contact are checked before scoring placement. A short persistence window and a hard four-electrode cap protect the inverse. A high effective spatial rank permits causal background updates. The burst detector does not add channels to the contact mask.
4. Fractional circular registration evaluates 25 positions. A nonnegative digit covariance fit and the projection of measured activity into the calibrated fields provide evidence. The reverse comparison checks how much of each proposed digit's covariance is absent from current activity. Temporal evidence decays when confidence drops. This reduces neighboring-digit aliases during spasms.
5. A strong coherent direction outside the target fields supplies a nuisance regressor. The demixer uses the estimated recruitment and residual uncertainty to regularize spatial inversion, corrects cross-talk, and tests for rank concentration within each group. Gain adaptation uses measured electrode residuals. Relative field curvature and current unexplained power bound the scalar amplitude correction. No session clock, trial length or guide identity enters the live update. A perfectly uniform unobserved gain change is inherently confounded with voluntary amplitude.
6. Evidence for small contractions remains continuous through the fine range. Power smoothing depends on measurement dispersion and persistent innovation. A smooth release response and bounded trend help compensate servo lag. Interpolation from a feasible lower drive preserves component and shared limits.
7. CONTRACT.md now specifies the physical envelope, sign and range of fractional motion, fatigue variability, guide timing, plateaus, noise, pickup, lead faults, involuntary sources and interface probes. The exact challenge schedule remains private. All eleven quantitative limits were tightened after correcting the estimator. Each score still uses the same unrounded observation-level sums.

## Calibration and separation of evidence

The original two-pool examples omitted sustained fine holds and used abrupt slips and amplitude decay. They remain useful regression tests. The blind suite covers three-pool overlap, fine holds, fractional and dynamic displacement, motion, broadband contact faults, drifting mains, spectral fatigue, electrode gains, a changing background, non-target activity and combined disturbances. Its 48 wearers supply 25,360 live decisions. Development included exploratory seeds 39173565, 552913 and 733985. The first post-repair check on 1426021195 passed but exposed a hold error of 0.07210 during involuntary activity. After the reverse spatial comparison this fell to 0.04928. That seed became development data.

A second validation cohort (343526062) passed 27/27 twice but its pooled release margin was 14.1% at an interim ceiling of 0.074. It is included in the development evidence. Traces showed a transient jump by more than two rows after rest and excess activity during electrode gain drift. The final implementation corrects individual gains before subtracting common signals and carries a slower placement estimate across periods of low confidence. The placement prior remains soft to permit real slip. On this cohort the combined-disturbance closing error fell from 0.06855 to 0.04840 and the gain-drift release error fell from 0.08351 to 0.06832. The final limits incorporate variation between wearers. They are all stricter than at the original handoff. There was no frontier agent trial.

After the last signal-processing change, seed 479377303 gave two more 27/27 passes. At that stage the hold-motion margin was 28.54% and its worst open/fine margin was 9.81%. This cohort informed final threshold calibration only. The controller was held fixed. The final limits also account for the difference in variability between population scores and the maxima of four-wearer groups. See repair/calibration for the interim measurements.

The final code and limits were frozen before drawing 1623768750. Only the master seed differs between that holdout and development seed 20260311. The two repetitions of each suite agree exactly on all pooled scores, all 60 regime scores, family counts and rewards. The original review suite used its unmodified verifier and original contract. Its scores equal the final development scores exactly.

## Docker verification

Fresh ARM64 containers used the authorized image, no network, two CPUs, all four thread limits set to two, no GPU and 3 GiB combined memory and swap. The timing column measures verifier execution. Peak memory comes from the cgroup. Timeout factors use the 600-second cap.

| Run | Reward | Checks | Seconds | Peak MiB | Timeout factor |
|---|---:|---:|---:|---:|---:|
| dev-1 | 1.0 | 27/27 | 56.272 | 249.4 | 10.66× |
| dev-2 | 1.0 | 27/27 | 63.057 | 248.8 | 9.52× |
| fresh-1 | 1.0 | 27/27 | 59.407 | 249.0 | 10.10× |
| fresh-2 | 1.0 | 27/27 | 53.475 | 249.1 | 11.22× |
| original | 1.0 | 27/27 | 55.313 | 248.2 | 10.85× |

Both final suites passed all integrity and immutability checks, gave zero prefix difference and passed silent and near-rail probes. All drives and reconstructed poses met the range, sum, slew and servo bounds with zero violations. The stricter motion count requires 11 of 12 regimes. The margin for this discrete count is reported in regimes. Its continuous counterpart is the second largest motion error.

### Score margins

Headroom is 100 × (ceiling − score) / ceiling. The pooled rows are the five competing axes. The worst rows take the maximum separately for each metric. Per-regime margins depend on which disturbance dominates in a given cohort.

| Lock | Metric | Maximum | Development | Margin | Holdout | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | hold_error | 0.0404 | 0.0336646 | 16.67% | 0.0311166 | 22.98% |
| pooled | open_fine | 0.0256 | 0.0200132 | 21.82% | 0.0201826 | 21.16% |
| pooled | closing_error | 0.06 | 0.0483150 | 19.47% | 0.0486000 | 19.00% |
| pooled | release_error | 0.072 | 0.0567810 | 21.14% | 0.0582399 | 19.11% |
| pooled | hold_motion | 0.01745 | 0.0143609 | 17.70% | 0.0137046 | 21.46% |
| regime | hold_error | 0.065 | 0.0543364 | 16.41% | 0.0506824 | 22.03% |
| regime | open_fine | 0.0395 | 0.0262461 | 33.55% | 0.0280309 | 29.04% |
| regime | closing_error | 0.068 | 0.0530121 | 22.04% | 0.0566403 | 16.71% |
| regime | release_error | 0.0845 | 0.0649013 | 23.19% | 0.0703437 | 16.75% |
| regime | hold_motion | 0.0245 | 0.0197555 | 19.37% | 0.0173022 | 29.38% |
| tight | hold_motion | 0.0212 | 0.0163503 | 22.88% | 0.0154436 | 27.15% |
| count | stable regimes | ≥11 | 12/12 | +1 | 12/12 | +1 |

The holdout pooled margins meet the 18–24% repair target. The regime guards vary more. The holdout alone leaves 29.04% on open/fine, 29.38% on maximum hold motion and 27.15% on the second largest motion. The calibration cohort reached 0.03247 open/fine and development reached 0.01976 motion. The following sensitivity check uses the largest error for each lock across development, calibration (479377303) and final holdout with identical controller hashes. It includes calibration data and is separate from the unseen performance above.

| Lock | Metric | Largest observed error | Headroom |
|---|---|---:|---:|
| pooled | hold_error | 0.0336646 | 16.67% |
| pooled | open_fine | 0.0211076 | 17.55% |
| pooled | closing_error | 0.0486000 | 19.00% |
| pooled | release_error | 0.0582399 | 19.11% |
| pooled | hold_motion | 0.0143609 | 17.70% |
| regime | hold_error | 0.0543364 | 16.41% |
| regime | open_fine | 0.0324692 | 17.80% |
| regime | closing_error | 0.0566403 | 16.71% |
| regime | release_error | 0.0703437 | 16.75% |
| regime | hold_motion | 0.0197555 | 19.37% |
| tight | hold_motion | 0.0163503 | 22.88% |

All five-number entries below use hold error, open/fine error, closing error, release error and hold motion in that order.

| Regime | Development | Holdout |
|---|---|---|
| r01_baseline_simultaneous | 0.027141 / 0.017744 / 0.046517 / 0.057682 / 0.013592 | 0.025410 / 0.017305 / 0.046439 / 0.054627 / 0.013482 |
| r02_fast_transitions_fine | 0.022471 / 0.016727 / 0.051600 / 0.058489 / 0.011327 | 0.025181 / 0.017693 / 0.049089 / 0.057224 / 0.012047 |
| r03_shift_static | 0.027728 / 0.017773 / 0.045983 / 0.054780 / 0.015000 | 0.028102 / 0.017426 / 0.048688 / 0.054197 / 0.013180 |
| r04_shift_dynamic | 0.028831 / 0.017931 / 0.048548 / 0.051550 / 0.012983 | 0.028789 / 0.018696 / 0.050212 / 0.052290 / 0.011275 |
| r05_motion_transients | 0.026567 / 0.018205 / 0.046994 / 0.054631 / 0.012717 | 0.026812 / 0.019112 / 0.047705 / 0.055933 / 0.013082 |
| r06_poor_contact | 0.023356 / 0.018697 / 0.047010 / 0.054212 / 0.013556 | 0.025179 / 0.017868 / 0.046906 / 0.053464 / 0.013260 |
| r07_line_pickup | 0.026896 / 0.017893 / 0.047432 / 0.055447 / 0.013722 | 0.024037 / 0.017562 / 0.048732 / 0.050524 / 0.012953 |
| r08_fatigue_spectral | 0.033526 / 0.018072 / 0.043877 / 0.064901 / 0.015463 | 0.032820 / 0.018986 / 0.044983 / 0.059277 / 0.015444 |
| r09_electrode_gain_drift | 0.047331 / 0.022104 / 0.053012 / 0.061975 / 0.014297 | 0.035505 / 0.020316 / 0.046613 / 0.063859 / 0.012685 |
| r10_elevated_noise | 0.022559 / 0.019941 / 0.048427 / 0.047717 / 0.011717 | 0.025984 / 0.021612 / 0.047085 / 0.050215 / 0.013245 |
| r11_involuntary_activity | 0.054336 / 0.025897 / 0.049884 / 0.059916 / 0.019755 | 0.035010 / 0.023976 / 0.056640 / 0.070006 / 0.015417 |
| r12_compound_clinical | 0.044760 / 0.026246 / 0.050367 / 0.056430 / 0.016350 | 0.050682 / 0.028031 / 0.048926 / 0.070344 / 0.017302 |

### Mechanical controls

The starter and standalone executable leave the streaming callbacks untouched. The static control estimates flexion from two window lengths using ridge regression and a feasible drive update. The strong control uses robust reweighted nonnegative power fitting, circular placement tracking, projected refinement and smoothing with slew and budget projection. Its ridge has a positive floor for silent calibration. The additional independent baseline replays the reviewer’s full classical solution with spatial deblurring, high-pass filtering, multiscale power, live noise adaptation, nonnegative regression and servo lead compensation. All controls passed the public smoke.

| Control | Reward | Passed | Pooled scores | Regimes failed | ≥2 axes failed | Seconds |
|---|---:|---:|---|---:|---:|---:|
| nop | 0.0 | 11/27 | 0.684315 / 0.114569 / 0.453060 / 0.399449 / 0.000000 | 12 | 12 | 37.13 |
| standalone_bypass | 0.0 | 11/27 | 0.684315 / 0.114569 / 0.453060 / 0.399449 / 0.000000 | 12 | 12 | 36.04 |
| decoupled_or_static | 0.0 | 9/27 | 0.255907 / 0.166208 / 0.225079 / 0.186685 / 0.038343 | 12 | 12 | 39.09 |
| strong_competent_baseline | 0.0 | 9/27 | 0.096296 / 0.107162 / 0.123116 / 0.114302 / 0.034593 | 12 | 12 | 43.04 |
| independent_baseline | 0.0 | 9/27 | 0.110526 / 0.112841 / 0.113799 / 0.101396 / 0.041382 | 12 | 12 | 75.52 |

### Additional coverage

The two historical cohorts test a different distribution, including abrupt shifts and faster raised-cosine movements. They use the archived grader and original ceilings. Their reported rewards apply only to those regression tests. The public grading results above use the blind verifier and the revised ceilings.

| Historical suite | Reward | Pooled | Worst regime | Seconds | Peak MiB |
|---|---:|---|---|---:|---:|
| 312692 | 1.0 | 0.05248166 0.02856814 0.06135159 0.06300688 0.01877412 | 0.06818419 0.03936415 0.0747834  0.08095475 0.02094194 | 64 | 288.9 |
| 1003361550 | 1.0 | 0.05349353 0.02876132 0.06270145 0.06218182 0.02019266 | 0.06446343 0.03376574 0.07332915 0.07347736 0.02354188 | 73 | 280.3 |

Supplementary episodes exercise independent source counts, fine plateaus at 0.10 and 0.25, and live durations of 300, 425, 800 and 1,000 ticks. Each calibration uses 300–1,000 ticks. The two-source variant retains only the first two spatial fields. The four-source variant introduces a separate, shifted dipole with reversed column polarity. These are diagnostic runs outside the 27 checks. All drives and poses satisfy the same actuation tests. Each group of four meets the per-regime limits.

| Physical sources per digit | Detected per digit | Scores |
|---|---|---|
| 2 | 2 | 0.028312 / 0.020003 / 0.058437 / 0.061101 / 0.012924 |
| 4 | 4 | 0.020564 / 0.015947 / 0.041059 / 0.045808 / 0.010544 |

## Reproduction and handoff

Build the environment as bmebench-a-bme-311-scienceadvan-myogestic-emg-interfa:dev. From the private task directory use repair/run.sh with the candidate directory name (or oracle), absolute test directory and a new output label. The task tests and repair/holdout provide the repeated suites. The original verifier is in repair/original and the runner mounts its corresponding contract read-only for that regression. The other supplementary tests are in repair/legacy-dev, fresh and repair/edge. Full precision outputs, smoke results and cgroup peaks are in repair/outputs. The solution, test and contract hashes are in repair/freeze.sha256. All public hashes are in PUBLIC-HANDOFF.md.

All reported runs used Docker directly. The historical reviewer’s Harbor verdict predates the repair. Independent acceptance remains with Role B.

