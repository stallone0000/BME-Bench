# Role A · Round 1

**Ready for independent review.** Both full dev runs and both fresh-seed runs scored 1.0. Each run passed 124 checks. All five controls scored zero. The archived winner and staged baseline both produced valid models that failed the quantitative gates. The original two-thread winner also completed all 96 studies.

## Changes to the inverse study

The two functions, fixed runner and physical output interface remain compatible with the archived release. The pinned source, license, exact locations and scope are in `PROVENANCE.md`. The simulator retains the 4×5 cuff, pose banks, curved paths, cosine taper, smoothed arc-length gradients, superposition before the segmented absolute peak, biphasic current balance, strength-duration model, branch recruitment and normalized selectivity. These are synthetic offline phantoms. The new measurement laws and acceptance levels have no clinical validation.

In each epoch the first 24 sweeps use verified unit identities. Each later 24-sweep block can give a different bijection inside each six-member template pool. A coherent differential artifact has a new waveform and fiber sensitivity in each epoch. Its width dependence can mimic a change in chronaxie. The paired monitor reads only differences of delivery errors and has its own dropout and outliers. Missing tracks, directional single-spike errors, burst errors and variable cuff coupling are retained. Neither anatomical ordering nor the correct attribution can be inferred from recording slot alone.

The scorer evaluates six regimes × sixteen preparations. Each has three epochs, 72 fibers and 96 measured sweeps per epoch. Clean responses on 48 hidden test patterns per epoch determine all scores. Miss and False now integrate exact disagreement lengths over a log-uniform current ramp. Shifting thresholds in one direction trades missed activation against false activation. The discrete branch curves retain the true selectivity mask. Pooled rates are separate. Every regime also has to meet both 2:1 priority limits and the three other limits. Two CPU cores, an RSS gate, a 120 s probe cap, a 480 s batch cap and a 600 s total cap bound computation. All calibration data are available offline.

## Reference and adversaries

The private reference uses the verified block for initial fiber levels. It alternates whole-track linear assignment, weighted rank-one interference estimation, and joint robust field, fiber and offset updates. Paired differences contribute residual-weighted terms to the offset block. The exact segmented peaks feed the second-stage fiber refit. The reference receives no generator state or regime labels.

The winning implementation is in `a-controls/r0_winner/`. The trial retained a command log. No final workspace snapshot was available. `r1/recover.py` extracts the effective edits from the original completed command records. `r1/edits.sh` applied to the archived starter reconstructs the three files. Temporary diagnostics reverted in the trajectory are excluded. The first three original preparations reproduced all 15 logged values at seven decimal places. See `r1/replay_check.log` for hashes. The old fit assumes persistent row identity and a single offset per sweep. Its robust point weights and alternate pose retries cannot explain the new persistent track errors.

The strong baseline uses the new track assignment, robust joint field and fiber fit, pose checks, monitor terms and conditional refit. It estimates the differential interference in one separate robust stage with 36 weighted updates and freezes it during recalibration. This is a practical staged alternative to repeatedly separating the modes. The static control uses nominal fields and a robust strength-duration grid. The independent nominal-bank script replaces the runner and fails the immutable-code gate. The untouched starter fails the implementation probe.

For the supplemental `r0_serial` check, `serial-check.sh` compares the installed solver files byte for byte and runs the full frozen verifier. The Docker CPU limit and four thread variables stay at two. A private Python startup module limits BLAS to one worker via threadpoolctl, matching the reference field fit and avoiding contention on this shared host. This only applies to the supplemental run. No changes were made to the solver, verifier, inputs, timeout or limits for that replay.

| Candidate | Reward | Checks passed | Failed axes per regime in generator order | Seconds |
|---|---:|---:|---|---:|
| dev1 | 1.0 | 124/124 | 0, 0, 0, 0, 0, 0 | 87.398 |
| dev2 | 1.0 | 124/124 | 0, 0, 0, 0, 0, 0 | 78.886 |
| holdout1 | 1.0 | 124/124 | 0, 0, 0, 0, 0, 0 | 95.731 |
| holdout2 | 1.0 | 124/124 | 0, 0, 0, 0, 0, 0 | 79.499 |
| r0_winner | 0.0 | 108/124 | 5, 5, 5, 5, 5, 5 | 476.895 |
| strong_competent_baseline | 0.0 | 112/124 | 0, 0, 3, 2, 4, 4 | 91.940 |
| decoupled_or_static | 0.0 | 108/124 | 5, 5, 5, 5, 5, 5 | 25.786 |
| standalone_bypass | 0.0 | 3/23 | no scored batch | 10.298 |
| nop | 0.0 | 4/23 | no scored batch | 9.617 |
| r0_serial | 0.0 | 108/124 | 5, 5, 5, 5, 5, 5 | 119.747 |

## Unrounded gates and measured outcomes

Values shown below are rounded for display. Each headroom percentage is 100 × (1 − value / limit). The worst activation rows use the two stated priorities.

| Gate | Limit | Dev | Margin | Fresh | Margin | Winner | Staged |
|---|---:|---:|---:|---:|---:|---:|---:|
| drive_pooled | 0.003400 | 0.00272409 | 19.88% | 0.00271955 | 20.01% | 0.03688311 | 0.00297404 |
| drive_worst | 0.003800 | 0.00311793 | 17.95% | 0.00303491 | 20.13% | 0.06351651 | 0.00327008 |
| threshold_pooled | 0.007270 | 0.00581454 | 20.02% | 0.00588077 | 19.11% | 0.13197209 | 0.01150651 |
| threshold_worst | 0.008460 | 0.00669613 | 20.85% | 0.00692871 | 18.10% | 0.21286341 | 0.01989734 |
| miss_pooled | 0.001270 | 0.00102175 | 19.55% | 0.00104602 | 17.64% | 0.02284585 | 0.00199746 |
| miss_worst | 0.001310 | 0.00105464 | 19.49% | 0.00104401 | 20.30% | 0.03444782 | 0.00294855 |
| false_pooled | 0.000775 | 0.00061560 | 20.57% | 0.00061310 | 20.89% | 0.01265711 | 0.00120594 |
| false_worst | 0.001100 | 0.00085926 | 21.89% | 0.00087068 | 20.85% | 0.02774728 | 0.00247702 |
| curve_pooled | 0.009180 | 0.00734803 | 19.96% | 0.00740693 | 19.31% | 0.03876445 | 0.00991157 |
| curve_worst | 0.009670 | 0.00769087 | 20.47% | 0.00801735 | 17.09% | 0.05495958 | 0.01305115 |

## Reproduction and validation

The largest oracle verifier time was 95.731 s (6.27× margin). The largest oracle pipeline time was 81.542 s (5.89×). Maximum oracle cgroup peak was 921.62 MiB. The per-preparation records and unrounded regime means matched on repeats. Logs are in `r1/<name>.log` with complete JSON companions.

The initial monitor-free pilot showed confounding of width and delivery errors. A pilot with independent paired measurements substantially reduced the error. Under direct single-rate regime gates, pilot seed 78567660 passed but the worst false margin was 10.99%. Reinstating the two pre-existing priority gates retained both operating constraints while reducing sampling sensitivity. Pilot seed 25935040 passed with 24.41% worst drive headroom. The final worst drive ceiling was reduced from 0.00389 to 0.00380. Both pilot seeds are calibration evidence only. The directories first-freeze and second-freeze preserve the earlier reports and limits. The two obsolete winner runs were stopped when the scoring rules changed and contribute no results. The earlier control runs were superseded when their gates changed.

The final development base is 718031. The fresh base 16212837 was randomly drawn after freezing the task files. The alternate run changes only the default generation seed in a temporary copy. Each batch has 96 distinct seeds, using base + 1000 × regime index + 37 × preparation index. `r1/frozen.sha256` covers the full task. `audit.py` checks hashes, the contract limits, per-preparation and regime aggregation, controls, repeatability, runtime and full-precision margins. `check.sh` runs the smoke checks and independent source, generator and loss cross-checks. See `r1/crosscheck.log`. The public smoke remains one tiny arbitrary interface fixture. `handoff.py` checks anonymity and the installed task schema.

Build the environment as `bmebench-a-bme-257-journalofneu-golgi-an-open-source:r1`. From this private directory use `./run.sh oracle dev1`, `./run.sh oracle holdout1 16212837`, then repeat with the suffix 2. For controls use `./run.sh NAME NAME`. The Docker wrapper confines runs to two CPUs, sets all four thread counts to two, disables networking and removes the named container on exit. Run `python3 -B audit.py` from this directory. Earlier Role B and C records refer to Round 0. No new blind review or Harbor solver trial is claimed.
