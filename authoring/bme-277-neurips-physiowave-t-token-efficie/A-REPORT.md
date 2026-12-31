# Role A engineering report

## Benchmark and integration

This T01_BSP task tests offline EEG reconstruction under packet loss, contact degradation and asynchronous acquisition. The 12 regimes span 24 and 32 electrodes at 256 and 512 Hz. Each has two independently drawn head models with 32 four-second windows each. The simulator sums oriented equivalent dipole fields on a dome with local activity, colored backgrounds, modulated rhythms and spindle-like transients. After a synchronized block the satellite rows restart with independent fractional delays. Noise, attenuation, transient and sustained contamination and bursts of packet loss then act in recorder coordinates. No clinical interpretation or real patient data are implied.

The verifier calls the extracted raw masking operator and the submitted Mixer.restore. Its immutable front end transforms zero-filled windows, evaluates the upstream normalized log RMS, energy entropy and log kurtosis, applies a frozen patchwise softmax network and grouped temporal filters and merges four streams into one. The shared decoder extension receives those tokens. The grader independently compiles the checked prefix and computes clean and restored fold targets for Shape. The frozen prefix and untouched starter checks reject a disconnected side implementation. The forward model and adaptation boundaries are documented in PROVENANCE.md. This is a test of the wavelet front end and dual reconstruction task, with no claim of full-model replication.

The private verify_extraction.py streams the original class from the read-only checkout into the ARM64 container. It loads the frozen parameters into that class and compares its output on identical bands to the extracted module. Maximum absolute differences were 0.0 for 24 channels at 256 Hz and 0.0 for 32 channels at 512 Hz (final/upstream-parity). The anonymous starter exactly matches extract.py output. Harbor's local Task loader parsed the task metadata successfully. Validation used direct Docker runs.

The reference uses the folded activity and spectral noise floor to initialize robust spatial estimation. It alternates weighted covariance fitting with leverage corrections, infers restart delays from leave-one-out spatial predictions, refines timing below one sample and translates both observations and confidence to the master clock. Separate support-aware edge solves and frequency-dependent shrinkage trade local waveform detail against transfer of artifacts. It maps the restoration back to the measurement clock to assess original contact quality.

## Dual locks

Headroom is 100 × (limit − measured error) / limit. Worst means maximum of the twelve regime means in that column. Every hard check applies per call. Unavailable reliability and known synchronous delays must be exactly zero, reliability is in [0,1], delays are within the declared support and potentials lie in [−10,10]. Outputs must be finite and correctly shaped. These discrete checks pass in all four oracle runs and have no percentage slack.

| Axis | Lock | Limit | Dev | Margin | Independent | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| Gap | mean | 0.224 | 0.18080588 | 19.28% | 0.17961873 | 19.81% |
| Gap | worst | 0.265 | 0.21363737 | 19.38% | 0.21208055 | 19.97% |
| Fault | mean | 0.23 | 0.18412427 | 19.95% | 0.18213415 | 20.81% |
| Fault | worst | 0.265 | 0.21169161 | 20.12% | 0.20972072 | 20.86% |
| Intact | mean | 1.195 | 0.97153024 | 18.70% | 0.96086361 | 19.59% |
| Intact | worst | 1.48 | 1.24620940 | 15.80% | 1.16316164 | 21.41% |
| Clock | mean | 0.455 | 0.36875646 | 18.95% | 0.37190715 | 18.26% |
| Clock | worst | 0.625 | 0.50095351 | 19.85% | 0.52549656 | 15.92% |
| Shape | mean | 0.286 | 0.23040610 | 19.44% | 0.22848450 | 20.11% |
| Shape | worst | 0.357 | 0.28715023 | 19.57% | 0.27969891 | 21.65% |
| Trust | mean | 0.0295 | 0.02406753 | 18.42% | 0.02331669 | 20.96% |
| Trust | worst | 0.042 | 0.03503313 | 16.59% | 0.03487577 | 16.96% |

## Reproduction

The private run wrapper uses the required dev tag built from environment, two CPUs, the four thread caps set to two, no network and a 3 GiB cgroup. Run `./run oracle` and `./run oracle 25987132` after rebuilding. The first runs the actual test.sh. The other calls the identical evaluator with a new root seed and writes its Boolean result. Both install the reference via solve.sh in fresh disposable containers. Repeats matched all reported regime values and aggregate scores. No training, checkpoints or GPU are used.

An earlier fixed eigenvalue cutoff failed trust on seed 67021193. The replacement compares three candidate model orders through robust leave-one-electrode-out prediction on both the calibration block and aligned measurements. The rejected version and runs are retained for audit. The post-fix independent suite uses 25987132, separate from calibration, development and that diagnostic seed. Seed 54297614 was also used to assess variability after the repair. We tightened limits after the estimator improved. No solver or simulator changes were made after setting these final thresholds.

| Suite | Reward | Evaluator seconds | Peak cgroup GiB | 600 s / runtime |
| --- | --- | --- | --- | --- |
| dev1 | 1.0 | 38.026 | 1.907 | 15.8× |
| dev2 | 1.0 | 36.448 | 1.891 | 16.5× |
| unseen1 | 1.0 | 36.858 | 1.894 | 16.3× |
| unseen2 | 1.0 | 36.879 | 1.901 | 16.3× |
| recheck | 1.0 | 38.032 | 1.888 | 15.8× |

The time measurement covers generation, submissions, representation evaluation and metric reduction inside evaluate(), excluding interpreter startup and imports. Cgroup memory.peak covers the whole container including the scoring process. VRAM is zero. See final/ and evidence/ for the raw logs. The 500 s worker timeout is subordinate to Harbor's 600 s verifier timeout.

## Wrong controls

Each control is installed by its own solve.sh. The no-op leaves the original workspace alone. The external approach installs a callable robust spatial completion outside the required class. The static approach uses low-pass filtering, pairwise covariance and fixed ridge reconstruction on the nominal clock. The strongest solver uses calibration, robust PCA completion with iterative reweighting and shrinkage, normalized correlation and parabolic sub-sample lag estimates, edge correction from adjacent contacts, and residual-based trust. It can outperform the reference on gap, fault and shape. Its errors in intact satellite signals and contact quality remain too high. The earlier, synchronous-only prototype was discarded when the competent control passed.

| Control | Reward | Pooled failures | Failed regimes | At least two failed axes |
| --- | --- | --- | --- | --- |
| nop | 0.0 | Starter gate | N/A | N/A |
| standalone_bypass | 0.0 | Starter gate | N/A | N/A |
| decoupled_or_static | 0.0 | Gap, Fault, Intact, Clock, Shape, Trust | 12 | 12 |
| strong_competent_baseline | 0.0 | Intact, Clock, Trust | 6 | 4 |

Control means in the same column order as the public contract.

| Control | Gap | Fault | Intact | Clock | Shape | Trust |
| --- | --- | --- | --- | --- | --- | --- |
| decoupled_or_static | 0.50501491 | 0.86859169 | 88.12676071 | 4.6913266 | 0.60096441 | 0.68679537 |
| strong_competent_baseline | 0.18051886 | 0.1814153 | 1.51587702 | 0.45777239 | 0.22546031 | 0.03943638 |

Strong control detail by zero-based regime.

| ID | Gap | Fault | Intact | Clock | Shape | Trust | Misses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.1456194 | 0.1482083 | 1.4323298 | 0.320836 | 0.2001372 | 0.031441 | Pass |
| 1 | 0.1738646 | 0.1751742 | 1.148913 | 0.4462625 | 0.2066699 | 0.0333193 | Pass |
| 2 | 0.1709574 | 0.1719023 | 1.6940848 | 0.492345 | 0.2399522 | 0.0470546 | Intact, Trust |
| 3 | 0.1834016 | 0.1597617 | 1.4317617 | 0.4945497 | 0.2300863 | 0.026602 | Pass |
| 4 | 0.1543645 | 0.1547345 | 1.4444065 | 0.3388747 | 0.2003775 | 0.0312426 | Pass |
| 5 | 0.1741015 | 0.1782788 | 1.138636 | 0.578943 | 0.2166116 | 0.0434474 | Trust |
| 6 | 0.1631976 | 0.1694584 | 1.4326337 | 0.3568947 | 0.1937653 | 0.0351599 | Pass |
| 7 | 0.2126196 | 0.2119063 | 1.2153945 | 0.5575213 | 0.2507268 | 0.0321314 | Pass |
| 8 | 0.1632275 | 0.161719 | 1.8278484 | 0.3098526 | 0.1968131 | 0.031711 | Intact |
| 9 | 0.1805838 | 0.1914655 | 1.6349619 | 0.4934307 | 0.2125706 | 0.050165 | Intact, Trust |
| 10 | 0.2103514 | 0.2177991 | 1.7711838 | 0.5880334 | 0.2815339 | 0.051878 | Intact, Trust |
| 11 | 0.2339374 | 0.2365755 | 2.0183703 | 0.515725 | 0.2762793 | 0.0590843 | Intact, Trust |

## Contract review

The interface specifies units, sign and numeric ranges, channel-major token order, synchronous prefix, satellite row cutoff, fractional interpolation, endpoint replication, zero-filled losses, analysis and synthesis boundaries, independent windows, offline access, exact quality targets, eligible lag pairs and reduction order. All comparisons are inclusive and there is no choice of label at ties. The closed form for the frozen representation supplies no solution for recovering latent voltages, delays or contact faults.

Difficulty evidence is from mechanical controls. There was no live frontier-model trial or clinical validation. The metadata venue discrepancy is recorded in PROVENANCE.md. The CPU-only option was selected after local verification.
