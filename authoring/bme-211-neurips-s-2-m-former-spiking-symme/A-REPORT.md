# Round 2 Role A verification

## Task and scientific scope

The task is one offline within-record inverse problem on synthetic wearable auditory EEG. I read the complete Round 1 B report before editing. The B and C reports still describe that round. Round 2 uses an adaptation of the prior independent verifier for development. Role B should verify independently from the anonymous handoff and public files.

The upstream checkout resolves to `cd851f1a0bcc44b797777e57798c00a2cb3f3400`. The original channel-wise charging rule, reset, local and shared pooling, gate and two passes of the dual temporal and frequency block are on the scoring path. See `PROVENANCE.md` for the mapping to the paper, the forward bodies in `model_zoo/S2MFormer.py`, the reduced-width instrument and the redistribution caveat. The frozen circuit, driver, smoke fixture and base image specification are byte-identical to the Round 1 archive. Each scored record passes the true and eight submitted histories through an evaluator-owned circuit. The acquisition physics, monitoring objective and uncertainty experiment are benchmark extensions. They establish no clinical efficacy or safety.

## What changed

* Two unlogged reference paths per bank have different electrode imbalance vectors. Each path switches at packet boundaries with population-dependent persistence. Motion has memory across switches and the bank clock can skip or repeat source samples.
* The very same contact state changes the lead, the noise floor and the conversion of reference motion into a differential voltage. Each electrode has an unknown sensitivity shared across the two reference paths. A reference switch can mimic simultaneous contact failures, while a true bridge changes both the neural response and the local loading. The two clocks, hidden range jitter and variable motion power remain active.
* Each bank can lose a 16-row fragment of four neighboring channels, in addition to independent sample loss. Contacts continue evolving through these gaps. F charges false alarms and M charges both all misses and the first six rows of each observed fault onset. Raising the intact probability exchanges warning cost for miss cost. C tests sample fidelity, E tests band power through a logarithm, S scores event probabilities across discontinuous resets, and U tests pooled nonlinear fusion. A single centered ensemble drives all three taps. Dispersion that improves spike probabilities can bias spectral power.
* The systems constraint is bounded computation. The two-CPU receiver has 1536 MiB peak RSS, 90 s for the probe batch and 480 s for the scored batch. Linux wait4 measures the receiver process. Total verification has 600 s. Full-record access is intentional, so onset localization is retrospective. No streaming claim is made. The harness relies on the in-process and isolation rules of the contract.
* The harness compares the driver and frozen prefix, checks the fresh-block repeat for an admissible whole-path permutation and scores all 42 unrounded comparisons. Each pooled ceiling is strictly lower than the average of the six corresponding regime caps. Failing any single gate gives zero. No latent estimate, training method or algorithm is separately required.

## Winner recovery and reference method

The original Harbor artifacts did not export workspace source. `r2/replay.py` reconstructs file writes from the successful commands in the trial's `agent/codex.txt`. The two resulting Python files are preserved in `a-controls/r1_winner/`. The archived test suite awarded 52/52 and reward 1.0. `r2/replay_check.py` verifies bit-for-bit equality of all 42 reported float values against the original Harbor result. `r2/reconstruction.log` records hashes. The same two files run unchanged on Round 2. The winner fits packet gain alternatives, electrode pickup, clock offsets and contacts, then draws from a banded source model. Its single fixed pickup vector cannot account for either the switching return or the state-dependent loading.

The reference uses only the public arrays. It initializes two candidate return patterns per bank from packet common-mode regressions. It profiles the reference amplitude when accumulating spatial information and compares joint range choices and relative clock hypotheses on shared packet interiors. Iterations combine Markov contact smoothing, packet reassignment, a shared-slope two-intercept loading regression, and banded source smoothing. Missing samples provide no measurement evidence, including when estimating the noise scale. Four fixed-seed pairs of opposite perturbations from the information factor give the eight histories. These are approximate conditional draws. Their score measures predictive fidelity through the circuit.

## Calibration and reproducibility

Each panel has ten independent 1536-row recordings in each of six populations. The development base is 2538000. The second calibration base is 8561000. I used both to estimate the loss scale and allowed for variation between panels. An initial post-freeze run at base 703400924 passed 52/52 but returned 14.55% on broadband M and 28.60% on slow-motion E. It became additional calibration data. I revised the regime limits and froze the task again. The earlier panel is excluded from fresh validation. Its completed verifier outputs are in `r2/pilot/`. A private runner edit during that pilot caused a shell error after output capture. All final controls use a stable runner. Raw calibration logs are excluded from the release evidence.

`r2/frozen.sha256` pins the complete task at validation time. The fresh seed is generated after hashing using an independent system random draw. The runner changes the recording base and probe seeds in a temporary test copy. It retains all acquisition settings, scores and limits. `r2/physical_check.log` checks standardized acquisition residuals in each population, the onset mask against an episode scan, and zero tap losses for replicated truth. The public smoke checks only shapes and finite histories. No hidden data, regime labels or scripts are built into the public workspace.

The margin is 100 × (1 − loss / ceiling). Binding values are the pooled and smallest per-regime margins for each axis. Reported margins are empirical for the specified batches. Unseen finite batches can vary. This includes the slow-motion calibration panel at 8561000 whose E and U margins under the revised limits are 13.75% and 14.31%. The limits are fixed across submissions.

### Development with base 2538000

Headroom in percent

| Population | F | M | C | E | S | U |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 17.665 | 19.582 | 18.629 | 18.690 | 18.827 | 18.994 |
| slow reference motion | 21.367 | 21.553 | 20.667 | 19.661 | 20.344 | 19.769 |
| low gain | 18.355 | 22.517 | 19.896 | 19.460 | 19.419 | 20.077 |
| asymmetric bridges | 18.667 | 22.114 | 18.953 | 18.888 | 19.958 | 18.729 |
| blink and mains surge | 15.407 | 19.611 | 19.712 | 18.865 | 19.550 | 19.598 |
| intermittent link | 18.119 | 18.110 | 21.024 | 20.554 | 21.223 | 20.428 |
| broadband pickup | 19.054 | 22.492 | 18.358 | 17.712 | 19.033 | 17.655 |

### Fresh validation with base 806191488

Headroom in percent

| Population | F | M | C | E | S | U |
|---|---:|---:|---:|---:|---:|---:|
| pooled | 17.975 | 17.586 | 19.538 | 20.143 | 19.084 | 20.645 |
| slow reference motion | 17.840 | 18.427 | 21.111 | 21.445 | 19.540 | 21.872 |
| low gain | 17.727 | 17.689 | 22.507 | 22.844 | 21.954 | 24.634 |
| asymmetric bridges | 17.202 | 15.990 | 20.368 | 20.021 | 20.763 | 21.039 |
| blink and mains surge | 17.086 | 18.925 | 18.719 | 15.999 | 19.324 | 15.466 |
| intermittent link | 21.623 | 18.980 | 22.166 | 24.153 | 20.596 | 23.237 |
| broadband pickup | 21.650 | 24.037 | 19.133 | 18.971 | 19.008 | 19.562 |

Each repeat reproduced all 42 unrounded losses exactly. Across development and fresh validation the binding range is 15.407% to 20.645%. All margins lie between 15.407% and 24.634%.

## Docker results

The image was built from the public environment for ARM64. Each disposable container used two CPUs, four 2-thread environment caps, no network and a 4 GiB memory limit. Every candidate went through the same grader. The runner timed the complete verification including workload generation and instrument evaluation.

| Candidate | Reward | Passed of 52 | Failed regimes | Wall s | Probes s | Batch s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 1.0 | 52 | 0 | 73.50 | 4.37 | 51.17 | 726.34 |
| `repeat` | 1.0 | 52 | 0 | 89.08 | 3.73 | 54.95 | 723.68 |
| `fresh` | 1.0 | 52 | 0 | 72.03 | 4.22 | 50.40 | 727.16 |
| `fresh_repeat` | 1.0 | 52 | 0 | 107.28 | 3.63 | 63.59 | 724.94 |
| `r1_winner` | 0.0 | 17 | 6 | 394.65 | 16.16 | 338.01 | 953.56 |
| `strong_competent_baseline` | 0.0 | 19 | 6 | 107.96 | 6.99 | 61.47 | 725.45 |
| `decoupled_or_static` | 0.0 | 10 | 6 | 26.72 | 1.51 | 2.11 | 638.83 |
| `standalone_bypass` | 0.0 | 51 | 0 | 107.28 | 3.85 | 67.68 | 639.45 |
| `nop` | 0.0 | 2 | 6 | 9.26 | 1.66 | 2.01 | 638.57 |
| `point` | 0.0 | 38 | 6 | 103.19 | 5.04 | 65.17 | 726.39 |
| `fixed_route` | 0.0 | 10 | 6 | 83.88 | 5.63 | 44.12 | 718.43 |
| `common_sensitivity` | 0.0 | 50 | 1 | 93.89 | 3.07 | 62.92 | 723.01 |

Worst reference runtime factors were 5.59× overall, 7.55× for the scored process and 20.61× for probes.

### Pooled losses

| Population | F | M | C | E | S | U |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.027912 | 0.062324 | 0.100168 | 0.023743 | 0.035797 | 0.062780 |
| fresh | 0.027807 | 0.063871 | 0.099048 | 0.023318 | 0.035684 | 0.061500 |
| r1 winner | 0.616381 | 0.065733 | 0.591665 | 0.250644 | 0.152550 | 1.341662 |
| strong competent baseline | 0.055904 | 0.067108 | 0.133406 | 0.034819 | 0.044747 | 0.098799 |
| decoupled or static | 0.280917 | 0.210083 | 1.572254 | 0.643026 | 0.363146 | 6.757054 |
| standalone bypass | 0.027912 | 0.062324 | 0.100168 | 0.023743 | 0.035797 | 0.062780 |
| point | 0.027912 | 0.062324 | 0.100168 | 0.026035 | 0.051224 | 0.080601 |
| fixed route | 0.363824 | 0.136610 | 0.256206 | 0.102489 | 0.078524 | 0.300780 |
| common sensitivity | 0.032027 | 0.066996 | 0.111427 | 0.027807 | 0.038704 | 0.074647 |
 
### Rejection evidence

* `r1_winner` completed the driver and passed every structural and resource check. All six populations rejected its estimates.
* `strong_competent_baseline` is a two-stage receiver. It fits two reference templates from packet regressions and clustering over the entire recording followed by one contact-weighted calibration pass. It holds those templates fixed during reconstruction while continuing to update packet assignments, channel sensitivities, offsets, gains, contact smoothing and cortical paths.
* `common_sensitivity` retains the two-path classifier and regression, joint gain and timing search, Markov inference, AR smoother and uncertainty propagation. It uses the prior mean sensitivity 0.9 for every electrode. It passed all pooled limits and failed only on slow motion. This extra near-pass control shows why both sets of ceilings matter. It does not meet the four-regime rejection criterion for the two-stage baseline.
* `fixed_route` learns per-channel sensitivity with one reference profile. `decoupled_or_static` solves a masked ridge inverse with an average lead, stationary contact probabilities and repeated estimates.
* `point` keeps the full reconstruction and repeats it eight times. This isolates nonlinear prediction under uncertainty.
* `standalone_bypass` uses the full reference estimator in a standalone batch converter. It produces identical metrics and loses only on the frozen driver requirement. `nop` leaves the supplied stubs unchanged and produces no valid recordings.

| Control | Failed limits by population in contract order | Failed pooled limits |
|---|---|---|
| `r1_winner` | FCESU, FCESU, FCESU, FCESU, FCESU, FCESU | FCESU |
| `strong_competent_baseline` | FCESU, FCESU, FCEU, FCESU, FCESU, FCEU | FCESU |
| `decoupled_or_static` | FMCESU, FMCESU, FMCESU, FMCESU, FMCESU, FMCESU | FMCESU |
| `standalone_bypass` | none, none, none, none, none, none | none |
| `nop` | FMCESU, FMCESU, FMCESU, FMCESU, FMCESU, FMCESU | FMCESU |
| `point` | SU, SU, SU, SU, SU, SU | SU |
| `fixed_route` | FMCESU, FMCESU, FMCESU, FMCESU, FMCESU, FMCESU | FMCESU |
| `common_sensitivity` | EU, none, none, none, none, none | none |

The no-op's unavailable limits count as failed. Full precision results are in `r2/final/*.json`. Run `python3 r2/check.py` from the private authoring folder to recompute the assertions and `r2/evidence.json`. The private runner supports `./run build`, `./run r1_winner old`, `./run oracle`, `./run oracle "$(cat r2/validation_seed)"` and `./run CONTROL_NAME`. Run `r2/audit` for the independent acquisition checks. Preserve the freeze and validation seed when replaying.
 
The Round 2 image was removed after verification. The filtered container list was empty. See `r2/cleanup.log`.
