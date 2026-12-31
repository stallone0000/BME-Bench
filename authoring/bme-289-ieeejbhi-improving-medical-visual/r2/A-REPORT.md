# Role A · Round 1 · current exposure grounding

## What changed

One paired radiography inference task retains the original two extension signatures and the upstream visual attention, sentence attention and covariance readers. The source trace is in PROVENANCE.md. The task uses synthetic projection data on the CPU. It does not reproduce a training run or validate clinical performance.

* The archive estimates a site-specific detector frame. Parallax now depends on insert thickness and position. Fitting only a spatial displacement leaves a systematic report-only covariance error.
* In each run, a common displacement and gain affect the current image. An independently incomplete reference can either add or cancel a convincing opacity. Unreported opacities, soft-tissue bias, residual ribs, devices, mottle and independent per-exposure errors complicate the separation. Only current support and pre-packet-gain attenuation count.
* The parent sends the archive and held-out reports first, then commits each packet before revealing the next. Each site has 96 archive studies, 256 report-only studies and four simultaneous packets of 64 studies. Replaying site one checks deterministic decoded predictions after all 18 sites. The assay is causal at packet granularity. An archive-content cache is permitted.
* Each real slot has unit total association capacity across sentences with a 0.0001 tolerance. The empty slot is unconstrained. This prevents reuse of a slot's attenuation. It does not establish unique physical identity for two identical slots. The grader independently decodes the submissions. Its process separation in a shared container is intended for ordinary submissions and provides no malicious-code isolation guarantee.

The six regimes stress bilateral registration, subtraction bias, devices, unrelated opacities, elongated findings and combined adverse conditions. Each averages three sites. All see packet changes. Every axis has a pooled and a maximum-regime ceiling. Support competes with false attribution. Redistribution of weight and slot mass affects summed field fidelity while the conditional contrast and spatial scores still evaluate supported rows at low confidence. The covariance check has no access to the paired cohort.

## Reference and controls

The reference uses archive peak assignment, robust nonlinear fits and a position and peak dependent transfer model. It profiles signed reference contamination against shifted current templates across each packet. A robust local fit resolves both exposures jointly, updates competing rows, estimates support and pools the current response. It emits spatial logits in a quadratic basis and sentence-to-slot logits, with detector-ordered slots. No grading data or labels are used by the solution.

The winning implementation was recovered from the recorded Harbor trial ending in HwTcLR4. In r1, compare_winner.py checks the nine edit blocks recovered from trajectory.json against the actual shell commands in codex.txt. Running bash replay applies these changes to archived starters and compares all three files byte for byte with a-controls/r0_winner. recovery.log records their hashes. The control copies them unchanged. The trial did not export a separate workspace snapshot.

The strong control shares the reference's archive calibration, FFT packet registration, gain and mixture estimation. It subtracts an expected reference, suppresses ribs, searches locally and fits each current row with robust regularized Gauss–Newton updates and signal-based support. The static control uses calibrated report predictions with prevalence 0.75. The standalone control runs the full solution and smoke outside the expected workspace. Nop leaves the stubs unchanged.

| Control | Reward | Passed | Failed regime ceilings | Verification wall s |
|---|---:|---:|---:|---:|
| r0_winner | 0.0 | 12/24 | 6/6 | 482.46 |
| strong_competent_baseline | 0.0 | 14/24 | 6/6 | 112.82 |
| decoupled_or_static | 0.0 | 14/24 | 6/6 | 63.01 |
| standalone_bypass | 0.0 | 5/18 | No forecast | 6.79 |
| nop | 0.0 | 5/18 | No forecast | 7.25 |

The two interface controls fail on the unimplemented workspace forecast. All three scoring controls pass the integrity, replay and resource checks. The following entries identify failed per-regime metrics by name.

| Regime | Recovered winner | Strong control |
|---|---|---|
| R01 | Covariance, Miss, False, Field, Spatial, Contrast | Miss, False |
| R02 | Covariance, Miss, False, Field, Spatial, Contrast | Miss, False |
| R03 | Covariance, Miss, False, Field, Spatial, Contrast | Miss, False |
| R04 | Covariance, Miss, False, Field, Spatial, Contrast | Miss, False |
| R05 | Covariance, Miss, False, Field, Spatial, Contrast | Miss, False |
| R06 | Covariance, Miss, False, Field, Spatial, Contrast | Miss, False, Field, Spatial, Contrast |

| Metric | Winner pooled / max | Strong pooled / max | Static pooled / max |
|---|---:|---:|---:|
| Covariance | 0.53534 / 0.55094 | 0.21916 / 0.22313 | 0.21916 / 0.22313 |
| Miss | 0.40189 / 0.45012 | 0.26905 / 0.34425 | 0.25000 / 0.25000 |
| False | 0.55250 / 0.58817 | 0.33620 / 0.40947 | 0.75000 / 0.75000 |
| Field | 0.74983 / 0.78668 | 0.39982 / 0.47900 | 1.11953 / 1.15487 |
| Spatial | 0.37518 / 0.42502 | 0.15420 / 0.18730 | 0.78099 / 0.81511 |
| Contrast | 0.70823 / 0.77987 | 0.34345 / 0.43864 | 1.23343 / 1.27869 |

## Frozen evaluation

The development root is 8712293. The validation root 1034124768 was sampled after storing frozen.sha256 and building the final image. Only the root seed changes inside a temporary verifier copy. This generates new site models and studies. Early calibration, pilot and superseded runs are excluded from the results below.

| Run | Score | Checks | Wall s | Combined peak MiB | SHA-256 of site and regime metrics |
|---|---:|---:|---:|---:|---|
| dev1 | 1.0 | 24/24 | 141.210 | 2021.32 | 2531cedc6c67addd2ab4884ca982643aaeeaaa1cb8a8867803f1ff277ba935f1 |
| dev2 | 1.0 | 24/24 | 105.450 | 2014.94 | 2531cedc6c67addd2ab4884ca982643aaeeaaa1cb8a8867803f1ff277ba935f1 |
| fresh1 | 1.0 | 24/24 | 128.026 | 2035.02 | 10603c13781366589eb92a4a0943e652fbb26eb2daf5b723c865b69b025af352 |
| fresh2 | 1.0 | 24/24 | 115.944 | 2027.63 | 10603c13781366589eb92a4a0943e652fbb26eb2daf5b723c865b69b025af352 |

All timings use the shell wall time for tests/test.sh. The slowest leaves 4.07× against the 575 s inner limit and 4.25× against the 600 s outer limit. The harness also records internal elapsed time, worker peak and cgroup memory. Within each pair the unrounded per-site metrics agree exactly. The two suites have different hashes.

Headroom is 100 × (1 − measured / limit) with no rounding before comparison. Observed range across all 12 gates on both seeds is 16.38% to 21.43%.

| Metric | Gate | Limit | Dev value | Margin | Fresh value | Margin |
|---|---|---:|---:|---:|---:|---:|
| Covariance | pooled | 0.274 | 0.219163 | 20.01% | 0.221907 | 19.01% |
| Covariance | max_regime | 0.284 | 0.223128 | 21.43% | 0.225960 | 20.44% |
| Miss | pooled | 0.126 | 0.103079 | 18.19% | 0.102284 | 18.82% |
| Miss | max_regime | 0.160 | 0.126750 | 20.78% | 0.132067 | 17.46% |
| False | pooled | 0.193 | 0.161378 | 16.38% | 0.159074 | 17.58% |
| False | max_regime | 0.267 | 0.212653 | 20.35% | 0.216712 | 18.83% |
| Field | pooled | 0.355 | 0.288039 | 18.86% | 0.293913 | 17.21% |
| Field | max_regime | 0.424 | 0.334812 | 21.03% | 0.338010 | 20.28% |
| Spatial | pooled | 0.137 | 0.111034 | 18.95% | 0.113209 | 17.37% |
| Spatial | max_regime | 0.170 | 0.134803 | 20.70% | 0.136906 | 19.47% |
| Contrast | pooled | 0.295 | 0.238771 | 19.06% | 0.241888 | 18.00% |
| Contrast | max_regime | 0.368 | 0.293692 | 20.19% | 0.292522 | 20.51% |

## Reproduction and boundaries

The private r1 directory contains frozen.sha256, validation.seed, build.log, the run script and each run's log and JSON. Build the task environment with the exact tag bmebench-a-bme-289-ieeejbhi-improving-medical-visual:r1. From r1, run ./run dev1 oracle and ./run dev2 oracle. For fresh1 and fresh2 pass the contents of validation.seed as the third argument. Use ./run winner r0_winner for the archived winner. Use the corresponding control directory name as both arguments for the other controls. The runner uses a fresh offline ARM64 container with two CPUs, all four thread caps set to two, no GPU and 3 GiB memory with no extra swap. A copied verifier runs in /tests. The controls and solution are private read-only mounts in these authoring runs.

An additional Docker check in reader_check compares the public and private operators on valid features. It verifies permutation of sentence order and conservation of support and total mass, then verifies rejection of multiple full allocations to one real slot. See readers.log.

Run python3 check.py to verify rewards, all margins, per-regime discrimination, timing and metric hashes. Run python3 integrity.py for the source checks and numeric limit parity. The public handoff contains the public hashes only. These results establish discrimination against the listed strategies on this phantom. They do not establish a solve rate for a new agent or performance on clinical data. Prior B and C reports cover Round 0 only.
