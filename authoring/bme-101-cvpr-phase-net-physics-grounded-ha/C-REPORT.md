# Role C independent audit

**ready_for_luna · 96/100 · zero blocking or corrective defects**

Task `bme-101-cvpr-phase-net-physics-grounded-ha` received 20/20 for grounding, 20/20 for anonymity, 19/20 for engineering, 19/20 for fairness and 18/20 for validation. The small reservations concern sampled memory accounting, dependence on a fixed synthetic suite and the limited scope of the standalone control.

## 1. Paper and implementation

- The seed gives publication year 2026. The [paper record](https://arxiv.org/abs/2509.24850) matches the title, authors and March 2026 revision. All three private symlinks resolve. The 15-page PDF 1.7 parsed successfully and its extracted text matched the 59,101-character paper.txt byte for byte. Poppler emitted a font warning without affecting extraction.
- The paper itself links the [official repository](https://github.com/Alex036225/PhaseNet). Its README identifies the CVPR 2026 release. The clean checkout has that origin and the exact seed HEAD `b0a5bfe414dfcf5315afc95d47cec1f1f1fd6d1b`.
- I checked PROVENANCE.md against §3.1 and §3.3, especially equations 12–16, and neural_methods/model/PhaseNet/PhaseNet.py lines 207–228, 275–292 and 574–598. The supplied logits replace the learned convolution. Spatial softmax, weighted reduction, first differences and gated temporal residuals execute in the trusted readout. It uses fixed coefficients and left padding. The crosswalk explicitly excludes the release's divergent permutation path.
- The public and trusted core.py copies are identical. The parent checks that identity and uses its own copy for every recording. Actual readout weights determine the regional error and only readout features reach the tracker.

## 2. Anonymity and packaging

All eight public handoff hashes and five frozen verifier hashes matched. Inspection and case-insensitive scans found no paper title, author, venue, identifier or repository link in the public files, and no listed local identity, host, group, shared path or mirror anywhere in task contents. No root README exists. The assigned directory name is outside the copied workspace. Metadata uses BME-Bench and omits verifier.environment.

## 3. Biomedical computation and operating limits

The camera simulates calibrated RGB absorption, structured motion and lighting, heteroscedastic sensor noise, cardiac harmonics, driven tissue displacement and complete outages. The two streaming estimators must recover a signed waveform and a time-varying rate with limited delay. The oracle performs online optical calibration, capped spatial weighting, causal readout inversion and harmonic state estimation. No test reads, answer tables or external data appear in the solution. The shell installs the modules and runs the smoke check.

Docker inspection confirmed arm64 and the default root user on bmebench-base-neuro-signal:arm64. This implementation uses two CPUs and zero GPUs, so no GPU compose file is needed. The manifest allocates 4096 MB to the environment. The contract and verifier impose a separate 3 GiB working limit. The 100 ms watchdog samples process memory and may miss short peaks. Role B's network-disabled, 3 GiB, no-extra-swap Docker replay reproduced all 65 unrounded oracle values. The seeded camera, fixed readout and single-threaded libraries require no downloads. There is no timing-based score.

## 4. Fairness and ground truth

The instruction and contract specify module lifetime, input order, shapes, units, validity, coordinates, measurement equations, target dynamics, output bounds, scoring and budgets. The forward equations leave estimation and tracking to the solver. The smoke example provides no scoring targets. The coupled causal estimation problem has no public exact-output or optimality certificate.

1. **Alignment and slope.** The verifier subtracts targets 119–833 from outputs 125–839. Differencing this vector includes the true error at 119 for the first scored slope. Pulse and rate use 714 targets per recording and never cross a recording boundary. The trailing 30-sample frequency mean ends at the target index.
2. **Visibility and regional error.** The 0.16 cap with 1e−10 tolerance applies after masked softmax. The scorer sums weight times squared interference at the target exposure before taking the visible-frame mean and root. Blackout error selects the complementary target mask even when output visibility differs.
3. **Tissue and pooling.** Substitution of velocity as the backward displacement difference gives the generator's denominator 30 + α and stiffness term on the previous displacement. The 150-sample warmup precedes camera index zero. Eligible samples concatenate before reduction. Rate alone uses absolute error without a root.

All 60 regime limits and five pooled limits matched the contract, verifier and receipts. The minimum recomputed margin across all 65 comparisons was **17.641%** on R07 slope, using 100 × (1 − value / ceiling). Performance claims apply to the fixed synthetic suite only.

## 5. Native receipts and controls

I inspected the unsuffixed -oracle and -nop jobs under synth/b-verify-jobs. Both locks specify Harbor 0.28.0. Both jobs completed one trial with zero errored trials. Both trial result.json files have null exception_info and valid rewards matching verifier/reward.txt. I did not rerun Harbor.

| Trial suffix | Reward | Passed | Numeric metrics | Sampled MiB |
|---|---:|---:|---:|---:|
| Oracle E5SMUiK | 1.0 | 66/66 | 65/65 | 1413.83 |
| Nop mcCf3cX | 0.0 | 0/66 | 0/65 | 1312.75 |

The oracle completed all 48 recordings across 12 regimes. Nop failed the interface with a verifier-side ValueError when the unfinished worker returned no answer. Its results enumerate all 65 comparisons as failed with null values. This is the expected early exit. Only the oracle demonstrates full native numerical execution.

I also checked b-controls/current sources and raw logs against B-REPORT.md. Standalone median/FFT earned 0.0 at the interface, so this control establishes rejection of the unsupported entry point only. The competent recursive optical estimator with spectral refinement and weighted three-harmonic regression completed the interface and all measurements. It passed regional limits but failed 52 comparisons across all 12 regimes and pooling, earning 0.0. The archived chirp modules matched the preserved sources byte for byte and failed all 65 numerical limits for 0.0. These completed runs establish discrimination independently of the interface failures.
