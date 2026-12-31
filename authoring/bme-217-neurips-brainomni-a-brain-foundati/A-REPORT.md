# Round 1 · Mixed EEG and MEG telemetry

## Scope

The two regions remain BackWardSolution.recover and RVQ.pack. The 64-channel, 16-source phantom uses 512 samples at 256 Hz. The public API adds a playback start and four pairs of missing leads. The old methods can ignore these keys and emit legal packets. The archive under easy-pool remains intact. The public starter retains the exact upstream-derived spatial, device, codec, loss and runner modules from the archive. The worker is CPU only, runs as nobody and receives one recording at a time. Only the two edits are assembled into a clean directory. Development and holdout share the same frozen receiver.

The task uses the local source and license mapped in PROVENANCE.md. ForwardSolution builds the signed nominal field through two attention heads. BackWardSolution hosts the inverse. Its random projection weights have no use as pretrained parameters. The encoder and independent receiver use EuclideanCodebook and RVQ. The grader invokes get_time_loss and the magnitude result from get_frequency_domain_loss on decoded fields. The engineering scenario is synthetic and makes no clinical performance claim.

## What changed

* A range change silently redraws both sensitivity to the delayed field and pickup of a broadband drifting reference. The changes occur two or three times at unlabelled block boundaries shared by all types. Both paths have independent channel deviations, centered over the connected leads of each type. Some sensors deliver few samples during an interval. A large measurement residual can come from either path, an intermittent fault or a source estimation error. The switch schedule, path parameters, reference waveforms and fault indicators never enter the worker inputs.
* The field path uses the original lead geometry and memory, including across erasures and switches. Recovery in nominal coordinates must retain source fidelity and generalize to the absent rows. The packet receiver scores the entire field, its periodic Hamming spectrum and four normalized same-type differential traces during a 128-sample request. Those eight sensors are all absent. This last score replaces the previous first-difference error. Concentrating bytes there leaves fewer refinements for the remaining array and spectrum.
* The recording-wide budget counts every transmitted optional stage. The hard prefix rule, 3072 MiB worker ceiling, 30-second response limit, two-core CPU configuration, global 600-second verification timeout and cross-worker repeat probe are retained. Both methods see the full recording. There is no streaming claim. The public smoke test contains a zero input and prints only shapes.
* The independent grader checks the edit AST, untouched modules, reassembly, output dtypes and shapes, finiteness and peak current, prefix and rate, input mutation, stdout, repeatability, memory and three boundary cases. Probe outputs receive the same validation as scored calls. All five pooled and forty regime checks must pass. The eight groups cover mixed acquisition, severe delay, broadband reference, frequent faults, burst loss, low capacity, sparse rhythms and heterogeneous combined stress. Each has ten independently generated recordings.

## Implementation and controls

The oracle uses robust high-frequency common signals to estimate relative pickup and infer shared change points. It then jointly updates whitened cosine currents and both sets of interval coefficients, eliminating the sample-wise reference for each type and re-estimating contact variance. The solve uses a masked delay operator and its adjoint with the initial sample clamped. The encoder alternates global packet-depth allocation with spatial lattice search, using separate field objectives inside and outside the request. A magnitude projection updates the waveform objective between sweeps. These are approximate inference and coding procedures. Neither procedure uses private seeds, regime identities or truth.

The archived trace, edit reconstruction and hashes are documented in a-controls/r0_winner/README.md. The pilot in r1/first.json passed an archived recording. The release replay installed those same methods. The old solver's stationary reference projection and lack of event-specific allocation are tested through ordinary numerical scoring.

The strong baseline detects the same switches and uses seven alternating inverse and regularized bivariate calibration fits. Its encoder uses the bipolar and whole-array Gram matrices, ten cyclic coordinate sweeps, phase updates and four global prefix reallocations. The additional prefix_optimization baseline runs twelve alternating calibration passes and solves the exact global byte allocation for order-preserving Euclidean prefixes under a separable field, differential and Hamming-windowed energy model. The static control uses the archived Round 0 reference solution. The event-agnostic control pairs the new inverse with the old reference encoder. The standalone control implements the new solution in a helper file and calls it from the edit regions. It works in the public smoke environment but the helper is absent from the assembled worker. The nop leaves the starter unchanged.

## Reproduction and limitations

Run r1/reproduce.sh to build and repeat the release checks sequentially, or r1/verify.sh with a control directory name or oracle, a result label and optionally a test directory. Build the task environment with the specified Round 1 tag first. The script uses automatic container removal, two CPUs, all four two-thread caps, a 4 GiB memory limit and no network. Logs and raw result JSON are under r1. Each final control also has a copy in its own directory. The independent r1/check.sh checks all five metrics, attention calibration, spectral support, byte order and invalid output rejection. The r1/integrity.py audit checks the public limits, frozen hashes, replay and seed-only validation diff. These are manual Docker results. The prior Harbor and Role B reports refer to Round 0.

The calibration runs used base seeds 940117 and 1060117. A 16-recording-per-regime pilot took 109.0 s on development and 178.3 s on a second draw under contention. Its two alternating controls each failed three regimes. I stopped its in-progress winner replay when moving to ten recordings per regime for runtime margin. The release retains all eight groups and the same continuous limits. The release uses base 940117, plus 100 per regime and the zero-based recording index. The probe uses the base seed and edge seeds start 2000 above it. The datasets are generated at run time.

The first 80-recording oracle passed on development and holdout 18990234. One repeat took 163.7 s under shared-host contention. To restore runtime margin I capped conjugate gradient work at 202 total iterations across seven calibration updates, retained 20 lattice paths and used three rate sweeps. No limits, observations or objective weights changed. The final solver and grader digests are in r1/freeze.sha256. Validation uses an independent draw with base 67050089 after these changes. Only the three seed expressions differ in r1/unseen.

I stopped the first full winner replay under sustained host load after its projected runtime exceeded the verifier budget. No stopped run counts as evidence. The separate first-regime diagnostic r1/witness.json completed all ten recordings with legal outputs. Source RMS was 0.391230 and differential MAE was 0.268261. The release grader has a general numerical early exit after any complete regime. It substitutes zero for every unmeasured regime in the pooled arithmetic mean. If the resulting lower bound already exceeds a ceiling, even perfect remaining outputs would fail. This rule is in the public contract. It does not change successful runs. The release control scores below use this grader.

The complete runs before adding the early exit are under r1/prebound. With the same ten recordings per regime the seven-step strong control failed five groups, the additional twelve-step prefix control failed all eight and the static control failed all eight. The event-agnostic and standalone controls use the original, higher-compute inverse. Both versions of the inverse implement the same calibration model.

For the independent threshold check, r1/report.py recomputes each reported pooled lower bound from the completed regime values. It compares every completed strong and static regime value with the original full evaluation and verifies that the winner’s first regime matches the separate diagnostic run. It checks the development and validation pairs for exact agreement before writing the release report. The supplemental prefix control and full control runs are preserved under r1/prebound. Round 0 controls are preserved separately under a-controls-r0.

## Release results

The controls used the development grader. Columns after time are pooled errors in contract order. A ≥ sign marks a pooled lower bound after early rejection. Failed regimes count only completed groups. Checks include only executed comparisons.

| Candidate | Reward | Checks | Failed regimes | Seconds | Sources | Missing | Field | Spectrum | Differential |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final_dev | 1.0 | 57/57 | 0 | 121.53 | 0.053947 | 0.045494 | 0.148113 | 0.086425 | 0.047959 |
| final_dev_repeat | 1.0 | 57/57 | 0 | 115.03 | 0.053947 | 0.045494 | 0.148113 | 0.086425 | 0.047959 |
| final_fresh | 1.0 | 57/57 | 0 | 127.00 | 0.053714 | 0.045592 | 0.147784 | 0.084801 | 0.048438 |
| final_fresh_repeat | 1.0 | 57/57 | 0 | 103.75 | 0.053714 | 0.045592 | 0.147784 | 0.084801 | 0.048438 |
| r0_winner | 0.0 | 6/17 | 2 | 315.64 | ≥0.098169 | ≥0.088601 | ≥0.066250 | ≥0.026343 | ≥0.067019 |
| strong_competent_baseline | 0.0 | 31/41 | 4 | 111.52 | ≥0.071938 | ≥0.060227 | ≥0.139447 | ≥0.080455 | ≥0.058691 |
| decoupled_or_static | 0.0 | 6/17 | 2 | 36.16 | ≥0.090575 | ≥0.080914 | ≥0.061956 | ≥0.027091 | ≥0.064901 |
| standalone_bypass | 0.0 | 3/4 | 0 | 3.28 | — | — | — | — | — |
| nop | 0.0 | 4/13 | 1 | 10.22 | ≥0.124673 | ≥0.137734 | ≥0.289163 | ≥0.052714 | ≥0.269471 |
| event_agnostic | 0.0 | 20/25 | 4 | 100.09 | ≥0.027171 | ≥0.022993 | ≥0.070212 | ≥0.039524 | ≥0.069491 |

* r0_winner missed R01, R02.
* strong_competent_baseline missed R01, R03, R04, R05.
* decoupled_or_static missed R01, R02.
* nop missed R01.
* event_agnostic missed R01, R02, R03, R04.

## Headroom

Each percentage is 100 × (1 − error / ceiling) before rounding. The local column takes the largest regime mean separately for each error. The smaller margin is binding. Both individual percentages are shown. Both complete run pairs agree exactly on all 45 scores.

| Suite | Axis | Pooled | Ceiling | Margin | Worst | Error | Ceiling | Margin |
|---|---|---:|---:|---:|---|---:|---:|---:|
| final_dev | rms_z | 0.0539466 | 0.068 | 20.67% | R08 | 0.0714711 | 0.088 | 18.78% |
| final_dev | rms_h | 0.0454936 | 0.0575 | 20.88% | R08 | 0.0600678 | 0.074 | 18.83% |
| final_dev | mae_p | 0.1481132 | 0.183 | 19.06% | R06 | 0.1539300 | 0.19 | 18.98% |
| final_dev | mae_f | 0.0864254 | 0.106 | 18.47% | R07 | 0.0923681 | 0.113 | 18.26% |
| final_dev | mae_event | 0.0479587 | 0.06 | 20.07% | R03 | 0.0535523 | 0.068 | 21.25% |
| final_fresh | rms_z | 0.0537137 | 0.068 | 21.01% | R02 | 0.0661939 | 0.088 | 24.78% |
| final_fresh | rms_h | 0.0455925 | 0.0575 | 20.71% | R02 | 0.0580005 | 0.074 | 21.62% |
| final_fresh | mae_p | 0.1477836 | 0.183 | 19.24% | R07 | 0.1530798 | 0.19 | 19.43% |
| final_fresh | mae_f | 0.0848014 | 0.106 | 20.00% | R07 | 0.0890531 | 0.113 | 21.19% |
| final_fresh | mae_event | 0.0484382 | 0.06 | 19.27% | R03 | 0.0528804 | 0.068 | 22.23% |

The slowest oracle verification leaves 4.72× runtime headroom. Peak worker RSS was 575.70 MiB across all four oracle runs.

For the independent validation draw the source RMS regime cap has 24.78% headroom. Its tighter pooled cap has 21.01%. This is the only one of the twenty entries outside 15–24%. I retained the locked thresholds. No entry exceeds 28%.

The first-regime witness and the final winner run agree on the five first-regime errors. Even perfect results in the remaining regimes could not bring the replay under the pooled source, missing-field and differential limits. The event-agnostic control passed the other four local axes in all four completed regimes. Its differential errors alone exceeded the pooled budget.

### Additional independent stress draw

Base 60160039 was drawn after the main validation run with unchanged grader and solution. Its raw results are in r1/robustness.json.

Reward 1.0 in 110.66 s.

| Error | Pooled | Pooled margin | Worst | Worst margin |
|---|---:|---:|---:|---:|
| rms_z | 0.0540536 | 20.51% | R08 0.0651675 | 25.95% |
| rms_h | 0.0460480 | 19.92% | R03 0.0551746 | 25.44% |
| mae_p | 0.1479155 | 19.17% | R07 0.1514195 | 20.31% |
| mae_f | 0.0862865 | 18.60% | R07 0.0908224 | 19.63% |
| mae_event | 0.0481466 | 19.76% | R03 0.0515680 | 24.16% |

Across all three seed sets the binding margins range from 18.26% to 21.01%. The largest nonbinding margin was 25.95% on the extra draw. The timing ratios are measurements on a shared machine and vary with contention.
