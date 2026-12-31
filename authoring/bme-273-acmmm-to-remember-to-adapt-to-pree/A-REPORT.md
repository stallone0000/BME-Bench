# Role A · Round 1 verification

## Scope and physical change

This is one streaming optical calibration task. It retains the two submission hooks, float32 teacher and student engine, paired 30 Hz exposures and independent spectrum scorer. The engine remains byte-identical to the archived distributed version. Its connection to the original implementation, departures from the video backbone and limitations on redistribution are recorded in PROVENANCE.md. The upstream commit is checked locally. These are engineering tests on simulated signals. They provide no evidence of patient performance.

A single preview contains two visually similar classes of patch errors. Independent preview transport errors disappear after calibration. Movement across a registered edge has a reproducible color direction and becomes sustained burst motion during acquisition. Two edges recur per setup and may have only two preview excursions. Other edges change with registration. Camera RGB noise now has unknown signed within-patch covariance. Physical transfer drift, silent global disturbances, in-band jamming, changing pulse rate and abrupt revisits coexist with these changes. There is no setup label, mask, rate label, measurement feedback or future preview. The 12 regimes each contribute 24 independent streams of 12 pairs. Generation is lazy by regime to keep the evaluator footprint small.

Rejecting every suspect patch would remove much of the perfused area. A large compensating gain raises detector noise and amplifies residual light and motion. Aggressive motion rejection can suppress pulse components in the same band. Forgetting an edge and retaining a stale edge produce different errors. The five measurements jointly bound these tradeoffs. The same measurement head faces the gain guard on every scored pair. The adjusted regime gain loss includes the stated two-standard-error noise term. All ten caps apply simultaneously.

## Reference design

The installation script inserts only the two editable bodies. The evidence builder flags regional discontinuities and iterates conditional prediction from other patches with a low-rank optical model and full regional noise blocks. Residual RGB directions enter a sign-invariant consensus estimate with robust refinement. A high-frequency covariance fingerprint selects a camera history. Weak consensus can match a remembered edge. Scene-wide scatter is pooled separately, with a drift-dependent contribution from the latest preview. A generalized spectral pilot locates the pulse ridge before estimating interference outside its harmonics. The final spatial optimization accounts for current edge directions and detector covariance. Estimated band energy sets gain and the proposal compensates carried student decay. The verifier then applies the full teacher and student update to the original preview.

No reference code reads the phantom, acquisition, test order, seeds or results. The public smoke input and both fixed engine files match the archive. The parent owns all latent measurements, executes the immutable engine and sends only the current preview and incoming residual copies over the worker protocol. The isolation check replays A after B and resets. Process separation controls data flow under the contract. It is not an operating-system security boundary against malicious code.

## Identity of the previous winner

The archived trial retained edit commands, console excerpts and full verifier metrics. It did not contain a final workspace snapshot. The private round1/recover.py replays the recorded text edits on the archived starter, including the transient experiment that was reverted, and checks the printed final source excerpts. The two recovered bodies are installed by a-controls/r0_winner/solve.sh. The same control runs on both suites. The archived replay must reproduce every recorded regime value and all pooled values exactly. The replay used the same public engine and starter as the trial. For Round 1 the effective change is the signal family and its acceptance budgets. There is no rejection based on solver identity or source patterns.

## Control interpretation

The strong control uses iterative noise-aware repair, sign-invariant consensus and four robust line-fit iterations. It shares the camera bank, drift-aware spectral beam, gain correction and student compensation. It re-estimates local directions from each current preview. This is a reasonable model for moving edges but loses sparsely observed stable ones. The stateless control minimizes loaded per-clip covariance for a nominal pulse signature. The standalone control implements chrominance waveform and rate extraction, also exporting its spatial coefficients through the hooks so the actual projection gets scored. The no-op leaves the starter untouched. Only the no-op is expected to fail at the interface.

## Reproduction

From the private authoring directory, gate builds the requested ARM64 tag, checks the manifest, replays the winner against the archive, runs four reference jobs and five controls and removes that tag. The run wrapper disables networking, uses a 3 GiB cgroup, two CPUs and the required four thread environment settings. The private archive replay is available via ./run r0_winner archive with the image built. Results and logs live in round1/. The sealed validation copy differs in exactly the two random seed defaults. Development diagnostics that omit the residual engine are excluded from acceptance. Earlier B and C records refer to the archived task. The current handoff is for independent B review.

### Independent plant checks

The private round1/physics.py diagnostic checked 288 additional pairs with a different seed. It verified zero temporal means, pulse and reference normalization, active patch counts and support, local measurement rank and calibration event magnitudes. It also checked 420 positive definite RGB covariance blocks with preserved marginal scales, 84 initial boundary observations and 492 sparse returns. No solver outcomes from this diagnostic contribute to the gate.

## Discrimination result

The previous winner reproduced every archived regime and pooled value at reward 1.0. On the release the same implementation failed all 12 regimes with 298 guard violations. The upgraded control passed the pooled gain, light and noise checks and kept all 3,456 gains inside the guard. It failed the motion and spectrum limits in each of the 12 regimes. The dominant difference between that control and the reference is how they infer local motion directions when only a few jumps recur. Detector noise alone would favor the less constrained control.

## Measured gate

All four full reference runs scored 1.0 on 22 of 22 checks. Each run scored 3,456 pairs with zero gain violations. Both repetitions match exactly on every pooled and regime value within their seed set. Slowest verifier time was 91.229 s of 600 s (6.58× headroom). Peak summed RSS was 1229.91 MiB of 3,072 MiB. Runtime is measured by the verifier, excluding container startup, installation and smoke.

| Run | Reward | Passed | Seconds | Summed RSS MiB | Failed scored regimes |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 22/22 | 91.229 | 1229.74 | 0 |
| dev2 | 1.0 | 22/22 | 90.692 | 1229.91 | 0 |
| unseen1 | 1.0 | 22/22 | 88.608 | 1229.82 | 0 |
| unseen2 | 1.0 | 22/22 | 90.963 | 1229.91 | 0 |
| r0_winner | 0.0 | 6/22 | 181.342 | 1255.81 | 12 |
| strong_competent_baseline | 0.0 | 8/22 | 94.357 | 1229.34 | 12 |
| decoupled_or_static | 0.0 | 5/22 | 53.196 | 1200.20 | 12 |
| standalone_bypass | 0.0 | 5/22 | 50.798 | 1200.82 | 12 |
| nop | 0.0 | 4/22 | 16.978 | 1185.10 | hook exception |

### Continuous limits

Headroom is 100 × (1 − loss / ceiling). The regime columns report the largest of the 12 regime means for that loss, including the gain adjustment where applicable. Guards and resource limits are separate. Figures are displayed rounded. The gate uses unrounded values.

| Axis | Limit | Dev | Binding | Margin | Fresh | Binding | Margin |
|---|---:|---:|---|---:|---:|---|---:|
| pooled_gain | 0.0102 | 0.0083109 | all | 18.521% | 0.0081910 | all | 19.696% |
| pooled_light | 0.082 | 0.0666133 | all | 18.764% | 0.0644660 | all | 21.383% |
| pooled_motion | 0.077 | 0.0627732 | all | 18.476% | 0.0614945 | all | 20.137% |
| pooled_noise | 0.279 | 0.2250838 | all | 19.325% | 0.2255527 | all | 19.157% |
| pooled_spectrum | 0.0297 | 0.0241245 | all | 18.773% | 0.0237860 | all | 19.912% |
| worst_gain_adj | 0.058 | 0.0474310 | R07 | 18.222% | 0.0478295 | R07 | 17.535% |
| worst_light | 0.103 | 0.0854975 | R12 | 16.993% | 0.0836774 | R12 | 18.760% |
| worst_motion | 0.092 | 0.0749455 | R10 | 18.538% | 0.0725818 | R10 | 21.107% |
| worst_noise | 0.388 | 0.3135690 | R07 | 19.183% | 0.3178684 | R07 | 18.075% |
| worst_spectrum | 0.039 | 0.0318223 | R12 | 18.404% | 0.0319068 | R07 | 18.188% |

### Pooled control evidence

| Run | Gain | Light | Motion | Noise | Spectrum | Guard violations |
|---|---:|---:|---:|---:|---:|---:|
| archive replay | 0.0054780 | 0.0558544 | 0.0458278 | 0.2387774 | 0.0226842 | 0 |
| r0_winner | 0.5028361 | 0.9464962 | 1.2504764 | 0.2298765 | 0.7236754 | 298 |
| strong_competent_baseline | 0.0081377 | 0.0650148 | 0.3195608 | 0.2165578 | 0.1036021 | 0 |
| decoupled_or_static | 0.0697220 | 0.6558753 | 0.5577317 | 0.3191577 | 0.3000291 | 0 |
| standalone_bypass | 0.0475376 | 0.4767341 | 1.5720982 | 0.3670175 | 0.5558488 | 0 |

### Where the previous winner and upgraded control fail

G stands for adjusted gain, L for light, M for motion, N for detector noise, S for spectral distance and guard for a per-pair violation. Both controls completed all streams. The values next to the failure lists give motion loss in pulse RMS units.

| Regime | Winner failures | Winner motion | Strong failures | Strong motion |
|---|---|---:|---|---:|
| R01_persistent_local_jitter | G, L, M, S, guard | 1.188304 | M, S | 0.268423 |
| R02_dormant_light_return | G, L, M, S, guard | 1.171556 | M, S | 0.316747 |
| R03_dormant_motion_return | G, L, M, S, guard | 1.451968 | M, S | 0.355556 |
| R04_abrupt_aba_revisit | G, L, M, S, guard | 1.195182 | M, S | 0.321017 |
| R05_multi_abc_revisit | G, L, M, S, guard | 1.276456 | M, S | 0.305887 |
| R06_inband_harmonic_jamming | G, L, M, S, guard | 1.119027 | M, S | 0.266352 |
| R07_high_heteroscedastic_noise | G, L, M, S, guard | 1.291879 | M, S | 0.340176 |
| R08_strong_bursty_motion | G, L, M, S, guard | 1.420363 | M, S | 0.368220 |
| R09_chromatic_camera_shift | G, L, M, S, guard | 1.155897 | M, S | 0.272734 |
| R10_drifting_transfer_patterns | G, L, M, S, guard | 1.187486 | M, S | 0.290863 |
| R11_extreme_hr_rapid_drift | G, L, M, S, guard | 1.220720 | M, S | 0.328754 |
| R12_combined_adversarial_stress | G, L, M, S, guard | 1.326878 | M, S | 0.400000 |

### Evidence and scope

The private directory round1/ contains recorded.json from the original trial, replay.json from the archived replay, each final result and stderr log, the frozen task SHA-256 manifest, independent seed pair and seed-only replication script. The old trial trajectory digest is in trajectory.sha256. The sealed verifier is in repair/r1-sealed/. The Docker wrapper checks reward.txt against results.json before recording each result. No private fixture or solver is included in the environment. The repeated fresh result is one independently drawn validation suite. Performance on arbitrary future draws is unmeasured. This handoff records manual Docker runs and a Harbor schema check. Independent Harbor execution belongs to the next review.
