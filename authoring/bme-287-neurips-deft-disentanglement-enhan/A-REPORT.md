# Role A repair verification

## EEG system and repair

The task isolates post-encoder inference for motor EEG. Each experiment processes 12 cohorts of 48 calibration and 288 independent query subjects. Each trial contains 16 one-second windows of 16-channel EEG at 200 Hz. Mu and beta activity at three cortical sites competes with frontal ocular and temporal muscle activity in the same frequency bins. The subject baseline changes both the offset and scale of the event response. Electrode drift, interference, amplifier noise and contact loss make the separation underdetermined from one sensor or one time point. Synthetic trials carry no patient identifiers and support no clinical claims.

The old reciprocal-gain fit forced a single periodic cycle. Any mismatch near the beginning or end contaminated the five windows used to infer resting amplitudes. The repaired estimator fits an intercept, independent linear and quadratic terms, and both harmonic quadratures on an endpoint-inclusive time grid. This allows monotone settling, curvature and cyclic motion. At each of four robust iterations it removes the noise bias from a weighted sensor-space Gram matrix and divides the resulting system by its mean diagonal, floored at one for low-energy inputs. In original units the diagonal regularizer and the squared sum constraints both scale with that trial's trace divided by the coefficient count. The intercept sum targets the electrode count and each drift sum targets zero, stabilizing the common time-varying scale. Positive reciprocals are then normalized to geometric mean one in every window.

The spatial inverse propagates noise through spectral power estimates. A response covariance learned from calibration and a robust rest estimate couple uncertainty across windows, bands and sites. A quartic residual term limits the leverage of unreliable resting observations. Its extra positive-tail penalty accounts for high-power artifacts that can make the log variance look artificially small. The resulting subject prior, observation grid and log precision enter the fixed decoder. Excess smoothing reduces response changes and lateralization. Misestimated gains contaminate the recovered resting profile and reconstructed amplitudes together. No regime index, random seed, query label or verifier code enters the solution.

## Execution evidence

The pinned code mapping is in PROVENANCE.md. The private audit checks both vendored classes against the checkout and verifies the license, syntax, public hashes, Harbor configuration and anonymity. The entire public tree and the independent verifier retain their pre-repair bytes. The only change under the task is solution/estimator.py. All scoring runs execute solve.sh or a control in an ephemeral ARM64 container. CPU inference requires no GPU reservation, model weights or network. Manual runs use two CPUs, two threads per library, a 3 GiB cgroup limit and no swap allowance beyond that limit.

The worker imports the installed method. A separate process computes all scored posteriors from the frozen upstream classes. The hook test on blind cohort zero counted one call to each of the four layers and 16 mixture selections per dynamic layer. Holding the observations fixed and changing the removal logits from 6 to −20 increased suppression RMS from 0.059898 to 0.427545 and reconstruction RMS from 0.031935 to 0.357009. Both starter and installed smoke checks passed. A separate regression multiplies EEG by four and checks that estimated log amplitudes shift by ln(4) away from power floors. See results/repair/trace.log and scale.log.

The unchanged contract fixes zero-based electrode, sample, window, feature and source order, microvolt units, the sample clock, no padding, both quadratures, the RMS divisor, offline access, trial reset and chronological decoding. Rest windows include both ends. All reconstructed coordinates use the specified exponential modulation. Scoring promotes to float64, uses a strict suppression mask and inclusive bounds, weights cohorts equally, and has no matching, alignment search, tie breaking or tolerance on the error ceilings.

## Independent checks

The original Role A generator was replaced during blind verification. The replacement private dev/stress.py builds waveforms, subject and event factors, signed field maps, gains and faults independently of the blind phantom. It reuses the unchanged scoring code and worker. Its twelve physical regimes cover gain dispersion, amplifier noise, field overlap, muscle interference, contact loss, settling, faint responses with contact loss, deep suppression with broad fields, faint noisy responses, interference bursts, deep suppression with noise and cap motion. Drift includes periodic motion, ramps, fractional cycles and decaying exponentials. The stress design also couples contact loss at trial boundaries with resting-profile inference. Development and pilot seeds were 8192, 347185 and 732073. The initial held-out sweep on 98432027 through 98432029 exposed excessive confidence in a few noisy rest windows. All three seeds then became regression cases. In particular, the faint response with contact loss on 98432029 passed with only 12.58% subject margin. The final correction brought that cohort to 19.16%. The initial evidence is in results/repair/initial. The phantom did not change. The final independent sweep uses four new consecutive seeds, 98432030 through 98432033. Each seed runs the full 12-cohort test twice. The frozen Role B suite separately covers twelve acquisition settings in six families. All suites use the same public thresholds.

## Continuous error limits

Margin is 100 × (1 − error / ceiling). Each cell reports the RMS error followed by its margin. The maximum is the largest of the twelve cohort scores for that metric. Full precision is used for decisions. The verifier exports six decimals for errors and two for margins.

### Development and regression

| Metric | Lock | Ceiling | 8192 | 98432027 | 98432028 | 98432029 |
|---|---|---:|---:|---:|---:|---:|
| suppression | mean | 0.102 | 0.083105 (18.52%) | 0.081599 (20.00%) | 0.082136 (19.47%) | 0.080517 (21.06%) |
| suppression | max | 0.1215 | 0.093840 (22.77%) | 0.092011 (24.27%) | 0.095566 (21.35%) | 0.097721 (19.57%) |
| subject | mean | 0.0406 | 0.031766 (21.76%) | 0.031061 (23.50%) | 0.031067 (23.48%) | 0.031340 (22.81%) |
| subject | max | 0.05 | 0.037695 (24.61%) | 0.037484 (25.03%) | 0.037263 (25.47%) | 0.040420 (19.16%) |
| change | mean | 0.058 | 0.046882 (19.17%) | 0.046915 (19.11%) | 0.047095 (18.80%) | 0.046720 (19.45%) |
| change | max | 0.0668 | 0.051266 (23.26%) | 0.051379 (23.09%) | 0.052711 (21.09%) | 0.051287 (23.22%) |
| lateralization | mean | 0.1045 | 0.081869 (21.66%) | 0.081308 (22.19%) | 0.081685 (21.83%) | 0.080064 (23.38%) |
| lateralization | max | 0.121 | 0.094926 (21.55%) | 0.091514 (24.37%) | 0.095969 (20.69%) | 0.089122 (26.35%) |
| reconstruction | mean | 0.0585 | 0.047364 (19.04%) | 0.046651 (20.25%) | 0.047029 (19.61%) | 0.046874 (19.87%) |
| reconstruction | max | 0.0695 | 0.054837 (21.10%) | 0.052640 (24.26%) | 0.055835 (19.66%) | 0.054056 (22.22%) |

### Independent stress and frozen blind

| Metric | Lock | Ceiling | 98432030 | 98432031 | 98432032 | 98432033 | Frozen blind |
|---|---|---:|---:|---:|---:|---:|---:|
| suppression | mean | 0.102 | 0.080491 (21.09%) | 0.081728 (19.87%) | 0.079632 (21.93%) | 0.081166 (20.43%) | 0.069501 (31.86%) |
| suppression | max | 0.1215 | 0.092517 (23.85%) | 0.093977 (22.65%) | 0.089058 (26.70%) | 0.092593 (23.79%) | 0.088776 (26.93%) |
| subject | mean | 0.0406 | 0.031068 (23.48%) | 0.031505 (22.40%) | 0.031223 (23.10%) | 0.030921 (23.84%) | 0.018791 (53.72%) |
| subject | max | 0.05 | 0.038086 (23.83%) | 0.037641 (24.72%) | 0.039930 (20.14%) | 0.037954 (24.09%) | 0.024361 (51.28%) |
| change | mean | 0.058 | 0.046711 (19.46%) | 0.046829 (19.26%) | 0.046755 (19.39%) | 0.047009 (18.95%) | 0.040119 (30.83%) |
| change | max | 0.0668 | 0.051482 (22.93%) | 0.051697 (22.61%) | 0.049979 (25.18%) | 0.051849 (22.38%) | 0.048560 (27.31%) |
| lateralization | mean | 0.1045 | 0.080220 (23.23%) | 0.080810 (22.67%) | 0.080608 (22.86%) | 0.081033 (22.46%) | 0.059956 (42.63%) |
| lateralization | max | 0.121 | 0.094480 (21.92%) | 0.093762 (22.51%) | 0.090052 (25.58%) | 0.093531 (22.70%) | 0.074270 (38.62%) |
| reconstruction | mean | 0.0585 | 0.046666 (20.23%) | 0.047073 (19.53%) | 0.046906 (19.82%) | 0.046748 (20.09%) | 0.035155 (39.91%) |
| reconstruction | max | 0.0695 | 0.054840 (21.09%) | 0.055423 (20.25%) | 0.052864 (23.94%) | 0.053944 (22.38%) | 0.042552 (38.77%) |

Every run must independently pass all 10 ceilings. For each lock the binding margin is the smallest over the four seeds in that group. This is equivalent to using the largest error for that lock. No averaging across seeds determines acceptance. Individual margins above 24% are shown in the tables.

| Metric | Regression mean | Regression maximum | Unseen mean | Unseen maximum |
|---|---:|---:|---:|---:|
| suppression | 18.52% | 19.57% | 19.87% | 22.65% |
| subject | 21.76% | 19.16% | 22.40% | 20.14% |
| change | 18.80% | 21.09% | 18.95% | 22.38% |
| lateralization | 21.66% | 20.69% | 22.46% | 21.92% |
| reconstruction | 19.04% | 19.66% | 19.53% | 20.25% |

The binding stress results come from the private physical sweep. The frozen blind suite alone leaves wider margins than the requested interval. Its verifier and public acceptance rules have been preserved per the repair request. The blind regression improved from 12/24 to 24/24, including both subject and reconstruction locks.

## Determinism, hard checks and resources

| Suite | Run | Checks | Replay difference | Wall s | Timeout factor | Cgroup MiB | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 1 | 24/24 | 0 | 18 | 33.3× | 1136.3 | 1.0 |
| 8192 | 2 | 24/24 | 0 | 23 | 26.1× | 1136.7 | 1.0 |
| 98432027 | 1 | 24/24 | 0 | 27 | 22.2× | 1137.8 | 1.0 |
| 98432027 | 2 | 24/24 | 0 | 32 | 18.8× | 1139.8 | 1.0 |
| 98432028 | 1 | 24/24 | 0 | 33 | 18.2× | 1138.8 | 1.0 |
| 98432028 | 2 | 24/24 | 0 | 32 | 18.8× | 1139.1 | 1.0 |
| 98432029 | 1 | 24/24 | 0 | 20 | 30.0× | 1139.7 | 1.0 |
| 98432029 | 2 | 24/24 | 0 | 21 | 28.6× | 1137.5 | 1.0 |
| 98432030 | 1 | 24/24 | 0 | 25 | 24.0× | 1140.0 | 1.0 |
| 98432030 | 2 | 24/24 | 0 | 33 | 18.2× | 1140.0 | 1.0 |
| 98432031 | 1 | 24/24 | 0 | 32 | 18.8× | 1139.6 | 1.0 |
| 98432031 | 2 | 24/24 | 0 | 30 | 20.0× | 1139.9 | 1.0 |
| 98432032 | 1 | 24/24 | 0 | 22 | 27.3× | 1139.1 | 1.0 |
| 98432032 | 2 | 24/24 | 0 | 24 | 25.0× | 1177.2 | 1.0 |
| 98432033 | 1 | 24/24 | 0 | 31 | 19.4× | 1137.5 | 1.0 |
| 98432033 | 2 | 24/24 | 0 | 34 | 17.6× | 1140.1 | 1.0 |
| b | 1 | 24/24 | 0 | 25 | 24.0× | 1212.0 | 1.0 |
| b | 2 | 24/24 | 0 | 39 | 15.4× | 1211.7 | 1.0 |

All 12 cohort decisions include the finite posterior and absolute bounds checks (4, 2, 4). Five integrity checks, five global means and two resource checks complete the 24. Every repeated cohort metric matched. All adapter output bytes matched across repeats on development and held-out suites. The blind worker replay also gave zero difference. The Harbor 0.28.0 oracle job in synth/a-repair-jobs/bme-287-neurips-deft-disentanglement-enhan-oracle-robust returned 1.0 in 47 seconds with zero exceptions, 24/24 passes and 1849.8 MiB combined peak RSS. This sum of process maxima is distinct from cgroup peak usage.

## Controls

The untouched image and the detached solver both leave the deployed method unchanged. The static inverse screens bad electrodes, unmixes five sources and debiases power without tracking gains. The strong control uses the exact method body of Role B control 6, including 32 robust alternating updates, smooth log-gain projection, GLS unmixing, noise correction, temporal covariance, subject update and phase correction. Its residual weights use a rational downweighting function.

| Suite | Control | Checks passed | Failed cohorts | Failed pooled axes | Reward |
|---|---|---:|---:|---:|---:|
| dev | nop | 7/24 | 12/12 | 5 | 0.0 |
| dev | standalone_bypass | 7/24 | 12/12 | 5 | 0.0 |
| dev | decoupled_or_static | 7/20 | 12/12 | incomplete | 0.0 |
| dev | strong_competent_baseline | 7/24 | 12/12 | 5 | 0.0 |
| blind | nop | 7/24 | 12/12 | 5 | 0.0 |
| blind | standalone_bypass | 7/24 | 12/12 | 5 | 0.0 |
| blind | decoupled_or_static | 7/20 | 12/12 | incomplete | 0.0 |
| blind | strong_competent_baseline | 14/24 | 7/12 | 3 | 0.0 |

An incomplete mean indicates a hard bound violation prevented full scoring. The strong control completed every cohort.

| Suite | Cohort | Single-cohort ceilings exceeded by strong control |
|---|---|---|
| dev | cohort_00_dispersion | suppression, subject, change, lateralization, reconstruction |
| dev | cohort_01_amplifier | subject, reconstruction |
| dev | cohort_02_overlap | suppression, subject, reconstruction |
| dev | cohort_03_temporalis | suppression, subject, change, lateralization, reconstruction |
| dev | cohort_04_contact | suppression, subject, lateralization, reconstruction |
| dev | cohort_05_settling | suppression, subject, reconstruction |
| dev | cohort_06_faint_contact | suppression, subject, change, lateralization, reconstruction |
| dev | cohort_07_deep_broad | suppression, subject, change, lateralization, reconstruction |
| dev | cohort_08_faint_noise | suppression, subject, reconstruction |
| dev | cohort_09_bursts | suppression, subject, change, lateralization, reconstruction |
| dev | cohort_10_deep_noise | suppression, subject, change, lateralization, reconstruction |
| dev | cohort_11_motion | suppression, subject, change, lateralization, reconstruction |
| blind | cohort_02_gain_drift_a | subject, reconstruction |
| blind | cohort_03_gain_drift_b | suppression, subject, reconstruction |
| blind | cohort_04_heavy_interf_a | subject, reconstruction |
| blind | cohort_05_heavy_interf_b | suppression, subject, change, lateralization, reconstruction |
| blind | cohort_07_contact_faults_b | subject, reconstruction |
| blind | cohort_10_combined_rapid_a | subject |
| blind | cohort_11_combined_rapid_b | suppression, subject, change, reconstruction |

## Reproduction

Build environment/ with tag bmebench-a-bme-287-neurips-deft-disentanglement-enhan:dev. From the private directory run `./measure oracle_b1 oracle_b2` and `./repeat-stress` and `./measure nop standalone_bypass decoupled_or_static strong_competent_baseline nop_blind standalone_bypass_blind decoupled_or_static_blind strong_competent_baseline_blind`. The private runner mounts the solution, tests, controls and dev scripts read-only. See results/repair/ for JSON, logs and input manifests. Run audit.py with the Harbor environment and report.py to validate the evidence and regenerate the handoff. For the auxiliary checks run `./run bash -ec "python3 smoke.py && /solution/solve.sh && python3 smoke.py && python3 /devtools/trace.py && python3 /devtools/scale_check.py"`. Remove the temporary dev tag after use.
