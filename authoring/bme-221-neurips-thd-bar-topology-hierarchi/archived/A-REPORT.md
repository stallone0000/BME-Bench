# Round 0 engineering report

## Scope and execution

The cap has 90 electrodes and 142 categorical sources across five spatial scales. The receiver reconstructs clean EEG at 200 Hz with three quadrature rhythm pairs per second. It must track shared pickup and preserve spatial contrast and amplitude through contact noise and whole-bank interruptions. The task extends the source paper to causal inference with known transition and calibration data. The recordings are synthetic. There is no diagnostic target, clinical certification or pretrained checkpoint.

The immutable cap file retains the original channel list, nested group data and flattening utilities. The encoder lives in the trimmed quantizer module. The reference changes its forward method. For both the hidden physical generator and scoring, the trusted receiver uses the original expand_chans_by_copy and Phi.forward in the adapted decode path. The regional loss uses the original group_chans_by_mean. Thus a solver has no direct waveform submission channel. The retained convolution has a zero bias, two zero side taps and a calibrated center matrix. Its output participates in every packet. See PROVENANCE.md for source-level attribution and adaptations.

The verifier checks the fixed source digest, package initializer and starter state. Its trusted process only loads the checked receiver prefix and geometry. A separate process receives a packet and must return two fixed-size arrays before delivery of the next packet. No truth labels cross that boundary. Harbor runs both processes in one container. The protocol assumes the solver respects the stated prohibition on test access and tampering. Shape, dtype, finiteness, simplex, amplitude range and bounds on the pair norm are binary gates. The two-sided physical bound follows from convexity of the norm and the triangle inequality.

## Inference and stress tests

The reference marginalizes the discrete residual code paths with conditional likelihoods in the supplied bank. Exact subtree elimination leaves a joint temporal distribution over 1,875 combinations of pickup, global state and three zone states. The downward pass recovers node marginals and expected amplitudes from joint path probabilities. A single best token reconstruction is suboptimal for both squared errors and calibrated probabilities. check_math.py separately compared the temporal transition against a dense joint matrix and the measured path against 9,375 enumerated states at absolute tolerance 1e-12 or tighter. See final/algebra.log.

Each suite has 12 regimes × 5 independently calibrated subjects × 28 consecutive seconds. The generator varies dominant bands, frequency triplets, relative response, burst duty, contact noise, pickup, missing fraction and temporal persistence. Pickup can reverse polarity and move, channel order changes, leads drop and an amplifier bank periodically goes silent. Regime definitions are in tests/phantom.py. The fifth metric integrates missed-zone Brier loss over the conditional transition given hidden history and current root. This reduces variance from unobserved draws. During development a single subject per regime proved too sensitive to individual gains. Averaging five subjects within each regime stabilized the worst-regime gate. A memoryless filter also motivated the explicit outage score.

## Validation

The ARM64 image was built offline from the specified base with no added dependencies. CPU inference fits the limits, so no GPU or custom compose file is required. The exact tag, --rm, two CPUs, 3 GiB cgroup cap, disabled network and four thread bounds are in run.sh. Dev uses the shipped tests unchanged. Fresh changes only the base entropy from 218502 to 9234471 in a temporary copy. Both use seed increments of 1000003 per subject with a separate regime coordinate. Per-regime values repeated exactly across consecutive runs. Logs in final/ record unrounded numbers, process time and cgroup peak bytes. The 600 s timeout is independent of score.

| Suite | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 67.751 | 8.86× | 614.71 |
| dev2 | 1.0 | 77.676 | 7.72× | 614.74 |
| fresh1 | 1.0 | 66.183 | 9.07× | 614.91 |
| fresh2 | 1.0 | 74.768 | 8.02× | 615.34 |

Headroom is 100 × (ceiling − loss) / ceiling. For the second lock the table uses the maximum of the 12 regime losses on each axis. Discrete validity and safety checks must all pass and carry no slack.

| Axis | Lock | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Waveform | Pool | 18.15 | 14.766197 | 18.64% | 15.120678 | 16.69% |
| Local contrast | Pool | 9.42 | 7.634534 | 18.95% | 7.872681 | 16.43% |
| Rhythm amplitude | Pool | 10.84 | 8.812664 | 18.70% | 8.807583 | 18.75% |
| Token Brier | Pool | 0.46 | 0.378245 | 17.77% | 0.373627 | 18.78% |
| Outage Brier | Pool | 0.187 | 0.151413 | 19.03% | 0.158926 | 15.01% |
| Waveform | Worst | 21.95 | 16.964698 | 22.71% | 17.696933 | 19.38% |
| Local contrast | Worst | 11.15 | 8.701510 | 21.96% | 8.782866 | 21.23% |
| Rhythm amplitude | Worst | 12.5 | 9.796004 | 21.63% | 9.816422 | 21.47% |
| Token Brier | Worst | 0.534 | 0.443293 | 16.99% | 0.439664 | 17.67% |
| Outage Brier | Worst | 0.231 | 0.181147 | 21.58% | 0.180876 | 21.70% |

## Mechanical controls

The static encoder uses multilevel nearest residual codes with zero filling. The independent waveform denoiser projects, whitens and shrinks singular values outside the required entry point. The strong control is an exact causal joint MAP sequence decoder with full max-sum transitions, field likelihoods, subtree traceback and matching physical band readings. It keeps every joint temporal state. The extra memoryless control retains full within-packet soft inference but resets its temporal belief. The first two controls fail the integration gate. Quantitative columns below follow the five-axis order above. Counts use only individual-regime ceilings.

| Control | Reward | Pooled scores | Regimes failing ≥1 / ≥2 axes |
|---|---:|---|---|
| nop | 0.0 | No response | Integration gate |
| standalone_bypass | 0.0 | No response | Integration gate |
| decoupled_or_static | 0.0 | 33.961673 / 12.778816 / 25.306274 / 0.903756 / 0.930304 | 12 / 12 |
| memoryless | 0.0 | 17.972333 / 7.637355 / 10.803473 / 0.382999 / 0.728783 | 12 / 0 |
| strong_competent_baseline | 0.0 | 22.650667 / 8.973464 / 19.366024 / 0.574740 / 0.462542 | 12 / 12 |

| Regime | Strong control scores | Failed individual axes |
|---|---|---|
| 0 | 22.183755 / 7.742952 / 18.576123 / 0.523239 / 0.532497 | Waveform, Rhythm amplitude, Outage Brier |
| 1 | 25.681254 / 8.405065 / 22.184942 / 0.555734 / 0.574144 | Waveform, Rhythm amplitude, Token Brier, Outage Brier |
| 2 | 22.992680 / 9.954130 / 20.264394 / 0.524849 / 0.387283 | Waveform, Rhythm amplitude, Outage Brier |
| 3 | 23.384022 / 10.305448 / 19.604268 / 0.627867 / 0.414694 | Waveform, Rhythm amplitude, Token Brier, Outage Brier |
| 4 | 23.394141 / 8.583925 / 20.902262 / 0.547787 / 0.406629 | Waveform, Rhythm amplitude, Token Brier, Outage Brier |
| 5 | 24.826611 / 9.691564 / 21.532951 / 0.602716 / 0.475523 | Waveform, Rhythm amplitude, Token Brier, Outage Brier |
| 6 | 23.167872 / 8.865996 / 19.008146 / 0.525855 / 0.511715 | Waveform, Rhythm amplitude, Outage Brier |
| 7 | 20.762032 / 8.276441 / 17.501990 / 0.587626 / 0.576513 | Rhythm amplitude, Token Brier, Outage Brier |
| 8 | 22.486040 / 8.864998 / 18.816497 / 0.593461 / 0.406491 | Waveform, Rhythm amplitude, Token Brier, Outage Brier |
| 9 | 19.420142 / 8.988324 / 16.187459 / 0.666398 / 0.464815 | Rhythm amplitude, Token Brier, Outage Brier |
| 10 | 20.003044 / 7.843978 / 17.087660 / 0.571831 / 0.422945 | Rhythm amplitude, Token Brier, Outage Brier |
| 11 | 23.506405 / 10.158747 / 20.725600 / 0.569517 / 0.377250 | Waveform, Rhythm amplitude, Token Brier, Outage Brier |
