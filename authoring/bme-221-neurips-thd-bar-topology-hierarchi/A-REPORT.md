# Round 1 engineering and verification report

**Ready for independent Role B review.** This is a single CPU streaming task in T01_BSP, neuro-signal. The earlier B and C reviews cover the archived predecessor only.

## Scope and source audit

The original five-level 1/3/12/36/90 scalp partition, 200 Hz temporal patches, shared book, center-tap Phi, expansion, summation and regional contrast remain on the evaluation path. I rechecked upstream revision `a7d86eb307b7f8f1df1884a31910b27e68effdfb`, the two file digests in PROVENANCE.md and the byte comparison against the first 119 lines of the cap source. The implementation extends these operators with a synthetic artifact and contact model. There are no patient outcomes, clinical validation claims or pretrained weights.

The archived solver retained the exact 1,875-state pickup/root/zone law and integrated the three lower scales. Both original trajectory patches replayed without conflicts on the identical starter. The complete recovered file and source hashes are in `a-controls/r0_winner/`. The signatures, output shapes, fixed model and cap still match. Its quantitative failure is reproducible without an adapter.

## What changed

Three simultaneous reference traces overlap the desired rhythms. Every contact has three hidden persistent gains with drift and unmarked discontinuities even across gaps. Broadband excitation can disappear almost completely. Contamination also includes sporadic sample impulses, stochastic pickup, time-varying carrier banks, changing transitions, unequal noise and lost zones. The old per-leaf Gaussian likelihood omits a time-correlated nuisance process. A single packet cannot reliably disambiguate a local token change from a contact change.

The private solution uses robust fitting in the joint signal and monitor space. It carries a Gaussian approximation to each contact's gain posterior, mixes continued and reset hypotheses, and integrates gain uncertainty into a dense observation covariance. A spatial pass screens pickup and root hypotheses before the full tree update. Posterior path and pickup moments feed back into the next gain distribution. The screening step is approximate. On the development workload the screened and unscreened versions agreed within 2e-14 on the preliminary aggregate losses. Tiny BLAS calls use a scoped single-thread limit, restoring caller settings on return. All containers received the requested four two-thread environment settings.

The scoring process holds hidden labels. Its separate worker receives one observation per reply, with no future batch. Physical gates use an independent receiver and check simplex mass, pair magnitudes and triangle bounds. Extra probes cover sensitivity, permutations, extremes, cold blackout, prefix invariance, mutation of returned arrays, deterministic repetition and reset against a new process. Memory accounting adds the largest child RSS to parent peak RSS. Independent checks of one-hot synthesis, 625-path conditional power and enumeration of unmeasured zone histories are recorded in `r1/crosscheck.log`.

W and A score the full montage, including the variance of silent zones. L isolates local detail at received electrodes against the full regional mean. I and F split the same probability reports by unexpected and usual parent-child patterns, exposing the cost of smoothing private activity or overcalling it. O tests propagation through zone outages. Each pooled ceiling is strictly below the mean of its four regime ceilings. Failing even one of the 30 limits gives zero reward.

## Calibration and holdout

The exploratory evaluator initially let the packetwise gain model pass. Scoring received contrast separately and conditioning full-outage losses on the known generating history reduced dilution and sampling noise. Development used 440978 and calibration used 541721. All six pilot suites passed, and all were treated as calibration once used to revise a bound or sampling design. Their logs are kept in the corresponding freeze directories under `r1/`.

| Pilot | Seed | Margins outside the design interval | Subsequent change |
|---|---:|---|---|
| First | 29202922 | 13.37%, 24.49% | Rebalanced the limits |
| Second | 75620992 | 24.64%, 25.28% | Tightened the reseating I and combined O limits and recentered drift L |
| Third | 84532199 | Combined W, A and O at 11.70%, 13.92%, 14.28% | Doubled the combined cohort to 24 to stabilize blackout sampling |
| Fourth | 27082945 | Combined O at 12.86%, reseating A at 24.18% | Integrated missing zone histories and the unseen current root for O and revised limits |
| Fifth | 44149917 | Reseating F at 24.001624% | Tightened that ceiling from 0.220 to 0.217 |
| Sixth | 29296997 | Drift L and A at 26.38%, 25.93% | Extended the cohort increase to every regime and rebalanced limits |

I froze the 96-recording task and drew 40828769 independently. Only SUITE_SEED changes in a temporary evaluator copy, regenerating all scored recordings. Short functional probes remain identical. No holdout values are used during inference.

## Docker verification

Image `bmebench-a-bme-221-neurips-thd-bar-topology-hierarchi:r1`, linux/arm64, offline with two CPUs and a 3 GiB cgroup cap. The exact launch options and cleanup trap are in `run.sh`. The verifier ran on 96 × 24 packets plus short probes in each complete trial. All oracle runs passed 23/23. Their repeated per-regime and pooled float64 losses matched exactly within each seed. The longest whole test.sh wall time was 87.271 s, giving 6.88× against 600 s. Maximum combined RSS was 1064.0 MiB. Headroom is 100 × (1 − loss / ceiling). Across both seeds the complete range was 16.60% to 23.27%.

| Trial | Reward | Checks passed | Failed regimes | Wall seconds |
|---|---:|---:|---:|---:|
| oracle-dev | 1.0 | 23/23 | 0 | 87.271 |
| oracle-40828769 | 1.0 | 23/23 | 0 | 86.399 |
| oracle_repeat-dev | 1.0 | 23/23 | 0 | 75.665 |
| oracle_repeat-40828769 | 1.0 | 23/23 | 0 | 78.917 |
| r0_winner-dev | 0.0 | 13/23 | 4 | 98.167 |
| strong_competent_baseline-dev | 0.0 | 17/23 | 4 | 90.780 |
| decoupled_or_static-dev | 0.0 | 17/23 | 4 | 96.785 |
| standalone_bypass-dev | 0.0 | 13/23 | 4 | 38.569 |
| nop-dev | 0.0 | 4/6 | not reached | 3.663 |

The R0 winner, robust packetwise baseline, adaptive decoupled filter and standalone adapter all passed the first 12 functional gates. The strong baseline marginalizes three unknown gains under a fresh Gaussian prior, uses robust time-domain fitting, full covariance, exact temporal pickup/root/zone inference and full path amplitudes. The decoupled version tracks gain moments using monitor information outside the bank only. The standalone method uses a robust subspace projection followed by residual quantization and returns valid outputs through the required class. Nop leaves the starter unmodified.

| Pooled trial | W | L | A | I | F | O |
|---|---:|---:|---:|---:|---:|---:|
| oracle-dev | 14.939853 | 1.692375 | 6.682880 | 0.455445 | 0.179590 | 0.345662 |
| oracle-40828769 | 14.786908 | 1.666645 | 6.646536 | 0.450233 | 0.176945 | 0.343390 |
| r0_winner-dev | 66.321745 | 29.636795 | 32.219670 | 1.174858 | 1.113029 | 0.686896 |
| strong_competent_baseline-dev | 16.700683 | 3.387881 | 7.777209 | 0.583967 | 0.216739 | 0.345662 |
| decoupled_or_static-dev | 16.558110 | 3.269291 | 7.688447 | 0.577167 | 0.214404 | 0.345662 |
| standalone_bypass-dev | 54.009325 | 8.458435 | 34.555064 | 0.789681 | 0.515591 | 0.800000 |

### Local contrast by regime

| Regime | Oracle | Packetwise gain model | Decoupled gain tracker | R0 winner | Ceiling |
|---|---:|---:|---:|---:|---:|
| Drift | 1.700747 | 3.373170 | 3.231368 | 28.060109 | 2.100000 |
| Reseating | 1.719331 | 3.287903 | 3.179694 | 28.162942 | 2.145000 |
| Impulses | 1.558084 | 3.424277 | 3.285698 | 30.797850 | 1.960000 |
| Combined | 1.791336 | 3.466175 | 3.380405 | 31.526279 | 2.210000 |

## Dual limits and actual headroom

| Group | Axis | Limit | Development | Headroom | Fresh | Headroom |
|---|---|---:|---:|---:|---:|---:|
| Pooled | W | 18.46 | 14.939853 | 19.07% | 14.786908 | 19.90% |
| Pooled | L | 2.07 | 1.692375 | 18.24% | 1.666645 | 19.49% |
| Pooled | A | 8.22 | 6.682880 | 18.70% | 6.646536 | 19.14% |
| Pooled | I | 0.55 | 0.455445 | 17.19% | 0.450233 | 18.14% |
| Pooled | F | 0.218 | 0.179590 | 17.62% | 0.176945 | 18.83% |
| Pooled | O | 0.425 | 0.345662 | 18.67% | 0.343390 | 19.20% |
| Drift | W | 17.55 | 14.153841 | 19.35% | 14.122046 | 19.53% |
| Drift | L | 2.1 | 1.700747 | 19.01% | 1.677434 | 20.12% |
| Drift | A | 8.3 | 6.820645 | 17.82% | 6.745451 | 18.73% |
| Drift | I | 0.56 | 0.456395 | 18.50% | 0.449142 | 19.80% |
| Drift | F | 0.227 | 0.183347 | 19.23% | 0.176780 | 22.12% |
| Drift | O | 0.38 | 0.304034 | 19.99% | 0.303495 | 20.13% |
| Reseating | W | 17.65 | 14.237640 | 19.33% | 14.174550 | 19.69% |
| Reseating | L | 2.145 | 1.719331 | 19.84% | 1.694957 | 20.98% |
| Reseating | A | 8.35 | 6.857257 | 17.88% | 6.721426 | 19.50% |
| Reseating | I | 0.566 | 0.457796 | 19.12% | 0.455211 | 19.57% |
| Reseating | F | 0.217 | 0.172348 | 20.58% | 0.174108 | 19.77% |
| Reseating | O | 0.38 | 0.304491 | 19.87% | 0.303377 | 20.16% |
| Impulses | W | 16.6 | 13.162316 | 20.71% | 13.296288 | 19.90% |
| Impulses | L | 1.96 | 1.558084 | 20.51% | 1.547314 | 21.06% |
| Impulses | A | 7.57 | 5.908141 | 21.95% | 6.304670 | 16.72% |
| Impulses | I | 0.524 | 0.426644 | 18.58% | 0.424193 | 19.05% |
| Impulses | F | 0.198 | 0.158329 | 20.04% | 0.155923 | 21.25% |
| Impulses | O | 0.498 | 0.398831 | 19.91% | 0.398033 | 20.07% |
| Combined | W | 22.88 | 18.205614 | 20.43% | 17.554750 | 23.27% |
| Combined | L | 2.21 | 1.791336 | 18.94% | 1.746876 | 20.96% |
| Combined | A | 8.86 | 7.145476 | 19.35% | 6.814596 | 23.09% |
| Combined | I | 0.598 | 0.480946 | 19.57% | 0.472385 | 21.01% |
| Combined | F | 0.253 | 0.204338 | 19.23% | 0.200970 | 20.57% |
| Combined | O | 0.45 | 0.375294 | 16.60% | 0.368654 | 18.08% |

## Evidence

Use the task environment as the Docker build context and the tag above. In the authoring directory run `./run.sh oracle dev`, then substitute the seed in `r1/validation.seed` for dev. The repeat labels begin with oracle_repeat. Each control uses its directory name and dev. Per-trial evidence lives under `r1/<label>-<seed>/` as run.log, reward.txt and results.json. Run `python3 -B r1/audit.py` with t exported as the absolute task directory to verify the reported checks. The task file hashes are in `r1/frozen.sha256`. The public handoff lists all eight visible files. Only one shape and finiteness smoke sample is visible. The public scan also covered the private solution and evaluator for identifying strings. The holdout is finite and these measurements do not guarantee performance on arbitrary new draws.
