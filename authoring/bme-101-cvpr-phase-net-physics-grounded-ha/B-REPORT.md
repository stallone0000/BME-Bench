# Independent verification after the chirp repair

**Ready for Role C.** All four required controls and the archived winner failed. The reference passed all 65 quantitative limits and the mandatory interface check in both native Harbor and an offline Docker replay.

## Scope and independence

The eight public files matched PUBLIC-HANDOFF.md. No paper, venue, identity, URL, machine or private path leaks were found. The image uses the root default on bmebench-base-neuro-signal:arm64. The CPU path preserves the upstream spatial softmax and gated residual operators, checked against PhaseNet.py lines 207–228 and 275–292. The benchmark supplies causal left context and fixed taps. These are simulated optical measurements with no clinical validation.

I wrote and hashed a complete blind verifier and independent camera before opening the solution or prior test sources. The original draft is in b-controls/current/blind. Its independently sampled fields and shorter outages differed from the fixed suite named in the contract. For scoring I retained the independent physiology, rank check, workers and scorer and matched the fixed acquisition schedule, field laws and RNG sequence from the preserved camera. The final freeze is b-freeze.sha256. No numerical limits were changed. The fixed data therefore share the prior acquisition design. The private audit in b-controls/current/audit.py verified exact equality of all 48 sets of camera frames, interference, waveform and rate targets with b-prior-snapshot/tests/camera.py. It also checked outage bounds, readout prefix invariance and an independent NumPy reconstruction of spatial weights, spread and both gated outputs. Maximum absolute feature discrepancy was 7.22 × 10⁻¹⁵.

## Measurement and safeguards

Each regime contains two direct harmonic and two driven compliant tissue recordings, each with 840 exposures and four outages. The table gives clock center and excursion in Hz, ordinary missing site count, blackout range in frames, light field scale and noise scale. Three additional channels of high sensor noise move to different sites across rows. Motion can track the cardiac clock, with independent tint, moving glare and a common spatial ripple. Per recording the verifier checks the seven-site interference floor and positive definiteness after eliminating frame intercepts.

| Regime | Center | Excursion | Missing | Outage | Light | Noise |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 1.19 | 0.042 | 2 | 12–15 | 0.54 | 0.045 |
| R02 | 1.51 | 0.064 | 7 | 14–17 | 0.57 | 0.066 |
| R03 | 1.72 | 0.053 | 4 | 12–15 | 0.47 | 0.045 |
| R04 | 1.07 | 0.081 | 10 | 18–21 | 0.59 | 0.08 |
| R05 | 1.92 | 0.062 | 5 | 12–15 | 0.53 | 0.052 |
| R06 | 1.38 | 0.096 | 9 | 14–17 | 0.56 | 0.056 |
| R07 | 1.28 | 0.046 | 3 | 12–15 | 0.52 | 0.033 |
| R08 | 2.12 | 0.042 | 6 | 12–15 | 0.51 | 0.047 |
| R09 | 0.97 | 0.075 | 13 | 18–21 | 0.54 | 0.086 |
| R10 | 1.62 | 0.059 | 8 | 14–17 | 0.59 | 0.047 |
| R11 | 1.82 | 0.068 | 10 | 16–19 | 0.51 | 0.06 |
| R12 | 2.22 | 0.083 | 12 | 18–21 | 0.62 | 0.085 |

The trusted parent verifies core.py byte for byte and executes its private copy. Fresh unprivileged workers under distinct UIDs get only their source and successive single observations via fixed-size pipes. Each answer gates release of the next observation within that stream. Only immutable readout features pass to the tracker. Recording order is seeded. The parent validates shapes, real finite numbers, logit and telemetry bounds and the actual 0.16 weight cap. It scores targets 120–833 at delay six, including error 119 for the first slope. Regional and blackout errors use target visibility. Each mean pools eligible samples within the group before taking any root.

The shell initializes a failing result, enforces the 580 s Python deadline and removes scratch files on exit. A watchdog samples proportional memory plus swap or falls back to RSS every 100 ms. It may miss transient peaks or double count shared pages in fallback mode. The offline replay used a 3 GiB cgroup with swap disabled and two CPUs. UID isolation and Python audit hooks limit ordinary side channels but do not provide a hostile native-code sandbox. No precomputed workspace outputs are read.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Verification s | Job s | Sampled MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 66 | 0 | 0 | 15.172236 | 29.615 | 1413.83 |
| nop | 0.0 | 0 | 66 | 0 | 2.229609 | 15.231 | 1312.75 |

The 600 s verifier timeout is 39.55 times the oracle verification interval. The offline replay matched every unrounded metric. Harbor's host-side pricing lookup fell back to local data. The verifier uses no network.

## Controls

| Control | Pass | Fail | Reward | Regimes failing at least two metrics |
|---|---:|---:|---:|---:|
| nop | 0 | 66 | 0.0 | unscored |
| standalone-bypass | 0 | 66 | 0.0 | unscored |
| static | 1 | 65 | 0.0 | 12 |
| strong-competent-baseline | 14 | 52 | 0.0 | 12 |
| archived-chirp | 1 | 65 | 0.0 | 12 |
| badshape | 0 | 66 | 0.0 | unscored |
| nan | 0 | 66 | 0.0 | unscored |
| cap | 0 | 66 | 0.0 | unscored |

An interface failure leaves all 65 mandatory comparisons unsatisfied with null values. The starter raises at first use. The standalone median optical estimator and FFT lack the required streaming entry points. The static control weights by inverse variance and holds the delayed signal during loss with a fixed rate. Additional controls return an invalid shape, NaN or concentrated attention.

The strong control uses recursive optical regression, global sinusoid estimation, Gaussian interference weighting, capped moment balancing, gate inversion, spectral acquisition, bounded frequency refinement and regularized three-harmonic regression. It passed regional interference in every row and pooled, missing all other axes in every row. The archived chirp code is unchanged from b-controls/chirp and missed all 65 quantitative limits.

## Oracle headroom and discrimination

Margins use 100 × (1 − error / ceiling). All decisions use full precision. The following table includes every continuous SLA.

| Group | Axis | Oracle | Ceiling | Margin | Strong | Archived |
|---|---|---:|---:|---:|---:|---:|
| R01 | regional | 0.038308096 | 0.0467 | 17.970% | 0.032473168 | 0.137257506 |
| R01 | pulse | 0.010418312 | 0.0127 | 17.966% | 0.059344525 | 0.024648249 |
| R01 | slope | 0.005560351 | 0.0068 | 18.230% | 0.017764831 | 0.008143373 |
| R01 | rate | 0.115669461 | 0.1411 | 18.023% | 1.089704124 | 0.176488640 |
| R01 | blackout | 0.025560112 | 0.0312 | 18.077% | 0.121093553 | 0.061155877 |
| R02 | regional | 0.038296673 | 0.0467 | 17.994% | 0.033429995 | 0.141247315 |
| R02 | pulse | 0.016802076 | 0.0205 | 18.039% | 0.106554652 | 0.031314803 |
| R02 | slope | 0.009333806 | 0.0114 | 18.125% | 0.042205916 | 0.012964109 |
| R02 | rate | 0.130117756 | 0.1587 | 18.010% | 1.937665138 | 0.225961549 |
| R02 | blackout | 0.038850987 | 0.0474 | 18.036% | 0.231685372 | 0.072662058 |
| R03 | regional | 0.037275178 | 0.0455 | 18.077% | 0.032688688 | 0.132345103 |
| R03 | pulse | 0.012199928 | 0.0149 | 18.121% | 0.083876885 | 0.029493674 |
| R03 | slope | 0.008031428 | 0.0098 | 18.047% | 0.037725750 | 0.013137994 |
| R03 | rate | 0.097051951 | 0.1184 | 18.030% | 1.623661146 | 0.163211942 |
| R03 | blackout | 0.029046559 | 0.0354 | 17.948% | 0.171338155 | 0.066658447 |
| R04 | regional | 0.038519963 | 0.0470 | 18.043% | 0.034215780 | 0.145645466 |
| R04 | pulse | 0.022760089 | 0.0278 | 18.129% | 0.141474321 | 0.041892813 |
| R04 | slope | 0.010300350 | 0.0126 | 18.251% | 0.039777595 | 0.013864137 |
| R04 | rate | 0.189012896 | 0.2306 | 18.034% | 2.540632561 | 0.330695864 |
| R04 | blackout | 0.060158792 | 0.0734 | 18.040% | 0.332007472 | 0.113159968 |
| R05 | regional | 0.037702258 | 0.0460 | 18.039% | 0.033344671 | 0.136526949 |
| R05 | pulse | 0.011890689 | 0.0145 | 17.995% | 0.092837869 | 0.029695802 |
| R05 | slope | 0.008843950 | 0.0108 | 18.112% | 0.046625842 | 0.014851522 |
| R05 | rate | 0.091189086 | 0.1113 | 18.069% | 1.869442194 | 0.167305107 |
| R05 | blackout | 0.025560288 | 0.0312 | 18.076% | 0.176048064 | 0.062166812 |
| R06 | regional | 0.037294557 | 0.0455 | 18.034% | 0.033193307 | 0.141801234 |
| R06 | pulse | 0.015895628 | 0.0194 | 18.064% | 0.116434051 | 0.030307387 |
| R06 | slope | 0.008131383 | 0.0099 | 17.865% | 0.042070934 | 0.012161640 |
| R06 | rate | 0.119778103 | 0.1461 | 18.016% | 2.450818217 | 0.230408654 |
| R06 | blackout | 0.043059100 | 0.0525 | 17.983% | 0.216710485 | 0.072779219 |
| R07 | regional | 0.037613620 | 0.0459 | 18.053% | 0.032528528 | 0.135207135 |
| R07 | pulse | 0.010768558 | 0.0131 | 17.797% | 0.065642747 | 0.025615549 |
| R07 | slope | 0.005518056 | 0.0067 | 17.641% | 0.021623624 | 0.009077464 |
| R07 | rate | 0.110397756 | 0.1347 | 18.042% | 1.256325124 | 0.156082068 |
| R07 | blackout | 0.025257035 | 0.0308 | 17.997% | 0.130260268 | 0.058640372 |
| R08 | regional | 0.037389448 | 0.0456 | 18.006% | 0.032549576 | 0.130802702 |
| R08 | pulse | 0.011523502 | 0.0141 | 18.273% | 0.060172934 | 0.027383943 |
| R08 | slope | 0.009691954 | 0.0118 | 17.865% | 0.032851223 | 0.014903976 |
| R08 | rate | 0.084861065 | 0.1035 | 18.009% | 1.126873117 | 0.118984109 |
| R08 | blackout | 0.022439943 | 0.0274 | 18.102% | 0.087546609 | 0.054907310 |
| R09 | regional | 0.039166928 | 0.0478 | 18.061% | 0.034513510 | 0.140703845 |
| R09 | pulse | 0.017879396 | 0.0218 | 17.984% | 0.111151742 | 0.031015413 |
| R09 | slope | 0.007097017 | 0.0087 | 18.425% | 0.028480800 | 0.009653615 |
| R09 | rate | 0.177680345 | 0.2168 | 18.044% | 2.242692117 | 0.288370999 |
| R09 | blackout | 0.046324179 | 0.0565 | 18.010% | 0.243396987 | 0.079218828 |
| R10 | regional | 0.038704621 | 0.0472 | 17.999% | 0.033526628 | 0.146773762 |
| R10 | pulse | 0.014961536 | 0.0183 | 18.243% | 0.097453645 | 0.030942027 |
| R10 | slope | 0.009127717 | 0.0111 | 17.768% | 0.041564453 | 0.013819567 |
| R10 | rate | 0.105306105 | 0.1285 | 18.050% | 1.884288294 | 0.197026364 |
| R10 | blackout | 0.037771414 | 0.0461 | 18.066% | 0.184765638 | 0.066888788 |
| R11 | regional | 0.038219273 | 0.0466 | 17.984% | 0.033162544 | 0.132686025 |
| R11 | pulse | 0.015508582 | 0.0189 | 17.944% | 0.086101438 | 0.030097274 |
| R11 | slope | 0.011029608 | 0.0135 | 18.299% | 0.040906640 | 0.015576867 |
| R11 | rate | 0.101593667 | 0.1239 | 18.003% | 1.659598818 | 0.170165272 |
| R11 | blackout | 0.037112141 | 0.0453 | 18.075% | 0.116088522 | 0.059716489 |
| R12 | regional | 0.039655356 | 0.0484 | 18.067% | 0.034650280 | 0.147791538 |
| R12 | pulse | 0.018102117 | 0.0221 | 18.090% | 0.126444742 | 0.034856020 |
| R12 | slope | 0.014954411 | 0.0182 | 17.833% | 0.076170747 | 0.022569539 |
| R12 | rate | 0.111682916 | 0.1363 | 18.061% | 2.382573392 | 0.228012552 |
| R12 | blackout | 0.040363857 | 0.0492 | 17.960% | 0.239707053 | 0.077606121 |
| pooled | regional | 0.038177253 | 0.0466 | 18.075% | 0.033354479 | 0.139125061 |
| pooled | pulse | 0.015308621 | 0.0187 | 18.136% | 0.098862339 | 0.030902543 |
| pooled | slope | 0.009293034 | 0.0113 | 17.761% | 0.041439946 | 0.013869635 |
| pooled | rate | 0.119528426 | 0.1458 | 18.019% | 1.838689520 | 0.204392760 |
| pooled | blackout | 0.038863997 | 0.0474 | 18.008% | 0.206414083 | 0.073805650 |

## Evidence

Native jobs are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. Private snapshots, logs, control sources, harbor.sh and run.sh are under b-controls/current. Run the shell scripts from the benchmark root. The four required controls are counted separately from the archived strategy and the three invalid-output probes.
