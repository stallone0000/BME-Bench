# Role A engineering report · Round 1

## Scanner and task boundary

Each cine starts with one full view, then 18 irrevocable batches 25 ms apart. Twelve focused pulses cost 2.34 ms of simulated round-trip time at 150 mm. A separate receive processing limit admits four full-quality lines. The ordered action now controls both the spatial mask and the receiver used for each echo. Both streams enter the existing three-frame FIFO. Only the four calibrated lines support exact projection. In particular, a zero in a fast channel can represent clipping and a dark reference pixel must remain exactly zero.

The scanner still executes the upstream recover, particle summarization, entropy, FIFO and next-mask feedback path. The two editable classes retain their callback signatures. The fixed wrapper supplies the current four reference indices to perception. The 4/8 receive split and impairments are new simulated engineering conditions, documented in PROVENANCE.md. They do not represent measured hardware limits or clinical safety claims. This remains an offline CPU experiment on the imaging base image.

The synthetic apical anatomy includes chambers, myocardium, papillary echoes, mobile leaflets, correlated quadrature speckle, rotation and regional tissue strain. Calibration persists in material coordinates. Distal acoustic shadow, decorrelation and depth-dependent brightness drift change the target itself. In the fast path a separate hidden compressor changes settings twice, with line-dependent gain, depth ramps, censoring and clustered positive or negative transients. At a given location, genuine shadow and receiver suppression can look similar. The selector sees the posterior and its entropy before committing another batch. No subject labels, future settings, control traces or quality fixtures enter the workspace.

## Why the old solution fails

The last complete source dump is step 50 in the winning Harbor trajectory. recover_winner.py splits the two files, applies both successful subsequent patches at steps 57 and 63 with exact context matching, and writes a-controls/r0_winner. The restored solver uses multiscale local optical flow, tissue-coordinate appearance transport, bandwise residual interpolation with leave-one-line-out errors, interval particles and ordered dynamic programming for line spacing. It assumes every reading is accurate. It also sorts the action, which repeatedly spends all reference slots on one side.

The archive replay in round0/replay.log passed all 141 checks. Its six pooled and 72 per-regime raw losses match round0/harbor-winner.json exactly. The same two files execute the new loop unchanged. Their new failure is quantitative, after the boundary tests and all 1,440 sparse updates.

## Inference and controls

The oracle couples a deformable material template with a global depth trend, local attenuation modes and receiver-specific terms. Iterative robust fitting discounts censored and contaminated echoes. The common receiver shift can move abruptly while the motion and attenuation priors carry through time. Residual fusion and antithetic hypotheses represent remaining uncertainty. A constrained optimizer tracks the previous two batches and the number and type of lines spent. It trades off predicted reference utility, particle disagreement, sector gaps and refresh.

The strong baseline uses the preceding reference implementation's nonrigid solver with an added robust sequential calibration stage. It estimates per-line offsets and slopes and common contrast against forecast tissue, censors clipped and strongly inconsistent samples, reconstructs corrected lines, uses uncertainty and recency in a spacing optimizer and greedily assigns precision by marginal interface coverage. The static control uses the full new oracle perception with a rolling interleaved raster. The detached PCHIP reconstruction passes its own numerical check but supplies no scanner callbacks. The untouched starter and detached control both reach the unimplemented posterior. Only the latter two controls fail by exception.

## Calibration and independence

Early joint fits confused tissue brightness with common receiver gain. With the first nuisance prior, image RMSE was 0.04928. Distinguishing common changes from individual offsets and modeling distal attenuation separately reduced it to 0.02309 on the same pilot. The earlier 0.0293 fast-path regime ceiling left 29.3% margin in one easy group on an exploratory validation suite. That suite is archived as calibration evidence in initial_freeze. The superseded in-progress replays were stopped and excluded. The final design stratifies probe corrections across subjects, varies their timing, and moderates the coincident leaflet and lateral shock. It tightens the fast, regret and interval regime limits. The final validation key was generated after freeze.sha256. The two final suites use distinct subject, motion, clutter and innovation draws. The oracle has no access to simulator state.

Role A checks use the private harness here. The old test tree is archived under round0/b-tests and easy-pool. The live tests directory is reserved for Role B's independent blind verifier. The old B and C reports describe Round 0. No new Harbor solver trial or independent Role B result is claimed.

## Reproduction

Build the environment directory with tag bmebench-a-bme-312-ieeetmi-patient-adaptive-echocardi:r1. From this directory run `./batch.sh dev1 dev2 fresh1 fresh2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop`. The launcher uses disposable named containers, no network, a 3 GiB limit, two CPUs and the four requested thread caps. Small linear solves use one BLAS thread. Each oracle run installs through /solution/solve.sh. The logs include memory.peak, the full precision metric vectors and the SHA-256 of actions, images and particle values in temporal order. The private gate is for known controls and does not isolate arbitrary hostile submissions. Run `./run.sh '/solution/solve.sh; python3 /private/cross_check.py && python3 /private/tradeoffs.py'` for the additional metric and sensitivity checks. Verify with `python3 report.py` before removing the image.

## Evidence from the final Docker image

| Suite | Key | Elapsed seconds | Peak MiB | Trace SHA-256 |
| --- | --- | --- | --- | --- |
| dev | 312001 | 49.58, 68.49 | 78.66, 78.46 | a92938b5a4794db1811f6cf870fbb8484c8f0c9fcda68993619c8c1d13d70111 |
| fresh | 3771253516 | 57.71, 66.42 | 78.62, 78.72 | bcfdc427761c0e0c6233005c383fda20aef705b7f1ebd83ed2311ac0702818cf |

All four runs earned 1.0. Their paired traces and raw metric vectors matched exactly. The slowest full private gate took 68.49 s, giving 8.76× headroom against 600 s. Times cover the private verification process from interface checks through evaluation. The smoke check and container startup are separate.

## Pooled and regime locks

Margin equals 100 × (1 − loss / ceiling). Worst is the maximum ten-cine loss per axis. Margins across pooled and worst locks span 16.78% to 20.67%. Across all 96 individual regime comparisons they span 16.78% to 27.20%. Grading uses unrounded values.


| Lock | Metric | Limit | Dev | Margin | Fresh | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| Pooled | Image | 0.0284 | 0.02275040 | 19.89% | 0.02293027 | 19.26% |
| Pooled | Fast recovery | 0.0275 | 0.02204881 | 19.82% | 0.02230293 | 18.90% |
| Pooled | Motion | 0.0249 | 0.01993540 | 19.94% | 0.01993128 | 19.95% |
| Pooled | Reference regret | 0.187 | 0.15046776 | 19.54% | 0.15099133 | 19.26% |
| Pooled | Refresh | 0.89 | 0.71482747 | 19.68% | 0.71433105 | 19.74% |
| Pooled | Interval | 0.095 | 0.07624461 | 19.74% | 0.07680881 | 19.15% |
| Worst | Image | 0.0298 | 0.02363994 | 20.67% | 0.02423630 | 18.67% |
| Worst | Fast recovery | 0.0285 | 0.02332438 | 18.16% | 0.02308252 | 19.01% |
| Worst | Motion | 0.0258 | 0.02067969 | 19.85% | 0.02115852 | 17.99% |
| Worst | Reference regret | 0.193 | 0.15599217 | 19.18% | 0.15599348 | 19.17% |
| Worst | Refresh | 0.912 | 0.73111979 | 19.83% | 0.72565104 | 20.43% |
| Worst | Interval | 0.0995 | 0.08088371 | 18.71% | 0.08280387 | 16.78% |

### Dev

| Regime | Image | Fast recovery | Motion | Reference regret | Refresh | Interval |
| --- | --- | --- | --- | --- | --- | --- |
| Mixed contraction | 0.0223265 | 0.0211144 | 0.0200332 | 0.1559922 | 0.7247396 | 0.0754269 |
| Probe drift | 0.0225589 | 0.0217298 | 0.0202759 | 0.1525317 | 0.7115234 | 0.0764049 |
| Hyperdynamic shortening | 0.0220601 | 0.0215047 | 0.0198340 | 0.1477632 | 0.7120443 | 0.0741147 |
| Decorrelating scatter | 0.0236399 | 0.0219368 | 0.0206797 | 0.1533638 | 0.7131510 | 0.0808837 |
| Moving shadow | 0.0222377 | 0.0216822 | 0.0194083 | 0.1455201 | 0.7032552 | 0.0753817 |
| Phase acceleration | 0.0225153 | 0.0223793 | 0.0195520 | 0.1502750 | 0.7311198 | 0.0724355 |
| Lateral correction with leaflet motion | 0.0233076 | 0.0233244 | 0.0198521 | 0.1494154 | 0.7071615 | 0.0764138 |
| Twist and axial recoil | 0.0233039 | 0.0226395 | 0.0198195 | 0.1486165 | 0.7156250 | 0.0788957 |

### Fresh

| Regime | Image | Fast recovery | Motion | Reference regret | Refresh | Interval |
| --- | --- | --- | --- | --- | --- | --- |
| Mixed contraction | 0.0225004 | 0.0215053 | 0.0200072 | 0.1539994 | 0.7128255 | 0.0761545 |
| Probe drift | 0.0227332 | 0.0219844 | 0.0201844 | 0.1559935 | 0.7083984 | 0.0768955 |
| Hyperdynamic shortening | 0.0218243 | 0.0208331 | 0.0195793 | 0.1541957 | 0.7102865 | 0.0730707 |
| Decorrelating scatter | 0.0242363 | 0.0228462 | 0.0211585 | 0.1525064 | 0.7256510 | 0.0828039 |
| Moving shadow | 0.0229153 | 0.0228206 | 0.0193204 | 0.1448669 | 0.7105469 | 0.0775795 |
| Phase acceleration | 0.0229424 | 0.0230825 | 0.0196774 | 0.1514427 | 0.7235026 | 0.0741127 |
| Lateral correction with leaflet motion | 0.0232181 | 0.0226462 | 0.0193033 | 0.1460901 | 0.7032552 | 0.0762965 |
| Twist and axial recoil | 0.0230015 | 0.0226092 | 0.0201549 | 0.1484557 | 0.7201823 | 0.0775573 |

## Control results

| Implementation | Reward | Regimes failed | Pooled failures | Seconds |
| --- | --- | --- | --- | --- |
| r0_winner | 0.0 | 8 | Image, Fast recovery, Motion, Reference regret, Refresh, Interval | 175.29 |
| strong_competent_baseline | 0.0 | 8 | Image, Fast recovery, Reference regret, Refresh, Interval | 58.55 |
| decoupled_or_static | 0.0 | 8 | Reference regret | 46.89 |
| standalone_bypass | 0.0 | No callbacks | Unimplemented posterior | — |
| nop | 0.0 | No callbacks | Unimplemented posterior | — |

| Pooled loss | Limit | Winner | Strong | Static | Oracle |
| --- | --- | --- | --- | --- | --- |
| Image | 0.0284 | 0.08634435 | 0.02983706 | 0.02219154 | 0.02275040 |
| Fast recovery | 0.0275 | 0.10694263 | 0.03029454 | 0.02145726 | 0.02204881 |
| Motion | 0.0249 | 0.06956251 | 0.02297824 | 0.02123734 | 0.01993540 |
| Reference regret | 0.187 | 0.74975773 | 0.30769222 | 0.70753075 | 0.15046776 |
| Refresh | 0.89 | 2.93365072 | 1.09254557 | 0.64062500 | 0.71482747 |
| Interval | 0.095 | 0.42900501 | 0.10868249 | 0.07516891 | 0.07624461 |

| Regime | Strong baseline exceeded ceilings |
| --- | --- |
| Mixed contraction | Image, Fast recovery, Reference regret, Refresh, Interval |
| Probe drift | Image, Fast recovery, Reference regret, Refresh, Interval |
| Hyperdynamic shortening | Fast recovery, Reference regret, Refresh, Interval |
| Decorrelating scatter | Image, Fast recovery, Reference regret, Refresh, Interval |
| Moving shadow | Image, Fast recovery, Reference regret, Refresh, Interval |
| Phase acceleration | Fast recovery, Reference regret, Refresh, Interval |
| Lateral correction with leaflet motion | Fast recovery, Reference regret, Refresh, Interval |
| Twist and axial recoil | Image, Fast recovery, Reference regret, Refresh, Interval |

## Cross-checks

The interface gate covers constant black and white cines, a saturated step, divergent futures, exact prefix equality and a replay after another case. The separate cross_check.py run used one subject from each regime and counted 144 calls each to recover, posterior sampling, belief aggregation, pairwise Gaussian comparison, entropy, selection and projection, with 152 buffer shifts including calibration. A second implementation allowed truncated and overlapping reference neighborhoods and computed all six losses with separate reductions. Agreement was within 7 × 10⁻¹⁶. See cross_check.log.

Changing the refresh weight alone on those same eight subjects gives the following sensitivity check. Each row uses the same perception algorithm.


| Acquisition preference | Image | Fast recovery | Motion | Reference regret | Refresh | Interval |
| --- | --- | --- | --- | --- | --- | --- |
| reference_first | 0.0238242 | 0.0244859 | 0.0194433 | 0.1023285 | 1.4633789 | 0.0789379 |
| balanced | 0.0232471 | 0.0229434 | 0.0200877 | 0.1504079 | 0.6916504 | 0.0774148 |
| refresh_first | 0.0231058 | 0.0232113 | 0.0199951 | 0.1870702 | 0.6394043 | 0.0773587 |

The controls and scoring code are private. The public handoff contains the interface summary and file hashes only.
