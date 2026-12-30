# Round 2 engineering handoff

Task `bme-123-ieeetmc-radarode-an-ode-embedded-d` is ready for independent Role B verification. The prior approval and failed blind replay describe earlier snapshots. The new Harbor checksum is `355d9a6d3d986dfa1d8e7c4e05649266123801f010a6f7439fd00a8e278222cf`.

## What changed

* The old instrument applied a first difference and fixed linear memory. The installed heads already represented a later model. I recovered the interrupted authoring run's forward model, removed its experiment code, and integrated it in `tests/phantom.py` with Role B's regime layout and master seed. The contract now specifies the exact transform, DC and Nyquist treatment, tap crop, drift and state carry, pilot coding, noise and burst laws, dual reflections and pacing. The forward model evaluates drift at every true packet center. Interpolation across drift nodes is an approximation used only for inference.
* The verifier stages the two edits with protected sources. A clean fork server starts each worker without session truth. Only the current acquisition goes over the pipe. The parent copies each fixed-shape result before sending the next epoch. It tests replay and prefix invariance on full simulated acquisitions. The image includes one unscored interface check on arbitrary noise. All scoring fixtures remain private.
* The two cleaned decoder heads estimate temporal features and mechanical state. Pilot calibration jointly estimates gain, delay and phase while rejecting interference. Spatial and spectral noise estimates separate four shared modes, two driven-only modes and receiver bursts. Matched pulses and ordered beat paths initialize an interval-dependent nonlinear fit with orientation, six drift coefficients, coupled echo pairs and cross-boundary state. The reference re-estimates noise and echoes from residuals and revisits ambiguous beats. A final epoch-local timing update detects a narrow alternating interval phase, conditions its pair differences on a uniform interval prior with Gaussian timing uncertainty, and uses disagreement with same-parity morphology to identify a displaced endpoint. The mechanical filter carries the joint packet fit. No family label is exposed. It does not access the grader, seeds, target rows or other sessions.
* The trusted readout applies the pinned upstream PQRST oscillator to both populations, with 199 Euler updates per row and interval-based waveform assembly over all four epochs. The 50-channel 200 Hz input and two mechanical packets follow the signal model. See PROVENANCE.md for scope and exact sources. The simulation makes no clinical performance claim.

## Worker lifecycle and numerical checks

The first two H2 runs each lost one worker exit status after it returned its data. The affected families differed. Concurrent Python process startup and join could both read the fork server status pipe. A lock now serializes process start, join and close while inference remains parallel. No error is waived. See `process-lock.diff` and `before-lock`. The generation, numerical reduction, limits, estimator and inputs are unchanged. The lock was active for all results in the run and control tables, including both native trials. Development, H0, H1 and the controls initially ran on the same inputs and limits before locking. All repeated predictions match exactly. The independent seeds remain tied to the manifest before this change.

`repair-r2/final-audit.log` records byte equality of all six reference modules with the starter, the successful smoke, exact equality to 81 × 200 upstream outputs before and after installation, all 78 public limits, full-spectrum receiver checks and a 16-session independent mechanics check. The latter covered 768 beats, 317 echo pairs and 48 boundary transitions. The numerical comparison of batched and single-session rendering was exact. The archived winner matches Role B's two recovered files byte for byte.

## Calibration and reproducibility

The initial 13 × 6 grid came from eight calibration panels of 160 sessions each (`calibration_r2_results.json`, excluding exploratory late-only metrics). The first validation runs tightened waveform and morphology targets from 20% to 19.5%, with row targets of 18% for Recovery and 19% for Long dense. The archived first revision passed every accuracy test. However, its subsequent panel 1889963327 had 11.50% reserve on Alternans RR and an isolated 217.94 ms displacement. I treated that as a development failure and added the alternating-pair update to **both** the reference and the strong baseline.

Development now includes master seeds 719483621 (Role B's original seed), 3452364507, 1311096215 and 1889963327. `inspect_estimates.py` and `assess.py` record the original fits and apply the final output correction independently of scoring. The exact final task runs on 719483621. For each axis and regime let m and M be the smallest and largest corrected panel means. `tighten.py` uses the minimum of the earlier ceiling, (m+M)/1.60 and m/0.762, rounded to four significant figures. This centers the observed extremes at 20% reserve and limits excess slack. 59 ceilings tightened and 19 stayed unchanged.

The independent stress suite comprises three new balanced panels of 160 sessions. I fixed all three seeds from the first three big-endian 32-bit words of SHA-256 of `before-worker-fix.sha256` after freezing the task physics, solver and limits. `holdout.py` reproduces H0, H1 and H2 with seeds 3578802417, 1741240232 and 1852800986. Each is a separate complete verifier run. The 480-session stress scores weight the unrounded panel means by their regime counts, as for a single concatenated suite. Each panel earned reward 1.0 twice. The panel-level ranges below show sampling variation. The 1,120 session seeds are distinct and disjoint from the eight initial calibration panels. The cloned verifier folders differ only by master seed. No holdout enters the reference, calibration or selection of limits.

Runs use the authorized ARM64 image, no network, two CPUs, 4096 MiB and single-threaded math. The optional GPU was unnecessary. Times below are grader elapsed seconds. RSS is peak session-worker MiB. Maximum whole-container cgroup usage over all recorded final Docker runs was 905.8 MiB. I increased the verifier timeout from 600 s to 1,000 s after the shared host slowed under competing workloads. An earlier replay under concurrent load took 140.96 s after one at 71.918 s on the same panel. The 980 s watchdog precedes the outer timeout. The budget is 9.34× the slowest listed oracle run. Runtime has no score weight. Every accuracy headroom below is 100 × (1 − unrounded mean / limit). Discrete requirements are pass/fail.

| Run | Reward | Checks | Seconds | RSS MiB | Smallest % | Largest % |
| --- | --- | --- | --- | --- | --- | --- |
| Development first | 1.0 | 96/96 | 72.988 | 391.25 | 15.750 | 22.159 |
| Development repeat | 1.0 | 96/96 | 89.029 | 391.62 | 15.750 | 22.159 |
| H0 first | 1.0 | 96/96 | 73.134 | 391.18 | 13.002 | 23.738 |
| H0 repeat | 1.0 | 96/96 | 88.744 | 393.0 | 13.002 | 23.738 |
| H1 first | 1.0 | 96/96 | 70.066 | 390.0 | 14.777 | 26.744 |
| H1 repeat | 1.0 | 96/96 | 86.111 | 392.3 | 14.777 | 26.744 |
| H2 first | 1.0 | 96/96 | 107.105 | 393.86 | 16.648 | 23.556 |
| H2 repeat | 1.0 | 96/96 | 77.984 | 393.76 | 16.648 | 23.556 |
| Harbor oracle | 1.0 | 96/96 | 94.037 | 392.26 | 15.750 | 22.159 |

### Variation across individual holdout panels

The stress comparison uses all 480 sessions. At the 160-session panel level the following cells fall outside the 15–24% design range. All meet the published pass criteria. These observations are retained without further fitting.

| Panel | Regime | Axis | Headroom % |
| --- | --- | --- | --- |
| H0 | Reposition | Peak | 13.002 |
| H1 | Alternans | R | 24.935 |
| H1 | Alternans | Wave | 26.133 |
| H1 | Alternans | Cycle | 25.228 |
| H1 | Alternans | Peak | 25.064 |
| H1 | Reposition | Wave | 24.245 |
| H1 | Reposition | Cycle | 26.053 |
| H1 | Reposition | Peak | 25.785 |
| H1 | Fast | Wave | 24.121 |
| H1 | Fast | Peak | 24.292 |
| H1 | Fast sparse | R | 24.314 |
| H1 | Fast sparse | T | 24.670 |
| H1 | Fast sparse | Peak | 26.744 |
| H1 | Fast dense | Wave | 25.685 |
| H1 | Fast dense | Cycle | 26.112 |
| H1 | Fast dense | Peak | 24.051 |
| H1 | Long sparse | RR | 14.777 |

| Run | Source | Interface and replays | Valid sessions | Separation | Memory |
| --- | --- | --- | --- | --- | --- |
| Development first | 12 | 3 | 160/160 valid | 160/160 passed, min_sep_ms=539.879 | True |
| Development repeat | 12 | 3 | 160/160 valid | 160/160 passed, min_sep_ms=539.879 | True |
| H0 first | 12 | 3 | 160/160 valid | 160/160 passed, min_sep_ms=539.983 | True |
| H0 repeat | 12 | 3 | 160/160 valid | 160/160 passed, min_sep_ms=539.983 | True |
| H1 first | 12 | 3 | 160/160 valid | 160/160 passed, min_sep_ms=539.855 | True |
| H1 repeat | 12 | 3 | 160/160 valid | 160/160 passed, min_sep_ms=539.855 | True |
| H2 first | 12 | 3 | 160/160 valid | 160/160 passed, min_sep_ms=539.898 | True |
| H2 repeat | 12 | 3 | 160/160 valid | 160/160 passed, min_sep_ms=539.898 | True |
| Harbor oracle | 12 | 3 | 160/160 valid | 160/160 passed, min_sep_ms=539.879 | True |

The 7,680 rows in each 160-session panel agree byte for byte between repeats. Native Harbor 0.28.0 matched the development digest. Its nop trial passed 12/96 and earned 0.0. Both trial exception fields are null.

| Panel | Prediction SHA-256 |
| --- | --- |
| Dev | 60039ca17811c1c35f229df44bcaa37b683bdec2bf3cc0facf8e71fac3cad396 |
| H0 | 2a05c032ba12d9ee3a93498579cbffec975c65d700aa611943785b41942005e4 |
| H1 | bb236ce6a29bf17cc734410a0b6f99d674440e23c44f397f8ba881d38a880091 |
| H2 | b79a678039b1e6e09ec78a6dd939a0871572146628ed98203ce10841b5731662 |


## Error means and headroom

Units are ms for R, RR and T, mV for Wave and Cycle and a fraction for Peak. Each cell shows the mean followed by headroom in percent. The limits are in the contract and the exact scores in the receipts.

### Development, 160 sessions

| Regime | Sessions | R | RR | T | Wave | Cycle | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Recovery | 40 | 1.912311 / 19.04% | 2.967923 / 18.75% | 2.158237 / 19.32% | 0.0255706 / 19.59% | 0.005402908 / 19.61% | 0.04915713 / 19.61% |
| Alternans | 40 | 1.506486 / 19.91% | 2.029622 / 20.96% | 1.840552 / 17.80% | 0.02187891 / 19.92% | 0.00546167 / 18.56% | 0.05099425 / 18.73% |
| Reflection | 40 | 1.893237 / 17.69% | 2.947769 / 17.38% | 2.099555 / 19.93% | 0.02636212 / 17.44% | 0.005338212 / 18.98% | 0.04783818 / 19.31% |
| Reposition | 40 | 2.00819 / 20.62% | 3.086125 / 20.19% | 2.266773 / 20.27% | 0.02788984 / 20.52% | 0.005811172 / 20.30% | 0.05368591 / 19.23% |
| Sparse | 80 | 1.771568 / 18.32% | 2.648614 / 19.32% | 2.029284 / 18.83% | 0.02443642 / 18.46% | 0.005234127 / 17.83% | 0.04850291 / 16.99% |
| Dense | 80 | 1.888544 / 20.15% | 2.867105 / 19.33% | 2.153275 / 20.54% | 0.02641432 / 20.75% | 0.005772854 / 20.23% | 0.05233483 / 21.06% |
| Fast | 64 | 1.891591 / 19.02% | 2.875705 / 18.49% | 2.069574 / 18.33% | 0.03211035 / 18.77% | 0.005533633 / 19.05% | 0.0505754 / 18.85% |
| Long | 96 | 1.789033 / 19.59% | 2.679296 / 20.12% | 2.10575 / 19.66% | 0.02096872 / 21.05% | 0.005483396 / 19.31% | 0.05031452 / 19.26% |
| Fast sparse | 32 | 1.834962 / 17.19% | 2.782779 / 16.83% | 2.040561 / 16.13% | 0.03105085 / 17.07% | 0.005260974 / 18.07% | 0.04823772 / 18.79% |
| Fast dense | 32 | 1.948219 / 21.09% | 2.968632 / 19.46% | 2.098586 / 22.16% | 0.03316985 / 21.60% | 0.005806292 / 21.55% | 0.05291308 / 20.97% |
| Long sparse | 48 | 1.729305 / 19.08% | 2.559171 / 21.04% | 2.021766 / 20.15% | 0.0200268 / 20.94% | 0.00521623 / 17.37% | 0.0486797 / 15.75% |
| Long dense | 48 | 1.84876 / 20.17% | 2.799421 / 19.26% | 2.189733 / 19.26% | 0.02191063 / 21.07% | 0.005750562 / 20.45% | 0.05194933 / 21.25% |
| Pooled | 160 | 1.830056 / 19.20% | 2.75786 / 19.24% | 2.091279 / 19.44% | 0.02542537 / 19.79% | 0.005503491 / 19.77% | 0.05041887 / 19.78% |

### Independent, 480 sessions

| Regime | Sessions | R | RR | T | Wave | Cycle | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Recovery | 120 | 1.94591 / 17.62% | 3.003013 / 17.79% | 2.18621 / 18.27% | 0.02603687 / 18.12% | 0.005489417 / 18.32% | 0.04934171 / 19.31% |
| Alternans | 120 | 1.465657 / 22.08% | 1.993496 / 22.37% | 1.783173 / 20.36% | 0.02143881 / 21.53% | 0.005294558 / 21.05% | 0.04978598 / 20.66% |
| Reflection | 120 | 1.811638 / 21.23% | 2.823811 / 20.86% | 2.067131 / 21.16% | 0.02500565 / 21.69% | 0.005185741 / 21.30% | 0.04801804 / 19.01% |
| Reposition | 120 | 2.005812 / 20.72% | 3.072923 / 20.53% | 2.273636 / 20.03% | 0.02816089 / 19.75% | 0.005823108 / 20.13% | 0.05328983 / 19.83% |
| Sparse | 240 | 1.721508 / 20.63% | 2.615776 / 20.32% | 1.984879 / 20.60% | 0.02394724 / 20.10% | 0.005148384 / 19.18% | 0.04679792 / 19.91% |
| Dense | 240 | 1.893 / 19.96% | 2.830846 / 20.35% | 2.170196 / 19.92% | 0.02637387 / 20.87% | 0.005748028 / 20.57% | 0.05341987 / 19.43% |
| Fast | 192 | 1.834819 / 21.45% | 2.753846 / 21.94% | 2.009607 / 20.69% | 0.03103352 / 21.49% | 0.005413091 / 20.81% | 0.04957926 / 20.44% |
| Long | 288 | 1.788877 / 19.60% | 2.702954 / 19.41% | 2.122825 / 19.01% | 0.02124524 / 20.01% | 0.005471616 / 19.49% | 0.05046198 / 19.03% |
| Fast sparse | 96 | 1.706522 / 22.99% | 2.60443 / 22.16% | 1.889641 / 22.33% | 0.02913792 / 22.17% | 0.00504302 / 21.46% | 0.0455136 / 23.38% |
| Fast dense | 96 | 1.963117 / 20.49% | 2.903263 / 21.24% | 2.129573 / 21.01% | 0.03292913 / 22.17% | 0.005783163 / 21.86% | 0.05364492 / 19.87% |
| Long sparse | 144 | 1.7315 / 18.98% | 2.62334 / 19.06% | 2.048371 / 19.10% | 0.02048679 / 19.12% | 0.005218627 / 17.34% | 0.04765413 / 17.52% |
| Long dense | 144 | 1.846255 / 20.28% | 2.782567 / 19.74% | 2.197278 / 18.98% | 0.02200369 / 20.74% | 0.005724604 / 20.81% | 0.05326983 / 19.25% |
| Pooled | 480 | 1.807254 / 20.21% | 2.723311 / 20.25% | 2.077538 / 19.97% | 0.02516055 / 20.63% | 0.005448206 / 20.58% | 0.05010889 / 20.27% |

### Calibration panel checks

The unrefined Alternans RR on 1889963327 was 3.19762 ms. The revised fit on those acquisitions gave 2.07805 ms. These data became development data when the low reserve was diagnosed.

| Calibration seed | Smallest % | Largest % |
| --- | --- | --- |
| 719483621 | 15.750 | 22.159 |
| 3452364507 | 15.266 | 23.164 |
| 1311096215 | 16.282 | 23.211 |
| 1889963327 | 15.521 | 23.795 |

## Development controls

| Candidate | Reward | Checks | Limits | Seconds | R | RR | T | Wave | Cycle | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 12/96 | 0/78 | 1.268 | — | — | — | — | — | — |
| standalone_bypass | 0.0 | 12/96 | 0/78 | 1.787 | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 18/96 | 0/78 | 25.343 | 16.35364 | 12.62288 | 23.10509 | 0.1713174 | 0.04720766 | 0.3600792 |
| strong_competent_baseline | 0.0 | 72/96 | 54/78 | 76.75 | 2.13889 | 3.195659 | 2.363734 | 0.03103019 | 0.006652182 | 0.06218733 |
| r1_winner | 0.0 | 18/96 | 0/78 | 118.935 | 15.808 | 17.39426 | 16.98439 | 0.133838 | 0.03021335 | 0.2324 |

The untouched starter and separate predictor leave the two required methods unimplemented. A dash means no valid session output. The static control calibrates the pilots and uses memoryless inversion. An additional classical tracker with covariance whitening, dynamic programming, fractional packet fitting and state recovery missed all 78 limits even on the looser initial grid (see `classical_tracker/results.json`). The archived Round 1 winning edits previously earned 1.0. In the final replay the same two files produced valid predictions on 160 sessions and failed all 78 limits.

The strongest control uses the same pilot and noise front end as the reference, then a constrained joint fit of drift, all beats, paired reflections and mechanics with line search and up to eight Gauss–Newton iterations. It applies the same final alternating-interval correction as the oracle. It holds the initial spectral model and echo assignments fixed. It satisfies all structural requirements and misses at least two axes in 6 non-pooled regimes. The following table gives its actual means.

| Regime | R | RR | T | Wave | Cycle | Peak | Failed axes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Recovery | 2.338189 | 3.614614 | 2.555372 | 0.03312176 | 0.006961506 | 0.06394518 | Wave, Cycle, Peak |
| Alternans | 1.778671 | 2.287714 | 2.068254 | 0.02662839 | 0.006591633 | 0.06316392 | Peak |
| Reflection | 2.30361 | 3.569678 | 2.473134 | 0.03358055 | 0.006840004 | 0.06420819 | R, RR, Wave, Cycle, Peak |
| Reposition | 2.13509 | 3.310629 | 2.358176 | 0.03079007 | 0.006215586 | 0.05743205 | — |
| Sparse | 1.900549 | 2.867158 | 2.131849 | 0.02706193 | 0.005697374 | 0.05305 | — |
| Dense | 2.377231 | 3.52416 | 2.595619 | 0.03499845 | 0.007606991 | 0.07132466 | R, Wave, Cycle, Peak |
| Fast | 2.289762 | 3.426345 | 2.411612 | 0.04024632 | 0.006945885 | 0.06479139 | Wave, Cycle, Peak |
| Long | 2.038308 | 3.041868 | 2.331815 | 0.0248861 | 0.006456381 | 0.06045129 | — |
| Fast sparse | 2.067868 | 3.135727 | 2.215172 | 0.0359683 | 0.006160962 | 0.05724409 | — |
| Fast dense | 2.511657 | 3.716963 | 2.608052 | 0.04452434 | 0.007730807 | 0.0723387 | R, RR, Wave, Cycle, Peak |
| Long sparse | 1.789002 | 2.688112 | 2.076301 | 0.02112435 | 0.005388315 | 0.05025394 | — |
| Long dense | 2.287614 | 3.395625 | 2.58733 | 0.02864785 | 0.007524446 | 0.07064864 | Wave, Cycle, Peak |
| Pooled | 2.13889 | 3.195659 | 2.363734 | 0.03103019 | 0.006652182 | 0.06218733 | — |

## Evidence

See `repair-r2/freeze.sha256` for every task file and PUBLIC-HANDOFF.md for the 12 public hashes. `repair-r2/run.sh` runs the chosen candidate from a fresh temporary container. Folders `repeat-{dev,h0,h1}` and `locked-{dev,holdout0,holdout1}` record two passes on development, H0 and H1. H2 uses `final-h2a` and `final-h2b`. Controls use `locked-<candidate>`. Each contains results.json, reward.txt and docker.log. The native trials are in `repair-r2/native-final`. Earlier receipts are retained for history. The task has no identifying citations, links, personal or host identifiers, mirrors, symlinks or archives.
