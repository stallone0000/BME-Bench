# Role A verification after independent chirp repair

The original independent chirp control passed 66/66 in runs/reproduction.log. Its two Python sources were preserved byte for byte. The new acquisition schedule retains the same 48 seeded cameras and pulse trajectories. Each complete loss now lasts 12–21 frames, up from 4–10. At a six-frame delay some predictions must span much of a beat without a fresh sample. The public upper bound is 30 frames. All five errors are scored both per regime and pooled. The former limits were too permissive even for short-window estimates.

## Measurement path

Each run processes 40,320 RGB exposures at 30 Hz. A private parent checks the workspace firmware digest and uses an identical copy of the released spatial softmax, weighted feature sum, backward difference and causal gated residual. Separate unprivileged workers exchange single observations and results through pipes. An unchanged submission cannot supply the required logits and telemetry. The spectral projection from the editable tracker initializes the reference carrier. Half the recordings drive three semi-implicit damped tissue modes. The remainder calibrate tracking on direct harmonic pulses. See PROVENANCE.md for line references.

The reference eliminates one unknown pulse intercept per frame from a joint weighted optical calibration. It tilts a capped spatial distribution to preserve the estimated common signal. Concentrating mass reduces interference but makes the mixture noisier. After inverting the firmware residual, a shared phase and frequency state drives changing harmonic amplitudes. A six-frame covariance update reconciles the delayed waveform and trailing rate. The estimator must balance noise suppression against rapid changes and prediction through loss. It has no access to private seeds or row identities.

## Verification

Build with `docker build -t bmebench-a-bme-101-cvpr-phase-net-physics-grounded-ha:dev tasks/bme-101-cvpr-phase-net-physics-grounded-ha/environment` from the benchmark root. From this directory run `bash check.sh`, `bash gate.sh oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline independent_chirp hybrid short-window robust_chirp` and `python3 report.py`. The check verifies the camera domain, full rank, visible interference floor and standardized noise for all 48 recordings, plus eight prefix comparisons and an independent numerical reconstruction of the firmware. Logs are in runs/. Fresh ARM64 CPU containers use two cores, no network and a 3 GiB cgroup limit with swap disabled. No GPU is needed. The 600 s budget gives 21.45× the slower oracle verifier time. Both runs produced identical unrounded scores.

Each full evaluation has 65 continuous checks and one binary interface check. Shape, numeric type, finiteness, logit bounds, the 0.16 weight cap, pulse and bpm ranges and completion within memory and time limits are mandatory. Both oracles passed all hard checks. Percentage headroom does not apply to binary checks. An interface exit at frame zero stops scoring. The memory watchdog samples process PSS every 150 ms and can miss transient peaks. The table uses cgroup peak memory. Process separation is not a malicious-code sandbox. These findings apply to deterministic phantoms. There was no clinical validation or frontier model trial.

| Run | Passed | Failed | Reward | Seconds | Peak MiB | Pooled misses | Rows missing ≥2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| oracle1 | 66 | 0 | 1.0 | 27.978 | 993.29 | none | 0 |
| oracle2 | 66 | 0 | 1.0 | 21.716 | 993.3 | none | 0 |
| nop | 0 | 1 | 0.0 | 2.026 | 859.27 | unscored | unscored |
| standalone_bypass | 0 | 1 | 0.0 | 2.107 | 873.56 | unscored | unscored |
| decoupled_or_static | 1 | 65 | 0.0 | 12.178 | 990.66 | IPSRB | 12 |
| strong_competent_baseline | 1 | 65 | 0.0 | 25.713 | 991.55 | IPSRB | 12 |
| independent_chirp | 1 | 65 | 0.0 | 26.568 | 992.01 | IPSRB | 12 |
| hybrid | 14 | 52 | 0.0 | 48.164 | 1000.27 | PSRB | 12 |
| short-window | 1 | 65 | 0.0 | 27.948 | 1016.71 | IPSRB | 12 |
| robust_chirp | 1 | 65 | 0.0 | 21.913 | 992.54 | IPSRB | 12 |

The nop and standalone controls leave the two required entry points untouched. The static control lacks adaptive tracking. The strong baseline combines robust color regression, adaptive spatial weighting and regularized chirp tracking. The independent chirp uses recursive site calibration and three-harmonic local nonlinear fitting. The hybrid pairs that tracker with the oracle spatial module to isolate temporal discrimination.

I, P, S, R and B denote regional interference, pulse, slope, rate and blackout respectively. Each cell lists failed axes.

| Row | decoupled_or_static | strong_competent_baseline | independent_chirp | hybrid | short-window | robust_chirp |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R02 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R03 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R04 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R05 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R06 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R07 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R08 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R09 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R10 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R11 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| R12 | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |
| pooled | IPSRB | IPSRB | IPSRB | PSRB | IPSRB | IPSRB |

## Oracle value / ceiling (headroom)

Limits were frozen at 1.22 times the development oracle rounded to four decimals. Headroom is 100 × (1 − value / ceiling). Comparisons use unrounded values.

| Row | Regional | Pulse | Slope | Rate | Blackout |
| --- | --- | --- | --- | --- | --- |
| R01 | 0.0383081 / 0.0467 (17.97%) | 0.0104183 / 0.0127 (17.97%) | 0.0055604 / 0.0068 (18.23%) | 0.1156695 / 0.1411 (18.02%) | 0.0255601 / 0.0312 (18.08%) |
| R02 | 0.0382967 / 0.0467 (17.99%) | 0.0168021 / 0.0205 (18.04%) | 0.0093338 / 0.0114 (18.12%) | 0.1301178 / 0.1587 (18.01%) | 0.0388510 / 0.0474 (18.04%) |
| R03 | 0.0372752 / 0.0455 (18.08%) | 0.0121999 / 0.0149 (18.12%) | 0.0080314 / 0.0098 (18.05%) | 0.0970520 / 0.1184 (18.03%) | 0.0290466 / 0.0354 (17.95%) |
| R04 | 0.0385200 / 0.0470 (18.04%) | 0.0227601 / 0.0278 (18.13%) | 0.0103003 / 0.0126 (18.25%) | 0.1890129 / 0.2306 (18.03%) | 0.0601588 / 0.0734 (18.04%) |
| R05 | 0.0377023 / 0.0460 (18.04%) | 0.0118907 / 0.0145 (18.00%) | 0.0088440 / 0.0108 (18.11%) | 0.0911891 / 0.1113 (18.07%) | 0.0255603 / 0.0312 (18.08%) |
| R06 | 0.0372946 / 0.0455 (18.03%) | 0.0158956 / 0.0194 (18.06%) | 0.0081314 / 0.0099 (17.86%) | 0.1197781 / 0.1461 (18.02%) | 0.0430591 / 0.0525 (17.98%) |
| R07 | 0.0376136 / 0.0459 (18.05%) | 0.0107686 / 0.0131 (17.80%) | 0.0055181 / 0.0067 (17.64%) | 0.1103978 / 0.1347 (18.04%) | 0.0252570 / 0.0308 (18.00%) |
| R08 | 0.0373894 / 0.0456 (18.01%) | 0.0115235 / 0.0141 (18.27%) | 0.0096920 / 0.0118 (17.86%) | 0.0848611 / 0.1035 (18.01%) | 0.0224399 / 0.0274 (18.10%) |
| R09 | 0.0391669 / 0.0478 (18.06%) | 0.0178794 / 0.0218 (17.98%) | 0.0070970 / 0.0087 (18.43%) | 0.1776803 / 0.2168 (18.04%) | 0.0463242 / 0.0565 (18.01%) |
| R10 | 0.0387046 / 0.0472 (18.00%) | 0.0149615 / 0.0183 (18.24%) | 0.0091277 / 0.0111 (17.77%) | 0.1053061 / 0.1285 (18.05%) | 0.0377714 / 0.0461 (18.07%) |
| R11 | 0.0382193 / 0.0466 (17.98%) | 0.0155086 / 0.0189 (17.94%) | 0.0110296 / 0.0135 (18.30%) | 0.1015937 / 0.1239 (18.00%) | 0.0371121 / 0.0453 (18.07%) |
| R12 | 0.0396554 / 0.0484 (18.07%) | 0.0181021 / 0.0221 (18.09%) | 0.0149544 / 0.0182 (17.83%) | 0.1116829 / 0.1363 (18.06%) | 0.0403639 / 0.0492 (17.96%) |
| pooled | 0.0381773 / 0.0466 (18.07%) | 0.0153086 / 0.0187 (18.14%) | 0.0092930 / 0.0113 (17.76%) | 0.1195284 / 0.1458 (18.02%) | 0.0388640 / 0.0474 (18.01%) |

## Pooled comparison

| Run | Regional | Pulse | Slope | Rate | Blackout |
| --- | --- | --- | --- | --- | --- |
| oracle1 | 0.03817725 | 0.01530862 | 0.00929303 | 0.11952843 | 0.03886400 |
| decoupled_or_static | 0.21302951 | 0.32810529 | 0.11521972 | 2.14755437 | 1.00762944 |
| strong_competent_baseline | 0.12044353 | 0.04057249 | 0.01717141 | 0.22966205 | 0.09159284 |
| independent_chirp | 0.13912506 | 0.03090254 | 0.01386964 | 0.20439276 | 0.07380565 |
| hybrid | 0.03817725 | 0.03107666 | 0.01402977 | 0.20612480 | 0.07370295 |
| short-window | 0.15596565 | 0.05023187 | 0.02182163 | 0.55155103 | 0.11769463 |
| robust_chirp | 0.12226618 | 0.04523950 | 0.01964192 | 0.28986285 | 0.09733720 |
