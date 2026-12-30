# Role A hardening report, Round 2

## Task and source boundary

The single task still calibrates a paced ECG simulator to supervise a latent denoiser on ARM64 CPU. I read the full prior B report before editing and checked the pinned upstream checkout and trainer. See PROVENANCE.md for the private source map. A syntax-tree comparison against the upstream checkout confirms both decoder classes and interlead_constraint_loss. The public engine, plant, decoder, frontal kernel, package initializers and starter trainer match Round 1 byte for byte. The supplied denoising schedule, actual MiniDecoderMSE forward call, Euler voltage dynamics, six parent identities, 16 spectral pairs and all three gradients remain on the scored path. The new acquisition mechanics are synthetic research phantoms. There is no patient data or clinical validation claim.

## Mechanical reproduction

The exact two winning modules are in a-controls/r1_winner/utils. I recovered the initial writes and all subsequent edits from the archived trial transcript. The recovery script and SHA256SUMS are beside the files. The install script copies both files unchanged. The archived replay in runs/r2/recovery/evidence.log reproduced every regime, pooled and boundary value in the winning trial at 40/40 and reward 1.0. In the new task the same modules pass the integrity, interface, replay, physical and gradient checks. Their quantitative errors independently fail in every regime. The cause is testable without changing the trainer or forcing an interface break. Sorting by challenge and fitting a single state to all ten rows loses the paced time course, while treating recorder chest rows as point sources misses respiratory movement and spatial averaging.

The private counterfactual.sh check reverses just segment 10 of enrollment in subject 0 of each regime while holding all recordings and other inputs fixed. The old winner returns exactly the same query voltages both times. These are diagnostic paired differences in µV with no extra score gate. See runs/r2/counterfactual.log.

| Regime | True RMS change | Winner RMS change | Oracle RMS change | Oracle RMS error of change |
|---|---:|---:|---:|---:|
| Cable reseat | 60.174 | 0 | 57.131 | 4.256 |
| Slow front end | 107.044 | 0 | 105.117 | 5.155 |
| Motion dropout | 55.870 | 0 | 59.958 | 6.138 |
| Axis excursion | 80.554 | 0 | 79.527 | 4.292 |

## Coupled system

Each of the 384 subjects has five visits and 55 ordered conditioning segments. Each visit contains ten observed states followed by an unrecorded provocation. Four slow response modes have distinct unknown gains and relaxation times shared across visits. They change normalized amplitudes, challenge sensitivities, centers and widths before the nonlinear voltage recursion. The resting state also evolves with correlated and independent innovations. The endpoint response persists into the next panel. The current estimate is copied and used for clean paired challenge readouts and training before any next visit is released. A 5800-double handoff and A → B → A replay cover state isolation. The oracle carries at most 5734 values.

A moving strip has a normalized finite footprint over chest sites before disconnection, in addition to the unknown limb terminal permutation and imbalance of the chest reference. Enrollment fixes the strip offset and cable assignment. Cable reseat emphasizes displacement and swaps, Slow front end emphasizes lag and stronger high-pass distortion, Motion dropout combines larger excursions with lost channels and steps, and Axis excursion amplifies correlated physiological changes. Physical limits and all six error axes apply throughout the actual regimes. The old separate loose boundary thresholds are gone. The outer challenge difference uses an identical query clock to isolate response. A separate decoder instance supplies the reference graph. The input mutation checks run at every visit.

The oracle fits the resting coordinates and eight log response parameters together, carries their joint uncertainty, and recomputes response histories for each proposed relaxation time. It differentiates the moving spatial weights, pole response, paced morphology and jitter. It compares cable layouts against the current forecast and refines plausible assignments with the full acquisition fit. The first pilot exposed an unstable enrollment linearization. Seeding the amplitudes before timing and susceptibility refinement resolved the physical failures. I expanded both development panels from 36 subjects per regime to 72, retaining the initial draws, and corrected a missed cable reversal under a large axis excursion. Both expanded panels passed, but under load their 159.46 and 164.35 second wall times exceeded the initial 150 second target.

## Cohort sizing and calibration

The initial 48-subject freeze passed the development and unseen 90533271 panels, with two Cable reseat margins just above target (24.41% response and 24.49% guidance). The next 48-subject freeze applied a uniform 21% maximum development allowance. It passed the development and unseen 37200847 panels, with five unseen margins outside the requested band (13.19–26.62% overall) and a 152.72 second development wall time. See runs/r2/first-freeze and second-freeze for the original limits and diagnostics.

To reduce sampling variation the scored workload now has 96 subjects per regime. I doubled the corresponding verifier timeout to 1200 seconds, keeping the same 0.625 seconds per scored visit as in Round 1, on two CPUs. The 300 second oracle target includes interpreter startup, replay, training validation and recording results. No subjects were ranked or selected by score. The expanded development panel extends root 4168209 in generation order. The independent panel substitutes only root 73149286. Both passed every check on first exposure, with a maximum 26.16% margin and concurrent wall times of 316.01 and 299.78 seconds under heavy host load. Receipts are retained in runs/r2/expanded.

For the final freeze, limits.py reads only the full development cohort measurement in runs/r2/expanded/dev1. It divides the errors by 0.815 at regime level and 0.825 at pooled level before rounding. I used the earlier validation results to review the spread of headroom and select a single allowance for all regime axes. The held-out cohort was unseen when first run and is replayed after the ceiling revision. No fit, subject, generation rule, training computation or metric changed between the expanded and final runs. A separate post-freeze check in repeat_capture.sh uses seed 88161507 for fresh recorder noise, steps, bursts, baseline, missingness and gradient probes on the same development physiology. It checks repeated measurements within a fixed population. It passed every ceiling, with one supplemental margin below the 15% target. Late error for Cable reseat was 5.53470 µV against 6.457 µV (14.28%). I retained the common calibration rule and the full result. The supplemental run is listed separately. After freezing all files I ran a completely new population at root 63617429 using confirm.sh. It passed all 36 checks. Ten of the 30 margins were outside the target band, including eight below 15%. I therefore fixed a further three independent validation roots in validation.sh and ran all three on exactly the same task. All four independent post-freeze results are included below. No new panel was used to revise ceilings.

The audit checked all 3840 scored visits in the two populations, plus rate and spatial sensitivity derivatives at representative visits. All six cable orders occurred. The two panels contained 793 and 805 double outages, and 743 and 731 triple outages respectively. See runs/r2/audit.log. The zero-input smoke passed in the final starter image and after installing the oracle.

## Frozen Docker results

These are complete shell times and summed peak RSS in MiB. All runs used the same image, two CPUs, 4 GiB, no network and the requested four thread environment settings. The test shell pins one numerical thread per worker. For serial timing, timing.sh runs one container at a time on the high-capacity CPU cluster (eligible CPU IDs 5–9 and 15–19, Docker quota two cores). It records cpu.max, effective affinity, CPU usage and wall time. The slowest of these timed oracle runs took 252.043 s, leaving 4.76× under 1200 s. In the unrestricted-affinity concurrent stress runs the slowest took 322.872 s (3.72×). These contended runs did not all reach 4×. All core and control receipts are retained. Peak oracle RSS was 1822.85 MiB under the 3072 MiB cap. Each pair reproduced every per-subject and aggregate value exactly. Each pooled ceiling is strictly below the mean of its four regime ceilings.

| Run | Reward | Checks | Failed regimes | Voltage | Slew | Response | Late | Outage | Guidance | Seconds | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| timing-dev | 1.0 | 36/36 | 0 | 6.2613 | 0.2917 | 10.5951 | 5.9977 | 8.2386 | 2.1613 | 252.04 | 1822.11 |
| timing-fresh | 1.0 | 36/36 | 0 | 6.2077 | 0.2879 | 10.4250 | 6.0139 | 8.1516 | 2.0959 | 129.32 | 1822.54 |
| timing-confirm | 1.0 | 36/36 | 0 | 6.2828 | 0.2865 | 10.7162 | 6.1259 | 8.1468 | 2.1226 | 159.65 | 1820.32 |
| timing-81247531 | 1.0 | 36/36 | 0 | 6.3227 | 0.2941 | 10.7379 | 6.0936 | 8.3075 | 2.1583 | 126.25 | 1821.48 |
| timing-21894637 | 1.0 | 36/36 | 0 | 6.2299 | 0.2845 | 10.6540 | 6.0492 | 8.1576 | 2.0945 | 133.46 | 1822.85 |
| timing-55906132 | 1.0 | 36/36 | 0 | 6.1614 | 0.2878 | 10.4472 | 5.9465 | 8.1443 | 2.0787 | 125.09 | 1820.75 |
| dev1 | 1.0 | 36/36 | 0 | 6.2613 | 0.2917 | 10.5951 | 5.9977 | 8.2386 | 2.1613 | 305.99 | 1821.02 |
| dev2 | 1.0 | 36/36 | 0 | 6.2613 | 0.2917 | 10.5951 | 5.9977 | 8.2386 | 2.1613 | 322.87 | 1820.93 |
| fresh1 | 1.0 | 36/36 | 0 | 6.2077 | 0.2879 | 10.4250 | 6.0139 | 8.1516 | 2.0959 | 265.18 | 1821.01 |
| fresh2 | 1.0 | 36/36 | 0 | 6.2077 | 0.2879 | 10.4250 | 6.0139 | 8.1516 | 2.0959 | 252.61 | 1819.7 |
| repeat_capture | 1.0 | 36/36 | 0 | 6.2635 | 0.2881 | 10.8121 | 6.0908 | 8.2928 | 2.1263 | 263.13 | 1820.03 |
| r1_winner | 0.0 | 6/36 | 4 | 40.6403 | 2.3808 | 43.4553 | 32.9060 | 43.6479 | 19.1362 | 545.39 | 1966.71 |
| strong_competent_baseline | 0.0 | 18/36 | 4 | 8.1511 | 0.4217 | 12.0829 | 7.4418 | 9.9551 | 3.3502 | 322.05 | 1819.98 |
| decoupled_or_static | 0.0 | 6/36 | 4 | 52.0840 | 2.8743 | 51.6904 | 44.8812 | 66.1615 | 23.5760 | 119.82 | 1818.24 |
| standalone_bypass | 0.0 | 3/36 | — | — | — | — | — | — | — | 45.95 | 1771.12 |
| nop | 0.0 | 3/36 | — | — | — | — | — | — | — | 30.67 | 1770.63 |

The strong comparator fits individual response gains with population time constants. It retains the complete joint morphology covariance, intervention history, timing, artifact handling, moving spatial footprints, cable search and exact trainer. The static comparator holds the full calibrated enrollment endpoint. The standalone control retains the calibration and physical losses but decodes via a differentiable interpolation and feature map. The missing decoder call fails the hook. The untouched starter fails numerical loss checks. Training failures have no waveform aggregates.

| Control | Scope | Voltage | Slew | Response | Late | Outage | Guidance |
|---|---|---:|---:|---:|---:|---:|---:|
| r1_winner | Cable reseat | 35.8411 | 2.1019 | 38.9304 | 29.3005 | 39.1148 | 16.8086 |
| r1_winner | Slow front end | 39.0044 | 2.2547 | 42.1022 | 32.0457 | 41.4980 | 17.6890 |
| r1_winner | Motion dropout | 39.0252 | 2.3057 | 42.0195 | 31.3261 | 42.5100 | 18.1294 |
| r1_winner | Axis excursion | 48.6905 | 2.8609 | 50.7689 | 38.9516 | 51.4686 | 23.9179 |
| strong_competent_baseline | Cable reseat | 7.3811 | 0.3967 | 10.9578 | 6.6345 | 9.1636 | 3.1778 |
| strong_competent_baseline | Slow front end | 7.8065 | 0.3951 | 11.7664 | 7.2213 | 9.4436 | 3.1066 |
| strong_competent_baseline | Motion dropout | 8.5716 | 0.4366 | 13.0447 | 7.8984 | 10.5412 | 3.3276 |
| strong_competent_baseline | Axis excursion | 8.8454 | 0.4584 | 12.5628 | 8.0132 | 10.6721 | 3.7889 |
| decoupled_or_static | Cable reseat | 44.7052 | 2.4836 | 44.8333 | 38.5358 | 56.5010 | 20.8176 |
| decoupled_or_static | Slow front end | 51.9744 | 2.8274 | 52.4378 | 45.3060 | 65.4615 | 22.7715 |
| decoupled_or_static | Motion dropout | 48.3246 | 2.7184 | 48.4488 | 40.7469 | 60.3304 | 21.8996 |
| decoupled_or_static | Axis excursion | 63.3317 | 3.4678 | 61.0417 | 54.9363 | 82.3530 | 28.8155 |

## Oracle margins

Parentheses give 100 × (1 − error / ceiling) before rounding. Voltage, Response, Late and Outage are in µV, Slew in mV/s and Guidance in percent. Across the development and validation replays all 60 comparisons lie between 15.91% and 23.54%. The four post-freeze populations give 384 independent subjects in each regime. The 30 validation means span 15.99% to 22.43% headroom. Individual populations vary more. Of the 120 independent seed-level comparisons, 11 fall outside 15–24%. Their full range is 11.12% to 25.21%. The means characterize expected performance. No individual result is replaced by a mean for scoring. See A-STATUS.json for the per-seed exceptions.

| Panel | Scope | Voltage | Slew | Response | Late | Outage | Guidance |
|---|---|---:|---:|---:|---:|---:|---:|
| dev1 | Pooled | 6.26130 (17.50%) | 0.29166 (17.49%) | 10.59514 (17.50%) | 5.99769 (17.50%) | 8.23857 (17.50%) | 2.16126 (17.51%) |
| dev1 | Cable reseat | 5.71286 (18.50%) | 0.28765 (18.49%) | 9.68395 (18.50%) | 5.26238 (18.50%) | 7.57959 (18.50%) | 2.17499 (18.51%) |
| dev1 | Slow front end | 6.13340 (18.50%) | 0.28066 (18.51%) | 10.42181 (18.50%) | 5.93464 (18.50%) | 8.02142 (18.50%) | 2.09812 (18.49%) |
| dev1 | Motion dropout | 7.05049 (18.50%) | 0.31757 (18.51%) | 11.90371 (18.50%) | 6.93094 (18.50%) | 9.22353 (18.50%) | 2.23884 (18.50%) |
| dev1 | Axis excursion | 6.14845 (18.50%) | 0.28077 (18.50%) | 10.37110 (18.50%) | 5.86279 (18.50%) | 8.12974 (18.50%) | 2.13310 (18.49%) |
| fresh1 | Pooled | 6.20775 (18.20%) | 0.28788 (18.56%) | 10.42495 (18.83%) | 6.01391 (17.28%) | 8.15162 (18.37%) | 2.09588 (20.00%) |
| fresh1 | Cable reseat | 5.60777 (20.00%) | 0.28011 (20.63%) | 9.44005 (20.55%) | 5.23258 (18.96%) | 7.23286 (22.23%) | 2.07278 (22.34%) |
| fresh1 | Slow front end | 6.14643 (18.33%) | 0.28039 (18.59%) | 10.36545 (18.94%) | 5.94659 (18.34%) | 8.13628 (17.33%) | 2.06460 (19.79%) |
| fresh1 | Motion dropout | 7.12340 (17.66%) | 0.31226 (19.87%) | 12.02680 (17.66%) | 7.15105 (15.91%) | 9.32573 (17.60%) | 2.24529 (18.26%) |
| fresh1 | Axis excursion | 5.95339 (21.08%) | 0.27878 (19.08%) | 9.86752 (22.46%) | 5.72541 (20.41%) | 7.91162 (20.69%) | 2.00087 (23.54%) |
| timing-confirm | Pooled | 6.28275 (17.21%) | 0.28650 (18.95%) | 10.71617 (16.56%) | 6.12591 (15.74%) | 8.14678 (18.42%) | 2.12257 (18.99%) |
| timing-confirm | Cable reseat | 6.08985 (13.13%) | 0.29262 (17.08%) | 10.30382 (13.28%) | 5.73894 (11.12%) | 7.96833 (14.32%) | 2.19816 (17.64%) |
| timing-confirm | Slow front end | 6.39831 (14.98%) | 0.28258 (17.95%) | 11.04082 (13.66%) | 6.27784 (13.79%) | 8.37652 (14.89%) | 2.06771 (19.67%) |
| timing-confirm | Motion dropout | 6.66529 (22.95%) | 0.29452 (24.42%) | 11.45600 (21.57%) | 6.66416 (21.63%) | 8.46381 (25.21%) | 2.15421 (21.58%) |
| timing-confirm | Axis excursion | 5.97757 (20.76%) | 0.27629 (19.80%) | 10.06404 (20.91%) | 5.82270 (19.06%) | 7.77848 (22.02%) | 2.07020 (20.89%) |
| timing-81247531 | Pooled | 6.32271 (16.69%) | 0.29415 (16.79%) | 10.73785 (16.39%) | 6.09363 (16.18%) | 8.30750 (16.81%) | 2.15825 (17.62%) |
| timing-81247531 | Cable reseat | 5.81667 (17.02%) | 0.28394 (19.54%) | 10.07688 (15.19%) | 5.41275 (16.17%) | 7.43931 (20.01%) | 2.10592 (21.10%) |
| timing-81247531 | Slow front end | 6.22811 (17.25%) | 0.28710 (16.64%) | 10.43209 (18.42%) | 6.10089 (16.22%) | 8.43395 (14.31%) | 2.10780 (18.11%) |
| timing-81247531 | Motion dropout | 7.04346 (18.58%) | 0.31503 (19.16%) | 11.91960 (18.39%) | 6.88772 (19.01%) | 9.02022 (20.29%) | 2.26617 (17.50%) |
| timing-81247531 | Axis excursion | 6.20259 (17.78%) | 0.29051 (15.67%) | 10.52283 (17.31%) | 5.97318 (16.97%) | 8.33653 (16.43%) | 2.15312 (17.73%) |
| timing-21894637 | Pooled | 6.22989 (17.91%) | 0.28454 (19.51%) | 10.65401 (17.04%) | 6.04922 (16.79%) | 8.15756 (18.31%) | 2.09448 (20.06%) |
| timing-21894637 | Cable reseat | 5.70437 (18.63%) | 0.28398 (19.53%) | 9.58182 (19.36%) | 5.28985 (18.08%) | 7.32154 (21.27%) | 2.15224 (19.36%) |
| timing-21894637 | Slow front end | 6.03952 (19.75%) | 0.27533 (20.05%) | 10.44672 (18.30%) | 5.89423 (19.06%) | 8.22795 (16.40%) | 2.00151 (22.24%) |
| timing-21894637 | Motion dropout | 7.01963 (18.86%) | 0.29844 (23.42%) | 12.32388 (15.62%) | 6.98982 (17.81%) | 9.09919 (19.60%) | 2.12730 (22.56%) |
| timing-21894637 | Axis excursion | 6.15603 (18.40%) | 0.28041 (18.61%) | 10.26361 (19.34%) | 6.02298 (16.28%) | 7.98155 (19.98%) | 2.09687 (19.88%) |
| timing-55906132 | Pooled | 6.16138 (18.81%) | 0.28779 (18.59%) | 10.44724 (18.65%) | 5.94648 (18.21%) | 8.14429 (18.44%) | 2.07873 (20.66%) |
| timing-55906132 | Cable reseat | 5.67670 (19.02%) | 0.28601 (18.96%) | 9.38734 (21.00%) | 5.24937 (18.70%) | 7.38167 (20.63%) | 2.10012 (21.31%) |
| timing-55906132 | Slow front end | 6.10473 (18.88%) | 0.27840 (19.16%) | 10.37853 (18.84%) | 5.94546 (18.35%) | 8.03319 (18.38%) | 2.02674 (21.26%) |
| timing-55906132 | Motion dropout | 6.79751 (21.43%) | 0.30120 (22.71%) | 11.69802 (19.91%) | 6.81918 (19.81%) | 9.06160 (19.93%) | 2.10289 (23.45%) |
| timing-55906132 | Axis excursion | 6.06658 (19.58%) | 0.28554 (17.12%) | 10.32507 (18.86%) | 5.77190 (19.77%) | 8.10071 (18.79%) | 2.08516 (20.32%) |
| Validation mean | Pooled | 6.24918 (17.65%) | 0.28824 (18.46%) | 10.63882 (17.16%) | 6.05381 (16.73%) | 8.18903 (17.99%) | 2.11351 (19.33%) |
| Validation mean | Cable reseat | 5.82190 (16.95%) | 0.28664 (18.78%) | 9.83746 (17.21%) | 5.42273 (16.02%) | 7.52771 (19.06%) | 2.13911 (19.85%) |
| Validation mean | Slow front end | 6.19267 (17.72%) | 0.28085 (18.45%) | 10.57454 (17.30%) | 6.05461 (16.86%) | 8.26790 (15.99%) | 2.05094 (20.32%) |
| Validation mean | Motion dropout | 6.88147 (20.45%) | 0.30230 (22.43%) | 11.84938 (18.87%) | 6.84022 (19.56%) | 8.91121 (21.26%) | 2.16264 (21.27%) |
| Validation mean | Axis excursion | 6.10069 (19.13%) | 0.28318 (17.80%) | 10.29389 (19.11%) | 5.89769 (18.02%) | 8.04931 (19.31%) | 2.10134 (19.70%) |

## Cleanup

After verification I removed the Round 2 tag and verified that no verification containers remained. See runs/r2/cleanup.log.

## Reproduction

From this authoring directory run `./verify.sh build`, `./repeat_capture.sh`, `./counterfactual.sh`, `./smoke.sh`, `./prove_recovery.sh`, `./audit_round2.sh` and `./verify.sh dev1 dev2 fresh1 fresh2 r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop`. Run `./timing.sh`, `./confirm.sh` and `./validation.sh` separately when other controls are finished. Run `python3 check_results.py` for independent reconstruction, threshold, seed-only diff, determinism, resource and digest checks. The image tag is `bmebench-a-bme-161-iclr-se-diff-simulator-and-experie:r2`. Remove it with `docker rmi -f` after testing. Pilot receipts are separate from the frozen runs in runs/r2. Earlier B and C reports refer to Round 1. The public manifest in PUBLIC-HANDOFF.md covers all 13 agent-visible files.
