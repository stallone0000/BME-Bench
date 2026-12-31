# Role A engineering review

## Decision and scope

CPU-only, offline, ready for independent review. This task tests when to open a speech gate using unlabeled ECoG. The intended use is evaluation on phantoms. There is no inference about clinical safety or real-patient accuracy, and no measured frontier-agent success rate.

Each run generates 72 calibration and playback pairs. Each pair has 72 s of calibration and 128 s of playback at 1 kHz, with 16 simulated contacts. There are 1,296 calibration trials and 2,304 playback trials. Speech has variable anticipatory recruitment in both grids. Latent contact sets, colored background, movement on overlapping and separate contacts, gain and impedance wander, line harmonics, impulse artifacts, and flagged data loss perturb the observations. Trial clocks and the day split are public. The true speech reference is private. The synthetic protocol reduces the anatomical montage and changes trial duration from the paper.

## Execution evidence

The verifier checks SHA-256 of the fixed local package and the noneditable prefix, then stages only those four modules, including the submitted suffix of local/clustering.py. The parent builds the signals and runs the original common average, high-gamma extraction pipeline and normalization. The child receives an unlabeled day via Session.fit and upstream dilated stacking. It returns a mask used in the calibration score, followed by 12,800 synchronous playback decisions. Only one vector and its inhibit flag are sent before the corresponding bit is read. Extra programs have no dispatch point. The worker runs without root privileges inside the default root container. See PROVENANCE.md for source differences.

The reference estimates cross-grid contact links on detrended activity, projects two spatial coordinates, then alternates temporally penalized path estimation with state-conditioned precision and background updates. It transfers contrast estimates from the inferred states to a rolling causal joint detector with a unilateral nuisance alternative, hysteresis and bounded gain adaptation. A hardware inhibit forces closure and suppresses updates through recovery. The strong control instead fits a seeded five-start Gaussian mixture, iteratively re-estimates a shrinkage discriminant and temporal path, then transfers the fitted projection to a drift-compensated moving window with separate opening and closing levels. The static control uses smoothed all-contact power. The bypass installs the strong detector outside the integrated module and confirms it imports. The untouched and bypass output hashes match.

An independent dynamic program agreed on 100 edit-distance checks. Whole-trial versus 10-sample packet extraction gave maximum absolute error zero. Dilation and initial zero padding passed. An injected opening during inhibition and a fixed dilation change each returned 0.0. See results/audit.log and results/interlock.log. Harbor parsed the task configuration locally. Docker checks used the prescribed ARM64 development tag, network disabled, two CPUs, four thread variables set to two, and a 3 GiB memory and swap limit. No Docker Compose override or extra install is needed.

## Calibration and repeatability

Initial runs with three sessions per condition passed, but validation seed 81129473 had only 11.51% pooled miss margin. The final protocol uses six independent pairs per condition to reduce sensitivity to individual implants. Validation and exploratory runs are excluded from the final holdout. The shipped seed is 427591. The independent seed 170920388 changes only the generator seed, retaining all profiles, interlocks, reference and limits. The private run script uses a temporary copy of tests for the independent run.

Headroom is 100 × (limit − measured loss) / limit. Each worst value is the maximum across the twelve separate ratios for that metric. Per-condition caps apply independently. The fresh worst calibration guard has 24.05% margin, slightly above 24%. All five binding pooled margins on both suites are inside 15–24%. Schema and interlock checks have no allowed violations. All four successful executions produced legal bits on every frame with zero prohibited openings.

| Metric | Pooled limit | Dev | Margin | Fresh | Margin | Cap | Dev worst | Margin | Fresh worst | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Calibration edit (ms) | 129.0 | 104.08179012 | 19.32% | 102.83950617 | 20.28% | 178.0 | 149.16666667 | 16.20% | 135.18518519 | 24.05% |
| Miss fraction | 0.0698 | 0.05430703 | 22.20% | 0.05540305 | 20.63% | 0.096 | 0.07387639 | 23.05% | 0.08055998 | 16.08% |
| False alarm fraction | 0.0298 | 0.02414079 | 18.99% | 0.02374723 | 20.31% | 0.035 | 0.02688077 | 23.20% | 0.02857143 | 18.37% |
| Playback edit (ms) | 159.0 | 127.92100694 | 19.55% | 127.60416667 | 19.75% | 187.0 | 143.85416667 | 23.07% | 150.26041667 | 19.65% |
| Edge error (ms) | 83.0 | 66.43898882 | 19.95% | 66.98969578 | 19.29% | 95.0 | 73.96341463 | 22.14% | 76.37426901 | 19.61% |

The digest covers calibration and playback bytes in order. Times measure the verification loop including synthesis and worker startup. Peak memory uses the container cgroup.

| Run | Reward | Seconds | 600 s / seconds | Peak MiB | SHA-256 of decisions |
|---|---:|---:|---:|---:|---|
| dev-1 | 1.0 | 69.019 | 8.69× | 190.99 | 5e6ac8117310c6f6c5c4077fcb236ce3aaa9cbc7245b2d4ee5d02f6cb456a297 |
| dev-2 | 1.0 | 78.643 | 7.63× | 191.18 | 5e6ac8117310c6f6c5c4077fcb236ce3aaa9cbc7245b2d4ee5d02f6cb456a297 |
| stress-1 | 1.0 | 75.192 | 7.98× | 191.77 | 394b481651deaa8bafccc668a9d7a833b922f5c3922ed2cdedb56b57cc3b3d4b |
| stress-2 | 1.0 | 71.390 | 8.40× | 193.44 | 394b481651deaa8bafccc668a9d7a833b922f5c3922ed2cdedb56b57cc3b3d4b |

## Mechanical controls

Values below follow contract order. A breach count includes conditions exceeding any cap. The last column requires at least two caps exceeded in the same condition. The logs retain full precision.

| Control | Reward | Cal ms | Miss | False alarm | Live ms | Edge ms | Failed pooled axes | Breaches | Multiple |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 1046.79012346 | 1.00000000 | 0.00000000 | 1044.24913194 | 500.00000000 | 4 | 12 | 12 |
| standalone_bypass | 0.0 | 1046.79012346 | 1.00000000 | 0.00000000 | 1044.24913194 | 500.00000000 | 4 | 12 | 12 |
| decoupled_or_static | 0.0 | 488.34876543 | 0.27476049 | 0.09832821 | 573.87586806 | 242.45503160 | 5 | 12 | 12 |
| strong_competent_baseline | 0.0 | 194.58333333 | 0.02891997 | 0.06969993 | 234.69618056 | 112.70782693 | 4 | 12 | 9 |

## Per-condition audit

The last column lists the strong control’s failed caps. The five numeric columns are the development reference. Raw fresh and control rows are in results/.

| Condition | Cal ms | Miss | False alarm | Live ms | Edge ms | Strong control failures |
|---|---:|---:|---:|---:|---:|---|
| 0 Mixed recruitment | 97.87037037 | 0.04593023 | 0.02106082 | 108.75000000 | 62.16463415 | False alarm fraction |
| 1 Weak articulation | 102.96296296 | 0.03806771 | 0.02429552 | 111.66666667 | 60.11494253 | Calibration edit (ms), False alarm fraction, Playback edit (ms), Edge error (ms) |
| 2 Competing limb activity | 134.44444444 | 0.07387639 | 0.02112664 | 139.32291667 | 65.63583815 | Calibration edit (ms), False alarm fraction, Playback edit (ms), Edge error (ms) |
| 3 Contact drift | 91.94444444 | 0.05199570 | 0.02340478 | 124.06250000 | 65.50847458 | False alarm fraction |
| 4 Electrode pops | 78.88888889 | 0.04559931 | 0.02537751 | 122.29166667 | 67.32142857 | False alarm fraction, Playback edit (ms), Edge error (ms) |
| 5 Intermittent response | 97.03703704 | 0.07224104 | 0.02348340 | 143.85416667 | 67.58823529 | Calibration edit (ms), False alarm fraction, Playback edit (ms), Edge error (ms) |
| 6 Line harmonic | 92.77777778 | 0.04122902 | 0.02660121 | 121.92708333 | 65.94827586 | False alarm fraction |
| 7 Telemetry loss | 93.51851852 | 0.06651711 | 0.02430941 | 139.06250000 | 73.96341463 | False alarm fraction, Playback edit (ms), Edge error (ms) |
| 8 Low contrast with movement | 149.16666667 | 0.05469667 | 0.02688077 | 137.13541667 | 69.97109827 | Calibration edit (ms), False alarm fraction, Playback edit (ms), Edge error (ms) |
| 9 Compound instability | 115.83333333 | 0.04658477 | 0.02203720 | 113.90625000 | 61.21387283 | Calibration edit (ms), False alarm fraction, Playback edit (ms), Edge error (ms) |
| 10 Breathy gaps | 97.87037037 | 0.06370747 | 0.02513585 | 143.17708333 | 71.16477273 | Calibration edit (ms), False alarm fraction, Playback edit (ms), Edge error (ms) |
| 11 Transient-rich activity | 96.66666667 | 0.05148293 | 0.02605743 | 129.89583333 | 66.87134503 | Calibration edit (ms), False alarm fraction, Playback edit (ms), Edge error (ms) |

## Reproduction

Build from the task directory using `docker build -t bmebench-a-bme-342-journalofneu-real-time-detection-o:dev environment`. In this authoring directory run `./run oracle`, `./run oracle 170920388`, or `./run CONTROL` for each control name above. Each command uses a fresh disposable container. Remove the development tag after use.
