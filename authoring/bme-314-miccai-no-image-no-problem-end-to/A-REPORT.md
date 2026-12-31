# Round 1 Role A verification

## Decision

The oracle passed all 17 checks twice on each of two independent seeds. Every one of the five private controls received 0.0. The archived winner and the new sequential baseline completed all 24 GPU batches and breached numeric ceilings in 6 and 6 of six regimes respectively. No model training, network access or patient data is required. The task retains its theme, single-task interface and imaging GPU stack.

## Measurement and scope

This is an offline reduced two-slice short-axis cine phantom. No clinical velocity or diagnostic validity is claimed. The source and scope of the four pinned kernels are documented in PROVENANCE.md. The private audit checks the syntax trees of PatchEmbed, both centered Fourier operators, and CLIPLoss against the upstream checkout. The line embedding is the supplied lossless patch bank. Only retained line tokens, indices and dimensions reach the encoder call. The decoder takes that latent alone. Clean k-space, hard tissue regions and the structural motion target are held by the verifier. All code runs in one worker, so the integrity checks and offline rules assume a cooperative submission and do not provide process isolation.

The generator keeps the original changing radius, approximately area-preserving wall thickening, noncircular surfaces, slice taper, torsion, receive field, phase curvature and partial volume. Complex blood now has its own spatial phase and inflow dynamics. Its partially volumed signal adds coherently to muscle. Alternating readout polarity produces unknown, slice-shared phase and slope terms, with a hidden drift change. Peripheral lines can be mistimed by either cyclic neighbor or corrupted by an extra phase and slope. Even the central band carries polarity mismatch. Individual subjects have their own nuisance draws.

The blood-to-wall phase endpoint replaces absolute volume MAE. It uses the inverse transform of the full predicted spectrum and hidden reference tissue regions. The cyclic slab volume change still measures functional consequences of cavity errors. The paired loss directly invokes upstream symmetric CLIPLoss on frame differences of a structural image at nominal blood signal and the occupancy projection. Fitting signal enhancement as changing anatomy hurts this score and volume changes. Strong smoothing can conceal true motion, while preserving incoherent lines damages phase or missing frequency accuracy. The two hard tissue Dice scores prevent compensation across the endocardial and epicardial boundaries. The worker additionally checks each four-connected interior and eight-connected complement, containment, border clearance, deterministic replay, protected kernels, resource peaks and elapsed time.

## Old winner and new estimator

The winning trial had no exported workspace. recover.py replays the reviewed source edits at trajectory steps 9, 17, 28, 32, 36 and 43 (zero-based) on the archived starter. The preserved files in a-controls/r0_winner have SHA-256 digests `2c39eaae8eab7a54b47817fa1c0570a1a90618e2269563924b1a73b7353a13ca` for encoder.py and `0d6417b120e9a88b4fc00a0fbbbc8545724274f7a37ec2a1809a697630b82580` for heads.py. Their Docker replay earned 1.0 against the archived verifier, matching all six pooled and all 72 per-profile measurements exactly. The same files were copied unmodified for the new trial. It passed all five integrity, replay, topology and resource checks and exceeded every one of the 36 per-regime ceilings and all six pooled limits.

The solution extends this cyclic solver. It initializes polarity from adjacent central projections across slices and fits a residual phase ramp in the same inverse problem as blood amplitude and affine phase, inner and outer angular contours, interface widths, contrast, receive bias and background phase. The Jacobian includes both tissue contributions and derivatives of the observation model. Block-preconditioned updates incorporate cyclic and interslice regularization. Large residuals on outer lines receive robust weights even after phase correction. The reconstructed image is evaluated without the acquisition errors. Connected growth maintains nested tissue masks. No private seeds, regime flags, generator parameters or hidden inputs enter solution code.

## Cohorts and calibration

The evaluation retains 12 distinct profiles and 960 subjects, totaling 15,360 planes per seed. Each of six regimes covers two related profiles and four batches of 40. In profile order the pairs are 01/03 routine and shading, 02/12 eightfold acceleration, 04/05 phase instability, 06/07 remodeling, 08/09 shape and torsion, and 10/11 noisy or compounded five-line scans. Each regime has six mandatory upper bounds. The same six axes also have a stricter pooled requirement. The motion retrieval pool remains 40 in every batch.

Development used seed 42185736. Calibration also used 725816. We observed that the worst single-profile missing error varied between 0.09127 and 0.10385 and pooled related profiles into four-batch regimes before setting ceilings. A preliminary holdout at 3830691550 passed all checks but gave 13.46–14.60% worst margins on four axes. This became additional calibration data. We raised only the individual regime ceilings for cavity, phase, missing signal and motion from 0.01210, 0.01280, 0.114 and 0.0455 respectively. The pre-revision evidence is in runs/r1/preliminary. The final independent seed 2440687406 was drawn after writing the full task checksum manifest. The estimator, profiles and score definitions remained fixed.

## Continuous limits

For each axis the regime row uses the largest score over the six regimes. Headroom is 100 times one minus the ratio of error to limit. The range across the 24 binding measurements is 16.81% to 22.58%. Nonbinding regimes can be easier. Display values are rounded.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | cavity_dice_err | 0.00857 | 0.0069187 | 19.27% | 0.0069333 | 19.10% |
| pooled | myo_dice_err | 0.01261 | 0.0102496 | 18.72% | 0.0100833 | 20.04% |
| pooled | phase_mae_rad | 0.00886 | 0.0071857 | 18.90% | 0.0071118 | 19.73% |
| pooled | dvol_mae_ml | 0.205 | 0.1652578 | 19.39% | 0.1648125 | 19.60% |
| pooled | k_rel_err | 0.083 | 0.0677050 | 18.43% | 0.0661057 | 20.35% |
| pooled | motion_loss_nats | 0.0393 | 0.0314438 | 19.99% | 0.0326939 | 16.81% |
| regime | cavity_dice_err | 0.01243 | 0.0097199 | 21.80% | 0.0100469 | 19.17% |
| regime | myo_dice_err | 0.01795 | 0.0147013 | 18.10% | 0.0142930 | 20.37% |
| regime | phase_mae_rad | 0.01306 | 0.0105546 | 19.18% | 0.0107356 | 17.80% |
| regime | dvol_mae_ml | 0.265 | 0.2141719 | 19.18% | 0.2154375 | 18.70% |
| regime | k_rel_err | 0.1175 | 0.0929418 | 20.90% | 0.0913726 | 22.24% |
| regime | motion_loss_nats | 0.0466 | 0.0360781 | 22.58% | 0.0361719 | 22.38% |

## Docker controls

| Control | Reward | Cavity | Wall | Phase | Change | Missing | Motion | Regimes over cap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| r0_winner | 0.0 | 0.137168 | 0.360811 | 0.329552 | 1.638563 | 1.248440 | 1.851900 | 6 |
| strong_competent_baseline | 0.0 | 0.014140 | 0.025926 | 0.048604 | 0.274641 | 0.209727 | 0.057112 | 6 |
| decoupled_or_static | 0.0 | 0.159661 | 0.265896 | 0.382558 | 1.874180 | 0.992417 | 3.688880 | 6 |
| standalone_bypass | 0.0 | — | — | — | — | — | — | — |
| nop | 0.0 | — | — | — | — | — | — | — |

All three numerical controls passed the five non-accuracy checks. The strong sequential control calibrates both offset and slope per gate using the central projections from both slices. It then fits the two-compartment blood model and full cyclic contour and receive model with robust peripheral handling. It holds its initial calibration fixed during inversion. The static control shares measured frequencies over time and estimates circular contours from the resulting magnitude. The standalone control supplies a dense zero-fill predictor outside the required interface. It and the untouched starter both reach the unimplemented encoder, which the worker records as a failed case.

| Regime | Axes over cap for archived winner | Axes over cap for sequential control |
|---|---|---|
| routine_and_shading | cavity_dice_err, myo_dice_err, phase_mae_rad, dvol_mae_ml, k_rel_err, motion_loss_nats | myo_dice_err, phase_mae_rad, k_rel_err |
| eightfold_acceleration | cavity_dice_err, myo_dice_err, phase_mae_rad, dvol_mae_ml, k_rel_err, motion_loss_nats | cavity_dice_err, myo_dice_err, phase_mae_rad, dvol_mae_ml, k_rel_err, motion_loss_nats |
| phase_instability | cavity_dice_err, myo_dice_err, phase_mae_rad, dvol_mae_ml, k_rel_err, motion_loss_nats | myo_dice_err, phase_mae_rad, k_rel_err |
| remodeling | cavity_dice_err, myo_dice_err, phase_mae_rad, dvol_mae_ml, k_rel_err, motion_loss_nats | myo_dice_err, phase_mae_rad, k_rel_err, motion_loss_nats |
| shape_and_torsion | cavity_dice_err, myo_dice_err, phase_mae_rad, dvol_mae_ml, k_rel_err, motion_loss_nats | myo_dice_err, phase_mae_rad, k_rel_err |
| five_line_low_quality | cavity_dice_err, myo_dice_err, phase_mae_rad, dvol_mae_ml, k_rel_err, motion_loss_nats | cavity_dice_err, myo_dice_err, phase_mae_rad, dvol_mae_ml, k_rel_err, motion_loss_nats |

## Determinism and execution

Both repeats match every recorded batch, regime and pooled metric for their respective seeds. The delayed first-input replay has zero maximum difference on all three outputs. The slowest full worker took 106.168 s against the 550 s cutoff, giving 5.18× headroom. The external verifier timeout is 600 s.

| Run | Reward | Seconds | Peak reserved MiB | Peak RSS MiB | Combined MiB |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 105.929 | 458.0 | 2245.43 | 2703.43 |
| dev2 | 1.0 | 106.168 | 458.0 | 2251.63 | 2709.63 |
| fresh1 | 1.0 | 101.398 | 458.0 | 2249.11 | 2707.11 |
| fresh2 | 1.0 | 102.758 | 458.0 | 2233.86 | 2691.86 |

The harness uses the requested ARM64 image tag with one GPU on this host, two CPUs, all four thread settings at two, a 4 GiB cgroup, no network and disposable named containers. Runs use the real test.sh entry point. Logs, worker reports, the seed and SHA-256 manifest are under runs/r1. The two threads per library were set explicitly on each manual Docker run. The private arithmetic checks cover valid and invalid topology, phase wrapping and zero signal, cyclic differences, Dice, missing-frequency error, paired retrieval, token ordering and the acquisition mask across all profiles. The public smoke checks schema only. Run gate to rebuild and repeat the controls and oracle pairs. These are Role A manual Docker runs. Independent Harbor verification belongs to Role B. Existing B and C reports describe Round 0.
