# Role A verification, Round 2

**Ready for independent Role B review.** The existing B and C reports refer to Round 1. The B report was read in full before editing. The previous task matched the archived task bytes. Earlier authoring material is preserved under r2/previous.

## Scope and source

The solver edits the observation stage for the same four-layer EEG Gaussian branch. The model, 11,656-byte frozen prefix, separately loaded decoder, MIT license and minimal shape and finiteness smoke check are unchanged. The pinned upstream extraction is checked by audit.py. PROVENANCE.md records the research context. The instrument and tolerances are synthetic research stressors. There are no diagnostic claims or new data dependencies.

In Round 1 the pilot and nominal maps constrained the geometry. Here the ocular and muscle fields have drifting projections onto the three cortical columns, with a shared latent posture change. The residual inside the cortical span survives a perfect spatial fit. A private equalizer transient also evades the pilot and can coincide with the physiological response. Independent single-band events can have the same timing. Contact faults, bridge changes, common reference pickup, interference bursts, shared session response and individual resting amplitudes remain. All 16 windows are available offline. The resource constraint is CPU time and combined peak RSS. There is no streaming claim.

Each run uses 12 cohorts with 96 calibration subjects and 512 disjoint query subjects per cohort, for 6,144 scored trials. The six errors are suppression, subject, temporal change, lateralization, reconstruction and quiet. Each has a maximum across the three cohort RMS values in each regime plus an independently pooled RMS over all selected scalars. All comparisons use unrounded values. A score below the ceiling by 100 × (1 − score / ceiling) percent has that much headroom.

## Reference and trade-offs

The reference profiles sensor gains against spectral residuals, estimates posture changes using multiband artifact statistics and accounts for uncertain source energy after projection. It separates private spectral shifts from session effects in calibration, then integrates over uncertain tilt intervals in query trials. The posterior couples rest and response with an activity-dependent covariance. The method consumes only public inputs. See architecture.md.

In results/r2/physics.log the first wet cohort shows the cost of shrinking observations 20% toward the prior. Quiet improves from 0.040939 to 0.033628 while suppression deteriorates from 0.092959 to 0.165256. In the first rapid cohort temporal smoothing improves quiet from 0.041342 to 0.039891 while change deteriorates from 0.055970 to 0.068372. Pooling 20% across hemispheres raises lateralization error from 0.074886 to 0.150247. With the removal gates disabled, reconstruction worsens from 0.043372 to 0.363157. Hooks confirm all four layers execute and both transition generators run 16 times. Independent numerical checks cover the physical invariants and all six score definitions.

## Mechanical discrimination

The Round 1 model was reconstructed from the surviving trajectory writes in VXheFAb. Step 47 and step 65 restore earlier backups. r2/recover.py reproduces the exact installed file in a-controls/r1_winner. The unmodified archive verifier awards 1.0 and all 30 scored cases equal the original Harbor results, including full-precision metrics. The Round 2 installer copies exactly that model. Its failures pass through the frozen decoder and all integrity and resource checks.

The strong control uses the full pilot, graph, iterative gain, reference, outlier, calibration and posterior machinery. It estimates both unknown projections by time-local multivariate ridge and tracks individual tilt with paired band contrasts and temporal medians. The decoupled control uses smooth reciprocal gains and nominal maps. In an initial run its decoded resting estimate crossed the hard bound by 0.0011. The final control clamps both clean estimates to the physiological support before deployment. The unconstrained evidence is in results/r2/uncapped-static. The standalone control uses the full working estimator and replaces the local decoder with direct inversion. All its submitted arrays match the oracle. Its only failure is the prefix check. The nop keeps the unmodified starter.

| Run | Reward | Checks | Cohorts over limit | Failed regimes | Prepare s | Wall s | Combined MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 43/43 | 0/12 | 0/4 | 13.90 | 58 | 1787.2 |
| validation | 1.0 | 43/43 | 0/12 | 0/4 | 11.39 | 39 | 1793.9 |
| repeat-dev | 1.0 | 43/43 | 0/12 | 0/4 | 19.98 | 67 | 1792.4 |
| repeat-validation | 1.0 | 43/43 | 0/12 | 0/4 | 16.07 | 54 | 1790.8 |
| r1_winner | 0.0 | 13/43 | 12/12 | 4/4 | 135.87 | 188 | 1521.8 |
| strong_competent_baseline | 0.0 | 22/43 | 12/12 | 4/4 | 15.10 | 68 | 1769.0 |
| decoupled_or_static | 0.0 | 13/43 | 12/12 | 4/4 | 15.65 | 57 | 1758.0 |
| standalone_bypass | 0.0 | 42/43 | 0/12 | 0/4 | 14.59 | 58 | 1792.5 |
| nop | 0.0 | 18/43 | 12/12 | 4/4 | 1.11 | 40 | 1378.5 |

## Score matrix

Each margin uses the error from its own run. R1 and strong are the two numerical controls. The other controls and exact unrounded results are in results/r2/verified.json.

| Scope and axis | Ceiling | Dev | Margin | Validation | Margin | R1 | Strong |
|---|---:|---:|---:|---:|---:|---:|---:|
| pooled suppression | 0.1337 | 0.108800 | 18.62% | 0.109540 | 18.07% | 0.330300 | 0.176547 |
| pooled subject | 0.0306 | 0.025225 | 17.57% | 0.025727 | 15.92% | 0.167572 | 0.029931 |
| pooled change | 0.0632 | 0.052115 | 17.54% | 0.052146 | 17.49% | 0.113265 | 0.065429 |
| pooled lateralization | 0.0945 | 0.077659 | 17.82% | 0.078288 | 17.16% | 0.185075 | 0.106563 |
| pooled reconstruction | 0.0598 | 0.049116 | 17.87% | 0.049450 | 17.31% | 0.198133 | 0.067262 |
| pooled quiet | 0.0510 | 0.042191 | 17.27% | 0.042008 | 17.63% | 0.095066 | 0.054582 |
| wet suppression | 0.1295 | 0.102274 | 21.02% | 0.100718 | 22.23% | 0.292501 | 0.147669 |
| wet subject | 0.0334 | 0.027186 | 18.61% | 0.028168 | 15.66% | 0.111893 | 0.030480 |
| wet change | 0.0636 | 0.050984 | 19.84% | 0.050547 | 20.52% | 0.102343 | 0.060001 |
| wet lateralization | 0.1003 | 0.079124 | 21.11% | 0.079376 | 20.86% | 0.162290 | 0.099365 |
| wet reconstruction | 0.0637 | 0.051011 | 19.92% | 0.051293 | 19.48% | 0.147783 | 0.064082 |
| wet quiet | 0.0546 | 0.044104 | 19.22% | 0.044800 | 17.95% | 0.085263 | 0.052809 |
| motion suppression | 0.1532 | 0.116539 | 23.93% | 0.118882 | 22.40% | 0.313067 | 0.168843 |
| motion subject | 0.0394 | 0.030547 | 22.47% | 0.032706 | 16.99% | 0.152831 | 0.037156 |
| motion change | 0.0664 | 0.052879 | 20.36% | 0.054917 | 17.29% | 0.110578 | 0.062160 |
| motion lateralization | 0.1057 | 0.083707 | 20.81% | 0.086269 | 18.38% | 0.174248 | 0.106042 |
| motion reconstruction | 0.0707 | 0.054966 | 22.26% | 0.058791 | 16.84% | 0.182781 | 0.071260 |
| motion quiet | 0.0568 | 0.046009 | 19.00% | 0.047512 | 16.35% | 0.092428 | 0.057654 |
| overlap suppression | 0.1320 | 0.106892 | 19.02% | 0.105448 | 20.12% | 0.410690 | 0.188678 |
| overlap subject | 0.0311 | 0.025615 | 17.64% | 0.025644 | 17.54% | 0.270419 | 0.030422 |
| overlap change | 0.0614 | 0.049099 | 20.03% | 0.048615 | 20.82% | 0.131578 | 0.065517 |
| overlap lateralization | 0.0962 | 0.077153 | 19.80% | 0.077099 | 19.86% | 0.240711 | 0.113365 |
| overlap reconstruction | 0.0607 | 0.048334 | 20.37% | 0.048271 | 20.48% | 0.302382 | 0.074273 |
| overlap quiet | 0.0496 | 0.039983 | 19.39% | 0.038993 | 21.39% | 0.115976 | 0.060425 |
| rapid suppression | 0.1693 | 0.138381 | 18.26% | 0.131360 | 22.41% | 0.331201 | 0.231792 |
| rapid subject | 0.0270 | 0.022503 | 16.65% | 0.022246 | 17.61% | 0.111681 | 0.027575 |
| rapid change | 0.0741 | 0.060327 | 18.59% | 0.059050 | 20.31% | 0.114813 | 0.078025 |
| rapid lateralization | 0.1018 | 0.082683 | 18.78% | 0.079813 | 21.60% | 0.167190 | 0.116866 |
| rapid reconstruction | 0.0574 | 0.046521 | 18.95% | 0.045305 | 21.07% | 0.141994 | 0.063081 |
| rapid quiet | 0.0545 | 0.043706 | 19.80% | 0.043506 | 20.17% | 0.095361 | 0.052824 |

## Freeze and reproducibility

Three preliminary holdouts passed the task and were promoted to development for margin calibration. In initial-lock, seed 1894178040 reached 13.35% on motion subject. The next revision changed the motion subject and quiet ceilings. In second-lock, seed 1024394470 reached 11.74% on motion suppression and 13.38% on motion reconstruction. The following revision adjusted motion suppression, lateralization and reconstruction. In third-lock, seed 128204459 gave 24.16% on rapid subject, so its ceiling was tightened from 0.0273 to 0.0270. All three sets of task hashes, limits and complete numerical results are retained. The solution and generator remained fixed across these revisions. The old scores in development folders correspond to earlier caps. See results/r2/lock.log for rescoring at the final limits.

The dev seed is 7331951. The final validation seed 1194469113 was drawn after freezing the task bytes. The validation launcher overrides only the generator seed. Both suites were run twice in separate containers. Every cohort's float32 output digest and every sum of squared errors matched across repetitions. Each run also passed a fresh-worker replay of the last cohort with maximum difference zero. The full range across all 30 dev comparisons is 16.65% to 23.93%. Validation ranges from 15.66% to 22.41%. These measurements describe the recorded suites. A new independently authored generator or a new seed warrants its own audit.

The slowest final oracle verification took 67 seconds against 600 seconds (8.96×). Maximum total prepare time was 19.98 seconds against 240 seconds (12.01×). The largest individual request took 2.60 seconds. Combined peak RSS stayed at or below 1793.9 MiB of 3072 MiB. Docker used the requested linux/arm64 tag, two CPUs, all four thread caps, no networking, 4 GiB memory, automatic removal and an exit trap. See r2/README.md for replay instructions, results/r2/frozen.sha256 and controls.sha256 for the hashes, and PUBLIC-HANDOFF.md for the seven public files. The separately pinned license and upstream checks, syntax, task configuration and identity scan passed.
