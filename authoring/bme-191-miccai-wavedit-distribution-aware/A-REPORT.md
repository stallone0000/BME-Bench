# Round 2 engineering and verification

## Outcome

The archived Round 1 winner scored 1.0 on the prior task. The same files scored **0.0** in Round 2. The oracle passed 89/89 in each of four clean Docker runs. Its 35 accuracy ceilings have 16.90% to 21.71% headroom across development and fresh validation. The peak RSS margin was 19.19% to 19.23%. The slowest oracle verifier ran in 50.09 seconds, giving 10.78× against the inner watchdog and 11.98× against the task timeout.

The Round 1 B report was read in full before editing. This report covers Role A Docker verification on linux/arm64. Independent Role B verification and the next solver gate remain separate. No new frontier solver success rate is inferred from the controls.

## Physical system

The single synthesis task keeps the upstream Haar operators, volume path, signed score and uniform sampler starter. See PROVENANCE.md for source boundaries. A synthetic registered T1 atlas conditions an eight-band velocity service. This is numerical fidelity testing with synthetic phantoms and a surrogate head. It uses no patient data, trained checkpoint or clinical outcome claims.

Three Cartesian shots use changing real receive sensitivities. Previous parity pinning is invalid because each half-field cell contributes with a different gain. Conditioning the anisotropic Gaussian on all available rows produces a singular covariance. Each study loses one free degree of freedom per block at each commit. Fast local confidence feeds a slow slice-coupled response. Both affect velocity. Previous confidence also initializes the next slow state and modulates the conditioning atlas. Candidate and reference commit to separate streams. Neither the future rows nor dense targets enter the worker.

The private Fourier check in records/r2/physics.log compared independent full-resolution sensitivity modulation and FFT line selection against all four block encodings. Maximum discrepancy was 2.67e-15 or less. Replicated slice averaging preserved column sums to 1.78e-15. QR restricted precision and the conditioned covariance agreed within 7.29e-17. Reversing only the slice gradient changed the velocity by RMS 0.00146 to 0.00376. Removing the previous confidence while holding the atlas fixed changed the next images by RMS 4.10e-5 and 3.67e-5. Removing the atlas update changed them by 0.0408 and 0.0478.

## Accuracy and calibration

The oracle uses a QR complement and the eigensystem of the precision restricted to that complement. It integrates standardized free displacements against the Gaussian interpolation measure. Local radial interpolation with a constant trend supplies prediction and delayed correction. The triangular exponential response evolves both risk fields, then the terminal risk is recomputed from interpolated offsets, log variances and corrected states. All three outputs use the same 32 calls.

The reference independently integrates X, H and L directly using 10 + 16 DOP853 steps in warped time with a boundary at 0.9. The 312 versus 624 evaluation comparison advanced both streams independently for 36 development previews. Maximum changes in axis order were 7.04e-10, 1.15e-08, 9.53e-09, 5.2e-10, 9.94e-10. The largest change relative to its regime ceiling was 0.0362%. See records/r2/refine-dev.log.

Calibration used four pairs of study seeds in records/r2/calibration.log, including the development pair (106, 1207). Each ceiling is the mean of the four matching statistics divided by 0.805 and rounded to three significant digits. The RSS cap is 1350 MiB against a pilot sum of about 1090 MiB. The service-call cap, exact data constraints and interface invariants are hard conditions. Headroom for a continuous ceiling is 100 × (1 − measured/ceiling). Only the dummy interface check enters the workspace.

The task digest manifest was written before drawing fresh seeds (946743966, 2747465865). The sole validation override changes the scored seed pair in the grader. The unscored unit and replay fixtures remain the same. The report script checks file hashes, the one-line seed difference, all complete pooled and regime reductions and exact equality of all 88 non-resource cases between repetitions. Interleaved replay error was zero.

| Run | Passed | Reward | Seconds | RSS MiB | RSS margin | 540 s multiple |
|---|---:|---:|---:|---:|---:|---:|
| oracle-dev-1 | 89/89 | 1.0 | 38.42 | 1090.55 | 19.22% | 14.06× |
| oracle-dev-2 | 89/89 | 1.0 | 39.81 | 1090.97 | 19.19% | 13.56× |
| oracle-fresh-1 | 89/89 | 1.0 | 50.07 | 1090.42 | 19.23% | 10.78× |
| oracle-fresh-2 | 89/89 | 1.0 | 50.09 | 1090.66 | 19.21% | 10.78× |

Every regime row uses the maximum over six previews for that axis. Pooled rows use the mean of all 36. The last column is the competent control error divided by the ceiling.

| Statistic | Ceiling | Dev | Margin | Fresh | Margin | Control ratio |
|---|---:|---:|---:|---:|---:|---:|
| standard max intensity | 1.51e-06 | 1.22737e-06 | 18.72% | 1.23991e-06 | 17.89% | 1.242 |
| standard max detail | 0.00012 | 9.73937e-05 | 18.84% | 9.86554e-05 | 17.79% | 1.471 |
| standard max monitor | 1.7e-05 | 1.35422e-05 | 20.34% | 1.36158e-05 | 19.91% | 3.074 |
| standard max memory | 2.38e-06 | 1.90994e-06 | 19.75% | 1.89292e-06 | 20.47% | 0.972 |
| standard max axial | 1.87e-06 | 1.49927e-06 | 19.83% | 1.49393e-06 | 20.11% | 1.316 |
| cortical max intensity | 7e-07 | 5.49872e-07 | 21.45% | 5.66166e-07 | 19.12% | 1.466 |
| cortical max detail | 0.000139 | 0.000112118 | 19.34% | 0.000115275 | 17.07% | 1.813 |
| cortical max monitor | 8.1e-06 | 6.58533e-06 | 18.70% | 6.59553e-06 | 18.57% | 2.670 |
| cortical max memory | 6.51e-06 | 5.34105e-06 | 17.96% | 5.3128e-06 | 18.39% | 2.391 |
| cortical max axial | 7.74e-07 | 6.15624e-07 | 20.46% | 6.40573e-07 | 17.24% | 1.571 |
| focal max intensity | 2.01e-06 | 1.6118e-06 | 19.81% | 1.64287e-06 | 18.27% | 1.146 |
| focal max detail | 0.000133 | 0.000105951 | 20.34% | 0.000109627 | 17.57% | 1.416 |
| focal max monitor | 2.11e-05 | 1.73352e-05 | 17.84% | 1.67235e-05 | 20.74% | 2.966 |
| focal max memory | 2.57e-06 | 2.05473e-06 | 20.05% | 2.09515e-06 | 18.48% | 0.995 |
| focal max axial | 2.48e-06 | 1.96605e-06 | 20.72% | 2.0035e-06 | 19.21% | 1.275 |
| thick max intensity | 1.28e-06 | 1.03448e-06 | 19.18% | 1.02837e-06 | 19.66% | 1.272 |
| thick max detail | 8.61e-05 | 6.91098e-05 | 19.73% | 6.89394e-05 | 19.93% | 1.467 |
| thick max monitor | 1.72e-05 | 1.38439e-05 | 19.51% | 1.36403e-05 | 20.70% | 3.056 |
| thick max memory | 1.92e-06 | 1.54476e-06 | 19.54% | 1.53196e-06 | 20.21% | 0.869 |
| thick max axial | 1.77e-06 | 1.42661e-06 | 19.40% | 1.41283e-06 | 20.18% | 1.339 |
| noisy max intensity | 3.76e-06 | 3.03345e-06 | 19.32% | 3.03595e-06 | 19.26% | 1.115 |
| noisy max detail | 7.36e-05 | 5.93001e-05 | 19.43% | 5.95147e-05 | 19.14% | 0.994 |
| noisy max monitor | 6.61e-05 | 5.28848e-05 | 19.99% | 5.4313e-05 | 17.83% | 1.940 |
| noisy max memory | 1.72e-06 | 1.39513e-06 | 18.89% | 1.40667e-06 | 18.22% | 0.900 |
| noisy max axial | 4.9e-06 | 3.90003e-06 | 20.41% | 3.93734e-06 | 19.65% | 1.114 |
| multiscale max intensity | 2.57e-06 | 2.02609e-06 | 21.16% | 2.08789e-06 | 18.76% | 1.221 |
| multiscale max detail | 0.000121 | 9.66505e-05 | 20.12% | 9.73615e-05 | 19.54% | 1.522 |
| multiscale max monitor | 3.77e-05 | 2.992e-05 | 20.64% | 3.07883e-05 | 18.33% | 1.611 |
| multiscale max memory | 2.62e-06 | 2.10813e-06 | 19.54% | 2.17728e-06 | 16.90% | 2.080 |
| multiscale max axial | 2.55e-06 | 1.99646e-06 | 21.71% | 2.06463e-06 | 19.03% | 1.335 |
| pooled mean intensity | 1.65e-06 | 1.31924e-06 | 20.05% | 1.33858e-06 | 18.87% | 1.213 |
| pooled mean detail | 9.34e-05 | 7.49918e-05 | 19.71% | 7.57784e-05 | 18.87% | 1.479 |
| pooled mean monitor | 2.05e-05 | 1.64664e-05 | 19.68% | 1.66711e-05 | 18.68% | 2.124 |
| pooled mean memory | 2.34e-06 | 1.88661e-06 | 19.38% | 1.89421e-06 | 19.05% | 1.421 |
| pooled mean axial | 2.01e-06 | 1.5994e-06 | 20.43% | 1.61752e-06 | 19.53% | 1.269 |

## Discrimination

A blocked study has no error statistic for its missing commits. Only computed accuracy failures count in the last column.

| Control | Reward | Passed | Failed regimes | Failed measured ceilings |
|---|---:|---:|---:|---:|
| r1_winner | 0.0 | 15/89 | 6/6 | 0/0 |
| adapted_winner | 0.0 | 54/89 | 6/6 | 35/35 |
| strong_competent_baseline | 0.0 | 59/89 | 6/6 | 30/35 |
| decoupled_or_static | 0.0 | 53/89 | 6/6 | 35/35 |
| standalone_bypass | 0.0 | 52/89 | 6/6 | 35/35 |
| nop | 0.0 | 6/89 | 6/6 | 0/0 |

* **r1_winner** comes from transcript dump 67 and the final edit in item 70. Both source SHA-256 digests match the archived winning grader and the new worker preflight. See r2/recover.py and records/r2/recovery.log. All 12 first commits broke the measured-row constraint. Worst endpoint residual per study ranged from 0.21127 to 0.34655 against 1e-9. The original entry points and signed objective ran unchanged. A separate replay with the archived environment and grader passed 82/82 and scored 1.0 in Docker. See records/r2/prior-replay.json.
* **adapted_winner** ports the winner's graded grid, adaptive polynomial forecast, lagged correction and nested Gaussian risk quadrature to the new conditional bridge and both risk equations. See r2/adapt.py. It completed all 36 commits.
* **strong_competent_baseline** uses full conditional geometry, the measured trajectory, five-sample prediction, seven-sample correction, Gaussian product quadrature and a triangular exponential response with interpolated risk. It completed the full path with 32 queries per preview and passed every non-accuracy check.
* **decoupled_or_static** uses the oracle with the previous confidence held fixed at the service while integrating the returned confidence fields.
* **standalone_bypass** gives the analytic one-component posterior bridge and a residual-based confidence estimate with no learned-field calls.
* **nop** leaves the workspace untouched.

## Reproduction and boundaries

The frozen manifest, Docker build log, verifier JSON files and reward logs are in records/r2. The archived replay uses r2/replay.sh. The six controls include the separately run adapted winner. The first standalone run produced a verdict but its outer shell exited with a parsing error after a concurrent wrapper edit. The wrapper-transition files retain this superseded run. The scored standalone evidence is from a clean rerun. The r2/build.sh script uses the requested image tag. From this authoring folder run ./run.sh oracle dev 1 or ./run.sh oracle fresh 1 after the build. Each control name above can replace oracle on development. The r2/docker.sh wrapper sets the two-core limit, all four thread variables, network isolation, automatic removal and an exit trap. The private checks use the existing CPU-capable arm64 imaging stack. The worker communicates through a local socket using typed array frames. File hashes, call accounting, read-only data, probe limits and determinism are verified. Process separation assumes compliance with the documented evaluator-access rules and does not sandbox a hostile root user.

Rerun python3 report.py to audit evidence and regenerate the status and handoff. The pilot files predate final calibration. The files in r1 and the previous B and C reports are historical.
