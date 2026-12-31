# Round 2 engineering and verification report

## Scope

The task remains one offline wrist signal recovery problem. The upstream supervised walking, chair rise and drinking activities enter through the four-channel watch extractor and within-person feature merge. The source record and commit are in PROVENANCE.md. The filter design, filtering, autocorrelation and merge functions match upstream syntax trees (r2/source.log). The independent scalar check in r2/scalar_check compared the XYZ operator, eligible counts and all six window readouts against the supplied kernels at both rates in all four regimes. The r2/geometry_check audit isolated each mode on 96 contact trajectories. Unit lengths, angular separation and inclination stayed in bounds. The largest component of the combined vibration normal to its moving contact plane was below 4e-16 m/s². No patient data or clinical labels enter the task.

The phantom adds two simultaneous shear drives with independent sweeps, phases, movement modulation and second-harmonic interruptions. Their contact plane moves with grip. Its mounting inclination is shared across activities up to load and drift. A single local harmonic line leaves another nuisance component in the wrist estimate. A strong projection in the wrong direction can preserve intensity while failing the transverse readout. Suppression of weak amplitudes trades quiet error against active recovery and transition autocorrelation. Q is computed per window on a log scale so repeated low-level errors contribute even in the presence of isolated large impacts.

The private reference retains the starter window analysis and merge. It estimates a common axis from confidence-weighted contact normals, pools frequency evidence, tracks activity-specific ridges and fits two varying transfer coefficients jointly with a complex envelope. It uses sustained coherence to distinguish contact bursts from bouts and restores filter phase. It approximates tremor by its shared major line, so independent drift and quadrature still produce directional error. The signal analysis and banded least-squares machinery adapt parts of the previous winning implementation. No simulator state or regime labels enter inference. The resource constraint is combined peak RSS. The contract permits offline processing within the triplet.

## Mechanical comparison

The previous winner was recovered from 19 workspace edits in the successful trial. r2/winner_check.py checks the reconstruction against the recorded command stream, replays the edits with relocated scratch files, compares both final modules byte for byte and checks all 25 full-precision values and window counts against the original result. The archived verifier gave 1.0 on 57/57 checks. The same installed file hashes appear under r2/parity and r2/r1_winner. The release replay passed all 32 non-readout checks and failed all 30 readout limits.

The upgraded heuristic shares the phase-aware analysis and robust common inclination fit. It tracks local plane projectors through dropouts, applies a distortionless beam, tracks a pooled frequency ridge and gates the estimated envelope against local background. It met every non-Q readout and missed all five Q limits. This comparison demonstrates a quiet-interval failure, without claiming every projection method will fail. The static control uses per-activity bandpass, PCA and gating. The standalone control runs the reference through alternate imports, passes smoke and fails integration. A separate direct comparison in r2/bypass_compare confirmed exact equality with the oracle on eight full triplets spanning all four regimes at both rates. The unmodified starter lacks reconstruction. No control is rejected by name.

## Release runs

Every row uses the same tagged ARM64 Docker image, two CPUs, two threads per specified math backend and disabled networking. Logs, installed hashes, results and rewards are in r2 under each row name. The normal verifier processes 1,024 triplets or 82,944 overlapping windows. Failed integration stops numerical scoring.

| Run | Reward | Passed | Seconds | RSS MiB | Failed limits |
| --- | ---: | ---: | ---: | ---: | ---: |
| oracle_dev | 1.0 | 62/62 | 95.14 | 247.04 | 0 |
| oracle_dev_repeat | 1.0 | 62/62 | 104.95 | 247.17 | 0 |
| oracle_fresh | 1.0 | 62/62 | 115.00 | 247.2 | 0 |
| oracle_fresh_repeat | 1.0 | 62/62 | 122.32 | 247.42 | 0 |
| r1_winner | 0.0 | 32/62 | 255.49 | 220.91 | 30 |
| strong_competent_baseline | 0.0 | 57/62 | 136.75 | 247.79 | 5 |
| decoupled_or_static | 0.0 | 32/62 | 70.98 | 222.24 | 30 |
| standalone_bypass | 0.0 | 7/12 | 3.31 | 232.07 | n/a |
| nop | 0.0 | 7/12 | 3.79 | 230.96 | n/a |

The slowest oracle leaves 7.36× wall-time headroom against 900 s. All 30 readouts and the 304 MiB RSS budget leave 16.40%–22.94% across individual release runs. The 2 m/s² instrument range and replay equality are hard invariants. The largest scored vector norms were 1.593774 m/s² on development and 1.830907 m/s² on validation. These are per-sample validity checks and are excluded from the 30 accuracy margins. All tests passed on both full repeats with identical numerical scores and window counts.

## Limits and held-out results

The two calibration draws used base offsets 279200000 and 179200000. The limits use the mean of the two development scores divided by 0.805 and rounded, as recorded in r2/limits.log. The raw calibration logs use provisional limits, including the earlier linear threshold on the new logarithmic Q. They are measurement runs. Only the release rows above use the frozen thresholds. r2/freeze.sha256 covers all task files before drawing fresh base 160334329251075339. r2/check_setup.py checks that only this offset differs in the held-out suite. r2/finalize.py verifies direct pooling and checks each individual margin without averaging over seeds. Positive headroom means 100 × (1 − value / limit).

| Readout | Ceiling | Dev | Fresh | Dev % | Fresh % | Prior winner | Strong heuristic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| regripping_strong_vib_E | 0.04852 | 0.038890 | 0.038874 | 19.85 | 19.88 | 0.494902 | 0.040273 |
| regripping_strong_vib_Q | 2.37 | 1.879544 | 1.840395 | 20.69 | 22.35 | 33.196045 | 2.754292 |
| regripping_strong_vib_A | 0.03096 | 0.025151 | 0.024860 | 18.76 | 19.70 | 0.163829 | 0.024827 |
| regripping_strong_vib_C | 0.02285 | 0.018710 | 0.017608 | 18.12 | 22.94 | 0.356876 | 0.017958 |
| regripping_strong_vib_P | 0.03969 | 0.031982 | 0.031800 | 19.42 | 19.88 | 0.458302 | 0.033452 |
| regripping_strong_vib_D | 0.06309 | 0.050481 | 0.051034 | 19.99 | 19.11 | 0.340330 | 0.051677 |
| harmonic_dropouts_weak_bouts_E | 0.04663 | 0.037750 | 0.037128 | 19.04 | 20.38 | 0.397961 | 0.042687 |
| harmonic_dropouts_weak_bouts_Q | 2.9065 | 2.426292 | 2.334405 | 16.52 | 19.68 | 31.864515 | 4.272550 |
| harmonic_dropouts_weak_bouts_A | 0.03625 | 0.029290 | 0.029478 | 19.20 | 18.68 | 0.151312 | 0.028914 |
| harmonic_dropouts_weak_bouts_C | 0.03711 | 0.030913 | 0.031024 | 16.70 | 16.40 | 0.272480 | 0.027535 |
| harmonic_dropouts_weak_bouts_P | 0.03962 | 0.032278 | 0.031566 | 18.53 | 20.33 | 0.376700 | 0.037386 |
| harmonic_dropouts_weak_bouts_D | 0.05009 | 0.040069 | 0.040673 | 20.01 | 18.80 | 0.292377 | 0.041745 |
| heavy_contact_strong_motion_E | 0.05639 | 0.045887 | 0.046166 | 18.63 | 18.13 | 0.439155 | 0.048940 |
| heavy_contact_strong_motion_Q | 3.4295 | 2.742605 | 2.865501 | 20.03 | 16.45 | 31.730468 | 3.894118 |
| heavy_contact_strong_motion_A | 0.03572 | 0.028878 | 0.029040 | 19.16 | 18.70 | 0.145491 | 0.028773 |
| heavy_contact_strong_motion_C | 0.02865 | 0.023514 | 0.022551 | 17.93 | 21.29 | 0.289064 | 0.021984 |
| heavy_contact_strong_motion_P | 0.04699 | 0.037994 | 0.038449 | 19.14 | 18.18 | 0.404950 | 0.041256 |
| heavy_contact_strong_motion_D | 0.06772 | 0.055008 | 0.054910 | 18.77 | 18.92 | 0.302119 | 0.055959 |
| combined_shifts_rapid_bouts_E | 0.05919 | 0.047683 | 0.047617 | 19.44 | 19.55 | 0.442832 | 0.050266 |
| combined_shifts_rapid_bouts_Q | 3.893 | 3.208087 | 3.217452 | 17.59 | 17.35 | 32.401390 | 4.620508 |
| combined_shifts_rapid_bouts_A | 0.04004 | 0.032420 | 0.032698 | 19.03 | 18.34 | 0.154742 | 0.030239 |
| combined_shifts_rapid_bouts_C | 0.03531 | 0.028749 | 0.028438 | 18.58 | 19.46 | 0.314038 | 0.027002 |
| combined_shifts_rapid_bouts_P | 0.051 | 0.041191 | 0.040524 | 19.23 | 20.54 | 0.414264 | 0.043488 |
| combined_shifts_rapid_bouts_D | 0.07108 | 0.055823 | 0.056283 | 21.46 | 20.82 | 0.296545 | 0.057555 |
| pooled_E | 0.05268 | 0.042552 | 0.042446 | 19.22 | 19.43 | 0.443713 | 0.045542 |
| pooled_Q | 3.1474 | 2.561982 | 2.561198 | 18.60 | 18.62 | 32.294301 | 3.888669 |
| pooled_A | 0.03566 | 0.028868 | 0.028941 | 19.05 | 18.84 | 0.153949 | 0.028126 |
| pooled_C | 0.03233 | 0.026640 | 0.026103 | 17.60 | 19.26 | 0.302250 | 0.024537 |
| pooled_P | 0.04433 | 0.035861 | 0.035585 | 19.10 | 19.73 | 0.413554 | 0.038896 |
| pooled_D | 0.06342 | 0.050714 | 0.051059 | 20.03 | 19.49 | 0.308695 | 0.052086 |

## Reproduction and handoff

Run the private reproduce script to build, run both cohorts and controls, and remove the tagged image. The original evidence is retained in r2. The refreshed PUBLIC-HANDOFF.md lists only day-one hashes and packaging checks. The prior B and C reports describe Round 1. This is Role A Docker evidence. Independent Role B verification remains pending.
