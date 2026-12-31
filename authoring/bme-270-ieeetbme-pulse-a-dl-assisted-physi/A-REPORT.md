# Role A repair verification

## System and source checks

Each record pairs a historical 490-node epicardial sock recording with noisy, simultaneous 192-lead torso voltages. The verifier uses 17 experimental canine beats and eight precomputed boundary-element operators across four geometries. The repeat beat and clean torso signal are hidden. Signal and conductor changes, colored noise, drift, common mode, spikes, bursts and unflagged electrode failures overlap. Generalization here concerns phantom draws from this preparation library. No clinical validity is inferred.

A separate extraction from a read-only mount of the pinned source repository reproduced all 26 numeric inputs within 1e−12 relative and absolute tolerances. The private proof.py compares the ASTs of DFBlock, normalize_by_axis and denormalize with the pinned upstream files after removal of docstrings. The starter engine and both immutable prefixes pass their original hash checks. Runtime instrumentation observes one conditioning call, three analytical updates, one normalization, one denormalization, one forward and one restoration per reconstruction. That gives 360 upstream fidelity updates on the 120 scored beats, excluding probes. The first two determine the only measurement available to the prior. The third reconciles the estimated waveform with conditioned sensor data. Neural weights are absent from the source distribution. The replacement prior uses the supplied recording and deterministic estimation on the current beat.

## Repair

* A zero affine span returns a finite zero array before inversion. Both endpoint lengths produce exact zero fields in the zero-record probes.
* Spatial median subtraction precedes quiet-end medians at their actual clock centers. A fitted common component absorbs residual reference offsets. Curvature-based lead precision, leverage-adjusted clipping and persistent residual weights limit channel failures. A cosine-domain second-difference penalty smooths weak modes more strongly. The corrected signal is centered with exact quiet ends.
* In observable modes the prior inverts the response of both analytical steps. A coarse shift and dilation grid fits the optimal gain at each candidate. Two stages of gradient-based refinement estimate regional delays and gains under an inverse covariance penalty and a smooth nonlinear clock. The residual slope term reduces bias from slowly varying morphology. Cubic resampling and a temporally smoothed graph-regularized residual update recover waveform detail. Bounded caches hold fixed geometry, residual and operator factors keyed by the full coordinate and matrix bytes. No recording-dependent estimate is shared.

The per-sample common-mode regression, nonzero-low zero-span probe and spectral round trip are in regression.py. The largest conditioning change from an added common waveform was below 3e−14 mV over five probes. Both starter and repaired smoke checks passed.

## Calibration and independent checks

The initial repair passed all 139 original checks while leaving 42–56% headroom. Inspection of high-leverage loose leads motivated the additional curvature precision estimate. This lowered the original development worst forward loss from 0.02076 to 0.01591. The first independent pilot (1852270983) passed all checks but left 31.1% worst-slope headroom. It became calibration data. Emphasizing residual derivatives and broad spatial modes reduced development slope loss from 0.240 to 0.189 and activation error from 0.436 to 0.334 ms. The limits were tightened to reflect the stronger solver. A subsequent 120-beat calibration run (3049376849) passed 139/139 but left only 14.3% worst temporal margin at 0.145. The next pilot (1101730248) also passed but worst slope and spatial margins were 11.9% and 25.2%. Both draws are retained as calibration runs. The published worst limits account for this variation.
 
Concurrent pilots took 165–179 s during heavy host contention, compared with 78–80 s in earlier checks. The cached operator alone was insufficient under that load. The final registration estimates timing on the leading 15 modes and starts on a three-sample grid. It refines on the original clock. The residual update uses the wider observable subspace. The independent draw was run after freezing these changes. A calibration run with seed 682839087 left up to 27.9% headroom. Only ceilings were tightened after this pilot. The next independent base was chosen before verification, with both solver and thresholds frozen. A first timing run on that base recorded 117.6 s in the verifier and 121.6 s including the shell and aggregation. Its complete score vector is saved in repair/timing/initial. The verification repeats use the same two-CPU quota. Wall times reflect shared host contention.


The independent base is the first 32 bits of the SHA-256 digest of the version label in independent.py. The production generator starts at 731000 and the independent draw starts at 3857596056. Each adds 100 times the zero-based regime index plus the record index. Only the seed changes in the temporary container copy. All 12 regimes retain ten beats each. The published ceilings and the verifier constants agree. Fixture code, historical arrays, loss formulas, aggregation and all hard checks are unchanged. Each ceiling is stricter than the one reviewed by Role B.

Headroom is 100 × (1 − observed / ceiling). Worst means the largest of the twelve regime means for each loss. Acceptance uses unrounded scores. Every per-record metric, regime mean and aggregate agreed exactly across two consecutive runs of each suite.

| Loss | Comparison | Ceiling | Development | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| temporal | pooled | 0.105 | 0.0842287 | 19.78% | 0.0826533 | 21.28% |
| temporal | worst | 0.148 | 0.1146515 | 22.53% | 0.1136834 | 23.19% |
| spatial | pooled | 0.086 | 0.0689813 | 19.79% | 0.0685906 | 20.24% |
| spatial | worst | 0.116 | 0.0917537 | 20.90% | 0.0890279 | 23.25% |
| slope | pooled | 0.234 | 0.1894898 | 19.02% | 0.1827519 | 21.90% |
| slope | worst | 0.292 | 0.2341122 | 19.82% | 0.2452739 | 16.00% |
| activation | pooled | 0.408 | 0.3330612 | 18.37% | 0.3198980 | 21.59% |
| activation | worst | 0.538 | 0.4422449 | 17.80% | 0.4489796 | 16.55% |
| forward | pooled | 0.0151 | 0.0120931 | 19.91% | 0.0120461 | 20.22% |
| forward | worst | 0.019 | 0.0157709 | 17.00% | 0.0147058 | 22.60% |

Each run passed all four integration checks, five invariant checks, 120 voltage and shape checks and ten numerical comparisons. Discrete checks have no percentage margin. Voltage limits are 100 mV absolute and 1e−8 mV absolute column mean. Both process-order and interface-isolation probes reported zero difference. Wall time covers the complete test.sh invocation. Cgroup peak includes verifier data and the worker. The two-CPU container uses the mandated library limits. The verifier observed one Torch thread and up to four OS threads. During the independent run, direct worker samples showed only two threads accumulating CPU ticks. The two remaining pool threads stayed at two and zero ticks respectively (repair/thread-sample.log).

| Run | Passed | Reward | Wall s | Worker peak MiB | Cgroup peak MiB | 600 s multiple |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 139/139 | 1.0 | 74.06 | 596.3 | 969.1 | 8.10× |
| dev2 | 139/139 | 1.0 | 62.60 | 597.5 | 969.0 | 9.58× |
| fresh1 | 139/139 | 1.0 | 69.73 | 601.1 | 965.1 | 8.61× |
| fresh2 | 139/139 | 1.0 | 58.31 | 595.8 | 966.2 | 10.29× |
| nop | 9/139 | 0.0 | 27.88 | 547.8 | 927.1 | 21.52× |
| standalone_bypass | 127/139 | 0.0 | 24.84 | 557.0 | 915.8 | 24.15× |
| decoupled_or_static | 129/139 | 0.0 | 38.55 | 573.4 | 941.5 | 15.56× |
| global_laplacian | 129/139 | 0.0 | 73.43 | 597.4 | 975.0 | 8.17× |
| strong_competent_baseline | 131/139 | 0.0 | 61.43 | 597.7 | 961.7 | 9.77× |

## Control discrimination

Vectors are temporal relative error, spatial distance, slope error, activation MAE in ms and forward error. A failed validity check makes metrics infinite under the supplied verifier. The last column counts regime means beyond two or more separate worst limits, restricted to valid reconstructions.

| Candidate | Pooled | Worst | Regimes |
|---|---|---|---:|
| nop | ∞ / ∞ / ∞ / ∞ / ∞ | ∞ / ∞ / ∞ / ∞ / ∞ | invalid |
| standalone_bypass | 0.418639 / 0.364301 / 0.966219 / 3.081463 / 0.063261 | 0.670613 / 0.512323 / 1.052014 / 3.738776 / 0.140967 | 12 |
| decoupled_or_static | 0.350576 / 0.322945 / 0.959469 / 3.059932 / 0.031698 | 0.406003 / 0.371748 / 1.058739 / 3.737959 / 0.036086 | 12 |
| global_laplacian | 0.166421 / 0.154422 / 0.554873 / 1.125357 / 0.018613 | 0.205111 / 0.190265 / 0.686341 / 1.470204 / 0.023605 | 12 |
| strong_competent_baseline | 0.162291 / 0.162010 / 0.471664 / 0.990425 / 0.013488 | 0.189078 / 0.189577 / 0.542426 / 1.198571 / 0.016919 | 12 |

The untouched workspace serves as nop. The standalone implementation uses a reference-centered ridge inverse with temporal smoothing and triggers the fixed engine and pipeline checks. The static prior uses the repaired conditioning and all fixed analytical steps with an unregistered historical beat. The extra global alignment control replays Role B’s cubic shift, dilation and gain search with robust projection and a graph Laplacian correction. Its geometry and operator cache keys use complete array bytes.

The primary strong control uses the same repaired conditioning, multistart robust nonlinear global registration, and spatially correlated delay and gain estimation by multiscale Gauss–Newton with line search. It passes all structural, edge, budget and validity checks. Below are its mean losses and the separate worst limits it misses.

| Regime | Strong baseline | Missed limits |
|---|---|---|
| R01_global_shift_scale | 0.153576 / 0.158278 / 0.449039 / 0.910612 / 0.012362 | temporal, spatial, slope, activation |
| R02_conduction_stretch | 0.145197 / 0.146513 / 0.423185 / 0.923673 / 0.012731 | spatial, slope, activation |
| R03_regional_timing | 0.145070 / 0.147419 / 0.455188 / 0.931837 / 0.012139 | spatial, slope, activation |
| R04_focal_slowing | 0.150397 / 0.146084 / 0.444876 / 0.911020 / 0.011638 | temporal, spatial, slope, activation |
| R05_within_beat_warp | 0.173304 / 0.181349 / 0.524914 / 1.198571 / 0.012982 | temporal, spatial, slope, activation |
| R06_waveform_morph | 0.188431 / 0.182293 / 0.542426 / 1.145306 / 0.013233 | temporal, spatial, slope, activation |
| R07_static_conductor | 0.189078 / 0.189577 / 0.511135 / 1.158776 / 0.014785 | temporal, spatial, slope, activation |
| R08_timevar_conductor | 0.173088 / 0.159548 / 0.437964 / 0.874286 / 0.014770 | temporal, spatial, slope, activation |
| R09_heavy_drift_cm | 0.148945 / 0.156155 / 0.443679 / 0.877551 / 0.016919 | temporal, spatial, slope, activation |
| R10_spikes_bursts | 0.148381 / 0.145680 / 0.452547 / 0.908980 / 0.012682 | temporal, spatial, slope, activation |
| R11_bad_leads_noise | 0.149771 / 0.148062 / 0.455847 / 0.896327 / 0.013436 | temporal, spatial, slope, activation |
| R12_coupled_stress | 0.182258 / 0.183168 / 0.519169 / 1.148163 / 0.014181 | temporal, spatial, slope, activation |

## Reproduction

Run rerun.sh in the authoring directory on the shared ARM64 host. It builds the authorized tag, runs isolated CPU containers with networking disabled, two CPUs, four thread settings of two, a 3 GiB memory cap and automatic removal, then checks the manifest and removes the dev image. Each result and full score table is retained under repair/<run>/results.json with reward.txt and run.log. The verifier runs in the main container. No frontier-agent solve trial was run.
