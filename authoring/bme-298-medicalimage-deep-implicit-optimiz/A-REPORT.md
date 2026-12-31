# Role A repair report for paired cardiac registration

## Repair and fit

The original oracle reproduced the independent failure on the original 72 pairs, with 57/73 checks passing and pooled area error 0.038671. The repair retains the acquisition generator, individual pairs, five losses, physical guards, interface checks and scoring engine. The contract now makes the repeated-call tolerance explicit. Both sets of error ceilings were tightened together in the contract and the verifier after the improved solver cleared the old limits by excessive margins.

The input is paired synthetic short-axis tagged MR with tag-cycle ambiguity, spatial phase drift, differential wall thickening and torsion. Twelve acquisition regimes cover motion scale, tag anisotropy, phase inhomogeneity, noise, dropout, interfering tissue, track corruption, hyperdynamic contraction, regional dysfunction, fading and compound stress. Each regime has six pairs. Measured tracks and reconstructed harmonics provide complementary observations of the same motion. The wall and strain losses include attenuated tissue. The tag loss excludes the acquisition dropout sector. Every pair faces full-wall orientation and displacement checks.

The oracle estimates geometry from the fixed mask. The radius is centered and scaled by the measured wall distribution. The radial basis includes quadratic terms and a constrained cubic correction on the dominant thickening modes. Extrapolation flattens beyond the wall, and tapering starts inside the cavity. In the noiseless projection test on the same angular model, adding curvature lowered pooled area error from 0.032567 to 0.002186 and R09 from 0.047811 to 0.002253.

A deterministic three-track consensus fit and robust reweighting anchor the large-scale motion before any dense observations. A pilot with only the track initialization and circular fit slipped by whole cycles on additional exploratory seeds. Short-range complex phase increments now refine slopes around the sparse estimate with shared weights and strong regularization. Mask-normalized smoothing protects both boundaries. The circular fit uses the two phase residuals together and carries spatial consistency weights from smoothed observations into the last unsmoothed fit. This limits the influence of coherent ghosts even when one direction happens to agree. No regime labels or hidden phase fields enter the encoder.

The development diagnostic in repair/prior.log uses the same encoder weights and registration code, with a single PyTorch thread. The last column is wall error inside W. Only the diagnostic scorer uses W. Mean error there fell from the independent report’s 1.55–2.08 mm range to 0.140–0.235 mm.

| Regime | Original wall mm | Repaired wall mm | Repaired inside W mm | Original area | Repaired area |
|---|---:|---:|---:|---:|---:|
| R06 | 0.401029 | 0.070796 | 0.154172 | 0.055880 | 0.010847 |
| R07 | 0.381316 | 0.139986 | 0.235154 | 0.056115 | 0.013814 |
| R12 | 0.353531 | 0.110584 | 0.139655 | 0.051150 | 0.013899 |

## Engine and isolation

PROVENANCE.md maps the paper and pinned upstream files to the adapted code. The official imaging image runs PyTorch on CPU without weights, patient data or accelerator reservation. The starter retains the large-kernel block. The oracle replaces its forward path with paired material-coordinate descriptors at full and half resolution. The upstream solver remains essential. The worker passes only numeric features to the scoring process. It has no scored displacement interface. Source digests protect the engine. This is a process boundary within a common container, with the usual Harbor trust assumptions.

Each registration uses two passes of the multiscale free-form solver with 10 coarse and 8 fine steps per pass. The intervening track loss trains the feature readouts through both scales of the implicit backward operation. The private path test checks the bilinear sampler and derivative against native interpolation, scores truth against itself, measures both feature gradients and disables the readout update in a diagnostic process to quantify its effect. The effect is small for these features. No diagnostic modifications are present in scored runs.

On the last development pair the coarse fixed and moving gradient norms were 0.03119 and 0.02823. Fine norms were 0.00905 and 0.00816. The learned update changed wall motion by up to 0.000624 pixels. Both starter and repaired smoke checks passed. See repair/path-prior.log and repair/preliminary/final-path.log.

## Verification

The development seed was 20261231. Exploratory seeds 211451, 493192 and 945232 tested cycle selection during development. The first calibration on 20270101 and the subsequent run on 20270102 both cleared all 73 checks, but the latter left only 13.29% pooled wall margin. Those two seeds are development evidence. Increasing angular and transmural regularization and allowing a wider final phase scale reduced pooled wall error there from 0.086706 to 0.080226 mm and pooled strain error from 0.016821 to 0.015506. The old results are retained in repair/preliminary. The solver was then frozen. Seeds 20270103 through 20270105 were used to check variation. Seed 20270104 had true R09 mean roughness 0.020490 and measured 0.020826. The initial 0.0223 regime guard would leave even ground truth only 8.1% margin. On the next stress draw, 20270106, the oracle passed all checks but area and roughness margins fell to 10.52% and 12.67%. The final regime roughness guard is 0.0275, still tighter than the original 0.0435. The joint calibration keeps the pooled limits tight and allows real curvature. The same encoder ran throughout this calibration. The independent master seeds 20270107 and 20270108 were first exercised after freezing the solver and all limits in repair/locked.sha256. The second holdout checks sampling variation after the first gave 24.51% pooled roughness headroom. Both full suites are reported. All seeds are retained. The generator and tests run inside ephemeral ARM64 Docker containers offline with two CPUs, all four thread limits of two, a 3 GiB hard memory cap and no additional swap.

Loss margin is 100 times one minus the observed loss divided by its limit. Worst selects the largest of the 12 regime means separately for each axis. Pass decisions use full precision. Each repeat reproduced all 65 floating-point scores and the guard extrema exactly.

| Lock | Axis | Limit | Dev | Margin | Largest holdout loss | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| Pooled | Wall mm | 0.096 | 0.074575 | 22.32% | 0.073875 | 23.05% |
| Pooled | Area | 0.01545 | 0.011787 | 23.71% | 0.012051 | 22.00% |
| Pooled | Strain | 0.019 | 0.014551 | 23.42% | 0.014872 | 21.73% |
| Pooled | Tag | 0.043 | 0.033096 | 23.03% | 0.033581 | 21.90% |
| Pooled | Roughness px | 0.0194 | 0.014771 | 23.86% | 0.014646 | 24.51% |
| Worst | Wall mm | 0.18 | 0.139986 | 22.23% | 0.127846 | 28.97% |
| Worst | Area | 0.0225 | 0.015387 | 31.61% | 0.015993 | 28.92% |
| Worst | Strain | 0.0272 | 0.020103 | 26.09% | 0.020511 | 24.59% |
| Worst | Tag | 0.081 | 0.061743 | 23.77% | 0.061419 | 24.17% |
| Worst | Roughness px | 0.0275 | 0.017026 | 38.09% | 0.017717 | 35.57% |

For each lock the fresh result above is the largest loss across the two holdouts. Neither draw is averaged with the other for grading. The binding margin on an axis is the smaller of its pooled and worst-regime margins. A looser secondary guard can have more headroom, particularly on slices with low physical curvature.

| Binding margin | Wall mm | Area | Strain | Tag | Roughness px |
| --- | --- | --- | --- | --- | --- |
| dev | 22.23% | 23.71% | 23.42% | 23.03% | 23.86% |
| 20270107 | 23.05% | 22.00% | 21.73% | 21.90% | 24.51% |
| 20270108 | 24.58% | 22.38% | 23.16% | 24.17% | 25.14% |
| Holdouts, minimum | 23.05% | 22.00% | 21.73% | 21.90% | 24.51% |


| Holdout | Lock | Wall mm | Area | Strain | Tag | Roughness px |
| --- | --- | --- | --- | --- | --- | --- |
| 20270107 | Pooled | 23.05% | 22.00% | 21.73% | 21.90% | 24.51% |
| 20270107 | Worst | 28.97% | 32.03% | 27.25% | 29.02% | 37.13% |
| 20270108 | Pooled | 24.58% | 22.38% | 23.16% | 24.27% | 25.14% |
| 20270108 | Worst | 29.59% | 28.92% | 24.59% | 24.17% | 35.57% |


| Guard | Requirement | dev | 20270107 | 20270108 |
| --- | --- | --- | --- | --- |
| Minimum wall determinant | ≥0.39 | 0.692318 | 0.752282 | 0.748004 |
| Maximum wall motion | ≤17 px | 15.258527 | 14.849391 | 15.096666 |
| Nonfinite fields or failed bounds | 0 | 0 | 0 | 0 |
| Integrity and interface checks | 5/5 | 5/5 | 5/5 | 5/5 |
| Feature repeat max difference | ≤1e-5 | 0.000e+00 | 0.000e+00 | 0.000e+00 |


| Suite | Run | Checks | Reward | Extract s | Total s | Timeout factor | RSS MiB | Cgroup MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 1 | 73/73 | 1.0 | 10.215 | 25.317 | 23.7 | 1082.68 | 671.3 |
| dev | 2 | 73/73 | 1.0 | 14.802 | 33.956 | 17.7 | 1082.18 | 670.94 |
| 20270107 | 1 | 73/73 | 1.0 | 16.127 | 35.083 | 17.1 | 1083.09 | 671.82 |
| 20270107 | 2 | 73/73 | 1.0 | 28.345 | 51.201 | 11.7 | 1083.24 | 671.12 |
| 20270108 | 1 | 73/73 | 1.0 | 26.586 | 46.066 | 13.0 | 1082.13 | 670.69 |
| 20270108 | 2 | 73/73 | 1.0 | 22.045 | 42.484 | 14.1 | 1082.64 | 671.34 |

### Other stress measurements with the same encoder
The calibration logs below are compared with the final limits using unrounded scores. Each draw contains 72 new pairs. Columns show the smaller margin across the two locks. The raw records preserve their original ceilings.

| Seed | Wall mm | Area | Strain | Tag | Roughness px |
| --- | --- | --- | --- | --- | --- |
| 20270102 | 16.43% | 18.32% | 18.39% | 17.10% | 22.39% |
| 20270103 | 24.41% | 25.70% | 24.92% | 22.53% | 22.05% |
| 20270104 | 20.96% | 24.38% | 21.81% | 20.88% | 23.08% |
| 20270105 | 24.95% | 26.85% | 24.91% | 24.70% | 25.29% |
| 20270106 | 20.39% | 18.28% | 18.53% | 19.78% | 18.49% |

Native Harbor 0.28.0 returned 1.0 with 73/73 checks and zero exceptions. Verification took 42.774 seconds with 1082.96 MiB combined peak RSS. The 65 scores and physical guard records match the manual development run.

## Controls on the final development suite

| Control | Reward | Pass/73 | Wall mm | Area | Strain | Tag | Roughness px | Regimes ≥2 failures | Seconds | RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 6 | 9.273955 | 0.371407 | 0.537260 | 0.557173 | 0.673677 | 12 | 33.377 | 1084.04 |
| standalone_bypass | 0.0 | 6 | 9.273955 | 0.371407 | 0.537260 | 0.557173 | 0.673677 | 12 | 32.966 | 1084.7 |
| decoupled_or_static | 0.0 | 21 | 1.602022 | 0.369465 | 0.344582 | 0.703875 | 0.000003 | 12 | 17.863 | 1082.65 |
| strong_competent_baseline | 0.0 | 18 | 0.331238 | 0.070793 | 0.062001 | 0.091711 | 0.032332 | 12 | 41.231 | 1106.29 |
| quadratic | 0.0 | 69 | 0.100525 | 0.014496 | 0.019219 | 0.037111 | 0.016229 | 1 | 32.854 | 1083.04 |

The unchanged starter and the standalone displacement estimator outside the required module fail the modification check. Both are graded through the same starter. The static control uses robust affine track regression. The strong baseline couples thin-plate initialization, wrapped tag residuals, spatial reference calibration, track reweighting and tensor cubic splines with bending regularization. It also exceeds the maximum displacement. The additional quadratic control is an exact copy of the independent solvability probe, which passed the old ceilings. It uses affine consensus and joint circular weighting. No control has been degraded. These measurements establish discrimination against the tested implementations only.
### Oracle

| Regime | Wall mm | Area | Strain | Tag | Roughness px | Failed axes |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 0.053454 | 0.010151 | 0.011553 | 0.022452 | 0.012864 | 0 |
| R02 | 0.048009 | 0.008367 | 0.010565 | 0.024538 | 0.014803 | 0 |
| R03 | 0.058364 | 0.009689 | 0.012339 | 0.024434 | 0.014806 | 0 |
| R04 | 0.058455 | 0.009744 | 0.012345 | 0.025018 | 0.017026 | 0 |
| R05 | 0.092439 | 0.015322 | 0.020103 | 0.036954 | 0.016741 | 0 |
| R06 | 0.070796 | 0.010847 | 0.013616 | 0.024854 | 0.012289 | 0 |
| R07 | 0.139986 | 0.013814 | 0.020065 | 0.061743 | 0.013698 | 0 |
| R08 | 0.052441 | 0.010357 | 0.011737 | 0.024875 | 0.015255 | 0 |
| R09 | 0.063610 | 0.010896 | 0.011999 | 0.028897 | 0.015419 | 0 |
| R10 | 0.073565 | 0.015387 | 0.017208 | 0.032033 | 0.016636 | 0 |
| R11 | 0.073198 | 0.012973 | 0.014989 | 0.034561 | 0.014131 | 0 |
| R12 | 0.110584 | 0.013899 | 0.018095 | 0.056789 | 0.013588 | 0 |

### 20270107

| Regime | Wall mm | Area | Strain | Tag | Roughness px | Failed axes |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 0.055106 | 0.009585 | 0.011764 | 0.023965 | 0.013570 | 0 |
| R02 | 0.053164 | 0.009789 | 0.012053 | 0.030188 | 0.013732 | 0 |
| R03 | 0.061595 | 0.010379 | 0.013507 | 0.026591 | 0.013643 | 0 |
| R04 | 0.055613 | 0.009083 | 0.011967 | 0.023567 | 0.013870 | 0 |
| R05 | 0.090217 | 0.013605 | 0.018024 | 0.039812 | 0.014462 | 0 |
| R06 | 0.061928 | 0.011623 | 0.013625 | 0.027777 | 0.014903 | 0 |
| R07 | 0.127846 | 0.014614 | 0.019788 | 0.057494 | 0.016211 | 0 |
| R08 | 0.055990 | 0.011144 | 0.012670 | 0.025718 | 0.013761 | 0 |
| R09 | 0.060412 | 0.012494 | 0.013925 | 0.026902 | 0.016617 | 0 |
| R10 | 0.071189 | 0.013497 | 0.016617 | 0.033461 | 0.017290 | 0 |
| R11 | 0.074104 | 0.013501 | 0.014865 | 0.031928 | 0.013418 | 0 |
| R12 | 0.119339 | 0.015292 | 0.019661 | 0.055568 | 0.014272 | 0 |

### 20270108

| Regime | Wall mm | Area | Strain | Tag | Roughness px | Failed axes |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 0.049518 | 0.009360 | 0.011239 | 0.021811 | 0.013234 | 0 |
| R02 | 0.054926 | 0.012394 | 0.013130 | 0.028404 | 0.015419 | 0 |
| R03 | 0.056825 | 0.010540 | 0.012724 | 0.024946 | 0.012941 | 0 |
| R04 | 0.052616 | 0.008694 | 0.010760 | 0.023267 | 0.014138 | 0 |
| R05 | 0.090955 | 0.015993 | 0.018137 | 0.037109 | 0.013369 | 0 |
| R06 | 0.069662 | 0.010703 | 0.013287 | 0.027456 | 0.013399 | 0 |
| R07 | 0.126739 | 0.014756 | 0.020379 | 0.055311 | 0.016124 | 0 |
| R08 | 0.049397 | 0.009105 | 0.010971 | 0.022998 | 0.013203 | 0 |
| R09 | 0.051589 | 0.008679 | 0.011469 | 0.023875 | 0.017717 | 0 |
| R10 | 0.074220 | 0.014330 | 0.017071 | 0.031825 | 0.017417 | 0 |
| R11 | 0.069231 | 0.013686 | 0.015524 | 0.032326 | 0.012711 | 0 |
| R12 | 0.123154 | 0.015660 | 0.020511 | 0.061419 | 0.014599 | 0 |

### Strong baseline

| Regime | Wall mm | Area | Strain | Tag | Roughness px | Failed axes |
| --- | --- | --- | --- | --- | --- | --- |
| R01 | 0.128366 | 0.052972 | 0.042027 | 0.055679 | 0.026429 | 2 |
| R02 | 0.344590 | 0.069148 | 0.063189 | 0.112281 | 0.031203 | 5 |
| R03 | 0.154224 | 0.064115 | 0.048022 | 0.071464 | 0.032096 | 3 |
| R04 | 0.144251 | 0.058748 | 0.046293 | 0.060953 | 0.032680 | 3 |
| R05 | 0.173267 | 0.066236 | 0.052767 | 0.072796 | 0.033817 | 3 |
| R06 | 0.327765 | 0.068796 | 0.064262 | 0.072173 | 0.031166 | 4 |
| R07 | 0.322473 | 0.073782 | 0.066855 | 0.102254 | 0.033484 | 5 |
| R08 | 0.403679 | 0.057583 | 0.056394 | 0.093470 | 0.032169 | 5 |
| R09 | 0.193389 | 0.085175 | 0.056736 | 0.090137 | 0.039131 | 5 |
| R10 | 0.337040 | 0.061394 | 0.053958 | 0.074730 | 0.030920 | 4 |
| R11 | 0.373013 | 0.093360 | 0.088470 | 0.119221 | 0.030161 | 5 |
| R12 | 1.072802 | 0.098209 | 0.105034 | 0.175380 | 0.034730 | 5 |

## Reproduction

From this private directory run ./run build and ./trial oracle dev v1. Use 20270107 and 20270108 in place of dev for the fresh suites and v2 for the second run. The trial script substitutes the master seed only in a temporary test copy. Use each listed control name in place of oracle with dev and v1. Raw JSON and container logs are in repair/. The earlier evidence directory and pilot logs predate the repair. Run python3 audit.py to validate the public package and python3 summarize.py to check the numerical evidence. The public workspace remains CPU-only and exposes a single schema smoke fixture.
