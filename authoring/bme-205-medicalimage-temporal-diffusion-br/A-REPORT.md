# Role A repair and validation

The oracle now clears the independent verifier on all 60 original studies. The 12 regimes, five studies per regime, reference operators, metric definitions, original seeds and dual aggregation are intact. The only verifier change is a stricter set of ten ceilings, mirrored in the public contract. All other public files retain the prior handoff hashes.

## Reconstruction and repair

The protected wrapper passes the current fit callable into the sequence solver. The solver builds a path matrix in branch slowness coordinates, estimates separate backward anatomy and forward vessel motion, then fits dispersed node kinetics and device shadows together. It projects derivatives through the calibrated sparse detector and eliminates frame offsets in the joint normal equations. Candidate last-arriving leaves handle changes in the shared normalization. The protected renderer calls the upstream node traversal, gamma samples and residual calculation on each submission. Independent rendering from the reported state supplies all five errors. No external training, clinical data, checkpoint or GPU is involved. See PROVENANCE.md for the precise boundaries of the adaptation.

* Early fast injection. A single late template mistook residual device tracks for persistent washout. The solver now computes clipped image correlations for each node and integer translation, compares 56 timing hypotheses spanning the allowed interval and profiles out a common gain. It weights the initial respiratory and cardiac fit by measured improvement over an empty exposure. An unsupported template cannot steer the phase fit merely by having a large gradient.
* Faint onset. The global subpixel reset and local motion override now charge increasing cost for a distant shift. An override must improve the robust objective over both the harmonic prediction and a blank vessel layer. Real abrupt motion can still win when the evidence supports it. Cubic centerlines, local normal widths and shadow-dependent uncertainty reduce interference at crossings. The solver preserves rapid low-order scatter changes and refits anatomy after updating the devices. It alternates the shadow and kinetic fits until the concentration change is small or five outer passes have completed.
* Overlapping tips. Among leaves that could plausibly arrive last, the solver measures detector overlap using only edges unique to each terminal. For competitive overlapping leaves it shifts the last arrival, refits motion and flow and compares the resulting image losses under a log-speed prior. This resolves local minima at changes in the maximum travel time.
* No case ID, seed, regime, fixed acquisition index or ground truth enters the reconstruction. The private regression checks use truth only after inference.

### Reproduced counterexamples

| Study | Version | Anatomy | Density | Temporal | Distal | Dice loss |
|---|---|---:|---:|---:|---:|---:|
| R06 s1 | Original | 0.0770280 | 0.1014788 | 0.3266956 | 0.0813945 | 0.0233516 |
| R06 s1 | Repaired | 0.0621143 | 0.0150668 | 0.0401420 | 0.0735905 | 0.0056985 |
| R10 s1 | Original | 0.1129017 | 0.9237695 | 1.1072804 | 1.2320486 | 0.8591265 |
| R10 s1 | Repaired | 0.0577139 | 0.0101249 | 0.0280461 | 0.0190060 | 0.0072098 |

Single-study values are diagnostics. The contract caps pooled and worst regime means. Individual distal errors can be higher where device shadows obscure thin daughters.

## Validation design

The development set uses the unchanged Role B generator with seed 205000 + 100r + s for zero-based r and s. A separate pilot offset of 1000000 supported development. The first validation round at offset 2000000 exposed excess worst-regime slack. A second offset of 3000000 revealed an ambiguity between distal branches. At offset 4000000 a device crossing the inlet degraded density. The final stress run uses offset 5000000 for every study with identical generation and evaluation logic. This set was unseen by the solver during development. The solver's per-study scores in coupled.json and fresh.json were used to calibrate the final numerical ceilings. The stress set therefore checks solver generalization and is part of threshold calibration. No seed or study was dropped. Both final suites ran twice from clean containers. All 60 per-study metric dictionaries and all aggregate scores match exactly within each pair. The verifier also checks immediate and interleaved repeats at 1e-9. Logs, raw results and task hashes are in recheck/.

The ARM64 image runs offline with two CPUs, all four thread variables set to two, a 3 GiB memory and swap limit, and zero VRAM. Peak below is the whole cgroup peak. The timeout factor is 600 seconds divided by verifier time. The discrete gates require every applicable check to pass. The starter throws before the direct graded call, so its verifier records one fewer check.

| Run | Checks passed | Reward | Seconds | Timeout factor | RSS GiB | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 82/82 | 1.0 | 53.70 | 11.2× | 0.408 | 0.392 |
| dev2 | 82/82 | 1.0 | 73.26 | 8.2× | 0.410 | 0.396 |
| stress1 | 82/82 | 1.0 | 56.46 | 10.6× | 0.411 | 0.398 |
| stress2 | 82/82 | 1.0 | 64.54 | 9.3× | 0.405 | 0.400 |
| nop | 4/81 | 0.0 | 6.63 | 90.5× | 0.303 | 0.301 |
| standalone_bypass | 8/82 | 0.0 | 48.31 | 12.4× | 0.400 | 0.392 |
| decoupled_or_static | 72/82 | 0.0 | 20.18 | 29.7× | 0.386 | 0.371 |
| strong_competent_baseline | 72/82 | 0.0 | 61.63 | 9.7× | 0.400 | 0.380 |

## Continuous scores

Headroom is 100 × (ceiling − error) / ceiling. The verifier compares unrounded float64 errors. Worst is the maximum of 12 separate means for the indicated metric.

| Axis | Lock | Ceiling | Development | Margin | Stress | Margin | Strong control |
|---|---|---:|---:|---:|---:|---:|---:|
| anatomy_rmse | pooled | 0.08 | 0.06330661 | 20.87% | 0.06240500 | 21.99% | 0.21665290 |
| anatomy_rmse | worst | 0.1164 | 0.09552304 | 17.94% | 0.08846945 | 24.00% | 0.28990060 |
| vessel_density | pooled | 0.014 | 0.01101684 | 21.31% | 0.01092572 | 21.96% | 0.10519741 |
| vessel_density | worst | 0.018 | 0.01393781 | 22.57% | 0.01354181 | 24.77% | 0.29053228 |
| temporal_change | pooled | 0.0378 | 0.03023360 | 20.02% | 0.02922268 | 22.69% | 0.18228233 |
| temporal_change | worst | 0.0494 | 0.04189953 | 15.18% | 0.03565561 | 27.82% | 0.53155172 |
| distal_enhancement | pooled | 0.0258 | 0.02099064 | 18.64% | 0.01972243 | 23.56% | 0.12306781 |
| distal_enhancement | worst | 0.0398 | 0.03115757 | 21.71% | 0.03200959 | 19.57% | 0.31394922 |
| mask_dice_loss | pooled | 0.0084 | 0.00669903 | 20.25% | 0.00654859 | 22.04% | 0.05820480 |
| mask_dice_loss | worst | 0.0112 | 0.00917685 | 18.06% | 0.00852309 | 23.90% | 0.19826523 |

All five pooled axes on both suites are within 18–24%. All ten gates on each suite are within the 15–28% outer band. The worst temporal scores have a larger spread than the pooled scores. A common ceiling inside the narrower interval is impossible for these two worst temporal means, since 0.0418995 / 0.82 exceeds 0.0356556 / 0.76. No individual regime can offset another regime exceeding a ceiling.

## Calibration history

The first repair already passed both runs on both suites. At offset 2000000, temporal and mask worst-case headroom exceeded 28%. The subsequent calibration used the same studies to assess a motion prior that depends on displacement, a narrower slowness prior and tighter convergence. Results from that offset are development evidence. The final stress run uses different seeds.

| Axis | First dev mean | First dev worst | First stress mean | First stress worst | First stress worst margin |
|---|---:|---:|---:|---:|---:|
| anatomy_rmse | 0.06331281 | 0.09556186 | 0.06460649 | 0.08715183 | 27.97% |
| vessel_density | 0.01145106 | 0.01441882 | 0.01154776 | 0.01459276 | 22.79% |
| temporal_change | 0.03093952 | 0.04347049 | 0.03081761 | 0.03935032 | 29.73% |
| distal_enhancement | 0.02135406 | 0.03150584 | 0.02098410 | 0.03229470 | 16.12% |
| mask_dice_loss | 0.00709035 | 0.00898097 | 0.00675238 | 0.00754857 | 34.36% |

At offset 3000000, the original worst distal margin was 7.2%. The R02 study at index 2 had two heavily overlapping leaf projections. The table below compares the full suite before and after the alternate-arrival refit. The full observations are in recheck/second/stress1.json and recheck/overlap.json.

| Axis | Earlier mean | Earlier worst | Repaired mean | Repaired worst |
|---|---:|---:|---:|---:|
| anatomy_rmse | 0.06602643 | 0.09380183 | 0.06602643 | 0.09380183 |
| vessel_density | 0.01177138 | 0.01398405 | 0.01174800 | 0.01398405 |
| temporal_change | 0.02988162 | 0.03968875 | 0.02985340 | 0.03968875 |
| distal_enhancement | 0.02195219 | 0.03758962 | 0.02070555 | 0.02889349 |
| mask_dice_loss | 0.00702351 | 0.00770517 | 0.00701372 | 0.00770517 |

The affected study's distal error fell from 0.097279 to 0.018880.

At offset 4000000 the previous worst density and Dice loss margins were 7.8% and 14.0%. Repeating the shadow fit during kinetic refinement yielded these changes on that set. The archived results are recheck/third/stress1.json and recheck/coupled4.json.

| Axis | Earlier mean | Earlier worst | Repaired mean | Repaired worst |
|---|---:|---:|---:|---:|
| anatomy_rmse | 0.06561274 | 0.09117585 | 0.06561274 | 0.09117585 |
| vessel_density | 0.01194307 | 0.01696648 | 0.01133018 | 0.01529241 |
| temporal_change | 0.03154213 | 0.04125951 | 0.03057805 | 0.04130980 |
| distal_enhancement | 0.01897892 | 0.03352143 | 0.01868140 | 0.03027539 |
| mask_dice_loss | 0.00704014 | 0.00933437 | 0.00676546 | 0.00838918 |

For comparison, the frozen solver on offset 4000000 also clears every final ceiling. The margins below are recomputed directly from the recorded errors without changing their values.

| Axis | Pooled margin | Worst margin |
|---|---:|---:|
| anatomy_rmse | 17.98% | 21.67% |
| vessel_density | 19.07% | 15.04% |
| temporal_change | 19.11% | 16.38% |
| distal_enhancement | 27.59% | 23.93% |
| mask_dice_loss | 19.46% | 25.10% |

## Discrete checks

| Family | Development | Stress | Required |
|---|---:|---:|---:|
| F_integrity | 2 | 2 | 2 |
| F_api_antibypass | 5 | 5 | 5 |
| R01_nominal_coronary | 5 | 5 | 5 |
| R02_strong_nonrigid_warp | 5 | 5 | 5 |
| R03_large_vessel_shift | 5 | 5 | 5 |
| R04_abrupt_vessel_jumps | 5 | 5 | 5 |
| R05_severe_scatter_drift | 5 | 5 | 5 |
| R06_dense_crossing_devices | 5 | 5 | 5 |
| R07_low_dose_high_noise | 5 | 5 | 5 |
| R08_stenosis_heterogeneous_flow | 5 | 5 | 5 |
| R09_high_dispersion_late_bolus | 5 | 5 | 5 |
| R10_early_arrival_fast_bolus | 5 | 5 | 5 |
| R11_overlapping_invisible_tips | 5 | 5 | 5 |
| R12_combined_clinical_stress | 5 | 5 | 5 |
| F_physical_bounds | 1 | 1 | 1 |
| F_determinism_independence | 2 | 2 | 2 |
| F_quantitative_slas | 10 | 10 | 10 |
| F_resources | 2 | 2 | 2 |

## Control discrimination

The untouched starter has no estimate. The bypass uses a separate transport implementation and ignores the supplied callback. The static variant registers anatomy but keeps nominal kinetics and zero vessel displacement. The strong control performs robust multiscale ten-parameter registration, alternating vessel projection, full motion-box matching, harmonic smoothing and joint analytic transport and subpixel updates with a branch prior. It passes every structural check. Its two passes lack explicit device separation and the subsequent joint refits. It fails both locks on all five axes and exceeds at least two regime ceilings in 12 of 12 regimes.

| Control | Failed families and counts |
|---|---|
| nop | F_api_antibypass (4), F_physical_bounds (1), F_determinism_independence (2), F_quantitative_slas (10), failed study checks (60) |
| standalone_bypass | F_api_antibypass (4), F_quantitative_slas (10), failed study checks (60) |
| decoupled_or_static | F_quantitative_slas (10), failed study checks (0) |
| strong_competent_baseline | F_quantitative_slas (10), failed study checks (0) |

### dev1 regime means

| Regime | Anatomy | Density | Temporal | Distal | Dice loss | Axes above ceiling |
|---|---:|---:|---:|---:|---:|---:|
| R01_nominal_coronary | 0.0543785 | 0.0092860 | 0.0286214 | 0.0199026 | 0.0048147 | 0 |
| R02_strong_nonrigid_warp | 0.0577240 | 0.0101939 | 0.0290011 | 0.0174272 | 0.0074905 | 0 |
| R03_large_vessel_shift | 0.0597857 | 0.0092008 | 0.0213838 | 0.0206897 | 0.0052289 | 0 |
| R04_abrupt_vessel_jumps | 0.0593523 | 0.0130288 | 0.0312486 | 0.0221562 | 0.0091769 | 0 |
| R05_severe_scatter_drift | 0.0566211 | 0.0096583 | 0.0313799 | 0.0142136 | 0.0057479 | 0 |
| R06_dense_crossing_devices | 0.0633787 | 0.0115379 | 0.0315380 | 0.0311576 | 0.0065282 | 0 |
| R07_low_dose_high_noise | 0.0955230 | 0.0139378 | 0.0418995 | 0.0244967 | 0.0076843 | 0 |
| R08_stenosis_heterogeneous_flow | 0.0595716 | 0.0120913 | 0.0309890 | 0.0202282 | 0.0083400 | 0 |
| R09_high_dispersion_late_bolus | 0.0579321 | 0.0101685 | 0.0296916 | 0.0159912 | 0.0063241 | 0 |
| R10_early_arrival_fast_bolus | 0.0641827 | 0.0108953 | 0.0307576 | 0.0138269 | 0.0068360 | 0 |
| R11_overlapping_invisible_tips | 0.0624923 | 0.0099548 | 0.0277854 | 0.0225334 | 0.0058847 | 0 |
| R12_combined_clinical_stress | 0.0687373 | 0.0122486 | 0.0285073 | 0.0292644 | 0.0063320 | 0 |

### stress1 regime means

| Regime | Anatomy | Density | Temporal | Distal | Dice loss | Axes above ceiling |
|---|---:|---:|---:|---:|---:|---:|
| R01_nominal_coronary | 0.0566893 | 0.0094434 | 0.0290677 | 0.0146910 | 0.0062639 | 0 |
| R02_strong_nonrigid_warp | 0.0561399 | 0.0089633 | 0.0265342 | 0.0138182 | 0.0054002 | 0 |
| R03_large_vessel_shift | 0.0566405 | 0.0109456 | 0.0234072 | 0.0154954 | 0.0064269 | 0 |
| R04_abrupt_vessel_jumps | 0.0575271 | 0.0106646 | 0.0260147 | 0.0135652 | 0.0058774 | 0 |
| R05_severe_scatter_drift | 0.0584173 | 0.0093754 | 0.0302317 | 0.0261617 | 0.0059032 | 0 |
| R06_dense_crossing_devices | 0.0637179 | 0.0135418 | 0.0332753 | 0.0242458 | 0.0085231 | 0 |
| R07_low_dose_high_noise | 0.0884695 | 0.0129290 | 0.0356556 | 0.0218403 | 0.0075477 | 0 |
| R08_stenosis_heterogeneous_flow | 0.0599537 | 0.0102444 | 0.0298958 | 0.0126173 | 0.0055718 | 0 |
| R09_high_dispersion_late_bolus | 0.0588587 | 0.0116620 | 0.0313422 | 0.0130453 | 0.0080476 | 0 |
| R10_early_arrival_fast_bolus | 0.0605638 | 0.0098280 | 0.0261285 | 0.0287291 | 0.0053757 | 0 |
| R11_overlapping_invisible_tips | 0.0612797 | 0.0105110 | 0.0284186 | 0.0320096 | 0.0063124 | 1 |
| R12_combined_clinical_stress | 0.0706027 | 0.0130001 | 0.0307005 | 0.0204504 | 0.0073331 | 0 |

### strong_competent_baseline regime means

| Regime | Anatomy | Density | Temporal | Distal | Dice loss | Axes above ceiling |
|---|---:|---:|---:|---:|---:|---:|
| R01_nominal_coronary | 0.1633224 | 0.0615014 | 0.1120480 | 0.0963577 | 0.0294891 | 5 |
| R02_strong_nonrigid_warp | 0.2218572 | 0.0910598 | 0.1773038 | 0.0895469 | 0.0346800 | 5 |
| R03_large_vessel_shift | 0.1835852 | 0.0653421 | 0.0948849 | 0.1153249 | 0.0330289 | 5 |
| R04_abrupt_vessel_jumps | 0.2045544 | 0.0792457 | 0.1242651 | 0.0674795 | 0.0382137 | 5 |
| R05_severe_scatter_drift | 0.1937198 | 0.0487221 | 0.1117685 | 0.0714123 | 0.0186573 | 5 |
| R06_dense_crossing_devices | 0.2899006 | 0.2905323 | 0.5315517 | 0.2146069 | 0.1596471 | 5 |
| R07_low_dose_high_noise | 0.2269183 | 0.0464202 | 0.0959482 | 0.0378256 | 0.0227713 | 5 |
| R08_stenosis_heterogeneous_flow | 0.2349770 | 0.0801843 | 0.1402670 | 0.1490777 | 0.0404931 | 5 |
| R09_high_dispersion_late_bolus | 0.1601906 | 0.0325291 | 0.0608055 | 0.0426509 | 0.0191061 | 5 |
| R10_early_arrival_fast_bolus | 0.2481298 | 0.2586018 | 0.3531069 | 0.3139492 | 0.1982652 | 5 |
| R11_overlapping_invisible_tips | 0.1898565 | 0.0593755 | 0.1305336 | 0.1160710 | 0.0293965 | 5 |
| R12_combined_clinical_stress | 0.2828229 | 0.1488548 | 0.2549049 | 0.1625109 | 0.0747092 | 5 |

## Additional checks and reproduction

Run ./gates in the private authoring directory, then ./harbor_gate with a fresh native job directory, then python3 report.py. The physics check compares the independent truth with the protected renderer and vectorized kinetics at the same state. The profile check spans 24 orientations, four widths and three straight or curved support patterns. The regression windows are frames 2–3 and 15–23 inclusive. Six additional paired checks translate the vessel layer by (1.4, −1.3) pixels for two frames starting at peak energy. These preserve the original nuisance and noise realization, so they test motion sensitivity separately from the scored acquisitions. Native Harbor 0.28.0 runs the main-container tests with no verifier override.

```text
Sequence API shapes and dtypes OK
R06_dense_crossing_devices_s1 peak shift error in affected window 0.13862705691537558
arrival, beta, gain [ 0.06282322  0.1124392  10.90980486] vs [ 0.06208698  0.11231206 10.82354915]
{'anatomy_rmse': 0.06211426303059035, 'vessel_density': 0.015066803588674392, 'temporal_change': 0.04014198171898358, 'distal_enhancement': 0.07359046425547051, 'mask_dice_loss': 0.005698497668796408}
R10_early_arrival_fast_bolus_s1 peak shift error in affected window 0.21231150169083285
arrival, beta, gain [1.78438581e-03 7.63985937e-02 1.23337372e+01] vs [1.33896202e-03 7.61421451e-02 1.23267582e+01]
{'anatomy_rmse': 0.05771392212334068, 'vessel_density': 0.010124947699760451, 'temporal_change': 0.028046130324205817, 'distal_enhancement': 0.01900597834395037, 'mask_dice_loss': 0.007209805335255948}
R06_dense_crossing_devices_s1 8 peak-window shift error [0.02477382 0.01308344]
R06_dense_crossing_devices_s2 8 peak-window shift error [0.04254743 0.01897849]
R06_dense_crossing_devices_s3 10 peak-window shift error [0.00536139 0.00667026]
R10_early_arrival_fast_bolus_s1 4 peak-window shift error [0.01017448 0.01985649]
R10_early_arrival_fast_bolus_s2 5 peak-window shift error [0.02649534 0.0070759 ]
R10_early_arrival_fast_bolus_s3 6 peak-window shift error [0.01320284 0.00368759]
0 60 max absolute errors B V U inverse-U [0.00000000e+00 0.00000000e+00 0.00000000e+00 2.66453526e-15]
5000000 60 max absolute errors B V U inverse-U [0.00000000e+00 0.00000000e+00 0.00000000e+00 3.05311332e-15]
DC and two harmonics, max absolute error 1.9984014443252818e-15
0.06 px off-phase jitter recovery slope 0.9712086523433959
288 shadows, relative L2 median, p95, max [0.05346615 0.07553219 0.08711984]
max by width [0.07614799 0.07240828 0.07648142 0.08711984]
Harbor 0.28.0 oracle reward 1.0 passed 82 / 82 seconds 68.25483797630295 RSS GiB 0.4068603515625
Harbor 0.28.0 nop reward 0.0 passed 4 / 81 seconds 8.702626856043935 RSS GiB 0.3022956848144531
```
