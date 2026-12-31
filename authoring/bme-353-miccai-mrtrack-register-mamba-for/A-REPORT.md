# Role A engineering report

## Scope and decision

Stage 0 passes. I verified the checkout, read the 11-page full text, and linked the prefetched PDF, extraction and checkout. No B or C report existed. See PROVENANCE.md for the source map and the discrepancies between the paper and the release. The task tests causal in-plane aspiration tracking and adds a 66.7 ms latency-compensation target. It does not replicate the trained model's published accuracy.

The source has portable scan code. The CPU path fits without a pretrained backbone or a CUDA extension. The task uses the authorized physics and robotics ARM64 base, root, no added dependencies, no GPU request and no compose override. Harbor 0.28.0's Task loader validated the manifest and test layout. Validation used direct offline Docker runs.

## Critical path

The verifier checks the vendor section of transhead.py and scan.py before computing any inputs. Each 24 × 112 display strip becomes 168 spatial segments. The released four-way flattening, projected parameters, selective state recurrence, register readout, inverse permutations and summation operate on every segment. One channel carries intensity and one carries the normalization reference. The descriptor joins an eight-frame chronological bank. The second set of scans transfers it into the initial tile template. The fixed operators use the released append and prepend order with one register per segment. Only current scan responses and the retrieved dynamic template cross the worker pipe. A separate worker imports the actual head and tracker. A standalone script cannot supply an alternative answer file. The verifier overlaps private scanner work with inference and waits for each reply before releasing the next image. The worker protocol enforces causal delivery, with ordinary benchmark trust in submissions respecting filesystem boundaries.

The oracle combines dynamic template contrast, short echo history, directional shaft support and subpixel image likelihoods with three seeded sequential Monte Carlo filters. These track the unknown stroke phase, rate, excursion, shape, centre, transverse coupling and drift. A missing-echo likelihood and dispersed phase proposals maintain hypotheses during loss. Consensus suppresses isolated false locks, and rollouts and bounded marker updates couple tracking and forecasting. Its motion prior includes rounded triangular and sinusoidal strokes appropriate to the phantom. It reads no hidden regime index, generator parameter, trajectory or future frame. The smoke fixture covers interface and finite shape only.

## Physical scope and audit

The generator uses a rectified 0.35 mm grid at 30 Hz. It simulates coherent moving tissue using correlated quadrature envelopes and log compression, sloping fascia, a finite-width shaft with a distal reflector, motion-dependent point spread, attenuation bursts, reverberation and competing moving returns. Strokes vary from slow robotic to fast manual, with frequency modulation, angle-dependent amplitude and differential transverse motion. Truth comes from the continuous trajectory before imaging jitter. It is a display-domain phantom without raw acoustic wave propagation or clinical validation. The marker bounds are display safeguards. They are not patient safety claims.

The contract pins the initial time, sample alignment, coordinate origin, pitch, row order, block centres, scanner boundaries, finite-history convention, final two predictions, hard tolerances, tail cardinality and tie behavior, plus the order of pooling and roots. The independent scorer uses all samples including occlusions. The simultaneous objectives penalize smoothing through turns, chasing echoes, overconfident extrapolation, and large failures hidden by easy clips.

## Reproduction

Build environment/ with the exact tag bmebench-a-bme-353-miccai-mrtrack-register-mamba-for:dev. In this private directory run ./run.sh with dev, blind, fresh or regression, or with one of the four control directory names. Each invocation uses a fresh disposable 2-CPU, 3-GiB container with network disabled and all four thread variables set to two. The verifier uses one Torch thread for the scanner. The public handoff lists hashes. Raw measurements below use the final build. Earlier concurrent development runs on a busy host took 140–145 seconds. The final verifier overlaps scanning and estimation, and validation uses at most two concurrent disposable containers, with half as many independent cines per condition. The original timing experiment and pilot diagnostics are excluded from final scoring.

The initial 32-cine per condition prototype also took 123 seconds in a single run under heavy load. The scored protocol keeps the full 96-frame history and 12 regimes with 16 independent cines apiece. The compact pilot used seed 3638823045. An early holdout at 2656692014 exposed a false lock and now serves as a regression test. Its worst tip mean was 0.79655 mm and worst tail 4.24885 mm. Wider phase proposals, extra process noise and revised shaft contrast reduced those to 0.64302 and 3.11395 mm. I also changed the transverse metric from the mean to the 80th percentile to test sustained off-axis errors independently of the largest outliers already penalized in the Euclidean tail.

Seed 3037749943 was drawn after freezing the revised tracker. The preliminary scoring check informed two limits. The pooled tail ceiling initially tightened from 2.42 to 2.32 mm and the condition displacement ceiling rose from 0.801 to 0.820 mm. I then drew an additional independent seed, 187862785, and ran the frozen system twice. Both runs passed, with a 12.73% tail margin. To respect the 15% minimum, I set the final tail ceiling to 2.39 mm and repeated all suites and controls. The solver never changed during these calibrations. See logs/tail-calibration for the earlier runs. The stress tests assess generalization to unseen trajectories. Their scores informed the final cutoffs, so they are independent of tracker tuning but not of threshold selection.

All five pooled losses on the dev and final stress suites have 15–24% room. Two development maxima (tip and transverse), one stress maximum (transverse), and the earlier fresh pooled tail have 24–26% room. The extra room protects the margins on harder seeds. None exceed 28%. No seed is discarded or substituted to turn a miss into a pass.

Private parity.sh loads the two original forward_core methods and the original selective_scan_ref from a read-only mount. Maximum absolute differences on the fixed numerical probe were both zero. With equal first and current frames, an intermediate brighter frame changed the retrieved template by 0.029833747 while the search response stayed identical. Once the differing frame aged out, the two templates matched exactly. See logs/parity.

## Measurements

The dev seed is 3587801, the stress seed is 187862785 and the earlier fresh seed is 3037749943. Only the seed changes. Each seed regenerates tissue fields, trajectory parameters, distractors, dropout timing, speckle and batch permutations. Scores are in mm. Margin is 100 × (limit − measured) / limit. The worst column uses the maximum over all conditions separately for each loss.

| Lock | Axis | Limit | Dev | Margin | Stress | Margin | Earlier fresh | Margin | Regression | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pool | Tip | 0.532 | 0.430838 | 19.02% | 0.448961 | 15.61% | 0.416005 | 21.80% | 0.437679 | 17.73% |
| pool | Tail | 2.39 | 1.952520 | 18.30% | 2.024648 | 15.29% | 1.777531 | 25.63% | 1.945421 | 18.60% |
| pool | Displacement | 0.6 | 0.481547 | 19.74% | 0.491965 | 18.01% | 0.467587 | 22.07% | 0.490837 | 18.19% |
| pool | Forecast | 1.61 | 1.291296 | 19.80% | 1.308704 | 18.71% | 1.261687 | 21.63% | 1.285949 | 20.13% |
| pool | Transverse | 0.238 | 0.184171 | 22.62% | 0.191340 | 19.60% | 0.187322 | 21.29% | 0.190027 | 20.16% |
| worst | Tip | 0.758 | 0.567000 | 25.20% | 0.620068 | 18.20% | 0.593169 | 21.75% | 0.643015 | 15.17% |
| worst | Tail | 3.76 | 2.925708 | 22.19% | 2.886592 | 23.23% | 2.992369 | 20.42% | 3.113945 | 17.18% |
| worst | Displacement | 0.82 | 0.653899 | 20.26% | 0.665269 | 18.87% | 0.690689 | 15.77% | 0.644460 | 21.41% |
| worst | Forecast | 2.115 | 1.683685 | 20.39% | 1.772829 | 16.18% | 1.689257 | 20.13% | 1.762093 | 16.69% |
| worst | Transverse | 0.315 | 0.235275 | 25.31% | 0.237264 | 24.68% | 0.241415 | 23.36% | 0.267316 | 15.14% |

All seven oracle runs passed the scanner, shape, finite output, initialization, image bounds, step and lead checks with zero violations. Each run covers 18,432 predictions including 192 initializations, 18,240 transitions and 18,048 scored forecasts. The 7 and 11 mm marker limits are hard constraints enforced by projection. No accuracy margin is assigned to a binary invariant.

| Run | Reward | Verifier s | 600 s / runtime | Peak MiB | SHA-256 of prediction bytes |
| --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 17 | 35.29× | 682.98 | 128a42fd3b6b0e0536a1e5cd75987d742866c4378f9c6e124d4da26c90bee12a |
| dev2 | 1.0 | 18 | 33.33× | 682.48 | 128a42fd3b6b0e0536a1e5cd75987d742866c4378f9c6e124d4da26c90bee12a |
| fresh1 | 1.0 | 19 | 31.58× | 682.40 | 75e05eedfb061b956ffb34c40816c7efec6a399947129ece99e0182dc80e6329 |
| fresh2 | 1.0 | 17 | 35.29× | 683.14 | 75e05eedfb061b956ffb34c40816c7efec6a399947129ece99e0182dc80e6329 |
| blind1 | 1.0 | 16 | 37.50× | 684.00 | 4193ce1a23644491d1f7fb5da8eecb141f9214a7bcc9333957bd3838e5cdb483 |
| blind2 | 1.0 | 18 | 33.33× | 682.07 | 4193ce1a23644491d1f7fb5da8eecb141f9214a7bcc9333957bd3838e5cdb483 |
| regression | 1.0 | 17 | 35.29× | 682.39 | 87c47fcf9d68cce62d4bae452a2543e77fccc85f39d37b856f5e69775a525a2d |
| nop | 0.0 | 3 | 200.00× | 657.52 | no output |
| standalone_bypass | 0.0 | 3 | 200.00× | 658.50 | no output |
| decoupled_or_static | 0.0 | 17 | 35.29× | 675.07 | 7e9329f38a6083f47f6888817f044be5f42d7c9d65ee28fd3354cc5ed789d966 |
| strong_competent_baseline | 0.0 | 16 | 37.50× | 676.26 | 68439983052cdf6664b8a2bcd83b1f991bc3f2be6e73ea6ac8672383a27added |

Runtime uses the shell seconds counter around tests/test.sh. Memory is cgroup memory.peak after verification, including the worker. There is no GPU allocation. Detailed raw logs are in logs/.

## Wrong controls

| Control | Reward | Tip | Tail | Displacement | Forecast | Transverse | Pooled failures | Regimes failing ≥2 limits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | — | — | — | — | — | interface failure | — |
| standalone_bypass | 0.0 | — | — | — | — | — | interface failure | — |
| decoupled_or_static | 0.0 | 1.676256 | 9.839269 | 2.667239 | 4.534348 | 0.440424 | 5 | 12 |
| strong_competent_baseline | 0.0 | 0.742018 | 4.559360 | 0.921773 | 2.369122 | 0.244815 | 5 | 8 |

The untouched starter fails at the unimplemented head. The standalone control installs a separate Gaussian peak tracker without extending the supplied head. The worker never dispatches to that program. The static control uses the full image head with peak localization, a bounded step and a held forecast. The strong control uses the earlier reference image head, including template contrast, echo history and directional shaft support. It fits 29 confidence-weighted harmonic regressions over a sliding window, uses residual-based model averaging, transverse drift and confidence-dependent spatial gating, and refines peak locations by a local soft centroid. Both numerical controls obey marker limits and finish all frames.

## Condition scores

Conditions follow REGIMES in tests/phantom.py from slow guided strokes to faster manually modulated motion. All pool and condition comparisons use raw values. Displayed numbers are rounded.

### dev1 

| Condition | Tip | Tail | Displacement | Forecast | Transverse | Failed limits |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.265934 | 0.990547 | 0.292177 | 0.845740 | 0.137018 | 0 |
| 2 | 0.311104 | 1.291320 | 0.319425 | 1.052005 | 0.146636 | 0 |
| 3 | 0.507336 | 2.925708 | 0.570343 | 1.446023 | 0.193081 | 0 |
| 4 | 0.325536 | 1.493337 | 0.399118 | 0.886028 | 0.172799 | 0 |
| 5 | 0.423840 | 1.845225 | 0.412644 | 1.231081 | 0.235275 | 0 |
| 6 | 0.402247 | 1.755128 | 0.413954 | 1.102465 | 0.168225 | 0 |
| 7 | 0.402227 | 2.069773 | 0.550835 | 1.238414 | 0.148250 | 0 |
| 8 | 0.535769 | 2.481627 | 0.575428 | 1.547280 | 0.225822 | 0 |
| 9 | 0.423866 | 1.797067 | 0.438145 | 1.215276 | 0.205659 | 0 |
| 10 | 0.484528 | 2.150798 | 0.589496 | 1.603139 | 0.180096 | 0 |
| 11 | 0.567000 | 2.489212 | 0.653899 | 1.644414 | 0.208185 | 0 |
| 12 | 0.520666 | 2.140499 | 0.563101 | 1.683685 | 0.189008 | 0 |

### blind1 

| Condition | Tip | Tail | Displacement | Forecast | Transverse | Failed limits |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.239857 | 0.864451 | 0.236484 | 0.748853 | 0.126755 | 0 |
| 2 | 0.434950 | 1.985507 | 0.410736 | 1.203787 | 0.193724 | 0 |
| 3 | 0.506627 | 2.886592 | 0.493466 | 1.282459 | 0.215617 | 0 |
| 4 | 0.341829 | 1.662036 | 0.402950 | 1.077147 | 0.145786 | 0 |
| 5 | 0.473668 | 2.235348 | 0.521912 | 1.248837 | 0.202513 | 0 |
| 6 | 0.437787 | 2.082609 | 0.505727 | 1.294889 | 0.174000 | 0 |
| 7 | 0.320319 | 1.374127 | 0.459146 | 1.062201 | 0.145753 | 0 |
| 8 | 0.620068 | 2.877578 | 0.621123 | 1.679841 | 0.228038 | 0 |
| 9 | 0.460602 | 1.914622 | 0.498506 | 1.275930 | 0.237264 | 0 |
| 10 | 0.400282 | 1.423796 | 0.446568 | 1.484033 | 0.173869 | 0 |
| 11 | 0.548867 | 2.392287 | 0.665269 | 1.573647 | 0.221629 | 0 |
| 12 | 0.602672 | 2.596824 | 0.641689 | 1.772829 | 0.231134 | 0 |

### fresh1 

| Condition | Tip | Tail | Displacement | Forecast | Transverse | Failed limits |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.253219 | 0.953405 | 0.286420 | 0.811575 | 0.121921 | 0 |
| 2 | 0.395701 | 1.862391 | 0.373771 | 1.155676 | 0.179791 | 0 |
| 3 | 0.356578 | 1.488108 | 0.379676 | 1.063452 | 0.203227 | 0 |
| 4 | 0.365025 | 1.875983 | 0.472441 | 1.094388 | 0.168779 | 0 |
| 5 | 0.405692 | 1.618137 | 0.407864 | 1.038488 | 0.215640 | 0 |
| 6 | 0.373176 | 1.614457 | 0.427499 | 1.109992 | 0.162780 | 0 |
| 7 | 0.323892 | 1.306135 | 0.458256 | 1.080691 | 0.146927 | 0 |
| 8 | 0.593169 | 2.722194 | 0.661448 | 1.649659 | 0.226241 | 0 |
| 9 | 0.471134 | 1.961362 | 0.542363 | 1.322512 | 0.241415 | 0 |
| 10 | 0.389652 | 1.283940 | 0.415977 | 1.467694 | 0.188404 | 0 |
| 11 | 0.588761 | 2.992369 | 0.690689 | 1.689257 | 0.193931 | 0 |
| 12 | 0.476062 | 1.651890 | 0.494634 | 1.656855 | 0.198812 | 0 |

### regression 

| Condition | Tip | Tail | Displacement | Forecast | Transverse | Failed limits |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.238951 | 0.890769 | 0.259568 | 0.774448 | 0.121129 | 0 |
| 2 | 0.395227 | 1.982600 | 0.470277 | 1.203426 | 0.165031 | 0 |
| 3 | 0.433161 | 2.209994 | 0.532548 | 1.226947 | 0.190024 | 0 |
| 4 | 0.309727 | 1.358586 | 0.420098 | 0.931951 | 0.142755 | 0 |
| 5 | 0.441802 | 1.934663 | 0.469272 | 1.227074 | 0.219590 | 0 |
| 6 | 0.402119 | 1.755416 | 0.420701 | 1.152243 | 0.168723 | 0 |
| 7 | 0.329237 | 1.408613 | 0.367859 | 1.053156 | 0.145599 | 0 |
| 8 | 0.643015 | 3.113945 | 0.643415 | 1.762093 | 0.251753 | 0 |
| 9 | 0.482935 | 2.138670 | 0.540783 | 1.295474 | 0.212702 | 0 |
| 10 | 0.485523 | 2.049507 | 0.581894 | 1.585323 | 0.190279 | 0 |
| 11 | 0.548805 | 2.220090 | 0.539171 | 1.530840 | 0.267316 | 0 |
| 12 | 0.541647 | 2.282203 | 0.644460 | 1.688410 | 0.205420 | 0 |

### decoupled_or_static 

| Condition | Tip | Tail | Displacement | Forecast | Transverse | Failed limits |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.572050 | 10.675088 | 2.580302 | 4.264898 | 0.307136 | 4 |
| 2 | 1.909965 | 11.152754 | 2.677309 | 4.629152 | 0.614875 | 5 |
| 3 | 1.686232 | 9.845819 | 2.650143 | 3.898712 | 0.394547 | 5 |
| 4 | 1.779631 | 9.944521 | 2.668226 | 4.011709 | 0.527774 | 5 |
| 5 | 1.486892 | 8.667669 | 2.620616 | 3.943081 | 0.441358 | 5 |
| 6 | 1.547421 | 9.329629 | 2.473067 | 4.464135 | 0.383635 | 5 |
| 7 | 1.740772 | 10.023498 | 2.798696 | 4.811478 | 0.380330 | 5 |
| 8 | 1.925818 | 10.896956 | 2.813953 | 4.907485 | 0.645513 | 5 |
| 9 | 1.719562 | 9.553572 | 2.711069 | 4.701537 | 0.476103 | 5 |
| 10 | 1.363248 | 8.415731 | 2.499588 | 4.843815 | 0.320789 | 5 |
| 11 | 1.799619 | 10.004138 | 2.921059 | 4.996264 | 0.411036 | 5 |
| 12 | 1.583860 | 9.561856 | 2.592834 | 4.939912 | 0.381989 | 5 |

### strong_competent_baseline 

| Condition | Tip | Tail | Displacement | Forecast | Transverse | Failed limits |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.451442 | 2.430956 | 0.645728 | 1.868746 | 0.191387 | 0 |
| 2 | 1.143236 | 8.199772 | 1.109440 | 3.422403 | 0.203066 | 4 |
| 3 | 0.859394 | 5.266449 | 0.993179 | 2.449411 | 0.238726 | 4 |
| 4 | 0.761329 | 5.059884 | 0.906198 | 2.510513 | 0.227638 | 4 |
| 5 | 1.089217 | 7.162331 | 0.990046 | 2.975198 | 0.332625 | 5 |
| 6 | 0.573142 | 3.077224 | 0.766847 | 1.746332 | 0.252911 | 0 |
| 7 | 0.542767 | 3.322042 | 0.846358 | 1.953208 | 0.195193 | 1 |
| 8 | 0.892371 | 5.317089 | 1.096344 | 2.598767 | 0.324866 | 5 |
| 9 | 0.586798 | 3.119146 | 0.740856 | 1.785316 | 0.271449 | 0 |
| 10 | 0.738553 | 4.646263 | 1.094126 | 2.579522 | 0.238980 | 3 |
| 11 | 0.720462 | 4.146695 | 1.016014 | 2.395548 | 0.239231 | 3 |
| 12 | 0.545500 | 2.964467 | 0.856135 | 2.144504 | 0.221706 | 2 |

The results establish failure of these controls on the fixed suite. No blind frontier-agent trial or clinical validation is claimed.
