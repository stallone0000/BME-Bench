# Role A engineering report

## Scope and integration

The task is inverse reconstruction of one left-ventricular 3D+t cine study per call. It retains the pinned conditional decoder, its learned attribute projection, sinusoidal queries, latent memory and temporal attention. The low-dimensional dense output expands into two closed 130-vertex surfaces in mm. The decoder sees a complete beat of 24 frames. The test workload spans 384 subjects, 9,216 frames and 2,396,160 material observations before masking. It requires no external data or downloads.

The full training entry imports absent utilities and expects cohort-specific HDF5. The independent decoder is executable. The compact head was fitted once with synthetic ventricular modes of size, thickness, ellipticity, radial shortening, long-axis motion and torsion. See train.py, train.log, the supplied source links and PROVENANCE.md. No training or convergence decision occurs at evaluation. This is a synthetic inverse problem, with no claim to clinical validation, a recreation of the paper's cohort performance or full-wave cardiac mechanics.

The base is bmebench-base-physics-robotics:arm64. CPU suffices. The worker calls CAE.recover in the cleaned model. The grader checks SHA-256 of the decoder prefix and weights, loads the verified prefix independently, generates the latent-conditioned reference for each hidden heart, and invokes the same decoder again on every returned code. The only writable extension point is below the marker. The reference evaluates a batch of perturbed codes to identify a local mesh tangent space. A standalone file cannot affect the fixed entry point.

## Inference and test design

Observed tracks superpose bulk respiratory translation, ring-specific stack slips, noise, false sector tracking, a moving shadow, individual loss and slice dropout. Each heart has weak diffuse motion outside the atlas plus a localized contraction deficit, with shear, phase variation, circumferential and longitudinal motion and attenuated outer amplitude. Within each regime the relative angular shadow is stratified. Regime definitions are in tests/phantom.py. The twelve rows differ jointly in velocity direction, timing, width, transmural gain and observation corruption.

The oracle estimates translations as nuisance variables with robust weights, initially registers the conditional model, searches for a regional defect using visibility-normalized matched responses and refines both the personal code and the spatial pulse. It eliminates translations by a Schur complement. Its symmetric packet and constant local direction ratios only approximate the asymmetric, spatially varying ground truth. The oracle only receives the observations, subject attributes and the public decoder. Its trade-off is between attributing motion to anatomy, regional dysfunction, tracking faults and scanner drift.

The verifier uses a separate interpreter and a numeric response channel. It checks both signed volumes, homologous wall vectors and every corresponding face. Errors are computed over all tracks including dropouts. See CONTRACT.md for units, seam, poles, wraparound, mask inclusivity, aggregation and hard bounds. There is no speed score.

## Determinism and resources

| Suite | Seed | Run | Reward | Seconds | Peak GiB | Timeout ratio | Output SHA-256 |
|---|---|---|---|---|---|---|---|
| Development | 12549 | 1 | 1.0 | 62.322 | 0.919 | 9.63 | 4df60105cbbdf9d101f01399b4f9debfc56359b8c5e085f19d4bbdfae5da411c |
| Development | 12549 | 2 | 1.0 | 55.164 | 0.92 | 10.88 | 4df60105cbbdf9d101f01399b4f9debfc56359b8c5e085f19d4bbdfae5da411c |
| Unseen | 1853403993 | 1 | 1.0 | 58.275 | 0.92 | 10.3 | 7264a4b8ba3c69a8618adc17453a6d48b804736a0f7dc8d21c342940a3870ba4 |
| Unseen | 1853403993 | 2 | 1.0 | 44.958 | 0.921 | 13.35 | 7264a4b8ba3c69a8618adc17453a6d48b804736a0f7dc8d21c342940a3870ba4 |

Peak is cgroup memory.peak in a 3 GiB container with swap disabled. CPU-only, zero GPU allocation. Times span verification through scoring. The second suite uses an independently drawn seed under the same twelve stress families. Outputs including code and displacement arrays were hashed as little-endian float64 in call order. This tests reproducibility and seed generalization, with no independent clinical validation.

## Quantitative locks

Headroom is 100 × (limit − error) / limit. Worst is the largest of twelve regime means separately for each error. Per-regime means are listed below, with full precision in runs/final*.log.

| Lock | Axis | Cap | Dev | Margin | Unseen | Margin |
|---|---|---|---|---|---|---|
| Pooled | Geometry | 0.231 | 0.1859442 | 19.50% | 0.1861584 | 19.41% |
| Pooled | Focal | 0.595 | 0.4837540 | 18.70% | 0.4771886 | 19.80% |
| Pooled | Quiet | 0.182 | 0.1476951 | 18.85% | 0.1472695 | 19.08% |
| Pooled | Motion | 0.072 | 0.0580423 | 19.39% | 0.0580839 | 19.33% |
| Pooled | Volume | 0.586 | 0.4644079 | 20.75% | 0.4699212 | 19.81% |
| Worst | Geometry | 0.257 | 0.2168517 | 15.62% | 0.2121313 | 17.46% |
| Worst | Focal | 0.82 | 0.6900496 | 15.85% | 0.6242607 | 23.87% |
| Worst | Quiet | 0.194 | 0.1603706 | 17.33% | 0.1568607 | 19.14% |
| Worst | Motion | 0.076 | 0.0626971 | 17.50% | 0.0615320 | 19.04% |
| Worst | Volume | 0.745 | 0.6249623 | 16.11% | 0.5844269 | 21.55% |

All discrete checks require zero violations. The minimum face dot ratio uses the squared reference normal for normalization. The wall projection divides by the reference wall length.

| Suite | Output errors | Face failures | Wall failures | Volume failures | Min face ratio | Min wall mm | Min cavity mL | Min wall mL |
|---|---|---|---|---|---|---|---|---|
| Dev | 0 | 0 | 0 | 0 | 0.9314985 | 5.4920769 | 36.0222119 | 74.7674476 |
| Unseen | 0 | 0 | 0 | 0 | 0.9313195 | 5.5207598 | 35.0273869 | 74.5386382 |

## Negative controls

The untouched workspace and the standalone alternative never implement the registered inverse. The static control decodes the population center without a residual field. The strong control performs 16 alternating robust registration steps, finite-difference sensitivity through the real decoder, per-slice and global shift elimination, density-normalized cylindrical smoothing over both walls with adaptive shrinkage, partial deblurring and geometric backtracking. It meets the interface and geometry requirements. Its numerical errors determine failure. The 120 s authoring target applies to the oracle. The baseline also ran to completion within the verifier timeout.

| Control | Reward | Seconds | Peak GiB | Pooled failures | Regimes failing 2+ errors |
|---|---|---|---|---|---|
| nop | 0.0 | 7.925 | 0.849 | Unimplemented entry | N/A |
| standalone_bypass | 0.0 | 8.844 | 0.849 | Unimplemented entry | N/A |
| decoupled_or_static | 0.0 | 16.525 | 0.905 | Geometry, Focal, Motion, Volume | 12 |
| strong_competent_baseline | 0.0 | 120.854 | 0.934 | Geometry, Focal, Quiet, Motion, Volume | 12 |

Strong control minima in the order of the safety table were 0.043255, 3.406666, 34.694658, 74.557684.

| Pooled control | Geometry | Focal | Quiet | Motion | Volume |
|---|---|---|---|---|---|
| decoupled_or_static | 1.9222527 | 3.0132961 | 0.1594586 | 0.1645949 | 14.2683050 |
| strong_competent_baseline | 0.4039348 | 1.7234668 | 0.2704435 | 0.1326281 | 0.7975885 |

### Development regime scores

| Regime | Geometry | Focal | Quiet | Motion | Volume | Failed limits |
|---|---|---|---|---|---|---|
| 1 | 0.1740174 | 0.4199805 | 0.1439433 | 0.0559584 | 0.3424941 | None |
| 2 | 0.1754485 | 0.4594248 | 0.1446812 | 0.0562405 | 0.4184497 | None |
| 3 | 0.2168517 | 0.6900496 | 0.1603706 | 0.0626971 | 0.6249623 | None |
| 4 | 0.1750950 | 0.4328670 | 0.1447306 | 0.0575167 | 0.4034605 | None |
| 5 | 0.1910331 | 0.4588747 | 0.1488149 | 0.0595332 | 0.4662963 | None |
| 6 | 0.1875478 | 0.5286822 | 0.1458187 | 0.0581811 | 0.5048273 | None |
| 7 | 0.2013520 | 0.5415788 | 0.1569880 | 0.0588979 | 0.5694915 | None |
| 8 | 0.1857098 | 0.4376097 | 0.1453733 | 0.0586131 | 0.4200425 | None |
| 9 | 0.1799441 | 0.4814791 | 0.1425762 | 0.0583256 | 0.4822805 | None |
| 10 | 0.1789466 | 0.4587193 | 0.1465328 | 0.0568019 | 0.4759492 | None |
| 11 | 0.1860149 | 0.4623739 | 0.1458982 | 0.0578000 | 0.3840418 | None |
| 12 | 0.1793699 | 0.4334088 | 0.1466134 | 0.0559417 | 0.4805987 | None |

### Unseen regime scores

| Regime | Geometry | Focal | Quiet | Motion | Volume | Failed limits |
|---|---|---|---|---|---|---|
| 1 | 0.1717213 | 0.3964960 | 0.1433846 | 0.0558703 | 0.4209654 | None |
| 2 | 0.1754697 | 0.4499510 | 0.1456647 | 0.0568188 | 0.4058328 | None |
| 3 | 0.1987701 | 0.5224668 | 0.1568607 | 0.0592796 | 0.5844269 | None |
| 4 | 0.1753331 | 0.4402485 | 0.1441142 | 0.0570430 | 0.4460298 | None |
| 5 | 0.1824205 | 0.4528789 | 0.1452283 | 0.0576420 | 0.4840426 | None |
| 6 | 0.1871924 | 0.4873754 | 0.1456984 | 0.0579208 | 0.5179839 | None |
| 7 | 0.2121313 | 0.6242607 | 0.1555415 | 0.0615320 | 0.5290909 | None |
| 8 | 0.1844118 | 0.4373690 | 0.1449478 | 0.0571902 | 0.4138807 | None |
| 9 | 0.1905254 | 0.5267183 | 0.1446959 | 0.0603638 | 0.5071041 | None |
| 10 | 0.1861512 | 0.4805003 | 0.1477800 | 0.0578799 | 0.4303633 | None |
| 11 | 0.1874138 | 0.4620830 | 0.1466403 | 0.0583649 | 0.4242566 | None |
| 12 | 0.1823601 | 0.4459158 | 0.1466779 | 0.0571020 | 0.4750769 | None |

### Strong baseline regime scores

| Regime | Geometry | Focal | Quiet | Motion | Volume | Failed limits |
|---|---|---|---|---|---|---|
| 1 | 0.3857560 | 1.5342780 | 0.2630563 | 0.1253240 | 0.6683430 | Geometry, Focal, Quiet, Motion |
| 2 | 0.3714857 | 1.6086946 | 0.2712172 | 0.1322334 | 0.6536276 | Geometry, Focal, Quiet, Motion |
| 3 | 0.4041633 | 1.9646887 | 0.2654307 | 0.1303814 | 0.8786512 | Geometry, Focal, Quiet, Motion, Volume |
| 4 | 0.3799518 | 1.6422434 | 0.2655129 | 0.1294544 | 0.7403688 | Geometry, Focal, Quiet, Motion |
| 5 | 0.4137061 | 1.6620881 | 0.2716758 | 0.1333258 | 0.8346039 | Geometry, Focal, Quiet, Motion, Volume |
| 6 | 0.4149770 | 1.7707948 | 0.2864967 | 0.1411825 | 0.8608742 | Geometry, Focal, Quiet, Motion, Volume |
| 7 | 0.4135243 | 1.9275593 | 0.2508556 | 0.1241761 | 0.9180794 | Geometry, Focal, Quiet, Motion, Volume |
| 8 | 0.4264009 | 1.6611137 | 0.2803801 | 0.1361489 | 0.7499361 | Geometry, Focal, Quiet, Motion, Volume |
| 9 | 0.4281108 | 1.8185010 | 0.2838547 | 0.1413795 | 0.9028247 | Geometry, Focal, Quiet, Motion, Volume |
| 10 | 0.3892559 | 1.8123266 | 0.2446470 | 0.1225889 | 0.9271430 | Geometry, Focal, Quiet, Motion, Volume |
| 11 | 0.4095140 | 1.6286915 | 0.2719542 | 0.1323422 | 0.6603253 | Geometry, Focal, Quiet, Motion |
| 12 | 0.4103721 | 1.6506219 | 0.2902415 | 0.1430005 | 0.7762850 | Geometry, Focal, Quiet, Motion, Volume |

## Reproduction

Use build.sh, then check.sh oracle 12549 finaldev1 and repeat with finaldev2. Use finalproof.sh for both held-out runs. For controls, pass the control filename, 12549 and final_ followed by the control filename to check.sh. Run audit.py for the public hashes. The final logs supersede exploratory measurements. The strong numerical baseline is a proxy, and no frontier-model trial was run by Role A.
