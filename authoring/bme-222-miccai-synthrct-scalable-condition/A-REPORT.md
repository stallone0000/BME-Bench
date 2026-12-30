# Round 0 engineering report

## System and scope

Stage 0 passed on real CPU operators. The private mapping in PROVENANCE.md covers the full preprint and pinned source. The benchmark isolates conditional slab decoding downstream of a learned encoder. It substitutes synthetic noisy local estimates and three supplied mode coefficients for learned weights. It does not train a network, reproduce patient performance or evaluate dose. All observations are generated in memory.

The supplied engine uses the upstream axial start rule, the paired canvas and overlap replacement from the registration model, and the full spatial transformer and integrator. The worker must instantiate the edited decoder. The verifier checks the protected source digests, executes the actual pair assembly in the worker and independently renders the returned velocity using the protected upstream transform in the parent. Only input arrays enter the worker over a pipe. Reference fields, points and derived targets stay with the grader. No private data are copied in the image. One interface smoke case passed with flow shape (5,3,11,8,9) and image shape (5,11,8,9). The unaltered source license accompanies the hidden verifier.

The twelve paired-subject regimes vary excursion, lateral imbalance, lag, dome position, lesion size, torsion, scatter, crop drift, outliers, coherent bursts and through-plane pitch. Each suite comprises 24 anatomies with 192 calibration states, 120 requested states and 9,000 landmark evaluations. The soft lung boundary, diaphragm, vessels, ribs, spine and nodule produce different spatial demands. All fields are anisotropic physical pullbacks. The navigator observes integrated motion. Its sparse endpoints include errors and sample across seams.

The oracle uses a robust simultaneous quadratic fit of slab frame offsets to overlap differences and sparse endpoints. Iterative full-field composition corrects the endpoint-to-velocity discrepancy. A tapered overlap residual enters the original pair merge. Shared state regression, tissue-dependent smooth continuation with a penalized polynomial basis and a final endpoint correction recover the requested modes. Smoothing reduces spurious volume changes and seam errors at the expense of local excursions and HU fidelity. The final correction recovers low-frequency displacement without estimating independent displacements for each requested phase.

## Verification

Arm64 Docker, offline, 2 CPU threads, 3 GiB cgroup memory and swap combined, no CUDA or checkpoints. Harbor 0.28.0 parsed the layout. Runs use the task image and shell verifier for dev. The independent run calls the identical evaluate function with a different seed under the same Docker limits. The independent seed was drawn after the solver, pooled thresholds and initial per-regime limits were fixed. The independent worst log-volume margin was 25.58%, so the per-regime log-volume limit was tightened from 0.0111 to 0.0108. The blind confirmation passed on first exposure with 17–20% pooled margins, but the most difficult landmark regime had only 11.40% margin. The local landmark limit was adjusted from 0.081 to 0.0845 mm to retain at least 15% in each measured worst case. Both local limit changes are disclosed because these suites informed calibration of the regime guards. All controls and all three suites were rerun. No solver, data, seed, metric or pooled threshold was changed in response to those runs. A separate preliminary calibration draw is retained in calibration/ and excluded here. Result logs under results/ use columns regime, landmark, HU, log volume, transition, minimum J, maximum J, pass. Elapsed times include Docker setup and solution installation.

Dev seeds 902341 and 902342. Independent first seed 906937673 and its successor. Blind confirmation used 840578447 and its successor, drawn after the solver and all four pooled thresholds were frozen.

| Run | Reward | Seconds | Peak MiB | Timeout multiple |
|---|---:|---:|---:|---:|
| reference.dev.1 | 1.0 | 62.363 | 891.50 | 9.62× |
| reference.dev.2 | 1.0 | 36.567 | 890.93 | 16.41× |
| reference.fresh.1 | 1.0 | 53.319 | 891.20 | 11.25× |
| reference.fresh.2 | 1.0 | 35.898 | 884.52 | 16.71× |
| reference.blind.1 | 1.0 | 53.184 | 889.10 | 11.28× |
| reference.blind.2 | 1.0 | 33.451 | 896.92 | 17.94× |

All three consecutive pairs had identical logged metrics and decisions. Headroom is 100 × (ceiling − observed) / ceiling. Worst means the largest of the 12 regime means on that column.

| Axis | Ceiling | Dev | Margin | Independent | Margin | Blind | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled landmark mm | 0.0695 | 0.056433996 | 18.800% | 0.057105805 | 17.833% | 0.056176354 | 19.171% |
| Pooled CT HU | 5.8 | 4.719126354 | 18.636% | 4.620244884 | 20.341% | 4.643612665 | 19.938% |
| Pooled log volume | 0.00855 | 0.006948844 | 18.727% | 0.006935460 | 18.884% | 0.006994959 | 18.188% |
| Pooled transition mm | 0.019 | 0.015454424 | 18.661% | 0.015927601 | 16.171% | 0.015706334 | 17.335% |
| Worst landmark mm | 0.0845 | 0.066055300 | 21.828% | 0.064282200 | 23.926% | 0.071768000 | 15.067% |
| Worst CT HU | 7.12 | 5.966164700 | 16.206% | 5.435948400 | 23.652% | 5.695639100 | 20.005% |
| Worst log volume | 0.0108 | 0.009037300 | 16.321% | 0.008260600 | 23.513% | 0.009104100 | 15.703% |
| Worst transition mm | 0.02747 | 0.023348200 | 15.005% | 0.022055100 | 19.712% | 0.021861600 | 20.416% |

| Hard check | Dev | Independent | Blind |
|---|---:|---:|---:|
| Valid finite outputs within component bound | 24/24 | 24/24 | 24/24 |
| Per-regime passes | 12/12 | 12/12 | 12/12 |
| Jacobians outside (0,4) | 0 | 0 | 0 |
| Jacobian range | 0.6850497 to 1.4803154 | 0.68364 to 1.4886305 | 0.6851724 to 1.5114063 |

## Negative controls on the final dev suite

The untouched and standalone controls stop at the missing decoder implementation. The standalone module provides its own reconstruction using uniform overlap, state projection and Gaussian filtering, and the harness never imports it. The decoupled control uses the real merge, a state pseudoinverse and Gaussian smoothing without navigator correction. The strong control fits full quadratic slab corrections by vector Huber regression with repeated flow updates, tapered overlap, robust conditional fitting, multiscale tissue-guided filtering and a final integrated navigator regression.

| Control | Reward | Landmark | CT | Log volume | Transition | Failed regimes | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | interface | 6.649 | 624.29 |
| standalone_bypass | 0.0 | — | — | — | — | interface | 4.657 | 625.22 |
| decoupled_or_static | 0.0 | 0.788317459 | 70.864922066 | 0.045344603 | 0.308115842 | 12 | 20.080 | 741.54 |
| strong_competent_baseline | 0.0 | 0.087340705 | 7.411345052 | 0.015009076 | 0.040650440 | 12 | 46.688 | 766.12 |

| Strong control regime | Landmark | CT | Log volume | Transition | Exceeded ceilings |
|---|---:|---:|---:|---:|---|
| 00 | 0.0695925 | 6.0210204 | 0.0121467 | 0.0324545 | log volume, transition |
| 01 | 0.0957746 | 7.5189630 | 0.0162810 | 0.0457574 | landmark, CT, log volume, transition |
| 02 | 0.0789311 | 6.3988541 | 0.0138926 | 0.0349856 | log volume, transition |
| 03 | 0.0917730 | 8.2290995 | 0.0165750 | 0.0443941 | landmark, CT, log volume, transition |
| 04 | 0.0846237 | 6.9667801 | 0.0143019 | 0.0366898 | landmark, log volume, transition |
| 05 | 0.0947164 | 7.1918320 | 0.0156892 | 0.0403994 | landmark, CT, log volume, transition |
| 06 | 0.0801148 | 7.0222298 | 0.0152221 | 0.0386283 | log volume, transition |
| 07 | 0.0807564 | 7.4898213 | 0.0142381 | 0.0370332 | CT, log volume, transition |
| 08 | 0.0747182 | 7.1304533 | 0.0147852 | 0.0377420 | CT, log volume, transition |
| 09 | 0.0912793 | 7.6164509 | 0.0141994 | 0.0470465 | landmark, CT, log volume, transition |
| 10 | 0.0995483 | 8.1587622 | 0.0160666 | 0.0465657 | landmark, CT, log volume, transition |
| 11 | 0.1062600 | 9.1918741 | 0.0167112 | 0.0461087 | landmark, CT, log volume, transition |

The strong control missed at least two ceilings in 12 regimes. These are mechanical control results. No frontier-model trial was conducted.

## Contract review and reproduction

Private check_geometry.py exercised 85 slab count, depth and end-padding combinations with exact reconstruction of matching slabs. It also verified a constant physical translation against independent trilinear interpolation with border replication, and tested signed analytic Jacobian determinants including a fold and excessive expansion. See geometry.log.

The contract fixes component order, units, grid origin, half-open slab ranges, crop padding, pull direction, integration duration and steps, continuous boundary sampling, valid zeros, state alignment, derivative stencils, landmark support, transitions, pooling, strict safeguards and inclusive error ties. There is no online window or sorting operation. Protected code fixes numerical rendering and the paired overlap interface.

From this directory run `./trial.sh build`, `./trial.sh reference smoke`, `./record.sh nop standalone_bypass decoupled_or_static strong_competent_baseline` and `./record.sh reference.dev.1 reference.dev.2 reference.fresh.1 reference.fresh.2 reference.blind.1 reference.blind.2`. The scripts pass all CPU thread flags and remove each container. Remove the temporary task image after verification. Run `python3 audit.py` in the Harbor environment for public checksums.
