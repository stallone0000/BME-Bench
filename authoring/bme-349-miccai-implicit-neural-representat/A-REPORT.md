# Round 0 engineering report

## System and scope

The offline CPU task estimates left ventricular material motion from two positive-frequency tag images per frame and 48 unreliable absolute tracks per target. Each scan contains ED plus six nonuniformly timed targets. The material map combines area-changing annular contraction, depth-dependent torsion, anisotropic stretch, rotated nonlinear shears and translation. Inverse mapping at pixel centers transports a perturbed tag phase. Complex noise, correlated drift, interfering stationary signal, partial dropout, fading, gross correspondence errors and random missingness complicate registration. The simulator generates new scans from hierarchical seeds. No patient data or pretrained weights are used.

Twelve profiles in index order emphasize moderate contraction, deep contraction, rotation, translation with short pitch, regional shear, late fading, sector dropout, low SNR, observer error, weak contraction with through-plane area change, combined short-pitch twist and combined decay with shear. Each has eight independent scans. The development seed is 61409 and the fresh seed is 504316. The fresh suite redraws all random parameters within the same profile families. It tests seed generalization within a simulation. Clinical generalization is outside this experiment.

## Execution and coupling

The editable module implements the missing sequence encoder in a subclass of the adapted upstream motion engine. The worker invokes inherited ED pairing. The grader accepts only signed latent codes, checks source integrity and uses a separate process to execute the fixed upstream sine layers, ReLU modulation and final linear displacement readout. The autograd operator differentiates through the annular chart, and the source projection and chord routines produce all strain scores. The Jacobian at 600 sites per frame, oriented triangles and image bounds constrain the field. The sealed reference positions and derivatives come from the analytic phantom and centered numerical differentiation. See PROVENANCE.md for the source crosswalk.

The reference uses robust spatial fits to disambiguate phase wraps, demodulated complex interpolation, iteratively reweighted updates transported by the current deformation gradient, curvature penalties, a coupled linearization of determinant variation and temporal subspace filtering. Spatial smoothing trades local motion against strain stability. Area coherence trades wall thickening against point fidelity. Temporal filtering trades noise against regional delay. The estimator needs no training, simulator parameters, fixture labels or case indices.

Checks in validate.py on additional random codes and a separate phantom draw per profile gave the following result.

Interface OK
max displacement discrepancy, max F discrepancy, max coordinate 1.3739009929736312e-15 2.9354380037815986e-11 35.110652209691466

## Calibration

An initial cut on seed 802176 passed with a pooled global error of 0.395129 pp but had 12.78% headroom. Before drawing the final independent suite, the pooled global cap changed from 0.453 to 0.469 pp and the per-regime cap from 0.595 to 0.610 pp. Pooled radial moved from 2.025 to 2.05 pp and worst velocity from 1.45 to 1.47 mm/s for seed variation. A second calibration pair on 337915 exposed variability in the per-regime maximum. The global worst cap moved to 0.640 pp and position tightened from 0.201 to 0.199 mm. All other limits and the solver stayed fixed. Both preliminary pairs are retained in calibration/. The final independent seed was chosen after these changes. All controls and both suites below were run with the final caps.

## Reference evidence

Run `./build`, `./check` and `./controls` in this directory to reproduce the image and evidence logs. The private run wrapper stages a temporary verifier copy with only the scan seed and count configurable. The development values are the shipped defaults. All runs use ARM64 Docker, no network, no GPU, two CPUs, a 3 GiB cgroup ceiling, no extra swap and two-thread environment variables. Numerical kernels use one thread per process. Times include the full test script. Peak memory comes from cgroup memory.peak, including both processes. Both consecutive pairs had identical code SHA-256 and all regime scores.

| Run | Reward | Seconds | 600 s / time | Peak MiB | Minimum J | Maximum J |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 13.343 | 45.0× | 718.5 | 0.96434 | 1.09235 |
| dev2 | 1.0 | 11.638 | 51.6× | 716.7 | 0.96434 | 1.09235 |
| fresh1 | 1.0 | 13.611 | 44.1× | 718.7 | 0.97079 | 1.08267 |
| fresh2 | 1.0 | 11.978 | 50.1× | 716.2 | 0.97079 | 1.08267 |

dev codes `8a830e7809310d5e6d5950593a846c7d378ccbceded76e249243e673cc0fcb6d`

fresh codes `57e8e1bed5c2727dffd26359bff0d72155c690600fde15adcd7c903e76dd5e79`

Margin is 100 × (cap − error) / cap. Worst takes the maximum of each column over all 12 regime RMS values. Strain units are percentage points.

| Lock | Error | Cap | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Position mm | 0.162 | 0.132818 | 18.01% | 0.131423 | 18.87% |
| Pooled | Global strain | 0.469 | 0.369106 | 21.30% | 0.387615 | 17.35% |
| Pooled | Local radial | 2.05 | 1.659381 | 19.05% | 1.681997 | 17.95% |
| Pooled | Local circumferential | 1.015 | 0.832808 | 17.95% | 0.834286 | 17.80% |
| Pooled | Velocity mm/s | 1.2 | 0.983097 | 18.08% | 0.987225 | 17.73% |
| Worst | Position mm | 0.199 | 0.163722 | 17.73% | 0.165538 | 16.81% |
| Worst | Global strain | 0.64 | 0.490766 | 23.32% | 0.535087 | 16.39% |
| Worst | Local radial | 2.46 | 2.016788 | 18.02% | 1.961739 | 20.25% |
| Worst | Local circumferential | 1.24 | 1.012017 | 18.39% | 1.001793 | 19.21% |
| Worst | Velocity mm/s | 1.47 | 1.184761 | 19.40% | 1.184725 | 19.41% |

All four runs met the discrete gates with zero invalid codes, inverted triangles, off-image landmarks or determinant violations (allowed range 0.65–1.40). Each run checks 345,600 determinants and 165,888 triangles. Thresholds here are engineering tests on phantoms.

## Negative controls

| Control | Reward | Position | Global | Radial | Circumferential | Velocity | Physical pass |
|---|---:|---:|---:|---:|---:|---:|---|
| nop | 0.0 | — | — | — | — | — | not reached |
| standalone_bypass | 0.0 | — | — | — | — | — | not reached |
| decoupled_or_static | 0.0 | 1.101705 | 3.913194 | 18.044776 | 8.162022 | 11.456418 | False |
| strong_competent_baseline | 0.0 | 0.164021 | 0.409924 | 4.152597 | 1.286041 | 1.325210 | True |

The untouched starter and the standalone radial basis interpolation predictor leave the required module untouched. The integrity gate rejects both before scoring. The static control fits robust regularized codes to landmarks alone. The strong control performs robust track initialization, complex carrier removal, nine coarse-to-fine phase refinement steps with joint amplitude and residual weights, deformation-gradient transport, bending regularization and temporal singular value shrinkage. It passes the physical constraints and uses the same network. It lacks the reference's coupled area penalty and frequency-specific temporal filter.

| Profile | Position | Global | Radial | Circumferential | Velocity | Violated regime caps |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.187071 | 0.538228 | 5.024555 | 1.402280 | 1.356455 | Local radial, Local circumferential |
| 1 | 0.157664 | 0.428226 | 4.834562 | 1.098403 | 1.250702 | Local radial |
| 2 | 0.166616 | 0.352007 | 3.732921 | 1.390714 | 1.378089 | Local radial, Local circumferential |
| 3 | 0.133515 | 0.318071 | 3.735353 | 1.026455 | 0.963042 | Local radial |
| 4 | 0.163508 | 0.356636 | 3.469144 | 1.309163 | 1.406549 | Local radial, Local circumferential |
| 5 | 0.164059 | 0.432223 | 4.136281 | 1.341706 | 1.448582 | Local radial, Local circumferential |
| 6 | 0.201890 | 0.503247 | 4.496435 | 1.579049 | 1.637585 | Position mm, Local radial, Local circumferential, Velocity mm/s |
| 7 | 0.156786 | 0.371696 | 3.985598 | 1.264976 | 1.233391 | Local radial, Local circumferential |
| 8 | 0.132188 | 0.352694 | 3.990176 | 0.971365 | 1.094476 | Local radial |
| 9 | 0.182382 | 0.358854 | 3.723200 | 1.478553 | 1.331631 | Local radial, Local circumferential |
| 10 | 0.138606 | 0.384669 | 4.258451 | 1.131559 | 1.141690 | Local radial |
| 11 | 0.168679 | 0.460160 | 4.154180 | 1.291707 | 1.512970 | Local radial, Local circumferential, Velocity mm/s |

The strong control exceeded two or more regime caps in 8 profiles. This establishes separation against the measured controls. No frontier agent trial was performed.
