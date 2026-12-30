# Role A repair of bidirectional MRI registration

## Failure and resolution

Role B measured 0.629082302 relative log-volume error and 0.897939352 relative bending error on phase ghost pair 11, seed 70644. Residual pose pair 6, seed 69779, had bending error 0.833462639. The former failed the reward and all three exceeded the release guards. Short-scale changes in displacement can have small point error but large first and second differences. The previous optimizer left too much of that variation in the fitted velocity.

I changed the spectral regularizer in the reference solver. For eigenvalue λ of the physical negative discrete Laplacian normalized to a 4 mm reference, the penalty multiplier is now 2500λ⁶ + 0.2λ³ + 0.0001λ. This steepens the high frequency penalty without penalizing translation. The estimator retains robust symmetric image forces, contrast normalization, signed distance and mask channels, a texture reliability check, local bias removal and separation of global rotation from nonrigid motion. The three stages now use 12, 10 and 15 iterations and three damped inner updates. All parameters apply to every case. Only the two images and spacing enter the estimate. There are no case identifiers, labels or fitted scan templates in the solution.

| Measurement | Previous | Repaired | Original ceiling | Original margin after repair | Release ceiling | Release margin |
|---|---:|---:|---:|---:|---:|---:|
| Pair 11 volume | 0.629082302 | 0.474445967 | 0.596 | 20.395% | 0.596 | 20.395% |
| Pair 11 bending | 0.897939352 | 0.513886057 | 0.930 | 44.743% | 0.635 | 19.073% |
| Pair 6 bending | 0.833462639 | 0.450254384 | 0.930 | 51.586% | 0.635 | 29.094% |

The original 0.5066 volume and 0.7905 bending guards both hold. The reduction in local distortion costs some point accuracy. The mean landmark error went from 0.33635 to 0.37008 mm. I tightened eleven of twelve ceilings to calibrate difficulty across the two suites. Pair volume is unchanged. The only verifier edits relative to Role B are the two arrays in metrics.py. The old file is retained at evidence/r2/frozen-metrics.py. All original phantom simulations, signs, seeds, landmark selections, score computations, orientation checks and isolation rules are unchanged.

## System and independent checks

A common material frame encodes bilateral cerebral anatomy, deep tissue, cerebellum and ventricles. Opposite half flows produce the pair. The six acquisition families are residual pose, anisotropic sampling, bias, noise, focal signal change and phase ghosts, each under two contrasts. Deterministic image-only registration runs on CPU. The authorized ARM64 imaging base supplies the numerical stack. No GPU, training, external data or weights are required.

The corrected upstream SpatialTransformer handles trilinear image and vector pulls in the optimizer. The upstream VecInt.forward integrates the two signs through seven self-compositions. The worker observes the transformer calls and exports the actual integrated fields. Independent corner weights, autograd and SciPy integration verify the spatial semantics. The parent measures bilateral label transport, stratified landmark errors, tissue surface distance tails, relative log-volume, reference-corrected cycle and physical bending. Eleven positive determinant tests apply at every interior point of both maps. See PROVENANCE.md for the paper and source crosswalk. These are engineering tests on simulated anatomy and do not establish clinical performance.

The contract pins channel and axis order, the voxel center origin, physical spacing, time direction, positive and negative integration, interpolation, closed bounds, half ties, border handling, quantile interpolation, stencil signs, score supports and reduction order. Inputs are complete image pairs with no temporal streaming. Public smoke checks only the interface. PUBLIC-HANDOFF.md records public hashes and the anonymity audit.

## Reproduction and scope

Run bash gate.sh from this directory on the target host, followed by python3 verify_summary.py. The gate checks evidence/r2/current.sha256 and rebuilds the requested dev image. Each offline disposable container has two CPUs of quota, performance-core affinity and a 3 GiB combined memory and swap cap. The peak column is the cgroup high water mark. The verifier additionally checks conservative parent and child RSS. See evidence/r2/release for logs, JSON and rewards. Remove the dev image after replay.

Dev uses Role B's 12 pairs. An exploratory seed base 872913 was used while comparing regularizers. Fresh uses a separate phantom seed base 1493251 and landmark base 49328 in container-local copies, preserving all 12 acquisition settings. The estimator was fixed before these fresh images were evaluated. The fresh scores informed final threshold calibration, so this is a check of solver generalization and not an independent estimate of threshold selection. The provisional results are under evidence/r2/verified. The final gates below use one common limit table. Individual case guards can be less restrictive on one set because the hardest case differs between sets. No pooled score can compensate for a case failure.

The independent geometry replay in evidence/r2/geometry.log validates all 24 true pairs, including zero self-error for every metric and lower image error for the true pull than for identity or the reversed pull. Explicit matrix determinants and the implementation both gave 0.4535528702683476 on the perturbed grid. The same audit checks reflections, degenerate maps, half ties and domain boundaries.

## Native Harbor 0.28.0

The oracle trial under evidence/r2/harbor/repaired completed with reward 1.0, 15 of 15 checks passed, no exception and a valid reward. Its 14 non-resource records match the Docker development run exactly. The verifier reported peak memory of 1,197,608,960 bytes. The first direct Docker runs met the 120 s target on both suites. Native verification took 139.490378 s during shared-host contention, above that target but leaving a 4.30× timeout ratio. Total job duration including setup and cleanup was 169.75 s. Timing is reported separately from numerical acceptance.

## Final Docker runs

| Run | Reward | Passed checks | Failed pairs | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 15/15 | 0/12 | 113.524 | 737517568 |
| dev2 | 1.0 | 15/15 | 0/12 | 110.855 | 738852864 |
| fresh1 | 1.0 | 15/15 | 0/12 | 105.823 | 739008512 |
| fresh2 | 1.0 | 15/15 | 0/12 | 113.884 | 741515264 |
| nop | 0.0 | 1/15 | 12/12 | 70.778 | 674553856 |
| standalone_bypass | 0.0 | 1/15 | 12/12 | 60.769 | 674217984 |
| decoupled_or_static | 0.0 | 2/15 | 12/12 | 76.655 | 675201024 |
| strong_competent_baseline | 0.0 | 2/15 | 12/12 | 101.551 | 740098048 |

Both repetitions of each suite have identical operator, case and pool records, including minimum determinants. Peak memory is measured independently. The table counts the operator gate, 12 pair gates, the pool and memory. All four control rewards are zero.

## Error margins

Margin is 100 × (1 − error / limit). Case columns show the largest error among the 12 pairs and its zero-based index. Every other pair has at least that margin.


### dev1

| Error | Pool | Limit | Margin | Worst | Pair | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| landmark | 0.370077513 | 0.501 | 26.132% | 0.453666244 | 9 | 0.74 | 38.694% |
| surface | 0.95721357 | 1.314 | 27.153% | 1.06877058 | 10 | 1.67 | 36.002% |
| overlap | 0.0465707398 | 0.061 | 23.655% | 0.0772611851 | 9 | 0.1051 | 26.488% |
| volume | 0.271508675 | 0.361 | 24.790% | 0.474445967 | 11 | 0.596 | 20.395% |
| cycle | 0.00229512761 | 0.00318 | 27.826% | 0.00324780104 | 1 | 0.00441 | 26.354% |
| bending | 0.392086027 | 0.511 | 23.271% | 0.513886057 | 11 | 0.635 | 19.073% |

Minimum determinant 0.7078924408442789

### fresh1

| Error | Pool | Limit | Margin | Worst | Pair | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| landmark | 0.410136401 | 0.501 | 18.136% | 0.605691067 | 3 | 0.74 | 18.150% |
| surface | 1.07652433 | 1.314 | 18.073% | 1.36549395 | 3 | 1.67 | 18.234% |
| overlap | 0.0498029364 | 0.061 | 18.356% | 0.0861485743 | 1 | 0.1051 | 18.032% |
| volume | 0.295394101 | 0.361 | 18.173% | 0.394595991 | 3 | 0.596 | 33.793% |
| cycle | 0.00263183 | 0.00318 | 17.238% | 0.00360965827 | 3 | 0.00441 | 18.148% |
| bending | 0.414303459 | 0.511 | 18.923% | 0.517301103 | 0 | 0.635 | 18.535% |

Minimum determinant 0.6238792459856024

## Controls

The untouched starter fails the spatial checks. The standalone application builds its own corrected geometry and runs registration in a separate module, leaving the imported starter untouched. The static control repairs the sampler and fits a global mask translation. The strong solver uses three resolutions, locally standardized intensity and mask channels, integrated midpoint warps, normalized symmetric gradient forces, Gaussian update and field smoothing, and a determinant safeguard.

| Control | Operator | Pool failures | Pairs with at least two failed axes |
|---|---|---|---:|
| nop | False | landmark, surface, overlap, volume, cycle, bending | 12 |
| standalone_bypass | False | landmark, surface, overlap, volume, cycle, bending | 12 |
| decoupled_or_static | True | landmark, surface, overlap, volume, cycle, bending | 12 |
| strong_competent_baseline | True | landmark, surface, volume, cycle, bending | 12 |

| Pair | Family | Strong control failed axes |
|---:|---|---|
| 0 | pose | volume, cycle, bending |
| 1 | anisotropic | surface, volume, cycle, bending |
| 2 | bias | cycle, bending |
| 3 | noise | cycle, bending |
| 4 | focal | cycle, bending |
| 5 | ghost | cycle, bending |
| 6 | pose | volume, cycle, bending |
| 7 | anisotropic | volume, cycle, bending |
| 8 | bias | cycle, bending |
| 9 | noise | volume, cycle, bending |
| 10 | focal | volume, cycle, bending |
| 11 | ghost | surface, volume, cycle, bending |
