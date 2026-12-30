# Round 0 engineering and gate report

Task `bme-125-medicalimage-beyond-the-lumir-chal` · T03_MIC · CPU on the ARM64 imaging stack

## System and evidence

The challenge study evaluates unlabeled pairwise brain MRI registration. This task reconstructs a bidirectional registration engine for known material maps without patient data or network downloads. See PROVENANCE.md for the pinned revision and source line crosswalk. One imperfect alignment can give good label transport but distort local volume or displace a small deep structure. Smoothing can hide the round-trip defect while erasing true spatial variation. All six objectives and zero folding must hold together.

The inputs are constructed in tests/phantom.py on 3D physical grids. The model includes cortical folds, a midline cleft, white matter, CSF, curved ventricular horns, paired deep structures, cerebellum and stem. Separate acquisitions share a material coordinate system, with smooth residual pose, two deformation scales and varying periventricular expansion or contraction. Each uses a receive field, signed tissue contrast differences across structures, magnitude noise and partial volume. Phase ghosts, slice blur and focal intensity change vary by regime. The registered participant receives images and spacing only. Truth maps are integrated independently with SciPy. Eight tissue classes split into 16 bilateral labels yield 512 stratified points per direction.

The public sampler retains the original misalignment. Restoring center alignment and border semantics is essential. The unchanged upstream VecInt.forward runs on both signs of the submitted physical velocity through the repaired SpatialTransformer. A separate parent process checks vector-Jacobian products, pull values and integration, then compares the fields actually produced by the worker to independent integration before scoring them. The source digital determinant and measurement routines test the full interior of both maps. A separate audit.py checks the stencils against direct signed volumes, detects a perturbed folded grid and confirms all six errors vanish on true fields across all cases. Transport Dice and round-trip error use a reference pull or composition to remove sampling bias.

The reference uses locally standardized intensities, support and signed distance channels. It brings the images toward a common midpoint via the upstream pull operator, recomputes robust image derivatives at three blur scales and solves damped linearizations with a cosine-domain high-order regularizer. This is an engineered instance optimizer, with no model training, hidden constants tied to case IDs or private data access.

## Mechanical gate

Reproduce with `bash gate.sh` from this directory. All six containers ran with Docker auto-removal, no network, two cores, a 3 GiB memory and swap cap, and no GPU. The base image supports native CPU execution, so no compose reservation was added. The image ID is `sha256:089e72554ab252bc13837afcc8b6d867391385b854b9a809b10f0bdeb63d90a4`. Individual raw logs are under evidence/. Wall times include test startup and all scoring. Peaks come from container memory.peak, in bytes.

| Run | Reward | Wall s | Peak bytes | Outcome |
|---|---:|---:|---:|---|
| nop | 0.0 | 6.809 | 864124928 | Starter passes smoke but fails the pull probe |
| standalone_bypass | 0.0 | 8.032 | 864415744 | Standalone application runs but the imported engine fails the pull probe |
| decoupled_or_static | 0.0 | 8.296 | 868077568 | Centroid translation passes operators and safety, fails quantitative gates |
| strong_competent_baseline | 0.0 | 17.735 | 926896128 | Safe across 12, misses 5 pooled axes and ≥2 axes on 7 cases |
| oracle1 | 1.0 | 24.630 | 914018304 | Passes all checks |
| oracle2 | 1.0 | 26.902 | 913526784 | Passes all checks |

Both clean runs have identical reported metrics to nine decimal places, 12/12 case passes, 24/24 oriented maps, zero nonpositive tested determinants, zero folded volume and all numerical probes passing. Those discrete checks allow no violations. The slower run leaves 22.30× timeout headroom. The highest oracle memory peak was 0.851 GiB with zero GPU allocation. These are direct Docker tests of the Harbor task scripts. No frontier-agent trial was run.

## Binding thresholds

Headroom is 100 × (limit − error) / limit. The worst column takes the maximum over the 12 bidirectional case scores. The alternative margin relative to the oracle itself is also in the 15–24% interval on every gate.

| Error | Pool | Limit | Headroom | Worst | Limit | Headroom |
|---|---:|---:|---:|---:|---:|---:|
| landmark | 1.162947859 | 1.4 | 16.93% | 1.450444906 | 1.74 | 16.64% |
| surface | 2.175937829 | 2.61 | 16.63% | 2.701408824 | 3.24 | 16.62% |
| overlap | 0.104371033 | 0.125 | 16.50% | 0.124634172 | 0.15 | 16.91% |
| volume | 0.418008294 | 0.5 | 16.40% | 0.496627417 | 0.596 | 16.67% |
| cycle | 0.018794218 | 0.0225 | 16.47% | 0.023117852 | 0.0277 | 16.54% |
| bending | 0.716510496 | 0.86 | 16.68% | 0.775039816 | 0.93 | 16.66% |

## Control discrimination

The independent strong control is a symmetric multiresolution demons implementation. It uses locally normalized signal, a support channel, centroid initialization, 70 iterations over three resolutions with unit-aware rescaling, midpoint composition, symmetric gradients, fluid and diffusion smoothing, a determinant check and final Gaussian regularization. It satisfies all operator and orientation tests. The static control uses the fitted centroid shift only. The bypass runs a separate implementation on a shifted volume without modifying the imported engine.

| Pooled measure | Translation | Strong control | Limit |
|---|---:|---:|---:|
| landmark | 6.594429542 | 1.405410249 | 1.4 |
| surface | 11.783294073 | 2.850565053 | 2.61 |
| overlap | 0.422349211 | 0.122069810 | 0.125 |
| volume | 1.000000001 | 0.556225924 | 0.5 |
| cycle | 0.023920946 | 0.026748774 | 0.0225 |
| bending | 0.999999999 | 1.006219513 | 0.86 |

| Case | Physical regime | Oracle | Strong control exceeds |
|---:|---|---|---|
| 0 | T1 residual pose | pass | bending |
| 1 | T2 receive bias and enlargement | pass | none |
| 2 | Inversion recovery focal change with ghost | pass | volume, bending |
| 3 | T1 thick slices and expansion | pass | surface, volume, cycle, bending |
| 4 | Susceptibility contrast with ghosts | pass | cycle, bending |
| 5 | T2 noisy thick slices and contraction | pass | surface, volume, cycle, bending |
| 6 | T1 pronounced expansion and high motion | pass | none |
| 7 | Inversion recovery focal change and expansion | pass | bending |
| 8 | Susceptibility contrast with bias and blur | pass | volume, cycle, bending |
| 9 | T1 contraction and phase ghost | pass | cycle, bending |
| 10 | T2 expansion with focal change | pass | none |
| 11 | Inversion recovery motion and focal change | pass | surface, overlap |

The strong control exceeded one or more ceilings on 9 regimes and at least two on 7. The status count uses the latter definition. The full per-case values are in the corresponding logs. These small synthetic volumes support reproducible engineering comparisons only. No clinical validity or performance on the original cohort is implied.
