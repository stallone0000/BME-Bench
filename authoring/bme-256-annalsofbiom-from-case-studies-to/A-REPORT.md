# Role A verification report

## Scope and fit

The benchmark exercises the 4D-flow velocity preparation stage of the pipeline in the private citation. The release implements this MRI engine as well as anatomical modeling and meshing. It does not supply the clinical images or a runnable downstream FSI job. The selected stage is independently executable on ARM64 on manufactured fields. This avoids allocating a cluster or training a segmenter. A pass says nothing about patient outcomes.

The measured quantities are three Cartesian velocities on 22 × 22 × 9 grids for twenty simultaneous phases per cycle, twice at distinct encoding ranges. This makes 522,720 velocity measurements per scan plus 174,240 magnitudes. One suite has 96 scans, processed successively. There is no stochastic training or wall time score. The reference uses only the submitted inputs and has no access to held-out truth, seeds or phantom coefficients.

## Source on the execution path

The scanner arrays are generated in the acquisition order. The fixed driver retains the axis swap, spatial reversal, component signs and permutation from Dicoms_to_vtk.py 110–137 and calls the extracted polynomial fit from utils/utils_registered.py 237–377 twice. Background fitting uses the reference tissue mask and a quadratic initial model. The driver passes the corrected pair directly to the velocity module. The supplied component-wise 4D phase operator from lines 394–481 is retained in that editable source. The oracle extends the module and uses this operator on the high-range acquisition. The driver and background kernels have verification digests. A standalone program with a pristine velocity module cannot submit an answer. The isolated Python worker copies only the three submitted pipeline sources alongside its adapter, receives measurement arrays over a pipe and emits dense fields. Metrics and labels stay in the parent. Process separation prevents accidental truth coupling and is not a security sandbox against hostile root code.

The original range detector skips measurements already folded into the principal interval. Untreated phase-order mistakes become velocity spikes. Ordinary denoising also suppresses the through-plane peak and changes the sign balance of tangential velocity near the wall. Here the solver must recover an unobserved field through drift, phase folding, spatial blur, corruption and physiological ambiguity.

## Physical construction and validation

In tests/phantom.py the manufacturing solution has an axisymmetric component, a rotating eccentric jet and reverse shelf, time-dependent swirl and two localized vortices. In cylindrical coordinates the rotating term F depends on angle minus α(z,t). It contributes −α_z ∂θF to ∂z velocity. The companion azimuthal speed r α_z F contributes the opposite divergence. The remaining transverse modes are planar curls of smooth stream functions with a squared wall envelope. Both the field and the first derivatives of these stream functions vanish at the wall. The continuous flow is solenoidal and satisfies no slip. The sampled divergence error is taken against the discrete truth to avoid penalizing truncation. Viscosity, timing convention and the 30 mm region follow the article. The shear and oscillation metrics use a resolved tangential slope proxy with a short distance floor to limit subpixel amplification. They are not an endothelial stress estimate validated against clinical data.

Regimes 0–11 respectively emphasize broad forward flow, narrow eccentric jet, high twist, broad reversal, fast upstroke with deep voids, counter-swirl and reversal, strong blur with dropout, high bias, peripheral backflow, noisy low-range encoding, strong secondary circulation, and combined fast eccentric flow with counter-rotation. Each varies physical scale, acquisition timing, jet orientation, secondary geometry, residual drift, ghost location, signal loss, noise and corrupted phase samples.

Private audit.py checks transform direction, identity scores, a known 2 mm/s axial perturbation, and rejection of exterior flow, nonfinite and excessive speeds. Across the first development scan in each regime the largest instantaneous through-plane velocity was 2028 mm/s, reverse velocity reached −246 mm/s, peak section flow ranged from 238 to 460 mL/s and the maximum across-slice flow range divided by peak flow was below 0.018%. The first background fit changed the low-range arrays by mean absolute 20–77.4 mm/s. See audit.log.

## Reference and discrimination

The reference estimates cubic residual bias by iteratively reweighting spatial reference points with shared temporal leverage. High-range phase recovery guides integer lift selection. Magnitude and estimated background noise govern robust fusion. A separable spatial covariance with a vanishing wall envelope and a measured point-spread operator permits small spectral inversions per frame and component. The predicted measurement updates low-range phase orders and confidence in both encodings. Shrinkage of weak temporal modes precedes a sparse weighted projection on complete interior stencils. Extending that projection into incomplete wall stencils distorted oscillation in development.

The strong control retains the same robust drift estimation, phase correction, fusion and constrained projection. It uses an axial curvature penalty, wall-aware transverse finite differences, a regularized inverse, clipped residual updates and singular-value shrinkage. Its transport error is competitive. Its wall errors reveal the cost of separating inversion from phase confidence and treating curvature near a subvoxel boundary with an approximate stencil. The static control smooths the high-range observation and enforces the exterior condition. The standalone program provides its own inverse transform, dual-range lifting, spatial filter and mask outside the required entry point. The unchanged starter and that submission both fail the integration gate before scoring.

## Calibration and reproducibility

Measure headroom for every upper bound as 100 × (limit − observed)/limit. Six independent pooled axes retain every scan. Local limits guard field and jet fidelity, volume transport and continuity, and shear magnitude and directional balance in pairs. Median wall limits separately bound persistent errors. A pilot with a wider wall band diluted local reversal errors. Restricting the band to the first 0.9 voxel tests near-wall reconstruction. Early individual local means also varied with isolated scans, so the final local checks combine normalized errors within the same regime and retain separate median wall checks. No easy regime can enter another regime's guards.

Development uses seed 16931. The independent stress seed 914493028 was drawn after freezing the solver and pooled limits. Its initial results informed the local guard calibration. A further blind seed 4065386167 was drawn after freezing the complete verifier. Only the seed line differs between suites. The simulator initializes a fresh generator from the root seed, regime and scan index. Per-regime output uses zero-based numbering.

Harbor 0.28.0 loaded the task configuration. Validation used direct Docker builds and runs with the requested development tag, network disabled, two CPUs, all four thread variables set to two, equal 3 GiB memory and memory-plus-swap limits, and automatic cleanup. The worker restricts native BLAS to one thread to avoid contention. Peak is cgroup memory.peak including interpreter, worker, smoke and file cache. Time is the verifier's monotonic interval. The timeout is 600 seconds. See run.sh, build.log and the named run logs. The model-facing environment has one blank smoke fixture. The private grading fixtures and solution are outside the build context.

## Verification results

Both consecutive runs in each suite produced identical floating-point metric records for all 12 regimes, all local gates and the pooled summary. Entries below give error and headroom. Maxima are across regime statistics.

| Metric | Ceiling | Development | Stress | Blind |
|---|---:|---:|---:|---:|
| Field (mm/s) | 9.04 | 7.397801 (18.17%) | 7.108594 (21.37%) | 7.088116 (21.59%) |
| Transport (mL/s) | 2.1 | 1.663501 (20.79%) | 1.745419 (16.88%) | 1.735341 (17.36%) |
| Jet (mm/s) | 20.0 | 16.31185 (18.44%) | 15.66155 (21.69%) | 15.85738 (20.71%) |
| Shear (Pa) | 0.01402 | 0.0111795 (20.26%) | 0.0109265 (22.06%) | 0.01165174 (16.89%) |
| Oscillation | 0.00918 | 0.007445671 (18.89%) | 0.007186468 (21.72%) | 0.007291557 (20.57%) |
| Continuity (1/s) | 0.76 | 0.6273795 (17.45%) | 0.5825012 (23.36%) | 0.592685 (22.02%) |
| Max B(field, jet) | 1.28 | 1.048781 (18.06%) | 1.049667 (17.99%) | 1.082677 (15.42%) |
| Max B(transport, continuity) | 1.22 | 0.9468207 (22.39%) | 1.013138 (16.96%) | 0.9791302 (19.74%) |
| Max B(shear, oscillation) | 1.23 | 1.011436 (17.77%) | 0.958466 (22.08%) | 0.9518217 (22.62%) |
| Max median shear (Pa) | 0.0178 | 0.01372798 (22.88%) | 0.01485141 (16.57%) | 0.0147282 (17.26%) |
| Max median oscillation | 0.0125 | 0.01037004 (17.04%) | 0.009913608 (20.69%) | 0.009980244 (20.16%) |

| Oracle log | Seconds | Timeout multiple | Peak MiB | Reward |
|---|---:|---:|---:|---:|
| dev1.log | 51.751 | 11.59× | 176.34 | 1.0 |
| dev2.log | 38.073 | 15.76× | 176.76 | 1.0 |
| fresh1.log | 48.693 | 12.32× | 179.39 | 1.0 |
| fresh2.log | 45.900 | 13.07× | 174.99 | 1.0 |
| blind1.log | 49.112 | 12.22× | 176.02 | 1.0 |
| blind2.log | 45.899 | 13.07× | 176.86 | 1.0 |

Every oracle run passed source integrity, output type, shape, finite values, exact exterior zeros and the 3000 mm/s speed ceiling on 96/96 scans. The upper speed bound rejects unphysical phase orders and is a hard invariant. No partial credit is assigned.

## Wrong controls on development

| Control | Reward | Failed pooled axes | Regimes failing ≥1 / ≥2 local checks | Outcome |
|---|---:|---|---|---|
| nop | 0.0 | Unscored | Unscored | Rejected at source gate |
| standalone_bypass | 0.0 | Unscored | Unscored | Rejected at source gate |
| decoupled_or_static | 0.0 | Field, Transport, Jet, Shear, Oscillation, Continuity | 12 / 12 | Failed both locks |
| strong_competent_baseline | 0.0 | Jet, Shear, Oscillation | 11 / 10 | Failed both locks |

The exact control arrays are in the corresponding log files. Numerical control scores follow the six pooled metrics in the same order as the table above.

- decoupled_or_static scored 46.099484147630385, 9.019461326518757, 113.7255437932835, 0.41525234515162096, 0.12471018374477111, 9.024368173696336.
- strong_competent_baseline scored 8.153657801884693, 1.5662190924304185, 20.36382837760741, 0.02294983906336376, 0.011837178633539634, 0.6055962639068605.

### Strong control by regime

| Regime | Field + jet | Transport + continuity | Shear + oscillation | Median shear | Median oscillation | Violations |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.5803524 | 0.5694944 | 1.124428 | 0.01721289 | 0.00791601 | 0 |
| 1 | 1.016762 | 0.763816 | 1.32883 **fail** | 0.01831886 **fail** | 0.008692882 | 2 |
| 2 | 1.122819 | 0.8950089 | 1.503084 **fail** | 0.01944629 **fail** | 0.01152457 | 2 |
| 3 | 0.7189528 | 0.6169941 | 1.247779 **fail** | 0.01769344 | 0.01114907 | 1 |
| 4 | 0.8899131 | 0.7015876 | 1.26387 **fail** | 0.01822704 **fail** | 0.01019488 | 2 |
| 5 | 0.9366632 | 0.7770346 | 1.42609 **fail** | 0.01792039 **fail** | 0.01365802 **fail** | 3 |
| 6 | 1.136741 | 0.842074 | 1.921424 **fail** | 0.03177905 **fail** | 0.01100873 | 2 |
| 7 | 1.116475 | 0.8410758 | 1.560023 **fail** | 0.01717836 | 0.01438032 **fail** | 2 |
| 8 | 0.9963709 | 0.7930899 | 1.617997 **fail** | 0.02739086 **fail** | 0.01045712 | 2 |
| 9 | 0.9027273 | 0.7996971 | 1.395022 **fail** | 0.02100837 **fail** | 0.009363356 | 2 |
| 10 | 1.029411 | 0.8677945 | 1.75466 **fail** | 0.0214921 **fail** | 0.01675237 **fail** | 3 |
| 11 | 1.125352 | 0.8312442 | 1.740435 **fail** | 0.02535524 **fail** | 0.0152396 **fail** | 3 |

The strong control exceeded the local paired wall ceiling and the separate median oscillation ceiling together in regimes 5, 7, 10 and 11. Its paired and median checks share observations. The independent pooled failures are jet velocity, shear magnitude and oscillation. These controls establish discrimination against the tested implementations. No live frontier model trial was run.
