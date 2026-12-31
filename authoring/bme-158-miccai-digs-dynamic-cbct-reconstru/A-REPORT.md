# Role A repair and Docker verification, round 3

## Decision

Ready for independent Role B verification. Both round 2 findings arose from the same undisclosed spatial template. The round 2 measurements and status files from A, B and C refer to that superseded release. The current manifest and the frozen file hashes identify this revision.

## Fairness and physics

The solver receives raw measurements, instrument telemetry and public geometry. Its initial cloud consists of the 3,700 strongest sites of a ramp-filtered backprojection, with initial peaks normalized by measured integral and pixel area. Both spatial control lattices start at zero. The two temporal factors use a regularized fit to the flex-corrected detector centroid and its slope. Their signs follow the scan. The detector vertical coordinate comes from the public projection matrix. The optimizer uses equal bending weights along all axes, a spatial norm penalty, temporal smoothness, a penalty on departure from the measured time trace and local determinant penalties. No organ center, direction of breathing, simulator mode, fixed spatial displacement, patient label, seed-specific branch or coordinate-dependent spatial anchor enters the optimization.

Each exposure gets a robust optical fit and a flux consensus. The two lag stores, dose including column load, saturation, spatial sharing, scatter and spectrum are inverted causally. Defect recovery precedes lag updates. The solver shrinks noisy cosine coefficients in overlapping patches of square-root transmission. The verifier records each estimate before providing the next measurement. A fresh replay creates calibrated cameras and the solver fits unbinned projections.

The anonymous upstream Scene, camera transforms, temporal spline, GaussianModel interfaces and native CUDA extension remain in use. The live fit runs 32 static and 173 dynamic Adam steps with four views each. CUDA graph capture covers differentiable spline deformation and mass transport. The native rasterizer runs on each view with the local Jacobian and the deformed opacity. The exported query combines the spatial spline evaluations and their analytical derivatives after centering the time factors on all training timestamps. The verifier checks the opacity and its gradients through both rendering paths and voxelization. Independent dynamic volumes and withheld rays use the submitted geometry. The phantom's inverse material map and reference ray integration remain independent of that renderer.

A private quarter-turn and superior/inferior reversal test transforms measurements, angles, detector geometry, gauge readings and query points. It compares fitted fields in a common frame. Relative RMS differences were 2.29% for displacement and 2.95% for the displacement gradient. See `final-symmetry.log`. This is a numerical robustness test. Training and finite sampling do not guarantee bitwise equivariance. `cross.log` verifies exact equality of every one of 32 returned arrays per development scan when replaying the reference kernels with CUDA graphs. Only graph launch scheduling changed in the simulator. Unit, safety, anti-bypass, causal and independent scoring logic were retained.

## Calibration and release

The tables use the frozen release. Preliminary draws are included here to document the calibration history. Development and calibration use the same 12 prescribed acquisition protocols. The separate calibration offset was 1225758176. An initial holdout (offset 1467136055) passed twice. Its worst volume and live margins were only 11.52% and 8.71%. Both receipts remain under `initial/`. It became calibration data. The spatial solver stayed unchanged. Volume limits now allow for half-fan truncation while protecting full-fan fidelity. Preview limits account for the measured lag burden as well as geometry. The high-lag rule uses the public mixture sum, since a smaller current-exposure fraction amplifies inversion noise. `release.log` retains the re-evaluation of those measurements under the revised limits. A second draw (351239789) also passed twice. All pooled margins were in range, but the largest volume, structural and tracking margins were 25.84%, 24.95% and 24.99%. That cohort was retained as calibration data in `second/`. Three offline caps were tightened. A third holdout (1042647597) passed, but its maximum tracking error under standard geometry was 1.490 mm. The 1.63 mm ceiling left only 8.60%. That draw became calibration data in `third/`. The standard tracking ceiling rose to 1.78 mm. The half-fan and short-arc ceilings tightened to 2.03 and 1.30 mm to reflect the corresponding measured ranges. The pooled tracking ceiling did not change. The original development suite and all four calibration cohorts have pooled and worst margins between 15% and 24% on the revised limits. The solver hash is unchanged throughout. The solver and limits were frozen before the new independent draw with offset 1190519356. Only 12 subject seed literals change. This varies anatomy, sampling, panel faults and noise under the existing motion protocols. It does not validate unseen protocol families or clinical patients. The old privileged scores were excluded from ceiling selection. Half-fan scans cover more air and less peripheral anatomy. The live and reconstruction limits reflect these different measurement conditions.

Each cell gives pooled / worst-scan margin in percent. Both use 100 times one minus the error-to-ceiling ratio. The worst scan maximizes this ratio with the applicable protocol limits. All thresholds are inclusive on unrounded errors.

| Metric | Pooled ceiling | Dev 1 | Dev 2 | Unseen 1 | Unseen 2 |
|---|---:|---:|---:|---:|---:|
| `vol_rmse_e3` | 0.89 | 19.03 / 21.12 | 19.03 / 21.12 | 19.38 / 17.97 | 19.39 / 17.97 |
| `moving_dssim` | 0.088 | 19.66 / 18.97 | 19.66 / 18.97 | 19.29 / 21.28 | 19.30 / 21.28 |
| `heldout_proj_nrmse_pct` | 1.63 | 19.81 / 21.15 | 19.81 / 21.14 | 19.63 / 22.97 | 19.63 / 22.97 |
| `tracking_mm` | 1.21 | 19.95 / 19.81 | 19.95 / 19.81 | 18.63 / 18.03 | 18.63 / 18.04 |
| `preview_peak5` | 0.00957 | 19.80 / 22.29 | 19.80 / 22.29 | 17.97 / 21.08 | 17.97 / 21.08 |
| `jac_det_mae` | 0.0224 | 19.84 / 21.46 | 19.84 / 21.46 | 20.94 / 21.30 | 20.95 / 21.30 |

### Resource and integration checks

| Run | Passed | Reward | Verifier seconds | Timeout ratio | Combined GiB | Worker / evaluator CUDA GiB |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 19/19 | 1.0 | 115.94 | 10.35× | 2.097 | 0.130 / 0.220 |
| dev2 | 19/19 | 1.0 | 124.55 | 9.63× | 2.097 | 0.130 / 0.220 |
| unseen1 | 19/19 | 1.0 | 121.22 | 9.90× | 2.097 | 0.130 / 0.220 |
| unseen2 | 19/19 | 1.0 | 126.44 | 9.49× | 2.097 | 0.130 / 0.220 |
| unseen3 | 19/19 | 1.0 | 66.08 | 18.16× | 2.097 | 0.130 / 0.220 |
| Harbor oracle | 19/19 | 1.0 | 101.01 | 11.88× | 2.098 | 0.130 / 0.220 |
| Harbor nop | 1/19 | 0.0 | 29.92 | 40.10× | 0.189 | 0.000 / 0.189 |

The verification timeout is 1,200 seconds. The per-scan cap remains 180 seconds. The timing column uses the verifier's own elapsed time and excludes container startup. The primary Docker runs overlapped with other verification jobs. The 120-second authoring target was exceeded in 3 of the first four runs. The `isolated.sh` follow-up ran after all of this task's other GPU jobs ended. On the same independent seeds, it took 66.08 seconds. It passed both sets of limits with margins of 17.97% to 22.97%. Other users can still share the host and device. Resource figures use the published worker RSS plus larger CUDA peak convention.

| Hard check across the four Docker runs | Observed | Requirement |
|---|---:|---:|
| Clinical scans passing | 48/48 | 48/48 |
| Native CUDA renders with a Jacobian per scan | 692 | ≥1 with finite nonzero dynamic backward |
| Nonidentity renders per scan | 688 | ≥1 |
| Splats per scan | 3700 | 100–8000 |
| Folded fraction | 0 | 0 |
| Determinant range | 0.759855 to 1.26425 | 0.30–2.50 |
| Max gauge drift in mm | 2.1974e-07 | ≤0.25 |
| Max FD relative error | 2.4889e-06 | ≤0.005 |
| Max mixed query difference | 2.3842e-07 | ≤1e-5 |
| Zero-lattice maximum residual | 0 | ≤1e-5 |
| Offline versus live panel and displacement | 0 | ≤1e-5 |
| Repeat panel and displacement | 0 | ≤1e-5 |
| Repeat mean displacement change | 4.1787e-07 | ≤0.008 |
| Repeat mean determinant change | 1.2035e-06 | ≤0.012 |
| Repeat full-volume RMSE ×1000 | 0.00011708 | ≤0.65 |
| Longest initial CLI call in seconds | 10.25 | ≤180 |

Discrete checks are all-or-nothing. Each oracle run passed the float64 reference, CUDA autograd, model integration, live isolation, independent reconstruction and repeat tests. See the first four cases in each result for the gradient norms, opacity errors and directional derivative residuals. CUDA reductions can change low-order digits. Determinism is measured by the public physical tolerances and repeated verdicts.

## Discrimination

| Control | Cases passed | Reward | Failed clinical scans | Failed families of six | Scans failing ≥2 scores |
|---|---:|---:|---:|---:|---:|
| Untouched starter (`nop`) | 1/19 | 0.0 | 12 | 6 | 0 |
| Standalone FBP and axial translation (`bypass`) | 5/19 | 0.0 | 12 | 6 | 0 |
| OLS panel and static fit (`static`) | 5/19 | 0.0 | 12 | 6 | 0 |
| Verbatim archived winner (`archive`) | 4/19 | 0.0 | 12 | 6 | 0 |
| Joint harmonic FFD baseline (`strong`) | 6/19 | 0.0 | 12 | 6 | 12 |
| Archived reconstruction with independent detector and mass transport (`bstrong`) | 17/19 | 0.0 | 1 | 1 | 0 |

The bypass uses actual live calibration, independent ramp-filtered backprojection, and interpolated centroid translation. The missing native Jacobian and FFD calls are detected. The static control uses optical least squares and a single-stage detector correction. The archived winner fails the transport integration test and the live limit on all 12 scans. This happens before any withheld acquisition can reach the CLI. Its three original source hashes were checked against the archive.

The joint harmonic control uses exactly the same new live interface, differentiable FFD and mass-conserving render and query integration as the oracle. It samples 2,200 splats from a 28³ ramp reconstruction, fits static structure for 150 updates, then fits both motion factors and all Gaussian parameters for 440 joint updates with Huber fidelity, temporal acceleration, spatial smoothness and determinant penalties. Its independently initialized sine and cosine coefficients are trainable. This control exercises the full numerical pipeline on every scan.

| Metric | Joint control mean | Ceiling | Failed scans |
|---|---:|---:|---|
| `vol_rmse_e3` | 1.554012 | 0.89 | 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12 |
| `moving_dssim` | 0.237691 | 0.088 | 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12 |
| `heldout_proj_nrmse_pct` | 4.087115 | 1.63 | 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12 |
| `tracking_mm` | 2.828503 | 1.21 | 01, 03, 04, 05, 06, 07, 08, 10, 11, 12 |
| `preview_peak5` | 0.007675098 | 0.00957 | None |
| `jac_det_mae` | 0.04791279 | 0.0224 | 01, 03, 04, 05, 06, 07, 08, 11, 12 |

The additional independent control pairs the original FDK, optical-flow SVD, rank-three fit and Bernstein bounds with Role B's detector and mass transport implementation. Its full live mean of 0.00979938 exceeds 0.00957. The displaced-panel live error of 0.00917409 exceeded 0.009. This local failure and the pooled preview failure are reproducible independently of the runtime of its reconstruction. This additional run began before the last two rounds of offline limit changes. `comparison.py` checks the original Docker receipt, unchanged online gate and evaluator source outside the constants. It reapplies all final limits to the available measurements and checks each verdict. All five primary controls used the final scoring rules. The first independent run and harmonic control used an image whose only changed file was the public contract. The anonymity edit reworded lines 4, 6, 8, 24 and 80 without changing any equation, score, threshold or code. The pre-edit manifest and image ID are in `wording/`. All other primary controls used the rebuilt image. The archived approach remains competitive on several image axes. The enhanced control fails the live gate, so its complete pooled imaging scores cannot be inferred from this run. Replacing its detector with a stronger implementation is a plausible avenue for future solvers. The discrimination evidence does not establish a zero solve probability for frontier agents.

## Evidence

`a-controls/r3` holds the release hashes, control installers, calibration and validation seeds, images' IDs, individual outputs, native Harbor jobs, and independent checks. `verify.py` compares every unrounded margin, all 48 metric/protocol combinations, frozen hashes and archive identity. The public handoff lists all 56 public files. The build context has one smoke scan, no solution, verifier, controls or private provenance. The Docker base, root user, GPU reservation and two-CPU constraints are unchanged. `PROVENANCE.md` records paper mappings and benchmark extensions privately.
