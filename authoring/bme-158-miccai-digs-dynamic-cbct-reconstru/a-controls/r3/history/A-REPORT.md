# Round 2 engineering and verification report

## Decision

Ready for independent verification. Development, new-subject validation and independent reacquisition each passed all 19 cases. The five negative controls earned zero on the frozen task. The archived winner exceeded the live ceiling on all 12 scans. The upgraded dynamic baseline missed a quantitative ceiling in 12 scans across 6 physical families.

## Reconstruction and acquisition

The problem remains one unbinned, chronological, GPU cone-beam reconstruction. The official upstream checkout, article and file mapping are recorded in PROVENANCE.md. I checked the pinned checkout again. The camera transforms, Gaussian representation, temporal spline, cubic spatial FFD interface, and native rasterizer and voxelizer are on the evaluated path. The existing sm_121 CUDA sources are unchanged from the archive.

The reference anatomy is an analytic thoracic and upper abdominal phantom. The ground truth comes from inverse warping, a local material balance, and 160-point cone-beam integration of the resulting voxel field. Each Gaussian transports its center and covariance and divides its canonical attenuation peak by the local determinant. With positive determinant this preserves integrated attenuation before finite support truncation. The new law is a synthetic material assumption. No patient or clinical efficacy claims are implied.

At each physical detector site the deposited quanta change subsequent collection efficiency both locally and through column load. Nonlinear saturation and charge sharing precede two electronic lag banks. Resetting either bank leaves dose memory intact. A damaged sample is lost only after the physical history update. The verifier commits frames in order before scan creation and also checks interleaved replay. It measures the worst consecutive five-view window after registration. A rejected stream never reaches the offline worker. No later fit can undo a live failure.

The verifier audits the transported peaks and weighted opacity gradients through both deformation grids in both rasterization paths and the voxelizer. A nonidentity CUDA projection must receive a finite, nonzero gradient in every fit. Independent volume and projection scoring uses the exported state. Unseen views are displaced by 37% of the arc from the contemporaneous camera. Mixed landmark, voxel and splat batches must agree with the separate deformation evaluations, including repeated and permuted times. The rank-four FFD probe, zero-lattice counterfactual, determinant bounds, mean-position gauge, finite differences and memory checks remain mandatory.

## Reference solution

The causal reference estimates shift from redundant optical channels, compensates the lag reservoirs, inverts the charge spread and dose-dependent response and updates the slow state in physical pixel coordinates. It uses the calibrated estimates for both camera construction and the quantitative fit. The optimizer seeds integrated attenuation from projection area and uses the axial centroid trajectory to initialize a smooth breathing mode. Other modes can fit hysteresis and cardiac motion. It regularizes the primary trajectory, fits the deformed peaks, means and covariances jointly and preserves the mass of each split pair using its actual scales. Temporal spacing is chosen away from a rounding discontinuity in the spline size. The solution reads only the scan, telemetry, invalid-pixel mask and seed. It does not use case names, simulator parameters, reference masks, reference motion or tests.

## Reproducibility and validation

In the first calibration, the largest held-out projection error of a new subject cohort had 37.52% margin under a single 1.89% limit. A panel with substantial lateral displacement sees more low-attenuation background, which can dilute whole-panel RMSE. The revised contract keeps the mean and general projection ceiling and imposes the extra half-fan ceiling. I also tightened the individual volume, live and Jacobian limits. These changes preceded a new independent seed draw. First-pass artifacts and preliminary paired acquisitions have no role in the final reward.

The next two independent cohorts are archived as oracle/first_subjects and oracle/replication. In the first of these, the projection mean had 24.3% margin. The individual tracking and determinant margins were 29.6% and 31.1%. The third calibration tightened all six pooled limits and added short-arc motion and local volume-change ceilings. In limited arcs the projection residual is less informative about local motion because the training data omit a range of directions. The scan volume cap was adjusted from 0.89 to 0.90 and the scan live cap from 0.01945 to 0.0198 to allow for observed variation. These calibration results, including those outside the desired margin band, remain in the private record. Only the final lock counts for acceptance.

On the third version the cohort in oracle/second_subjects passed 19/19 with 14.7% pooled tracking margin and 31.1% individual live margin. The separate confirmation run began on that version and is archived under oracle/confirmation. The fourth version sets pooled tracking to 0.795 mm and determinant MAE to 0.014. It adjusts the sparse short-arc tracking ceiling to 0.94 mm and half-fan projection to 1.38% to give clearance on earlier stress scans. The short-arc live ceiling was set to 0.015 and applied before scan writing. The general ceiling is 0.020. Five consecutive exposures account for a greater portion of a sparse arc, so its live requirement is stricter. All versions use the same solution, synthetic measurement law and optimizer.

The fourth version produced 1.1880 mm tracking error on an unseen displaced half-fan scan, or only 13.9% clearance. The preceding confirmation run also showed 1.2310 mm tracking error, 0.02324 determinant MAE and 0.07910 moving DSSIM on this protocol. In the fifth version the half-fan caps account for partial visibility of peripheral anatomy. Its projection ceiling is 1.41%, tracking is 1.48 mm, and determinant MAE is 0.028. The moving DSSIM cap is 0.095 for all protocols. All pooled ceilings remain as in the fourth version. The last calibration results, including those outside the target band, remain archived.

The fifth calibration cohort reached 0.0241 determinant MAE on a displaced half-fan scan, leaving only 14.0% headroom. It also reached 1.1858% projection error. The sixth version used half-fan limits of 0.030 and 1.44% and a mean determinant ceiling of 0.0141. No solver, phantom or negative control code changed between locks. 

On the sixth version the fresh cohort achieved a 25.7% binding determinant margin. Two additional full runs of the same inputs tested CUDA variability. The final calibration uses 0.0137 for the determinant mean and 0.028, 0.029 and 0.0148 for the general, half-fan and short-arc limits. The general volume and tracking caps are 0.905 and 1.41 mm respectively, and the half-fan projection cap is 1.42%. All final controls and reference runs use the resulting image and locked limits. Two independent random offsets were drawn after the lock.

The acceptance limits and task hashes were frozen before drawing a fresh random seed offset of 1428232978. Both suites use the same twelve programmed respiratory and cardiac drives and acquisition protocols. Validation changes all twelve subject seeds, including the organ geometry, lesions, attenuation, gantry start, irregular cadence where enabled, telemetry, noise and defects. This is a new-subject comparison under matched protocols. It does not establish margins for arbitrary new motion programs. Only the twelve seed literals differ between the two test directories. The validation copy stays private.

The six families cover irregular breathing, hysteresis and cardiac motion, displaced half-fan truncation, limited arcs, low-dose panel stress, and compression and shear with origin or excursion changes. Each has two scans. Limits apply both to the unweighted mean and individually, with a stricter projection ceiling of 1.42% for displaced half-fan panels, half-fan tracking and determinant ceilings of 1.48 mm and 0.029 and ceilings of 0.94 mm, 0.0148 and 0.015 for short-arc tracking, determinant and live errors respectively. For the individual margin the verifier uses the largest error-to-ceiling ratio, which can occur on a different scan from the raw maximum. Percent headroom equals 100 times one minus the measured error divided by its ceiling. Each margin pair gives the pooled and worst normalized margin. The smaller value is binding. Raw maxima are shown separately.

| Error | Mean limit | Scan limit | Dev mean | Dev max | Dev margins (%) | Validation mean | Validation max | Validation margins (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vol_rmse_e3` | 0.695 | 0.905 | 0.570048 | 0.740080 | 17.98 / 18.22 | 0.556366 | 0.704638 | 19.95 / 22.14 |
| `moving_dssim` | 0.072 | 0.095 | 0.058234 | 0.075285 | 19.12 / 20.75 | 0.058041 | 0.074020 | 19.39 / 22.08 |
| `heldout_proj_nrmse_pct` | 1.04 | 1.89 / 1.42 half-fan | 0.849391 | 1.516209 | 18.33 / 19.78 | 0.808862 | 1.124873 | 22.22 / 25.66 |
| `tracking_mm` | 0.795 | 1.41 / 1.48 half-fan / 0.94 short | 0.623948 | 1.129432 | 21.52 / 19.90 | 0.611805 | 1.120698 | 23.04 / 24.28 |
| `preview_peak5` | 0.013 | 0.02 / 0.015 short | 0.010541 | 0.016082 | 18.91 / 19.59 | 0.010459 | 0.014797 | 19.55 / 26.01 |
| `jac_det_mae` | 0.0137 | 0.028 / 0.029 half-fan / 0.0148 short | 0.011079 | 0.021939 | 19.13 / 21.65 | 0.010792 | 0.020745 | 21.23 / 21.98 |

The third suite tests repeated exposure of the same twelve development phantoms. A separate random stream, with a new offset of 59036485 added to each subject seed, starts before the photon draw. True anatomy, paths and telemetry are fixed. Shot noise, dose histories, electronic noise, defects and stripes are new. This isolates detector variability from patient changes. The main validation suite above changes both. The acceptance audit checks each test directory byte-for-byte against its expected seed change.

| Reacquisition error | Mean | Maximum | Pooled margin (%) | Individual margin (%) |
|---|---:|---:|---:|---:|
| `vol_rmse_e3` | 0.567970 | 0.688281 | 18.278 | 23.947 |
| `moving_dssim` | 0.058475 | 0.072434 | 18.784 | 23.753 |
| `heldout_proj_nrmse_pct` | 0.858946 | 1.319621 | 17.409 | 22.156 |
| `tracking_mm` | 0.653420 | 1.197276 | 17.809 | 15.087 |
| `preview_peak5` | 0.010649 | 0.016817 | 18.087 | 15.914 |
| `jac_det_mae` | 0.010929 | 0.017586 | 20.229 | 29.614 |

Across the three runs the 18 binding margins range from 15.087% to 23.043%. Across both columns the range is 15.087% to 29.614%. Both columns must have at least 15% clearance and the tighter one must be at most 24%. The audit flags any secondary margin above 28%. Physical invariants and repeatability are pass or fail checks. Runtime and memory are reported separately.

For development and fresh-subject validation the audit also enforces 28% on every secondary margin. The largest is 26.014%. The additional reacquisition study is reported separately from those two required cohorts.

**Secondary margins above 28%.** `oracle/reacquired` jac_det_mae 29.6139%. These are the less restrictive of the two checks for the corresponding metric. The tighter limits remained within band. A literal upper bound on every secondary margin was not achieved.

## Docker receipts

| Run under a-controls | Reward | Checks passed | Failed scans | Failed families | Verifier seconds |
|---|---:|---:|---:|---:|---:|
| `oracle/locked` | 1.0 | 19/19 | 0 | 0 | 318.31 |
| `oracle/subjects` | 1.0 | 19/19 | 0 | 0 | 358.84 |
| `oracle/reacquired` | 1.0 | 19/19 | 0 | 0 | 313.74 |
| `r1_winner/locked` | 0.0 | 4/19 | 12 | 6 | 64.85 |
| `strong_competent_baseline/locked` | 0.0 | 6/19 | 12 | 6 | 440.35 |
| `decoupled_or_static/locked` | 0.0 | 6/19 | 12 | 6 | 110.14 |
| `standalone_bypass/locked` | 0.0 | 5/19 | 12 | 6 | 333.97 |
| `nop/locked` | 0.0 | 1/19 | 12 | 6 | 65.03 |

The build used `bmebench-a-bme-158-miccai-digs-dynamic-cbct-reconstru:r2` on arm64. Each run had one GPU, two CPUs, 4096 MiB, no networking, four thread limits of two, automatic removal and explicit cleanup on exit. The same verifier scripts ran offline for all controls. Run directories contain image IDs, input hashes, wall clock stamps, console output and native reward and JSON receipts in `logs/verifier`. The oracle elapsed times include case generation, a second reconstruction of the first scan and the independent image evaluation.

**oracle/locked** took 318.31 s of 1,800 s (5.65×). The slowest scored CLI took 22.87 s of 180 s. Peak worker RSS was 2.189 GiB. Worker and evaluator CUDA peaks were 0.107 and 0.192 GiB. Combined accounting was 2.381 GiB of 3 GiB. Repeat panel differences were 0 and 0. Mean displacement change was 0.000892 world units, mean determinant change 0.001576 and volume RMSE ×1000 was 0.03305.

**oracle/subjects** took 358.84 s of 1,800 s (5.02×). The slowest scored CLI took 32.28 s of 180 s. Peak worker RSS was 2.188 GiB. Worker and evaluator CUDA peaks were 0.106 and 0.192 GiB. Combined accounting was 2.380 GiB of 3 GiB. Repeat panel differences were 0 and 0. Mean displacement change was 0.000260 world units, mean determinant change 0.000581 and volume RMSE ×1000 was 0.01821.

**oracle/reacquired** took 313.74 s of 1,800 s (5.74×). The slowest scored CLI took 26.62 s of 180 s. Peak worker RSS was 2.189 GiB. Worker and evaluator CUDA peaks were 0.107 and 0.192 GiB. Combined accounting was 2.381 GiB of 3 GiB. Repeat panel differences were 0 and 0. Mean displacement change was 0.000955 world units, mean determinant change 0.001741 and volume RMSE ×1000 was 0.03295.

## Discrimination

**r1_winner** preserves the three edited modules from the archived successful Harbor rollout. Its README, extraction script, replay, source hash, module hashes and original 19/19 receipt are together in that directory. The unchanged code still passes the cubic interpolation and autograd checks. The new integrated transport probe measured a relative opacity error of 0.1553. Live five-exposure errors ranged from 0.27455 to 0.42778, with mean 0.34776. The scored verifier therefore rejected all twelve streams before writing scan files.

An additional pre-freeze single-scan diagnostic in `r1_winner/diagnostic` allowed the solver to reconstruct the first scan despite its live error. It fitted 7,500 splats, made 3,648 CUDA Jacobian calls, passed the FFD and gradient checks and produced a held-out error of 10.0774%. This diagnostic used pilot limits and a reduced test loop. Its reward is excluded from the scored results.

**strong_competent_baseline** has the complete new detector inversion, exact CUDA FFD, mass-corrected upstream render/query, ramp-filtered initialization with 2,200 splats, two temporal modes, 150 static and 440 dynamic Adam updates, robust residuals, spatial and temporal penalties and a log-determinant penalty. It runs full image, landmark and field evaluation on every scan.

| Error | Strong mean | Strong maximum | Individual ceiling violations |
|---|---:|---:|---:|
| `vol_rmse_e3` | 1.545938 | 2.900433 | 12 / 12 |
| `moving_dssim` | 0.236833 | 0.430422 | 12 / 12 |
| `heldout_proj_nrmse_pct` | 4.087075 | 7.639662 | 12 / 12 |
| `tracking_mm` | 2.816636 | 7.224653 | 10 / 12 |
| `preview_peak5` | 0.010541 | 0.016082 | 0 / 12 |
| `jac_det_mae` | 0.045929 | 0.095659 | 9 / 12 |

**decoupled_or_static** calibrates the full stream, optimizes the canonical Gaussian cloud for 360 CUDA updates and uses the zero lattice. It cannot track the moving anatomy. **standalone_bypass** uses the full dynamic reconstruction with an independently implemented separable cubic evaluator for exported motion. The rank-four call monitor rejects it on every scan. **nop** leaves the starter intact.

## Causal history ablation

For a separate detector study the same inverse started with empty state on each sliding prefix of length at most 1, 2, 5 or 10. For each frame the study retained only the last estimate. A full-state replay used all previous committed exposures. The acquisition and live metric are identical to the final task. This diagnostic is outside the five controls.

| History length | Mean peak-window MAE | Worst scan | Scans above final ceiling |
|---|---:|---:|---:|
| 1 | 0.158843 | 0.238042 | 12 |
| 2 | 0.124661 | 0.194938 | 12 |
| 5 | 0.129804 | 0.173225 | 12 |
| 10 | 0.103490 | 0.130251 | 12 |
| all | 0.010541 | 0.016082 | 0 |

## Sensitivity outside the release runs

The table below applies current limits to stored measurements from the calibration history. These are retrospective comparisons. The runs used earlier verifiers and do not count as additional passes on this release. The full JSON is in a-controls/retrospective.json. I changed the private audit during calibration to distinguish binding from secondary margins. The final audit enforces the 28% upper bound on all development and new-subject checks. It reports secondary overages in the additional noise study. This authoring audit has no effect on the task reward. The seven earlier development runs used the same simulator and solution bytes as the final run. Their differences give an indication of CUDA variability.

| Earlier oracle run | Original reward | Smallest binding margin (%) | Largest binding margin (%) | Largest secondary margin (%) |
|---|---:|---:|---:|---:|
| dev | 1.0 | 17.87 | 19.81 | 21.48 |
| validation | 1.0 | 17.36 | 21.32 | 30.11 |
| paired | 1.0 | 15.56 | 21.63 | 27.71 |
| pre_release | 1.0 | 16.52 | 21.82 | 21.94 |
| first_subjects | 1.0 | 18.16 | 22.21 | 31.59 |
| replication | 1.0 | 16.32 | 21.64 | 27.70 |
| prior | 1.0 | 17.49 | 20.25 | 21.00 |
| second_subjects | 1.0 | 17.37 | 19.89 | 32.52 |
| confirmation | 1.0 | 15.80 | 20.15 | 23.13 |
| final | 1.0 | 17.90 | 20.65 | 21.83 |
| heldout | 1.0 | 18.01 | 20.66 | 27.05 |
| release | 1.0 | 17.58 | 21.58 | 22.29 |
| unseen | 1.0 | 16.49 | 21.33 | 24.08 |
| scored-r2 | 1.0 | 18.03 | 21.86 | 23.36 |
| blind-r2 | 1.0 | 19.69 | 23.50 | 27.19 |
| repeat-dev | 1.0 | 16.18 | 18.91 | 20.80 |
| repeat-blind | 1.0 | 19.66 | 23.86 | 28.13 |

The paired reacquisition had 1.1657% half-fan projection error, and the replication cohort had 0.7866 mm short-arc tracking error. These measurements informed the revised ceilings. Some historical runs have secondary margins above 28% when rescored. The individual figures are included to distinguish the two criteria. This sensitivity analysis does not guarantee a specific margin on arbitrary future seed draws.

## Scope and reproduction

The public smoke check passed. The public manifest covers the prompt, configuration and complete image context. The anonymity audit also examined decompressed smoke arrays. There is no clinical scoring fixture in the image. The independent test suite is mounted only for verification. The code-path checks target ordinary implementations and are not a security boundary against malicious interpreter introspection. The simulation has no patient data. Repeatability means a stable verdict and agreement within the physical tolerances. CUDA splat reductions can vary between executions.

From a-controls, verify the lock with `sha256sum -c frozen.sha256`. Build the image using the command in locked_build.sh without regenerating the validation seeds. Use `./run.sh oracle replay-dev` and `./run.sh oracle replay-validation "$PWD/holdback"` for a replay. Use `./run.sh oracle replay-noise "$PWD/noise"` for the repeated exposure study. Substitute each control directory name for oracle with a new run label for controls. The script protects existing scored receipts. Run `python3 acceptance.py` to audit the original receipts. Earlier development experiments and pilots are excluded from this decision. B and C reports from the preceding round are historical.
