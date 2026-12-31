# Role A verification

Task `bme-369-ieeetmi-visualizing-definitional-d` runs on the authorized ARM64 physics-robotics image with no GPU. See PROVENANCE.md for the paper, commit, equations and implementation differences. This benchmark measures phantom recovery and the changes in a population readout. It does not measure clinical accuracy or reproduce patient results.

## System and integration

Twelve cohorts each have 72 registered ED shells, six views and 160 points on 288 triangles per shell. The nominal geometry is shared within a cohort. Its tapered, asymmetric cross sections and basal tilt vary between cohorts. Broad contraction, torsion and localized wall motion give the ES shape. Six signed line-of-sight measurements per vertex are confounded by view drift, correlated sector slips, individual mismatches and missing sectors. The table in tests/phantom.py varies aperture, speckle scale, shadow loss, slip burden, isolated clutter, anatomy, basal taper, drift and recruitment. The problem is synthetic and model-based. The calibrated mode dictionary spans the truth, while coefficients and the active anatomy are latent.

Seven cleaned checkout files were verified by transformation and byte comparison (vendor.py and logs/source-audit). Octave executes the real graph and regression kernels. process.m calls jointSpace.m, whose editable recovery function must supply the ES field. strainViews.m maps that field through the reference tangent derivatives. The three resulting descriptor matrices feed the upstream eigensystem. divergenceNdesc.m generates 100 balanced draws per subject, decodes with the leave-one-out multiscale regressor and returns local spread. The modified recovery tail is mandatory and the upstream prefix and other fixed modules are hash checked. A separate Octave process reruns that path from the fixed modules for both truth and submitted motion. Grading checks both returned readouts, and independently contracts triangle tangents in NumPy. Changing the workspace alone cannot redefine the target through an edited readout. Like other same-container benchmarks this assumes compliance with the ban on accessing verifier files.

The reference uses the bridge to estimate broad deformation, probe coefficients and sparse paired local components in a joint model. It first discounts between-sector differences, then estimates which sector intercepts are necessary, reweights individual residuals, and searches paired support with conditional evidence and swaps. A simpler alternating offset correction initially gave poor estimates. The final solver marginalizes offsets during the solve. No regime identity, seed or true coefficients enter the estimator.

## Calibration and repeatability

A preliminary RMS contrast formulation passed both suites but its extreme cohort margins varied too much. The final losses use mean one-sided errors on high and low contrast entries. This retains opposite penalties for local smoothing and amplification. Development seed 6485192. After calibration a separate seed 1222159746 was drawn for the independent check. It redraws all latent motion, noise, slip and dropout realizations with the same 12 regime definitions. Logs in preliminary/ under logs are superseded.

Headroom is 100 × (limit − observed) / limit. The worst column uses the largest observed loss across the twelve cohorts independently on each axis. Geometry and integration are hard validity gates, not optimization margins.

| Lock | Loss | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| mean | Motion | 0.54 | 0.43316321 | 19.78% | 0.43895285 | 18.71% |
| mean | Directional strain | 0.00933 | 0.0074787857 | 19.84% | 0.0074958318 | 19.66% |
| mean | Lost contrast | 0.00446 | 0.0034968636 | 21.59% | 0.0036764075 | 17.57% |
| mean | Spurious contrast | 0.00326 | 0.0026880449 | 17.54% | 0.0025978483 | 20.31% |
| mean | Discrepancy | 0.00291 | 0.0022761982 | 21.78% | 0.0023138297 | 20.49% |
| max | Motion | 0.615 | 0.48493806 | 21.15% | 0.50697047 | 17.57% |
| max | Directional strain | 0.0109 | 0.0088920202 | 18.42% | 0.0085752615 | 21.33% |
| max | Lost contrast | 0.00534 | 0.0041618243 | 22.06% | 0.0043263634 | 18.98% |
| max | Spurious contrast | 0.00382 | 0.0031158441 | 18.43% | 0.0030188781 | 20.97% |
| max | Discrepancy | 0.00372 | 0.0028646936 | 22.99% | 0.0028962419 | 22.14% |

| Run | Reward | Seconds | Timeout factor | Peak MiB | Min and max signed area ratio | Largest displacement mm |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 26.96 | 22.3× | 132.24 | 0.212155 to 1.18374 | 26.1083 |
| dev2 | 1.0 | 29.46 | 20.4× | 132.39 | 0.212155 to 1.18374 | 26.1083 |
| blind1 | 1.0 | 27.54 | 21.8× | 131.04 | 0.225645 to 1.21077 | 25.3756 |
| blind2 | 1.0 | 28.48 | 21.1× | 130.49 | 0.225645 to 1.21077 | 25.3756 |

Both pairs matched on every reported per-cohort loss and geometry statistic. Every field passed finite double, shape, replay (absolute error ≤ 1e−8), signed area [0.05, 2.5] and maximum norm 40 mm gates. No GPU allocated. Independent analytic checks of estimated strain for rigid motion and 20% isotropic contraction are recorded in logs/geometry. Both starter and reference pass the sole flat-patch smoke test.

## Controls

| Control | Reward | Pooled losses in contract order | Cohorts over at least two caps |
|---|---:|---|---:|
| nop | 0.0 | Unchanged entry, stopped before scoring | N/A |
| standalone_bypass | 0.0 | Unchanged entry, stopped before scoring | N/A |
| decoupled_or_static | 0.0 | 1.895292, 0.04244186, 0.02050137, 0.01780259, 0.007771669 | 12/12 |
| strong_competent_baseline | 0.0 | 0.6496896, 0.01294466, 0.005848206, 0.004785542, 0.003471728 | 8/12 |

The standalone control places the full robust CLI beside the unchanged upstream code. The static control estimates the global modes by confidence-weighted ridge from all available beams. The strong control fits all broad, local and drift components, using 12 rounds of Huber reweighting, sector-level standardized residual detection, adaptive group regularization and offset correction. Both numerical controls run the real downstream endpoint and pass structural checks. Their raw records are in logs under the control names.

| Cohort (zero based) | Strong baseline losses over ceiling |
|---:|---|
| 0 | None |
| 1 | None |
| 2 | Directional strain, Spurious contrast |
| 3 | None |
| 4 | Motion, Directional strain, Lost contrast, Spurious contrast, Discrepancy |
| 5 | None |
| 6 | Motion, Directional strain, Lost contrast, Spurious contrast |
| 7 | Motion, Directional strain, Lost contrast, Spurious contrast, Discrepancy |
| 8 | Motion, Directional strain, Lost contrast, Spurious contrast |
| 9 | Motion, Directional strain, Lost contrast, Spurious contrast, Discrepancy |
| 10 | Motion, Directional strain, Lost contrast, Spurious contrast, Discrepancy |
| 11 | Motion, Directional strain, Lost contrast, Spurious contrast, Discrepancy |

## Reproduction

Build from the environment directory with `docker build -t bmebench-a-bme-369-ieeetmi-visualizing-definitional-d:dev .`. From the private authoring directory use `./trial oracle`, `./trial oracle 1222159746` and `./trial CONTROL_NAME`. The wrapper uses --rm, two CPUs, the four requested thread environment variables, a 3 GiB cgroup limit, no network and read-only test/solution/control mounts. Small-matrix workers use one BLAS thread internally. Development and controls run the actual test.sh. Independent runs call the same grade.run with the fresh seed. Timing is observational. The Harbor timeout is 600 s. Docker tests do not establish how a particular agent will perform.

## Scope of the margin claim

The table covers the two complete final verification suites. An additional pre-freeze sensitivity diagnostic (logs/sensitivity) evaluated strain and motion only, without the Octave discrepancy stage. Applying the final limits retrospectively to those diagnostic values, seed 5432143 would have about 9.94% margin on worst-cohort lost contrast and seed 15261234 about 14.36% on pooled lost contrast. Both losses are below the limits. The target margin is not guaranteed for arbitrary new draws.
