# Round 1 engineering and verification

## Scope

The worker extends the existing three-dimensional GPU loss class. Its protected source prefix matches Round 0 byte for byte. The scale hooks, signed windowed correlation, gradient scaling, grid interpolation and PyTorch backward stay in every scored observation. I checked the linked source at revision `9bd0b322f23a7aa8007f01530003367fcacaef38` and retained the Apache license. See PROVENANCE.md for the source and paper mapping.

The test models two fluorescence scans of a clamped gel with the global pose removed. The phantom uses a float64 RK4 flow with localized divergence, rotation, oscillatory and axial components. The moving image samples an analytic tissue field at detector-shifted coordinates before blur, staining and noise. A separate point sensor observes embedded bead links with noisy moving positions, bright and dim bands, false links and groups of correlated false matches. A link contains both sample displacement and detector drift. Neither is given separately.

Five acquisition blocks cover expansion pockets, channel imbalance with strong color drift, large axial pitch with slips, optical blur mismatch, and simultaneous slip, axial distortion and photometric changes. Each has twelve independent pairs. At each scale, a committed two-channel correction controls the scan that enters subsequent measurements. Reconstructing a smooth tissue field against an uncorrected stack absorbs scanner motion into strain. Aggressive rectification can remove real tissue motion. Strong spatial regularization reduces round-trip error but loses local expansion. The six separate limits measure these competing effects. All scored maps also face per-call motion and clamping checks and final corner-determinant bounds in both directions. This discrete test does not certify the continuous interpolant everywhere. The fixtures are synthetic and the thresholds are engineering targets with no clinical validation.

The numerical reference fits two depth traces and a shared clamped tissue field with robust iteratively reweighted regression. It updates estimates of moving depth, suppresses inconsistent links, and adjusts smoothing near scan discontinuities. Coarse bead motion anchors the image-based adaptive compositional updates. The native fit uses residuals relative to the current displacement. A damped inverse iteration receives a second-ordering round-trip correction. It uses only the public inputs and no regime or seed information.

## Reproduction

I read B-REPORT.md before edits. The archived trial retained its trajectory instead of a final workspace snapshot. The private script `r1/replay.sh` contains the source edits from trajectory steps 11, 25, 29, 37, 39, 43, 49, 54, 57, 68 and 69 in order, with diagnostic commands omitted. Running them from the archived starter recovered both files in `a-controls/r0_winner/`. The Docker replay against the archived environment and tests earned 1.0 on 33/33 checks. Every one of the 60 unrounded regime means exactly matched the archived trial, as did all pooled means. Round 1 runs these same two files. A missing rectification method is a valid zero correction. No control receives special treatment in the verifier.

The strong control estimates depth-specific drift separately per channel by robust local smoothing with boundary weighting, subtracts the current tissue estimate at bead locations, and recalibrates at every level. It retains the prior reference's adaptive compositional optimizer and symmetric inverse refinement. The static control uses robust per-channel translations with that optimizer. The standalone control executes a separate volumetric Demons implementation on a sanity fixture, leaving the service entry points untouched. The nop leaves the starter unchanged.

## Checks and evidence

The private analytic checks independently exercise expansion, shear, reversal, translation, strain, raw-coordinate interpolation, scanner direction and multilevel averaging. On the 60 development phantoms, measured true cell ratios ranged from 0.393336 to 2.894184. All center Jacobians were positive. Both the starter and installed reference passed the minimal GPU interface smoke. The public manifest and scanner are in PUBLIC-HANDOFF.md and `r1/audit_public.py`. All six pooled caps are strictly below the mean of their corresponding regime caps. Tests and reference files are outside the workspace.

## Calibrating the exposure regimes

The original twelve-pair block gates were sensitive to the random mix of gel curvature, drift and fluorescence texture. For example, a preliminary combined-stress calibration margin reached 29.77%, while chromatic round-trip headroom fell to 10.62% on another draw. All three exploratory suites scored 1.0 but missed the requested headroom band. Those suites became calibration data. Their original logs are retained under `r1/fresh`, `r1/hold1` and `r1/hold2`. They are excluded from the final blind validation.

The final protocol evaluates five actual exposure conditions. High slip, for example, covers both the anisotropic and compound blocks. The same pair may belong to multiple exposure regimes, so a failure affecting a specific stressor cannot be diluted across the entire pool. Each limit uses a mean over 24 or 36 pairs. Individual twelve-pair block means are diagnostic. All 60 pairs have separate hard checks. The pooled mean weights all 60 pairs uniformly. The solver and generator were unchanged during this revision. For each of the 36 inequalities, `r1/verify_locks.py` constructs a vector of five nonnegative block means that violates only that inequality. The resulting witnesses in `r1/final/independent_locks.json` establish algebraic nonredundancy, without assuming that arbitrary metric combinations can physically be realized.

The rows below apply the final thresholds to unrounded calibration block means before inverse refinement. Each range covers every pooled and per-regime gate. Headroom is 100 × (limit − observed) / limit.

| Calibration base seed | Min % | Max % |
| --- | --- | --- |
| 4216000 | 15.40 | 22.60 |
| 6216000 | 18.48 | 23.61 |
| 9216000 | 16.90 | 22.71 |
| 14216000 | 16.89 | 21.71 |
| 18421600 | 17.38 | 23.17 |
| 28421600 | 16.07 | 23.42 |

## Final Docker evidence

The first check after locking thresholds (39421600) passed 19/19. Strong-attenuation round-trip margin was 14.50%. I kept the limits fixed and added one damped inverse refinement. It weights the forward residual by the inverse volume ratio, pulls the reverse residual back through the physical Jacobian and accepts only a decrease in measured two-way error. The resulting repeat on 39421600 is a regression check.

The development base seed is 4216000. The fresh base seed is 58421600. Each adds 100 times the zero-based block number plus the zero-based pair number. Both scripts are identical apart from the base seed. The blind seed was reserved after the exposure design and inverse refinement were frozen. It passed every gate on the first run. The development low-slip E margin was 24.014%, so the sole subsequent change tightened that limit from 0.00143 to 0.00142 µm. The solver, seed sets and measurement code stayed fixed. All eight runs were repeated in Docker under the stricter contract. Each repeat reproduced the complete unrounded measurements exactly. Earlier receipts are in `r1/final/pre_tighten`. Every phantom, tissue, detector trace, bead association and image noise draw is regenerated. All controls use development seeds. The runner `r1/run` builds no data cache. It launches a new container from the task image for each run with network disabled, one GPU, a two-CPU quota and the four two-thread environment settings. It mounts the private artifacts read-only and writes receipts to the named run directory. These are direct Docker measurements with the task verifier. No new Harbor solver attempt is claimed.

| Run | Reward | Checks | Seconds | 480 s ratio | Peak GPU MiB | Peak RSS MiB |
| --- | --- | --- | --- | --- | --- | --- |
| dev | 1.0 | 19/19 | 89.96 | 5.34 | 228.52 | 1914.65 |
| regression | 1.0 | 19/19 | 86.41 | 5.55 | 228.52 | 1915.01 |
| validation | 1.0 | 19/19 | 109.2 | 4.40 | 228.52 | 1914.5 |
| r0_winner | 0.0 | 13/19 | 90.51 | 5.30 | 228.52 | 1905.41 |
| strong_competent_baseline | 0.0 | 13/19 | 78.96 | 6.08 | 228.52 | 1843.79 |
| decoupled_or_static | 0.0 | 13/19 | 80.98 | 5.93 | 228.52 | 1856.59 |
| standalone_bypass | 0.0 | 13/19 | 58.65 | 8.18 | 228.52 | 1822.83 |
| nop | 0.0 | 13/19 | 32.65 | 14.70 | 228.52 | 1822.11 |

The following letters indicate missed ceilings. A measures tissue displacement, B raw localization tail, C log-volume, D strain, E two-way inverse consistency and F calibration.

| Control | Pooled misses | Low slip | High slip | Strong attenuation | Mild attenuation | High precision |
| --- | --- | --- | --- | --- | --- | --- |
| r0_winner | ABCDEF | ABCDEF | ABCDEF | ABCDEF | ABCDEF | ABCDEF |
| strong_competent_baseline | ACDF | ABCDF | ACDF | ACDF | ACDF | ACDF |
| decoupled_or_static | ABCDEF | ABCDEF | ABCDEF | ABCDEF | ABCDEF | ABCDEF |
| standalone_bypass | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF |
| nop | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF | ABCDF |

| Control | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| r0_winner | 0.1642300 | 0.1948631 | 0.0572865 | 0.1137994 | 0.0028761 | 0.1839184 |
| strong_competent_baseline | 0.0435954 | 0.0495142 | 0.0243763 | 0.0446048 | 0.0013416 | 0.0307386 |
| decoupled_or_static | 0.1185181 | 0.1434930 | 0.0403139 | 0.0876439 | 0.0018774 | 0.1283095 |
| standalone_bypass | 0.2782551 | 0.7219289 | 0.1421004 | 0.2327072 | 0.0000000 | 0.1839184 |
| nop | 0.2782551 | 0.7219289 | 0.1421004 | 0.2327072 | 0.0000000 | 0.1839184 |

### Dev measurements and margins

| Scope | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| Pooled | 0.0217685 (16.95%) | 0.0443152 (16.93%) | 0.0173585 (17.61%) | 0.0307126 (18.27%) | 0.0012661 (20.57%) | 0.0132806 (16.16%) |
| Low slip | 0.0210419 (17.71%) | 0.0372120 (19.49%) | 0.0173821 (18.51%) | 0.0289541 (20.10%) | 0.0010866 (23.48%) | 0.0114924 (18.84%) |
| High slip | 0.0228585 (19.03%) | 0.0549699 (16.96%) | 0.0173231 (19.54%) | 0.0333504 (18.86%) | 0.0015353 (19.41%) | 0.0159630 (15.94%) |
| Strong attenuation | 0.0255250 (18.42%) | 0.0521680 (19.72%) | 0.0197795 (18.90%) | 0.0346553 (19.84%) | 0.0012805 (21.87%) | 0.0145090 (15.40%) |
| Mild attenuation | 0.0192642 (18.16%) | 0.0390800 (16.90%) | 0.0157446 (18.93%) | 0.0280841 (19.34%) | 0.0012565 (21.81%) | 0.0124617 (19.24%) |
| High precision | 0.0193705 (20.84%) | 0.0401540 (19.74%) | 0.0159577 (19.65%) | 0.0281337 (20.75%) | 0.0012732 (22.41%) | 0.0122699 (19.65%) |

### Regression measurements and margins

| Scope | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| Pooled | 0.0216034 (17.58%) | 0.0439097 (17.70%) | 0.0175895 (16.52%) | 0.0311828 (17.02%) | 0.0013343 (16.29%) | 0.0130726 (17.47%) |
| Low slip | 0.0208161 (18.59%) | 0.0367894 (20.40%) | 0.0173175 (18.81%) | 0.0294050 (18.86%) | 0.0011730 (17.40%) | 0.0115882 (18.16%) |
| High slip | 0.0227845 (19.29%) | 0.0545900 (17.54%) | 0.0179974 (16.41%) | 0.0338496 (17.64%) | 0.0015762 (17.26%) | 0.0152992 (19.44%) |
| Strong attenuation | 0.0255212 (18.44%) | 0.0523453 (19.44%) | 0.0201537 (17.37%) | 0.0347625 (19.59%) | 0.0013813 (15.72%) | 0.0139675 (18.56%) |
| Mild attenuation | 0.0189916 (19.32%) | 0.0382859 (18.59%) | 0.0158800 (18.23%) | 0.0287964 (17.30%) | 0.0013029 (18.92%) | 0.0124759 (19.14%) |
| High precision | 0.0196038 (19.89%) | 0.0404148 (19.22%) | 0.0163398 (17.72%) | 0.0289707 (18.39%) | 0.0013129 (19.99%) | 0.0124245 (18.63%) |

### Validation measurements and margins

| Scope | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| Pooled | 0.0212443 (18.95%) | 0.0433714 (18.70%) | 0.0169994 (19.32%) | 0.0300807 (19.96%) | 0.0012882 (19.18%) | 0.0131175 (17.19%) |
| Low slip | 0.0204552 (20.00%) | 0.0370821 (19.77%) | 0.0170470 (20.08%) | 0.0287565 (20.65%) | 0.0011507 (18.97%) | 0.0114797 (18.93%) |
| High slip | 0.0224278 (20.55%) | 0.0528055 (20.23%) | 0.0169279 (21.38%) | 0.0320669 (21.98%) | 0.0014946 (21.54%) | 0.0155741 (17.99%) |
| Strong attenuation | 0.0247350 (20.95%) | 0.0516554 (20.51%) | 0.0190813 (21.77%) | 0.0338110 (21.79%) | 0.0012857 (21.56%) | 0.0140538 (18.05%) |
| Mild attenuation | 0.0189172 (19.64%) | 0.0378488 (19.52%) | 0.0156114 (19.61%) | 0.0275938 (20.75%) | 0.0012899 (19.73%) | 0.0124932 (19.03%) |
| High precision | 0.0194141 (20.66%) | 0.0403232 (19.40%) | 0.0159338 (19.77%) | 0.0283650 (20.10%) | 0.0013217 (19.45%) | 0.0122840 (19.55%) |

Before the inverse refinement, the development measurements reproduced all 30 earlier unrounded block means. After refinement, all forward and calibration measurements remain identical. Reverse-order fresh-instance replay compares all three offset tables and both final maps. All replay differences were exactly zero. The logs retain every replay difference and every per-block hard-check result. Run `r1/rerun` from this private directory to build the specified image, execute a clean replay, check the unrounded metrics and remove the image.
