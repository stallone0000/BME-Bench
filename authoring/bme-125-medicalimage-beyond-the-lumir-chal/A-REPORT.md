# Role A repair of bidirectional brain MRI registration

## Resolution

The former fit had substantial local curvature error even at low landmark error. The reference now estimates a stationary velocity using a covariance over long spatial wavelengths. A constant covariance term supports translation. Radial sinc functions represent direction-averaged spatial modes on the normalized field of view. The mean physical extent sets their scale in mm. Gauss–Legendre quadrature and separable interpolation keep the solve small and avoid forcing a zero normal derivative at each face.

The estimator compares relative high-frequency energy within each brain. With a large sharpness mismatch it smooths the sharper acquisition before feature extraction and gives more weight to long wavelengths. Low-intensity halos reduce the reliability of binary outlines. For these images the fit relies more heavily on local texture and uses a narrower robust residual scale. Each stage jointly estimates correspondence and regularized motion with symmetric half-time warps. No label, case index, seed, reference field or other pair is available to the estimator.

The four repaired bending errors are below both the old release guards and the new ones. The final column uses the new ceiling. All margins equal 100 × (1 − error / ceiling).
| Pair | Before | After | Old guard | Old margin | Release margin |
|---|---|---|---|---|---|
| 0 | 0.5633041253057071 | 0.4166678875 | 0.53975 | 34.383% | 34.383% |
| 7 | 0.5819225833640088 | 0.4844325311 | 0.53975 | 23.711% | 23.711% |
| 9 | 0.6085329417564229 | 0.5160269521 | 0.53975 | 18.736% | 18.736% |
| pool | 0.4479557867995698 | 0.3773621593 | 0.43435 | 26.152% | 18.143% |

## Execution and scoring

The ARM64 imaging base runs on CPU with no accelerator reservation. The upstream SpatialTransformer performs trilinear image and vector pulls, including in the midpoint updates. The corrected center alignment and border extension are exercised through both gradients. The unchanged VecInt integrates both signs with seven self-compositions after physical units are converted to voxel units. The parent independently checks the fields before calculating any clinical scores. The reference uses deterministic inference without training or external files. PROVENANCE.md records the manuscript and source locations.

Each suite contains twelve distinct pairs across six acquisition families and twelve sampling grids. Anisotropy, contrast reversal, bias, blur with noise, focal intensity change and ghosting interact with independent material motion and bilateral anatomy. A SciPy reference generates true maps in both directions. Physical distances, transported labels, log-volume, corrected round trips and axial curvature all use the same maps. These engineering tests provide no clinical validation.

All five frozen hashes matched before the repair. Only the two threshold rows changed in the verifier. Eleven ceilings tightened and the per-pair bending ceiling stayed fixed. The contract now explicitly requires exact repeatability. The original optimizer, contract and metrics file are retained in evidence/r3.

Development uses the unchanged Role B seeds. The fresh and holdout streams were used to check the estimator and set common limits. The first additional stream (blind) revealed a focal-change failure at pair 4. The initial error was 0.403129 for volume and 0.575947 for bending. Those runs remain in evidence/r3/release. When the intermediate field has small axial second differences, the final fit now favors long waves and reduces the weight of the contour. The next trial used a provisional per-pair volume ceiling of 0.420. The unseen stream was introduced after this change. Applying the adjustment to every smooth field raised the development anisotropic cycle error to 0.002537 mm. The final solver requires a coherent residual in the shared foreground before strengthening this prior.

The check stream was added after freezing the solver. All pairs passed the provisional reward checks. Pair 9 of that stream reached 0.036425 overlap error and 0.360055 volume error, leaving less than 15% against provisional ceilings of 0.0415 and 0.420. The released values are 0.045 and 0.445, both tighter than the original limits. Thresholds use the most demanding observation across the six streams. The check stream is independent of solver tuning and contributes to threshold calibration. No seeds were removed. The seed columns give the base image and landmark seeds. The increments remain 137 per pair and two per pair plus direction, respectively.

| Suite | Images | Landmarks | Passed | Run 1 s | Run 2 s | Peak bytes | Min determinant |
|---|---|---|---|---|---|---|---|
| dev | 83571 | 745 | 25/25 twice | 78.238 | 46.289 | 864526336 | 0.7745071 |
| fresh | 320057 | 7783 | 25/25 twice | 77.695 | 58.72 | 855969792 | 0.7503297 |
| holdout | 920481 | 28131 | 25/25 twice | 64.203 | 72.16 | 858939392 | 0.7591656 |
| blind | 564197 | 9311 | 25/25 twice | 81.103 | 65.589 | 864018432 | 0.7428080 |
| unseen | 1860493 | 61751 | 25/25 twice | 77.592 | 56.457 | 856997888 | 0.7599225 |
| check | 701983 | 90197 | 25/25 twice | 74.522 | 72.896 | 862429184 | 0.7779548 |

The 600 s timeout provides 7.40× the longest release run. All 25 records matched exactly across consecutive containers and against the provisional runs. The first velocity and both fields also matched exactly on repeated inference within each run. Six pull and derivative checks and six integration checks passed in each run. The float32 and float64 scaled tolerances were 5e−5 and 1e−9. All eleven determinants were positive throughout both interiors for every pair. There were no folds. The hard gates have no percentage slack.

## Quantitative release checks

A pair guard and a pooled guard apply simultaneously on each axis. The case row uses the highest error independently on each axis. Each suite cell contains error and headroom. The last column uses the most demanding observation across suites. Individual easier pairs can have larger margins.

| Error | Scope | Before | Limit | dev | fresh | holdout | blind | unseen | check | Binding |
|---|---|---|---|---|---|---|---|---|---|---|
| landmark | pool | 0.501 | 0.405 | 0.3142388 (22.41%) | 0.3290063 (18.76%) | 0.3121855 (22.92%) | 0.2987118 (26.24%) | 0.3083448 (23.87%) | 0.3073220 (24.12%) | 18.76% |
| landmark | case | 0.74 | 0.55 | 0.3561309 (35.25%) | 0.4482704 (18.50%) | 0.3670650 (33.26%) | 0.3845716 (30.08%) | 0.4160363 (24.36%) | 0.3940266 (28.36%) | 18.50% |
| surface | pool | 1.314 | 0.85 | 0.6710526 (21.05%) | 0.6937822 (18.38%) | 0.6626309 (22.04%) | 0.6344971 (25.35%) | 0.6777922 (20.26%) | 0.6809015 (19.89%) | 18.38% |
| surface | case | 1.67 | 1.015 | 0.8132326 (19.88%) | 0.7962776 (21.55%) | 0.8052911 (20.66%) | 0.7392431 (27.17%) | 0.7717378 (23.97%) | 0.8272759 (18.49%) | 18.49% |
| overlap | pool | 0.061 | 0.029 | 0.0205103 (29.27%) | 0.0236674 (18.39%) | 0.0233979 (19.32%) | 0.0217815 (24.89%) | 0.0209994 (27.59%) | 0.0224140 (22.71%) | 18.39% |
| overlap | case | 0.1051 | 0.045 | 0.0279926 (37.79%) | 0.0338838 (24.70%) | 0.0309589 (31.20%) | 0.0315468 (29.90%) | 0.0299592 (33.42%) | 0.0364247 (19.06%) | 19.06% |
| volume | pool | 0.361 | 0.26 | 0.1766417 (32.06%) | 0.1890279 (27.30%) | 0.2122183 (18.38%) | 0.2050039 (21.15%) | 0.1930341 (25.76%) | 0.1918614 (26.21%) | 18.38% |
| volume | case | 0.596 | 0.445 | 0.2399599 (46.08%) | 0.2979283 (33.05%) | 0.3110653 (30.10%) | 0.3418292 (23.18%) | 0.3052341 (31.41%) | 0.3600545 (19.09%) | 19.09% |
| cycle | pool | 0.00318 | 0.00169 | 0.0012967 (23.27%) | 0.0013664 (19.15%) | 0.0012420 (26.51%) | 0.0012614 (25.36%) | 0.0012643 (25.19%) | 0.0013682 (19.04%) | 19.04% |
| cycle | case | 0.00441 | 0.00243 | 0.0019836 (18.37%) | 0.0017775 (26.85%) | 0.0017732 (27.03%) | 0.0016825 (30.76%) | 0.0018566 (23.60%) | 0.0018739 (22.88%) | 18.37% |
| bending | pool | 0.511 | 0.461 | 0.3773622 (18.14%) | 0.3599927 (21.91%) | 0.3157319 (31.51%) | 0.3618053 (21.52%) | 0.3508514 (23.89%) | 0.3680730 (20.16%) | 18.14% |
| bending | case | 0.635 | 0.635 | 0.5160270 (18.74%) | 0.4886342 (23.05%) | 0.4484983 (29.37%) | 0.4807097 (24.30%) | 0.5367420 (15.47%) | 0.4217969 (33.58%) | 15.47% |

## Negative controls

The starter and standalone bypass keep the original workspace classes untouched. The standalone control also runs its own corrected multiscale implementation on a private pair, outside the required path. The static control fixes the sampler and estimates physical centroid translation. The strong control fixes sampling and uses normalized local contrast and mask channels, centroid pose, three levels with 70 symmetric updates, fluid and diffusion smoothing, and a determinant safeguard. Its registration is evaluated through the same worker and source integrator as the reference.

| Control | Pass | Fail | Pairs failed | Pairs failing ≥2 | landmark | surface | overlap | volume | cycle | bending | Reward |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nop | 2 | 23 | 12 | 12 | 12 | 12 | 12 | 12 | 11 | 12 | 0.0 |
| standalone_bypass | 2 | 23 | 12 | 12 | 12 | 12 | 12 | 12 | 11 | 12 | 0.0 |
| decoupled_or_static | 12 | 13 | 12 | 12 | 12 | 12 | 12 | 12 | 11 | 12 | 0.0 |
| strong_competent_baseline | 12 | 13 | 12 | 12 | 7 | 12 | 3 | 11 | 12 | 12 | 0.0 |

Strong control errors and failures by pair. The final row uses the pooled limits.

| Pair | Family | landmark | surface | overlap | volume | cycle | bending | Misses |
|---|---|---|---|---|---|---|---|---|
| 0 | anisotropic | 0.579486 | 1.408644 | 0.051259 | 0.793327 | 0.010398 | 2.970489 | landmark, surface, overlap, volume, cycle, bending |
| 1 | contrast | 0.534487 | 1.283154 | 0.036680 | 0.495073 | 0.008714 | 3.044567 | surface, volume, cycle, bending |
| 2 | bias | 0.521840 | 1.132495 | 0.028350 | 0.500633 | 0.009071 | 2.295535 | surface, volume, cycle, bending |
| 3 | blur_noise | 0.803257 | 1.565284 | 0.036425 | 0.927184 | 0.014059 | 4.833483 | landmark, surface, volume, cycle, bending |
| 4 | focal | 0.553922 | 1.246141 | 0.025738 | 0.603071 | 0.009143 | 3.331133 | landmark, surface, volume, cycle, bending |
| 5 | ghost | 0.529031 | 1.113010 | 0.036126 | 0.606560 | 0.009264 | 3.084933 | surface, volume, cycle, bending |
| 6 | anisotropic | 0.660683 | 1.599219 | 0.043923 | 0.658422 | 0.010284 | 2.839029 | landmark, surface, volume, cycle, bending |
| 7 | contrast | 0.520662 | 1.262218 | 0.044719 | 0.736742 | 0.008783 | 3.778952 | surface, volume, cycle, bending |
| 8 | bias | 0.564390 | 1.200789 | 0.045212 | 0.438994 | 0.011050 | 1.814433 | landmark, surface, overlap, cycle, bending |
| 9 | blur_noise | 0.788145 | 1.807854 | 0.055492 | 1.375177 | 0.015263 | 6.069697 | landmark, surface, overlap, volume, cycle, bending |
| 10 | focal | 0.519322 | 1.208648 | 0.036510 | 0.657546 | 0.009251 | 2.826470 | surface, volume, cycle, bending |
| 11 | ghost | 0.575807 | 1.273740 | 0.043139 | 0.552203 | 0.010047 | 2.527235 | landmark, surface, volume, cycle, bending |
| pool | aggregate | 0.595919 | 1.341766 | 0.040298 | 0.695411 | 0.010444 | 3.284663 | landmark, surface, overlap, volume, cycle, bending |

## Reproduction

From the repository root, use the commands below. The run script copies the tests into each disposable, offline two-CPU container with RAM and swap combined capped at 3 GiB. Only the two seed bases change on alternate suites. All final oracle and control records are in evidence/r3/ready. The directory evidence/r3/verified contains the same solver run with provisional limits. The controls mount only a-controls and the tests. Both the image and all verifier files were identical for controls and release runs. The separate archived verifier uses its own historical contract and limits. The low-signal branch passed the archived verifier in evidence/r3/release/archive. That optional historical test took 122.069 s under shared load. The current verifier timings are shown above. The public handoff covers all eight visible files. No extra fixture, attribution beyond the organizational license, or private artifact ships in the image.

```bash
id=bme-125-medicalimage-beyond-the-lumir-chal
r=authoring/$id/evidence/r3
sha256sum -c "$r/current.sha256"
docker build -t bmebench-a-$id:dev tasks/$id/environment
bash "$r/run.sh" replay dev1 dev2 fresh1 fresh2 holdout1 holdout2 blind1 blind2 unseen1 unseen2 check1 check2
bash "$r/run.sh" replay nop standalone_bypass decoupled_or_static strong_competent_baseline
docker rmi -f bmebench-a-$id:dev
```
