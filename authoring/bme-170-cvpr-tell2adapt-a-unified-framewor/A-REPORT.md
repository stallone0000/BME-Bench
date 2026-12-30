# Role A engineering report for Round 1

## Change in the clinical computation

The original solution could treat one heartbeat as a single closed tracking problem and estimate both interfaces from local image evidence. This version retains the two class methods and requires a common identity across three material layers. An assignment permanently fixes the origins used to score all interfaces. Each channel mixes neighboring layers at the same scanner pixel before magnitude formation. Motion displaces anatomical correspondences from that pixel. An apparent edge can therefore arise in the wrong layer. A navigator supplies the common layer thickness as the tracked slab shortens. Cavity emptying and conservation of total myocardial volume must hold simultaneously with local shape accuracy.

This extension uses the pinned cardiac component engine and MRI priors identified in PROVENANCE.md. The driver runs the original scoring and screening before assigning any centroids. In a direct read-only comparison with the checkout, all 216 component masks and full reports matched, covering 864 component scores. Picking the best sum of log densities frame by frame missed 53 targets. Joint assignment made zero errors, also when alternating candidate tuples were reversed. The test is in `a-controls/audit.py`. The original component prefix and exact driver and prior bytes are checked on every scored run.

The data are synthetic. Each study contains 12 synchronous phases at three levels, two moving candidate cavities and 36 frames of 76 × 144 pixels. A 360-ray surface model includes taper, torsion, delayed regional shortening, a moving center and thickening. A common transmural expansion factor solves the positive quadratic for constant total tissue volume at each depth. Coarse predictions have spatially and temporally correlated displacements and can favor the mimic for most of a single level. Image formation includes partial-volume transitions, a receive field, papillary structures, moving contrast bands, correlated texture, calibrated cross-talk and independent complex noise before magnitude formation. Stress regimes emphasize leakage, low signal-to-noise, band loss, papillary and gain bias, regional dysfunction and multiple simultaneous disturbances.

The oracle associates triples of components over one closed cycle. It accounts for slice response, fits signed radial edges and estimates tissue levels in moving polar coordinates. Periodic filtering acts separately on radial motion and thickness, with distinct penalties on slab mean, taper and bending. The final opposite radial shifts remove the volume residual at each phase. Their squared terms cancel in the difference of squared radii. This enforces one conserved slab volume while allowing local redistribution. The implementation only consumes public inputs. The thresholds are engineering targets for this phantom family and have no demonstrated clinical validity.

## Numerical checks and calibration

The private evaluator intersects each hidden surface with the selected rays by 25 bisections on [0,35] pixels. A 69 × 69 window around the nearest integer center covers both bounded masks. Independent full-frame rasterization, sector indexing, volume and cyclic difference calculations agreed to within 1e-11 on one study per regime. Tests include exact-target zeros, deliberate identity and geometry errors, a known one-layer expansion, nonconservation and reverse-order replay. Additional analytic tests exercise 10, 11, 13 and 16 phases, rectangular and square grids, spacing and time endpoints, identity and maximum leakage, variable candidate counts and read-only input checks. These checks do not enter pooled metrics.

Each suite uses six equally weighted regimes with 36 independent studies apiece, 216 studies and 7,776 frames. The generator uses NumPy SeedSequence on the suite seed, regime index and within-regime index. Development used 17031 and a calibration probe used 263581. An initial validation probe 825724 passed the binary gate but exposed 13.47% margin for maximum thickness error and 25.64% for maximum emptying-rate error. We retained those receipts, changed the corresponding per-regime limits from 0.314 to 0.322 mm and 0.0538 to 0.0526 per second, and held the algorithm and generator fixed.

After freezing the revised task and private harness we drew validation seed 614809 using system randomness. The two runs for each seed used separate containers. Each pair produced the same SHA-256 over all returned centroid and float64 radius bytes. Every identity, completeness, geometry and conservation check passed. The maximum predicted relative mass deviation over these runs was 1.33e-15 against the hard 0.001 tolerance. No percentage margin is assigned to exact physical, interface or identity requirements.

## Accuracy and resources

Headroom is 100 × (1 − measurement / limit). The binding value for a shared regime ceiling is the largest unrounded regime mean on that axis. The five pooled and five worst-regime gates are independent. Their margins span 17.50% to 22.62% across the two suites.

| Gate | Limit | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| Pooled LV loss | 0.0112 | 0.00896339 | 19.97% | 0.00907745 | 18.95% |
| Pooled Wall loss | 0.023 | 0.01848714 | 19.62% | 0.01843993 | 19.83% |
| Pooled Emptying rate (1/s) | 0.0448 | 0.03619469 | 19.21% | 0.03654186 | 18.43% |
| Pooled Sector thickness (mm) | 0.27 | 0.21556523 | 20.16% | 0.22072386 | 18.25% |
| Pooled Through-plane slope | 0.037 | 0.02986122 | 19.29% | 0.03040459 | 17.83% |
| Maximum LV loss | 0.0131 | 0.01054124 | 19.53% | 0.01056557 | 19.35% |
| Maximum Wall loss | 0.0269 | 0.02177492 | 19.05% | 0.02185698 | 18.75% |
| Maximum Emptying rate (1/s) | 0.0526 | 0.04264379 | 18.93% | 0.04130013 | 21.48% |
| Maximum Sector thickness (mm) | 0.322 | 0.24917063 | 22.62% | 0.25492227 | 20.83% |
| Maximum Through-plane slope | 0.0445 | 0.03658545 | 17.79% | 0.03671349 | 17.50% |

| Run | Wall s | Grading s | Peak RSS MiB | Output SHA-256 |
|---|---:|---:|---:|---|
| oracle-17031-1 | 105.390 | 102.855 | 132.07 | `9de7d2022a78f29fc703146538ab903880e725d1948f684e11f5b2b883ff706e` |
| oracle-17031-2 | 126.837 | 122.416 | 131.89 | `9de7d2022a78f29fc703146538ab903880e725d1948f684e11f5b2b883ff706e` |
| oracle-614809-1 | 116.438 | 112.587 | 132.04 | `f6733f6bb4382ad272f43f2652b93f448b65ea4cde39781031d79679ef5bfec8` |
| oracle-614809-2 | 133.651 | 130.094 | 131.32 | `f6733f6bb4382ad272f43f2652b93f448b65ea4cde39781031d79679ef5bfec8` |

The slowest wall time of 133.651 s leaves 4.49× under 600 s. Wall times include Docker startup, solution installation, smoke, input generation, reconstruction, scoring and cleanup. The grading column starts inside the Python evaluator. The CPU-only image uses the imaging-gpu base on Linux ARM64 with two CPUs, 3 GiB container memory, no network and no GPU. Cgroup peaks are in the receipts.

## Adversarial controls

The winning implementation was recovered from the archived agent trajectory and its original starter. The recovery script and source hashes are in `a-controls/r0_winner/`. On the archived suite the recovered bytes earned 1.0 with 27/27 checks and an exact match to all 12 original regime results and the pooled metrics. On this round precisely the same component file completed every study. All 216 studies violated mass conservation and the largest drift was 6.328%. Its continuous scores also independently fail the task.

The strong control retains the winner's second-order tracking and paired subpixel likelihood fit. It removes calibrated cross-talk, fits three separate closed cycles, estimates local uncertainty from wall contrast, pools through-plane curvature after removing translation and static taper and enforces navigator-based conservation. The decoupled control also corrects cross-talk and volume, using the preceding reference's full independent contour solver per layer without joint surface inference. Both controls completed the suite with correct identity and valid geometry and mass. The standalone submission successfully returned finite contours through its own callable but left the required class methods unimplemented. The no-op used the untouched starter.

| Submission | Reward | LV | Wall | Rate | Thickness | Slope | Failed regimes |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r0_winner` | 0.0 | 0.02276853 | 0.05042904 | 0.11235122 | 0.68786844 | 0.13356060 | 6 |
| `strong_competent_baseline` | 0.0 | 0.01308978 | 0.02453145 | 0.10328740 | 0.27266665 | 0.05100428 | 6 |
| `decoupled_or_static` | 0.0 | 0.01299733 | 0.02618425 | 0.09008791 | 0.36322659 | 0.06846708 | 6 |
| `standalone_bypass` | 0.0 | — | — | — | — | — | Entry point |
| `nop` | 0.0 | — | — | — | — | — | Entry point |

The upgraded baseline exceeded at least one regime ceiling in 6/6 regimes and at least two in 4/6. Full-precision values are in `a-controls/logs/locked/summary.json`.

| Strong control regime | LV | Wall | Rate | Thickness | Slope | Missed ceilings |
|---|---:|---:|---:|---:|---:|---:|
| slice_leakage | 0.01034444 | 0.02041690 | 0.09779151 | 0.21248511 | 0.04237292 | 1 |
| low_snr | 0.01180537 | 0.02381352 | 0.12029030 | 0.25219822 | 0.04941614 | 2 |
| band_loss | 0.01364167 | 0.02602551 | 0.11889942 | 0.25902403 | 0.06739311 | 3 |
| papillary_bias | 0.01582389 | 0.02517411 | 0.08965922 | 0.34145607 | 0.03992631 | 3 |
| regional_stunning | 0.01002819 | 0.02048696 | 0.07709109 | 0.21172572 | 0.03978454 | 1 |
| mixed | 0.01689509 | 0.03127169 | 0.11599283 | 0.35911076 | 0.06713267 | 5 |

## Reproduction and handoff

Build the environment directory with `docker build -t bmebench-a-bme-170-cvpr-tell2adapt-a-unified-framewor:r1 .`. In the private `a-controls` directory run `./run oracle 17031 36` twice and `./run oracle 614809 36` twice. Use the five control names in the table in place of oracle with development seed 17031. Use `./run audit`, `./extremes` and `./replay` for supplemental checks. The common wrapper sets all four thread variables to two, caps each container at two CPUs, enables automatic removal and installs exit cleanup. Run `python3 -B verify_receipts.py` against the saved logs and `python3 handoff_check.py` for public integrity. The temporary image was removed after verification.

Role A's validation is private. The old single-plane tests and earlier authoring artifacts are preserved under `round0/`. Role B owns the new blind verifier and Harbor baselines. There has been no new live solver trial. The public manifest covers ten files and the scan also covers the two private solution files in the task tree.
