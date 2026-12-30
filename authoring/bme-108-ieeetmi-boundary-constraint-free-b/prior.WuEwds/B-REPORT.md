# Independent verification of subsurface liver motion

**Needs Role A repair.** The independent classical solver passed every physical, case and pooled check. Only three of four negative controls failed. The frozen workload is too permissive to demonstrate the requested discrimination. This finding applies to these workloads. It does not establish that every possible contract-compliant suite is easy.

## Public review and isolation

All 15 manifest hashes matched. No public provenance or local identifiers were found. The authorized physics and robotics ARM64 image defaults to root. The repaired projection branch uses the correct edge coefficient. The supplied C++ engine assembles tetrahedral elasticity, solves the two load fields and refreshes closest-triangle projections. No contract ambiguity was identified. I preserved the previous tests separately and froze the new suite in b-freeze.sha256 before running the oracle. I did not inspect solution sources.

The verifier authenticates the Makefile and fixed engine by digest and copies only regular, size-limited submissions into a fresh serial build. The static executable runs unprivileged in an empty chroot with socket creation blocked, one invocation per phantom. It receives 30 seconds, 2560 MiB address space and 1 MiB output. The build gets 150 seconds. Private control containers were limited to 3 GiB. The public Harbor container is configured for 4096 MiB. This CPU task uses no GPU. Empty, truncated, infinite and NaN fields were rejected in scorer probes. All 12 synthetic truth fields scored zero and passed the physical checks. Invalid scan inputs are outside the contract.

## Workloads and scoring

Each pair has equal pooled weight. Seeds follow 731933 + 919 times the zero-based index. Independent SciPy assembly uses affine shape gradients and isotropic Lamé coefficients. The loads combine four signed Gaussian contacts with weak transverse traction, rigid-mode removal, translation and spin. Six shuffled loads have complementary crops, unequal sample counts, isotropic noise, clustered returns and scattered clutter. The scorer checks both force columns, independent equilibrium, and all deformation determinants and singular values at seven levels. The five errors use 256 volume-sampled embedded targets, reference areas and volumes, and linear percentile interpolation.

| IDs | Regime | Main stress |
|---|---|---|
| 0–1 | Focal | 24–25 mm contact widths |
| 2–3 | Occlusion | 36–38% of faces cropped per view |
| 4–5 | Stiff | Poisson ratios 0.49 and 0.488 |
| 6–7 | Clusters | 18–19% contamination |
| 8–9 | Anisotropy | Thin asymmetric lobes and stronger deformation |
| 10–11 | Heterogeneous | Frame noise multipliers from 0.41 to 1.88 |

## Native Harbor 0.28.0 on ARM64

| Agent | Reward | Passed | Failed | Verify seconds | Trial seconds | Exceptions |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 12 | 0 | 22.208566 | 41.219676 | 0 |
| nop | 0.0 | 0 | 12 | 10.603563 | 24.087091 | 0 |

The 600-second timeout is 27.02 times oracle verification. Native records are under synth/b-verify-jobs/bme-108-ieeetmi-boundary-constraint-free-b-{oracle,nop}. Harbor used its local cost-map fallback. The verifier has no network dependency.

## Controls

Run bash b-controls/run.sh NAME from this directory. The bypass compiles a standalone executable and leaves a saved output. The fresh build ignores both. Static estimates a single robust translation. The competent solver fits rigid motion followed by 32 area-weighted Gaussian vector load bases, projects out rigid modes and jointly estimates both columns with damped, regularized, robust point-to-plane Gauss–Newton updates. It uses the supplied FEM solver and refreshes correspondences through all 28 iterations. No archived winning round was present.

| Control | Reward | Passed | Failed | Fully passed families | Pooled pass |
|---|---:|---:|---:|---:|---|
| nop | 0.0 | 0 | 12 | 0/6 | False |
| standalone-bypass | 0.0 | 0 | 12 | 0/6 | False |
| static | 0.0 | 0 | 12 | 0/6 | False |
| strong-competent-baseline | 1.0 | 12 | 0 | 6/6 | True |

## Continuous limits

Headroom is 100 × (1 − oracle error / limit). All 65 comparisons exceed the 15% minimum. The large margins exceed the preferred calibration range. Full precision is retained in results.json for both runs.

| Case | Metric | Oracle | Competent | Limit | Oracle headroom |
|---|---|---:|---:|---:|---:|
| Pooled | target | 0.26703508 | 0.32389817 | 0.71 | 62.39% |
| Pooled | excursion | 0.63481027 | 0.83096957 | 1.53 | 58.51% |
| Pooled | normal | 0.07257507 | 0.07653401 | 0.24 | 69.76% |
| Pooled | strain | 0.01057636 | 0.01415917 | 0.023 | 54.02% |
| Pooled | tail | 0.60840767 | 0.77422441 | 1.5 | 59.44% |
| 0 | target | 0.12408692 | 0.17936324 | 0.55 | 77.44% |
| 0 | excursion | 0.38385668 | 0.78985517 | 1.14 | 66.33% |
| 0 | normal | 0.03163884 | 0.04055803 | 0.168 | 81.17% |
| 0 | strain | 0.00638300 | 0.01180180 | 0.018 | 64.54% |
| 0 | tail | 0.31551568 | 0.52524715 | 1.11 | 71.58% |
| 1 | target | 0.26399577 | 0.37070359 | 0.8 | 67.00% |
| 1 | excursion | 0.46606377 | 0.84787360 | 2.16 | 78.42% |
| 1 | normal | 0.07775570 | 0.09492211 | 0.347 | 77.59% |
| 1 | strain | 0.01002812 | 0.01960455 | 0.0273 | 63.27% |
| 1 | tail | 0.58642347 | 0.94024747 | 1.88 | 68.81% |
| 2 | target | 0.15774307 | 0.21779963 | 0.55 | 71.32% |
| 2 | excursion | 0.28030919 | 0.40705271 | 1.14 | 75.41% |
| 2 | normal | 0.03512774 | 0.03425884 | 0.168 | 79.09% |
| 2 | strain | 0.00611164 | 0.00849986 | 0.018 | 66.05% |
| 2 | tail | 0.32867035 | 0.48956831 | 1.11 | 70.39% |
| 3 | target | 0.27566766 | 0.27025011 | 0.8 | 65.54% |
| 3 | excursion | 0.51700223 | 0.64618176 | 2.16 | 76.06% |
| 3 | normal | 0.07374057 | 0.07719912 | 0.347 | 78.75% |
| 3 | strain | 0.01250741 | 0.01322122 | 0.0273 | 54.19% |
| 3 | tail | 0.64465220 | 0.61603502 | 1.88 | 65.71% |
| 4 | target | 0.15659921 | 0.16878964 | 0.55 | 71.53% |
| 4 | excursion | 0.44233987 | 0.46662729 | 1.14 | 61.20% |
| 4 | normal | 0.03260160 | 0.03027880 | 0.168 | 80.59% |
| 4 | strain | 0.00681589 | 0.00769003 | 0.018 | 62.13% |
| 4 | tail | 0.38711047 | 0.40101110 | 1.11 | 65.13% |
| 5 | target | 0.38771826 | 0.42069015 | 1.68 | 76.92% |
| 5 | excursion | 1.22465154 | 1.10745801 | 2.86 | 57.18% |
| 5 | normal | 0.12418403 | 0.11965461 | 0.454 | 72.65% |
| 5 | strain | 0.01522747 | 0.01506666 | 0.0365 | 58.28% |
| 5 | tail | 0.96337615 | 0.98337346 | 3.35 | 71.24% |
| 6 | target | 0.13661833 | 0.16230806 | 0.55 | 75.16% |
| 6 | excursion | 0.35587775 | 0.45385006 | 1.14 | 68.78% |
| 6 | normal | 0.03948933 | 0.03986994 | 0.168 | 76.49% |
| 6 | strain | 0.00577547 | 0.00796435 | 0.018 | 67.91% |
| 6 | tail | 0.30009417 | 0.38834008 | 1.11 | 72.96% |
| 7 | target | 0.23949792 | 0.48729106 | 0.8 | 70.06% |
| 7 | excursion | 0.48263358 | 0.94756317 | 2.16 | 77.66% |
| 7 | normal | 0.08746720 | 0.10048052 | 0.347 | 74.79% |
| 7 | strain | 0.00936772 | 0.02064056 | 0.0273 | 65.69% |
| 7 | tail | 0.53162903 | 1.07560741 | 1.88 | 71.72% |
| 8 | target | 0.33195576 | 0.30839158 | 0.8 | 58.51% |
| 8 | excursion | 0.73637317 | 0.69770241 | 2.16 | 65.91% |
| 8 | normal | 0.07304558 | 0.06634780 | 0.347 | 78.95% |
| 8 | strain | 0.01378828 | 0.01461548 | 0.0273 | 49.49% |
| 8 | tail | 0.70536260 | 0.66611471 | 1.88 | 62.48% |
| 9 | target | 0.40683208 | 0.40188654 | 1.68 | 75.78% |
| 9 | excursion | 0.97026743 | 0.98841680 | 2.86 | 66.07% |
| 9 | normal | 0.10649587 | 0.11112275 | 0.454 | 76.54% |
| 9 | strain | 0.01587004 | 0.01723307 | 0.0365 | 56.52% |
| 9 | tail | 0.89288547 | 0.92838231 | 3.35 | 73.35% |
| 10 | target | 0.34694720 | 0.43200796 | 1.68 | 79.35% |
| 10 | excursion | 0.66476876 | 1.22311809 | 2.86 | 76.76% |
| 10 | normal | 0.08405746 | 0.09054675 | 0.454 | 81.49% |
| 10 | strain | 0.01286362 | 0.01768790 | 0.0365 | 64.76% |
| 10 | tail | 0.75295615 | 0.99435745 | 3.35 | 77.52% |
| 11 | target | 0.37675880 | 0.46729649 | 1.68 | 77.57% |
| 11 | excursion | 1.09357929 | 1.39593579 | 2.86 | 61.76% |
| 11 | normal | 0.10529694 | 0.11316885 | 0.454 | 76.81% |
| 11 | strain | 0.01217770 | 0.01588451 | 0.0365 | 66.64% |
| 11 | tail | 0.89221632 | 1.28240845 | 3.35 | 73.37% |

## Repair recommendation

Recalibrate with fewer observations, more persistent blind regions across load extremes and stronger contact variability. These cases retain 680–800 measurements per view, leaving substantial redundancy. Replay the independent solver and oracle before setting new public limits. Require failures in at least two regimes or axes while preserving oracle margins. No thresholds or fixtures were changed after the baseline results.
