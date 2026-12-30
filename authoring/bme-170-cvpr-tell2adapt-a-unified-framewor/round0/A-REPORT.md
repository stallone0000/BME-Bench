# Role A engineering report

## Scope and fit

The task extends the independent statistical refinement engine from §3.3 of the source identified in PROVENANCE.md. The source ships the numerical implementation, class-specific distributions and tests. This stage accepts segmented images and probability maps directly. The task uses that boundary so no foundation-model inference, prompt API, trained weights or stochastic distillation is involved. The base remains the authorized ARM64 imaging image. CPU execution fits the budget, so gpus = 0 and no compose overlay is shipped.

A cycle is a 2D short-axis image sequence with two competing ventricular appearances. Phantom motion, eccentricity, regional strain, variable thickness and partial-volume boundaries evolve through 14 phases. A 360-ray continuous model defines the interfaces before sampling. We simulate spatially varying receive gain, contrast loss, local papillary structures, blur, structured ghosts, diffuse texture and complex Gaussian noise before magnitude formation. Corrupted coarse boundaries and per-class confidence maps include temporally correlated failures and saturation. These are synthetic model outputs. The second appearance is a matched moving distractor, a controlled stress test of false localization. The thresholds have no asserted clinical validity.

## Critical path and controls on integration

The original loader reads the priors once per cine. Each 80 × 152 frame goes through alias resolution, connected components, category-specific density evaluation and raw-score threshold code. The immutable driver exposes those scores, decisions, areas and locations for association. With few components the common cutoff alone often retains everything. Selecting an index fixes each origin for both boundaries. A wrong track immediately fails. The trusted runner checks the original class prefix and the entire driver and prior asset before import. Both required implementations live in the original class. A separate solution cannot replace its entry point.

The read-only source comparison in a-controls/compare.py matched all 168 masks, complete reports and 672 component scores on one development cine per regime. Picking the highest joint density independently mislocalized 29 of these frames. The reference made zero such errors. The solver optimizes closed-cycle component assignment, samples the signed interfaces, then fits coupled subpixel surfaces using multiscale evidence, a moving coordinate frame, robust thickness initialization, shading and partial-volume residuals. Temporal and angular regularization act differently on translation, common deformation and wall thickness. There is no access to hidden geometry or simulator constants at run time.

The public contract pins scan order, component ties, centroid coordinates, periodicity, raster boundaries, padding, surface neighborhoods, area rates, sectors, units and all thresholds. The private scorer evaluates a 69-pixel square around the nearest integer centroid, sufficient under the radial bound with a background margin. Target rays are intersected by 22 bisections of [0,35] pixels. The resulting sub-0.00001 pixel uncertainty is negligible. The metric audit includes exact-target zeros, wrong tracks, crossed and oversized contours, a known one-pixel wall expansion and a two-increment cyclic area check. All 12 regimes passed. A second implementation in crosscheck.py used full-frame rendering and bidirectional k-d tree distances. It agreed on all five metrics within 1e-11 on another cine per regime.

## Calibration and independent verification

The initial gradient-only solution lost to a strong control on thickness. Robust tissue fitting and coupled motion estimation corrected this. Development seed 1703 and calibration probe 9831047 exposed instability in maxima with small regime sizes. We expanded to 36 cines per regime. A further validation probe (456924) passed but had only 14.38% margin on the worst thickness error under 0.643 mm. We set this cap to 0.650 mm. A second probe (932107) had a 24.63% margin on the same worst-case gate. To reduce sampling variance we doubled only the slow-flow cohort to 72 independent cines and retained equal weighting of all regime means. No further solver or threshold changes. We ran the frozen system on development and a fresh independent seed (726330). Each suite contains 468 independent cines, or 6,552 frames. NumPy SeedSequence receives the suite seed, regime index and within-regime index. Only the private evaluator generates targets. The command argument 36 is the base regime sample count.

Headroom is 100 × (limit − observed) / limit. Each worst value is the largest of 12 unrounded regime means on that axis. Five pooled gates and five worst-regime gates must all pass.

| Gate | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| POOL LV loss | 0.01355 | 0.01097174 | 19.03% | 0.01085700 | 19.87% |
| POOL Wall loss | 0.0269 | 0.02176988 | 19.07% | 0.02179577 | 18.97% |
| POOL ASD mm | 0.226 | 0.18404554 | 18.56% | 0.18430946 | 18.45% |
| POOL Area rate 1/s | 0.128 | 0.10277079 | 19.71% | 0.10131158 | 20.85% |
| POOL Sector mm | 0.408 | 0.33251287 | 18.50% | 0.33100032 | 18.87% |
| MAX LV loss | 0.0236 | 0.01859992 | 21.19% | 0.01843676 | 21.88% |
| MAX Wall loss | 0.0365 | 0.02864483 | 21.52% | 0.02863110 | 21.56% |
| MAX ASD mm | 0.316 | 0.25130835 | 20.47% | 0.24753563 | 21.67% |
| MAX Area rate 1/s | 0.201 | 0.15616289 | 22.31% | 0.16889993 | 15.97% |
| MAX Sector mm | 0.65 | 0.50514577 | 22.29% | 0.52646061 | 19.01% |

The two consecutive runs of each suite matched byte for byte on all returned centroid and float64 radii arrays. Geometry, identity, schema and completeness require zero violations. Each run had zero. Every run earned 1.0.

| Seed | Times in seconds | Memory peaks in MiB | SHA-256 of outputs |
|---|---:|---:|---|
| 1703 | 67.385, 57.497 | 77.89, 77.82 | `9e72853fa554613d8698b054c262724e9ca3dc9a95c0ff0f158e19b8425bd129` |
| 726330 | 75.315, 58.305 | 77.90, 77.85 | `e975705cbefce6846a030a4276c7ee0c934175e106200cbecdef25676d27b8d7` |

The 600 s timeout is 7.97× the slowest measured suite. Timing covers synthesis, reconstruction and grading, excluding interpreter startup. Memory is the container's cgroup memory.peak. No CUDA device was requested.

## Negative controls

| Submission | Reward | LV | Wall | ASD | Area rate | Thickness | Failure |
|---|---:|---:|---:|---:|---:|---:|---|
| nop | 0.0 | — | — | — | — | — | Unimplemented class entry point |
| standalone_bypass | 0.0 | — | — | — | — | — | Unimplemented class entry point |
| decoupled_or_static | 0.0 | 0.0877092 | 0.1655722 | 1.4590542 | 2.6449006 | 2.2791363 | All five pooled limits |
| strong_competent_baseline | 0.0 | 0.0175988 | 0.0354561 | 0.2998338 | 0.2532946 | 0.4783493 | All five pooled limits |

The bypass ships a separate callable reconstruction function, tested on the public smoke input, leaving the starter untouched. The static control uses full cyclic association and smooths the two raw mask interfaces independently. The strongest control uses the same cyclic association as the reference, cubic polar resampling, signed normalized gradients, alternating angular dynamic programming with two laps and staggered seams, motion-corrected temporal and thickness costs, and subpixel refinement. It completed every cine with valid geometry. Its failures are quantitative.

| Regime | LV | Wall | ASD | Area rate | Thickness | Missed per-regime gates |
|---|---:|---:|---:|---:|---:|---|
| lateral_shading | 0.0134801 | 0.0266477 | 0.2228698 | 0.1978584 | 0.3314359 | None |
| low_snr | 0.0169989 | 0.0379629 | 0.3281224 | 0.2620169 | 0.4893451 | Wall loss, ASD mm, Area rate 1/s |
| respiratory_ghost | 0.0154135 | 0.0327862 | 0.2840591 | 0.2187281 | 0.4211200 | Area rate 1/s |
| papillary | 0.0206709 | 0.0327873 | 0.2804913 | 0.2448385 | 0.5143965 | Area rate 1/s |
| epicardial_fade | 0.0132573 | 0.0308975 | 0.2642476 | 0.1951942 | 0.4225993 | None |
| scar_motion | 0.0129827 | 0.0284083 | 0.2322228 | 0.1906504 | 0.3497949 | None |
| partial_volume | 0.0215401 | 0.0448555 | 0.3783056 | 0.2964263 | 0.5858374 | Wall loss, ASD mm, Area rate 1/s |
| gating_shift | 0.0131238 | 0.0276439 | 0.2388448 | 0.2047594 | 0.3398395 | Area rate 1/s |
| overconfident_mimic | 0.0170696 | 0.0341259 | 0.2957205 | 0.2696281 | 0.4418749 | Area rate 1/s |
| slow_flow | 0.0297053 | 0.0459961 | 0.4018161 | 0.4526245 | 0.7796333 | LV loss, Wall loss, ASD mm, Area rate 1/s, Sector mm |
| focal_thinning | 0.0146215 | 0.0366631 | 0.2633526 | 0.2077524 | 0.4259699 | Wall loss, Area rate 1/s |
| combined | 0.0223217 | 0.0466993 | 0.4079530 | 0.2990576 | 0.6383454 | Wall loss, ASD mm, Area rate 1/s |

The competent baseline missed at least one regime gate in 9/12 regimes and at least two gates in 5/12. The latter count is used for the conservative status field. The result measures this numerical baseline. No live frontier-agent trial was run.

## Reproduction and handoff

Build from the task's environment directory with `docker build -t bmebench-a-bme-170-cvpr-tell2adapt-a-unified-framewor:dev .`. In the private a-controls directory run `./run oracle 1703 36` and `./run oracle 726330 36` twice each. Substitute each control name above for oracle with seed 1703. The wrapper uses fresh network-disabled, auto-removed containers limited to two CPUs and 3 GiB. The solution and private controls are mounted read-only. The recorded runs are in a-controls/logs/locked. The source parity check additionally mounts the pinned checkout read-only at /source. Use PUBLIC-HANDOFF.md to check the public files. The private Role A evaluation harness remains outside the agent workspace and is separate from Role B's independent verifier.

