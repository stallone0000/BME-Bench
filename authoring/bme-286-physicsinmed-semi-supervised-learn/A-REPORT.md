# Role A · Round 1 · PET organ dosimetry

## System and provenance

This remains a single loader and encoder task in the pinned dose regression port. See PROVENANCE.md and UPSTREAM-LICENSE. The original source revision was checked locally at 98a34c294e0c2287a9352b3a0c3b485cc3c8db6c. The two starter modules and fixed PyTorch learner are byte-identical to the previous release. The loader still returns six CT, PET and path-length channel triplets. The trusted trainer still stacks weak predictions by subject, rejects high-dispersion pseudo-labels by organ and fits the supervised and strong-view losses. The verifier alone matches subjects and computes log-dose targets. The public smoke check uses two constant images.

The hidden simulator extends the preceding independent verifier. Each of four sites generates ten disjoint cohorts of 176 subjects. Each cohort has 48 supervised subjects, 48 subjects with three weak and one strong view, and 80 query subjects with two deployment repeats. A suite has 16,000 primary acquisitions, 40 trained models and 38,400 scored organ doses. Re-encoding and interface probes are extra. Training and query subjects are disjoint. New suite seeds regenerate all subjects, kinetic variation, foci, poses, electronic effects, counts and permutations.

The therapy endpoint integrates blood input, tissue retention or urinary excretion and physical decay over 480 h under a fixed 7.4 GBq administration. The diagnostic observation is a coronal projection at 2 h. This is a reduced local energy deposition simulation. It uses analytic synthetic anatomy and kinetics and does not reproduce photon transport, full tomographic reconstruction or patient outcomes.

## Why the previous strategy fails

The successful solver profiles organ motion and nonnegative regional amplitudes, estimates Poisson reliability, filters positive contamination and combines close poses before encoding five features. Its observation model treats sensitivity as uniform. A sensitivity trough can then look like weak binding, while a high-sensitivity region can act like a displaced bright structure. Gain changes also scale random coincidences in air. Intermittent partial losses break the separability of the overall sensitivity field. Neither the CT nor a calibration view directly reveals that field.

The four settings stress axial drift and differential respiration, lateral drift with nonlinear transfer, partial losses with altered renal physiology, and both drift directions under blur, motion, count loss and overlap. The latent strip responses have unit geometric means independently on both axes. Random local losses follow this normalization. Both reference and deployment acquisitions can be affected. Each repeat gets a new realization. Foci, binding and anatomy are shared within subject.

The reference solution estimates seven tissue concentrations over global and two-group respiratory poses. It initializes the two detector fields by robust median fitting in block space, compensates suspect blocks when revisiting pose and jointly updates concentrations with 24 log sensitivities using robust count information. It suppresses large negative block residuals and gradually tightens residual weighting. Its registration score approximates boundary cropping by shifting blurred templates. The encoder uses log concentration and two terms in log circulating tracer. All estimated quantities are scan-local. No seed, site, pairing, label or generator access is used in the solution.

The five losses separate large- and small-organ performance, adverse dose extremes, rescan variation and inter-organ ratios. Shrinkage can improve repeatability at the cost of missing extremes. Strong artifact rejection can suppress genuine small structures. A shared calibration adjustment can improve absolute error without restoring organ balance. Each metric must pass both its pooled and four individual ceilings. The 540 s wall clock includes generation and learning. The 1856 MiB memory charge adds two Linux process high-water marks and is deliberately conservative. These peaks need not be simultaneous.

## Calibration history

Round 0 artifacts are preserved in r1/original. Six-cohort pilots checked the detector design. The first eight-cohort experiment passed on both suites. Under the old one-sided tail measure, however, validation site margins ranged from 9.79% to 28.04%. The final score keeps the same asymmetric priorities and counts opposite-direction quartile errors at half weight. Ten cohorts per site reduce sampling variability. The preliminary validation seed 67939981 became calibration data. The final validation uses a separate draw. Data in pilot, dev8, validation8, dev10 and cal10 are intermediate only.

The first implementation with these caps passed but took 171.718 s on development and 154.836 s on an earlier holdout (963172277) during heavy CPU contention. One holdout margin reached 26.5%. Those results are preserved in first-dev and first-fresh. Only the private reference implementation changed after that measurement. It caches template products, limits BLAS to one worker on small systems and uses four joint updates. A trial that also dropped a registration pass lost too much balance accuracy. The chosen version retains both initial correction passes. The tests, all public files, and all caps stayed fixed throughout the performance work. Compare initial.sha256 with locked.sha256.


## Frozen Docker evidence

The final image bmebench-a-bme-286-physicsinmed-semi-supervised-learn:r1 was built from environment only. Each run used automatic removal, no network, two CPUs, a 4 GiB container limit, no additional swap, and OpenBLAS, OMP, MKL and Torch thread settings of two. See run, r1/final-build.log, r1/locked.sha256 and the per-run directories. Each directory contains run.log and, for graded runs, results.json and reward.txt. The default suite is 286101. The fresh suite 240675675 was drawn after freezing the task. The fresh runner imports the same verifier and changes only SUITE before calling main. Both suites were repeated in clean containers. Every pooled and site value matched exactly across repeats within each seed.

| Run | Reward | Checks passed | Seconds | Runtime factor | Charged MiB |
|---|---:|---:|---:|---:|---:|
| final-dev | 1.0 | 37/37 | 102.592 | 5.26× | 1486.70 |
| final-fresh | 1.0 | 37/37 | 98.252 | 5.50× | 1480.17 |
| repeat-dev | 1.0 | 37/37 | 101.866 | 5.30× | 1486.43 |
| repeat-fresh | 1.0 | 37/37 | 54.588 | 9.89× | 1479.95 |
| r0_winner | 0.0 | 11/33 | 540.054 | — | 1486.42 |
| strong_competent_baseline | 0.0 | 13/37 | 106.193 | — | 1493.72 |
| decoupled_or_static | 0.0 | 12/37 | 66.418 | — | 1491.02 |
| standalone_bypass | 0.0 | 5/8 | 0.066 | — | 120.38 |
| nop | 0.0 | 5/8 | 0.105 | — | 120.76 |
| replay | 0.0 | 12/37 | 335.632 | — | 1486.23 |

### Headroom on every loss and memory charge

Headroom is 100 × (1 − value / ceiling). All comparisons use unrounded values. Time is assessed separately against the required fourfold factor.

| Check | Cap | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
| motion_bulk | 6.95 | 5.51853 | 20.60% | 5.49645 | 20.91% |
| motion_small | 10.40 | 8.42079 | 19.03% | 7.97866 | 23.28% |
| motion_tails | 7.22 | 5.70998 | 20.91% | 5.69822 | 21.08% |
| motion_repeat | 6.95 | 5.55490 | 20.07% | 5.34121 | 23.15% |
| motion_balance | 7.15 | 5.78415 | 19.10% | 5.61410 | 21.48% |
| response_bulk | 6.95 | 5.55352 | 20.09% | 5.46313 | 21.39% |
| response_small | 14.55 | 11.37165 | 21.84% | 11.20144 | 23.01% |
| response_tails | 8.55 | 6.68501 | 21.81% | 6.71896 | 21.42% |
| response_repeat | 8.25 | 6.63648 | 19.56% | 6.45993 | 21.70% |
| response_balance | 8.30 | 6.96046 | 16.14% | 6.56393 | 20.92% |
| clearance_bulk | 7.80 | 6.19229 | 20.61% | 6.23238 | 20.10% |
| clearance_small | 12.35 | 9.77641 | 20.84% | 9.66127 | 21.77% |
| clearance_tails | 8.30 | 6.61286 | 20.33% | 6.57918 | 20.73% |
| clearance_repeat | 7.78 | 6.10432 | 21.54% | 6.32191 | 18.74% |
| clearance_balance | 7.80 | 6.19320 | 20.60% | 6.33039 | 18.84% |
| compound_bulk | 8.80 | 7.02676 | 20.15% | 7.13132 | 18.96% |
| compound_small | 16.50 | 13.37528 | 18.94% | 13.32266 | 19.26% |
| compound_tails | 10.35 | 8.48947 | 17.98% | 8.46260 | 18.24% |
| compound_repeat | 10.15 | 8.14237 | 19.78% | 8.12849 | 19.92% |
| compound_balance | 9.95 | 8.07097 | 18.88% | 8.25984 | 16.99% |
| pooled_bulk | 7.50 | 6.07278 | 19.03% | 6.08082 | 18.92% |
| pooled_small | 13.25 | 10.73603 | 18.97% | 10.54101 | 20.45% |
| pooled_tails | 8.48 | 6.87433 | 18.93% | 6.86474 | 19.05% |
| pooled_repeat | 8.22 | 6.60952 | 19.59% | 6.56288 | 20.16% |
| pooled_balance | 8.20 | 6.75219 | 17.66% | 6.69206 | 18.39% |
| memory_budget | 1856.00 | 1486.69531 | 19.90% | 1480.17188 | 20.25% |

### Controls

All five controls live in a-controls. The replay uses the archived shell payload. Its two module hashes match the preserved sources. The strong heuristic shares the full two-group registration, initial gain and bad-block correction and encoder with the oracle. It alternates five robust median gain and variance-weighted organ updates. The static control is the previous author oracle with a fixed unit flat field. The supervised standalone CLI fits and predicts on a separate fixture but supplies neither required module. The nop leaves the original stubs untouched. The latter two fail the interface.

| Control | Site | Bulk | Small | Tails | Repeat | Balance | Failed axes |
|---|---|---:|---:|---:|---:|---:|---:|
| replay | motion | 31.316 | 39.404 | 40.902 | 14.912 | 40.783 | 5 |
| replay | response | 31.199 | 38.287 | 42.366 | 13.535 | 42.105 | 5 |
| replay | clearance | 32.565 | 37.633 | 44.047 | 9.382 | 41.764 | 5 |
| replay | compound | 31.598 | 39.457 | 43.673 | 11.449 | 45.654 | 5 |
| replay | pooled | 31.670 | 38.695 | 42.747 | 12.319 | 42.577 | 5 |
| strong_competent_baseline | motion | 6.834 | 11.277 | 7.734 | 8.190 | 7.882 | 4 |
| strong_competent_baseline | response | 7.036 | 15.558 | 9.525 | 9.433 | 9.614 | 5 |
| strong_competent_baseline | clearance | 8.518 | 14.720 | 10.440 | 9.567 | 9.645 | 5 |
| strong_competent_baseline | compound | 9.090 | 18.268 | 12.156 | 11.487 | 11.644 | 5 |
| strong_competent_baseline | pooled | 7.869 | 14.956 | 9.964 | 9.669 | 9.696 | 5 |
| decoupled_or_static | motion | 26.990 | 37.948 | 37.614 | 16.893 | 35.221 | 5 |
| decoupled_or_static | response | 27.453 | 38.281 | 38.720 | 16.377 | 39.534 | 5 |
| decoupled_or_static | clearance | 26.840 | 35.986 | 37.259 | 15.811 | 35.546 | 5 |
| decoupled_or_static | compound | 29.080 | 37.408 | 40.526 | 15.043 | 41.013 | 5 |
| decoupled_or_static | pooled | 27.591 | 37.406 | 38.530 | 16.031 | 37.829 | 5 |

The first r0_winner Docker run recorded 0.0. It completed Motion, Response and Clearance, exceeding all 15 quality limits there before reaching 540 s in Compound cohort index 5. It has no pooled score. A separate diagnostic replayed all ten Compound cohorts from the same suite through the exact preserved modules, extraction script and fixed trainer. All five errors exceeded their caps. The replay row above is a complete second r0_winner run against the unchanged verifier. It passed every interface and resource check, failed all 25 quality checks and reproduced both the three original site scores and the supplemental Compound measurements exactly. See r1/replay/results.json and r1/compound/diagnostic.json.

### Independent checks and training ablation

The private physics check verifies nested quadrature against compartment formulas, detector blur, zero padding, block geometry, randomization maps, nominal ranges, and synthetic score identities. See r1/final-physics/run.log. The ablation in r1/ablation/run.log measures the initial supervised head versus the full paired refinement on identical representations and cohorts, outside grading. The columns follow the same five-loss order as above.

| Site | Supervised only | Full weak and strong training |
|---|---|---|
| motion | 8.984, 10.616, 8.284, 5.664, 20.867 | 5.519, 8.421, 5.710, 5.555, 5.784 |
| response | 30.519, 15.432, 20.350, 6.543, 43.158 | 5.554, 11.372, 6.685, 6.636, 6.960 |
| clearance | 12.367, 15.574, 12.159, 5.496, 27.971 | 6.192, 9.776, 6.613, 6.104, 6.193 |
| compound | 19.335, 14.776, 14.922, 8.056, 40.012 | 7.027, 13.375, 8.489, 8.142, 8.071 |

### Reproduction

Build the exact tag from the task environment. From this authoring directory run ./run oracle final-dev and ./run oracle final-fresh $(cat r1/fresh-seed), then use the same commands with repeat-dev and repeat-fresh as run labels. Run ./run followed by each control name, ./run physics final-physics, ./run compound, ./run ablation and ./run r0_winner replay. Run python3 r1/check-results.py and python3 audit_handoff.py. Delete the task image tag after verification. The checks establish performance for these suites on this ARM64 environment. Other hosts, random draws and independent implementations can differ.
