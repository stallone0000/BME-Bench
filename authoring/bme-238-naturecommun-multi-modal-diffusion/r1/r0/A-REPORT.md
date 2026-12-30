# Round 0 engineering report

## Scope and grounding

This CPU benchmark compresses an actual paired RNA and chromatin attention operator. Each profile has 24 latent features on each side and 5 noise levels. A 192-pair cache replaces 576 possible directed counterparts in each direction, with one common support, two sets of normalized positive weights, and a minimum of four incident pairs. All five levels must share that support and calibration. A pair spent on a rare peak cannot be spent elsewhere. Matching a mean can destroy the derivative or distort the decoded probability profile.

The private PROVENANCE.md gives line and section references. The mandatory execution path is GaussianDiffusion.q_sample → normalized paired inputs → Profile.plan → Cell.sparse → independent CrossAttentionBlock_cell._forward and masked replay → autograd and Decoder.decode. A hash check protects the frozen operators and requires both extension files to change. Isolated worker processes run the extensions on the same projection tensors as the verifier. The scoring process retains separate tensors and heads, accepts fixed-length binary arrays, verifies all four sparse outputs, and derives scores from its own replay. This protects numerical checks from ordinary implementation errors. As in other in-container tasks, it assumes a cooperative solver respecting the verification boundary.

The source release supports single-cell training and full reverse sampling. This task targets its inference kernel with controlled projections, upstream corruption, assay likelihoods and real derivatives. It does not train an atlas, infer a clinical effect, reproduce published cohort scores, or benchmark GPU throughput. No GPU slot, service, private sample or external checkpoint is needed.

## Phantoms and design checks

Each of twelve regimes contains 48 independent paired profiles from shared lineage and maturation factors, assay-specific loadings, gamma-Poisson counts, binary accessibility and tied diagnostic projections. The schedule couples noise levels through one Gaussian draw per modality. The dimensions, clocks, weights and seed boundaries are explicit in tests/cases.py. Regime order in each raw log follows this table.

| ID | Mean depth parameter | Dispersion | Baseline opening | Program scale | Mixture | Signed gains | Noise indices |
|---|---:|---:|---:|---:|---:|---|---|
| 1 | 1100 | 5 | 0.13 | 1 | 0.3 | 0.28 0.29 | 850, 430, 260, 130, 10 |
| 2 | 140 | 2 | 0.06 | 0.9 | 0.1 | 0.33 -0.23 | 960, 550, 350, 210, 70 |
| 3 | 5000 | 9 | 0.23 | 1.4 | 0.2 | -0.25 0.37 | 700, 360, 220, 90, 0 |
| 4 | 2300 | 3 | 0.035 | 1.2 | 0.4 | 0.39 0.24 | 930, 480, 310, 135, 15 |
| 5 | 800 | 1 | 0.31 | 1.8 | 0.15 | -0.38 -0.37 | 999, 530, 380, 255, 135 |
| 6 | 330 | 8 | 0.19 | 0.6 | 0.5 | 0.21 0.32 | 655, 310, 215, 145, 30 |
| 7 | 3400 | 1 | 0.075 | 2 | 0.08 | 0.34 -0.36 | 900, 490, 300, 125, 20 |
| 8 | 680 | 4 | 0.28 | 1.5 | 0.23 | -0.29 0.26 | 800, 375, 205, 95, 5 |
| 9 | 1600 | 12 | 0.045 | 0.75 | 0.18 | 0.26 -0.39 | 925, 415, 320, 160, 25 |
| 10 | 290 | 1 | 0.1 | 1.65 | 0.34 | -0.32 -0.31 | 750, 500, 280, 175, 65 |
| 11 | 4200 | 7 | 0.15 | 1.7 | 0.05 | 0.38 0.35 | 970, 445, 265, 145, 45 |
| 12 | 950 | 6 | 0.21 | 0.85 | 0.42 | -0.24 0.22 | 865, 390, 280, 190, 60 |

In the first pilot, an unweighted cache let multistart local search approach annealing within roughly 4% on pooled scores. The final task requires direction-specific calibration on a shared graph. The reference converts projected messages and their self derivatives to first and centered second moments. Clearing the normalizer gives coupled nonnegative least-squares residuals. At each deletion it measures the loss of refitting without the candidate, updates both affected endpoints, and retains minimum incidence. A final normalized fit and sparse grouped evaluation implement the service. This trades moment precision against support available to the other direction. No cohort identifiers or tuning to individual examples enter the solution.

The 24-cell pilot had unstable worst-regime margins. Doubling cohort size and checking calibration runs with seeds 43172 and 912401 preceded the independent check. All comparisons use raw scores. Headroom is 100 × (ceiling − error) / ceiling. Worst is the maximum cohort mean per axis, so a single cohort over any ceiling fails.

| Lock | Axis | Ceiling | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | RNA response | 0.004080 | 0.003242381 | 20.53% | 0.003289809 | 19.37% |
| Pooled | ATAC response | 0.004120 | 0.003300475 | 19.89% | 0.003287343 | 20.21% |
| Pooled | RNA sensitivity | 0.008650 | 0.006884233 | 20.41% | 0.006940200 | 19.77% |
| Pooled | ATAC sensitivity | 0.008600 | 0.006838321 | 20.48% | 0.006813550 | 20.77% |
| Pooled | Assay | 0.000860 | 0.000686794 | 20.14% | 0.000693674 | 19.34% |
| Worst | RNA response | 0.005450 | 0.004379426 | 19.64% | 0.004297524 | 21.15% |
| Worst | ATAC response | 0.005750 | 0.004649839 | 19.13% | 0.004650077 | 19.13% |
| Worst | RNA sensitivity | 0.012300 | 0.010184859 | 17.20% | 0.009540926 | 22.43% |
| Worst | ATAC sensitivity | 0.011950 | 0.009698673 | 18.84% | 0.009527617 | 20.27% |
| Worst | Assay | 0.001130 | 0.000923626 | 18.26% | 0.000904091 | 19.99% |

Exact gates have no percentage slack. All 576 calls per suite must return valid CPU float64 arrays, exactly 192 shared pairs per cell, degree ≥4 on both sides, weights ≥1e−7 on support, normalization within 1e−9, four residual and derivative arrays within 1e−8, and admissible decoded profiles including library conservation within 1e−7. Every gate passed on both repeats of both suites.

## Docker measurements

Private run and trials scripts record the image tag, 2 CPUs, thread limits, 3 GiB hard memory cap with no additional swap, no network and automatic container removal. The timing below is for test.sh, including worker startup, generation and verification. Peak is the full cgroup high-water mark including setup and smoke. Raw evidence is in results/. The independent copy changes only the generation seed.

| Run | Seed | Reward | Seconds | Peak MiB | 600 s / time |
|---|---:|---:|---:|---:|---:|
| oracle1 | 43172 | 1.0 | 61.404 | 933.6 | 9.8× |
| oracle2 | 43172 | 1.0 | 65.581 | 933.5 | 9.1× |
| fresh1 | 20261230 | 1.0 | 56.104 | 933.4 | 10.7× |
| fresh2 | 20261230 | 1.0 | 58.723 | 932.8 | 10.2× |

Both reruns agree across all printed cohort entries and summaries to nine decimal places. The two-worker split is fixed by index. No wall-clock score or stochastic convergence criterion is used.

## Wrong controls

Entries after reward give pooled errors in contract order, followed by the number of cohorts exceeding each worst ceiling. Controls live under a-controls/.

| Submission | Reward | RNA | ATAC | dRNA | dATAC | Assay | Failed cohorts by axis |
|---|---:|---:|---:|---:|---:|---:|---|
| nop | 0.0 | — | — | — | — | — | Unchanged modules |
| standalone_bypass | 0.0 | — | — | — | — | — | Separate working API ignored |
| decoupled_or_static | 0.0 | 0.567275986 | 0.551817599 | 0.660823313 | 0.668376792 | 0.119485291 | 12 12 12 12 12 |
| strong_competent_baseline | 0.0 | 0.026528468 | 0.026914754 | 0.066080870 | 0.066317075 | 0.005747225 | 12 12 12 12 12 |
| joint_refit | 0.0 | 0.010575795 | 0.010578377 | 0.025157955 | 0.025060545 | 0.002266184 | 12 12 12 12 12 |

* The static control constructs eight disjoint maximum-weight matchings using both attention directions averaged over time. It runs the exact sparse evaluator.
* The strong baseline uses 160,000 seeded annealing proposals per cell, including paired exchanges, endpoint moves and relocations. It tracks both tilted moments in both directions, then fits nonnegative weights with a constrained nonlinear least-squares refinement and analytic Jacobian.
* The joint refit control solves ridge-regularized nonnegative regressions after each support change, ranks edges by combined weighted column contribution and refines the exact nonlinear objective on the final graph. It tests a coupled solver that recalibrates throughout pruning.

The calibration and controls establish discrimination against these implementations. There was no frontier agent trial. The private verifier includes the intact MIT notice. The public file manifest and anonymity review are in PUBLIC-HANDOFF.md.

## Reproduction

Harbor 0.28.0 parsed the task with the requested 2 CPUs, 4096 MB, 8192 MB storage, zero GPUs, 3600 s agent budget and 600 s verifier budget. Tests were run directly in the development image. From the private authoring directory, use `./run build` and `./trials oracle1 oracle2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline joint_refit`. The fresh tests are a temporary private copy with one seed substitution. Each invocation runs in a clean container. Remove only the tagged development image after testing.
