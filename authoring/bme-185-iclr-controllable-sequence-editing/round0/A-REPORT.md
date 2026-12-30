# Round 0 engineering report

## Scope and fit

This is a retrospective inverse problem on a synthetic metabolic panel. It exercises a trained, frozen transformer on every generated visit, nonlinear feedback from earlier virtual lab edits, mixed aliquot measurements and overlapping analytical errors. There is no training or external data access at test time. Synthetic assay errors and virtual edits are an engineering stress model. They have no validated clinical interpretation. PROVENANCE.md maps the paper to source and records the masked-mean choice.

A single suite has 12 cohorts of 96 independent subjects. Each has six irregular historical draws, 18 future visits, 54 correlated hidden log changes, 96 scalar assays and 90 possible two-state error sources. The hidden regimes cross pulse, ramp, periodic, reverse pulse, intermittent and oscillatory contexts with changes in sample cadence, history missingness, assay pooling, correlated innovation length, state-dependent variance, selective gaps and delayed withholding. The three withdrawal designs suppress selected channels after a cutoff, interrupt all edits temporarily or rotate their scope. Four calibration sources share a draw and a fifth loading links different draws via a lot. The 90 binary states and correlated continuous field make exhaustive joint enumeration impractical.

## Integration and validation

The model extension is the sole entry point. The fixed source outside the extension and numeric checkpoint are SHA-256 checked in the parent. A separate Python process receives the observation arrays. The verifier checks lengths, shapes, finiteness and bounds, observes rate evaluations and independently replays both branches from the original history through the verified model. It checks the observation archive digest before scoring. Solver and verifier have separate implementations of rollout and assay aggregation. The task assumes ordinary benchmark isolation and adherence to the published no-tampering rules. It is not a hostile-code sandbox.

The reference computes local eight-output Jacobians on flattened causal windows, composes derivatives across the six-draw memory and differentiates pooling before the log. Each linearization integrates out the correlated Gaussian edits. A triangular factorization permits bounded-width search over joint calibration hypotheses with likelihood averaging. Four updates, two discrete searches and two final causal simulations are used per patient. This keeps the calibration and response uncertainty coupled. Autograd was checked against independent centered directional differences with maximum absolute error 3.48e-10. Both truth branches in both suites obey the public envelopes, as recorded in validate.log.

## Calibration

The initial weakly coupled calibration design did not discriminate against multistart inference. It was replaced by the overlapping analytical chain. An independent pilot passed but had 12% worst-cohort calibration margin. That ceiling moved from 0.00925 to 0.00965 before drawing the final fresh seed. The other limits stayed fixed. The final stress suite resamples all patient, observation and source randomness using the same 12 regime definitions. It is a seed generalization test, not validation on external clinical populations.

Headroom is 100 times (limit minus measured error) divided by limit. The cohort lock uses the maximum observed over the 12 cohorts separately for each axis. The reported scores are rounded for display. The verifier compares unrounded numbers.

### Dev seed 605973

| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Edit increments | 0.02850959 | 0.0352 | 19.01% | 0.03260368 | 0.0398 | 18.08% |
| Edited labs | 0.01943658 | 0.024 | 19.01% | 0.02202690 | 0.0272 | 19.02% |
| Indirect labs | 0.00174264 | 0.00216 | 19.32% | 0.00207629 | 0.00255 | 18.58% |
| Branch contrast | 0.00923738 | 0.0114 | 18.97% | 0.01046095 | 0.01295 | 19.22% |
| Calibration | 0.00610684 | 0.00755 | 19.11% | 0.00746802 | 0.00965 | 22.61% |

### Stress seed 1126619545330170802

| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Edit increments | 0.02902455 | 0.0352 | 17.54% | 0.03143251 | 0.0398 | 21.02% |
| Edited labs | 0.01972041 | 0.024 | 17.83% | 0.02152868 | 0.0272 | 20.85% |
| Indirect labs | 0.00179258 | 0.00216 | 17.01% | 0.00210255 | 0.00255 | 17.55% |
| Branch contrast | 0.00939189 | 0.0114 | 17.62% | 0.01038927 | 0.01295 | 19.77% |
| Calibration | 0.00635060 | 0.00755 | 15.89% | 0.00762945 | 0.00965 | 20.94% |

## Mechanical controls

The untouched starter and standalone alternative have no integrated methods. The standalone control installs the complete inverse implementation with its own script. The static control uses the full prior and analytical sensitivities with one linearization and Gaussian random effects. The strong control shares the exact neural Jacobian, full covariance, mask, readout and four nonlinear iterations. It uses a Gaussian initialization and 16 seeded restarts of exact conditional sign updates on the reduced joint quadratic. Each restart runs up to 20 sweeps. Distinct converged patterns are likelihood averaged. It recomputes the discrete estimates at every iteration. Both numerical controls pass replay and fail quantitatively.

| Control | Reward | Pooled failures | Cohorts failing ≥2 ceilings | Outcome |
|---|---:|---:|---:|---|
| nop | 0.0 | — | — | integration fail |
| standalone_bypass | 0.0 | — | — | integration fail |
| decoupled_or_static | 0.0 | 5/5 | 12/12 | quantitative fail |
| strong_competent_baseline | 0.0 | 5/5 | 12/12 | quantitative fail |

| Numerical control | Increments | Edited | Indirect | Contrast | Calibration |
|---|---:|---:|---:|---:|---:|
| decoupled_or_static | 0.05518922 | 0.03820687 | 0.00386760 | 0.01795495 | 0.02221016 |
| strong_competent_baseline | 0.04367403 | 0.03000455 | 0.00284921 | 0.01411640 | 0.01585703 |

Raw per-cohort tables are in the corresponding logs. No live frontier-agent trial was conducted. Control failures are evidence of discrimination against these implementations only.

## Runtime and reproducibility

All four oracle runs passed every discrete check, including the entry point, fixed model, decoder participation, bounded edits and states, both trajectory envelopes and the 1e−7 independent replay tolerance. Each suite repeated with identical reported cohort scores.

| Run | Reward | Grading seconds | Cgroup peak bytes |
|---|---:|---:|---:|
| dev 1 | 1.0 | 26.981 | 1018720256 |
| dev 2 | 1.0 | 32.463 | 1025978368 |
| stress 1 | 1.0 | 29.077 | 1024184320 |
| stress 2 | 1.0 | 30.625 | 1024032768 |

Peak memory was 0.956 GiB with zero GPU use. The grader timer starts after imports. The 600 s verifier budget is 18.5 times the slowest measured grading interval. The final runs used the CPU path because it fits the time and memory limits without CUDA. Each clean container used two CPUs, no network, a 3 GiB hard limit and automatic removal.

From the benchmark root build the environment with the authorized dev tag. Run final.sh under this authoring directory for the four oracle checks. The command check.sh CONTROL dev 1 runs a named control. The stress harness changes only the random seed in a temporary verifier copy. audit.py verifies public hashes and scans task contents. The public smoke check passed after oracle installation.
