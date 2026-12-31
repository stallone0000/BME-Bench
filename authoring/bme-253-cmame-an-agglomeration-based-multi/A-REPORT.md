# Role A • cardiac pacing inverse problem

The repository at the pinned commit contains a real discontinuous cardiac solver. The base lacks its full distributed finite-element dependencies. The reduced backend keeps the compiled spatial tree visitor and the 2D nodal ionic update. The serial adaptation is described in PROVENANCE.md. This is an extension of the isolated-sheet test, with simulated optical measurements and hidden focal impulses. It does not reproduce the cluster scaling experiments.

## Execution evidence

* The original C++ visitor extracts groups from packed cell boxes. The entrant restores transfer blocks in this header. The verifier independently labels cells with the fixed build, checks reproduction of all four bilinear modes and uses the submitted blocks directly in every projected coarse system. The standalone control has the complete working Python reference estimator and leaves the header untouched.
* The scaled Q1 model has 1,024 fine and 64 coarse unknowns per sheet. Consistent mass, symmetric face terms, directional conductivity, nodal recovery and interpolated cubic current determine the seven updates. The clean path uses sparse LU. The estimated path uses a two-level V-cycle with three pre/post diagonal polynomial stages, Cholesky on the inherited operator and PCG on the batch. All 12 × 128 preparations undergo replay.
* audit.py checks the stiffness quadratic form against separately integrated cell and face terms for discontinuous random fields, the no-flux constant mode, mass row sums, symmetry and Cholesky, group sizes, camera normalization and the two native reaction identities. Both n=8 and n=16 passed. smoke.log also records the solved interface test.
* The optical inverse solver profiles frame-specific planes, performs constrained robust sparse deconvolution, initializes contact centers and fits full elliptical profiles with damped, reweighted nonlinear corrections. Its data model ignores the asymmetric shoulder. It has no fixture seeds or regime tables. The losses constrain peak recovery, spill, edge amplitude, delayed propagation and regional dose balance simultaneously.
* Hidden regimes vary directional stiffness, step size, preactivation, contact density, skew, eccentricity, optical blur, read noise, impulse noise, tilt and dropout including persistent occlusion. All inputs are generated offline. Trials within each regime have independent continuous contact locations and fresh noise. The fresh check resamples the same regime families with a different seed. It tests generalization within these families.

## Reproduction and resource audit

Harbor 0.28.0 loaded the task via Task with its default verification checks. Docker build and manual end-to-end checks used the authorized CPU base and exact development tag. run.sh mounts each solution or control and the verifier into a fresh offline container with two CPUs, the requested thread variables and a 3 GiB cgroup limit. Internal dense BLAS is limited to one thread in the reference and grader to avoid spin waits. No GPU was requested. Build the environment with the tag in run.sh and run that script with arguments dev1 dev2 freshA freshB followed by the five control names below. Only the master seed differs in stress/bench.py. Raw per-regime values are in the matching logs.

| Run | Seed | Reward | Verify s | 600 s / time | Cgroup peak MiB | Max PCG iterations |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 571291 | 1 | 48.96 | 12.3 | 634.0 | 5 |
| dev2 | 571291 | 1 | 56.02 | 10.7 | 634.0 | 5 |
| freshA | 658013994 | 1 | 29.98 | 20.0 | 634.3 | 5 |
| freshB | 658013994 | 1 | 46.19 | 13.0 | 634.3 | 5 |

All logged regime values agree between repeats to all nine reported decimals. All four runs passed exact shape and dtype checks, finite and bounded impulses, transfer reproduction, solver convergence and finite bounded voltage at every replay step. These are hard gates with no partial credit.

## Accuracy

Headroom is 100 × (limit − measured) / limit. Each worst value is the maximum over regime means on its own axis. Displays use the nine-decimal regime logs. The grader compares unrounded values.

| Lock | Axis | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Core | 0.0264 | 0.02147198 | 18.67% | 0.02179133 | 17.46% |
| Pooled | Spill | 0.00336 | 0.00272469 | 18.91% | 0.00272092 | 19.02% |
| Pooled | Edge | 0.01286 | 0.01043713 | 18.84% | 0.01050251 | 18.33% |
| Pooled | Late | 0.00249 | 0.00201816 | 18.95% | 0.00204016 | 18.07% |
| Pooled | Charge | 0.0355 | 0.02884399 | 18.75% | 0.02873475 | 19.06% |
| Worst | Core | 0.0309 | 0.02443451 | 20.92% | 0.02502047 | 19.03% |
| Worst | Spill | 0.004 | 0.00321719 | 19.57% | 0.00320118 | 19.97% |
| Worst | Edge | 0.01565 | 0.01258525 | 19.58% | 0.01242761 | 20.59% |
| Worst | Late | 0.00362 | 0.00295632 | 18.33% | 0.00288311 | 20.36% |
| Worst | Charge | 0.0438 | 0.03698689 | 15.56% | 0.03424580 | 21.81% |

## Mechanical controls

| Control | Reward | Core | Spill | Edge | Late | Charge | Regimes over ≥2 ceilings |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | blocked | blocked | blocked | blocked | blocked | n/a |
| standalone_bypass | 0.0 | blocked | blocked | blocked | blocked | blocked | n/a |
| decoupled_or_static | 0.0 | 0.10352656 | 0.06018348 | 0.05292407 | 0.09687933 | 1.05788991 | 12 |
| robust_sparse | 0.0 | 0.05549395 | 0.00699191 | 0.02546220 | 0.00745106 | 0.08010812 | 12 |
| strong_competent_baseline | 0.0 | 0.04333411 | 0.00669100 | 0.02216892 | 0.00382458 | 0.06127327 | 11 |

Columns show pooled errors. The starter and standalone estimator fail transfer reproduction before any scoring. Static uses normalized masked spatial smoothing and first-frame subtraction. Robust sparse uses all three frames, the sheet operator, sparse LU, nonlinear forward correction, a jointly fitted affine optical baseline, Huber clipping, positivity, sparsity and curvature penalties. The strongest control adds contact detection and robust damped simultaneous fits of center, amplitude and individual circular radius with repeated nonlinear physical correction. Direction-dependent contact shapes are a meaningful distinction even after accounting for anisotropic tissue and optical blur.

| Regime index | Strong control failed ceilings |
|---|---|
| 0 | Spill, Charge |
| 1 | Core, Spill, Edge, Charge |
| 2 | none |
| 3 | Core, Spill, Edge, Late, Charge |
| 4 | Core, Spill, Edge, Late, Charge |
| 5 | Core, Spill, Edge, Charge |
| 6 | Core, Spill, Edge, Late, Charge |
| 7 | Core, Spill, Edge, Late, Charge |
| 8 | Core, Spill, Edge, Charge |
| 9 | Core, Spill, Edge, Late, Charge |
| 10 | Core, Spill, Edge, Late, Charge |
| 11 | Core, Spill, Edge, Late, Charge |

The controls establish numerical discrimination. A blind frontier-agent trial has not been run.
