# Round 0 engineering report

## Fit and design

The Stage 0 gate passed for the reduced CPU formulation. The full-resolution published checkpoint exceeds the GPU allowance. The repository supports a smaller synthetic CPU path. We benchmark inference numerics on an atlas-conditioned distribution using the source operators, with no patient scans or checkpoint. The score measures preservation of a specified stochastic draw, its path and spatial risk. There is no inference about real-world utility or the paper's population-level scores. See PROVENANCE.md for precise source boundaries.

The 12 registered T1 phantoms combine folded cortical and white matter surfaces, a medial cleft, paired ventricular horns, partial volume, focal deficits, age, bias fields, deformation, through-plane blur and variable noise. The 24 × 32 × 32 and 24 × 32 × 40 grids vary the coefficient count between 24,576 and 30,720. The noise draw and phantom phases change with the seed. The hidden service computes subband-dependent local variance from tissue occupancy, interface energy, acquisition blur and noise.

Every probe runs the real six-statistic network on eight noisy bands plus HF energy. Its last layer is calibrated by a deterministic ridge solve on 384 separate synthetic states labelled with the analytic posterior variance of a two-component Gaussian interpolation. The small readout calibrates uncertainty only. Current log variances, age and depth modulate the upstream in-plane and depth attention stages on spatial patches. Attention, current evidence and uncertainty set the mixture odds. The conditional velocity head uses the resulting soft component assignment for each coefficient. The same log variance weights a spatial velocity diagnostic. This couples the solver's trajectory, endpoint and risk integral. The conditional head and atlas are benchmark adaptations. We do not use a random untrained full-size denoiser.

The submitted driver must use the protected transform and synthesis class. The grader checks protected hashes and requires edits to both starter modules. It uses an isolated Python worker and a binary tensor pipe without pickle. Only the parent holds the service and reference in memory. It counts every query, checks shapes, finite values, times, state range and output bounds, and scores returned fields independently. The worker checks each loss field against the prescribed density. Functional isolation assumes compliance with the benchmark rules. A malicious root user remains outside its security scope.

## Numerical evidence

The reference solution integrates in the moving, standardized atlas frame. A logarithmic time coordinate depends on the local variance floor. It reserves 14 intervals before the monitor and 17 after, deriving quadrature weights from moments on up to five nodes. It recomputes earlier interval weights as observations arrive, including the integral at the intermediate time. The risk and final coefficients share all 32 evaluations. This allocation trades late directional accuracy against early trajectory and diagnostic accuracy.

Ground truth uses a separate float64 DOP853 tableau in the original coefficient basis with 8 and 16 steps on a fixed compressed clock, 288 calls. A 540-call refinement gave maximum discrepancies of 5.19e-8, 2.23e-7, 1.75e-7 and 1.53e-5 respectively across the development suite (refine.log, last row per case). The dense reference starts from a clone, so the input draw is preserved. In probe_check.py on case 3 at t=0.97, removing the uncertainty output, spatial projection or depth projection changed velocity RMS by 0.01888, 0.05114 and 0.03373 respectively. The rectangular transform round trip had maximum absolute error 7.77e-16. See operator-check.log.

## Final mechanical checks

run.sh uses the authorized ARM64 base and dev tag, two CPU cores with all four thread environment variables set to two, no network or GPU, automatic container removal and a 3 GiB memory cap. The reference and worker each use one PyTorch thread. The actual task allocation is 4096 MiB, zero GPUs. The image adds no packages. Verification used Docker directly with the same /workspace, /solution, /tests and reward layout. No separate Harbor agent trial was run.

Development used seed 98741. Calibration used disjoint draws. A pilot with seed 185322703 led to tightening the intermediate worst-case ceiling. The final held-out seed was drawn independently and recorded in holdout.seed. Only the seed changes in grade_fresh.py. The same frozen solution and pooled targets were used throughout the holdout checks. The individual intermediate limit was rounded down from 2.19e-5 to 2.18e-5 for final verification. Both pairs of final traces have exactly equal per-volume values and call counts. Records are oracle-dev-1/2 and oracle-independent-3/4.

Final held-out seed 4044512872. Headroom is 100 × (1 − measured / ceiling). For the individual lock the measurement is the largest of the 12 errors.

| Axis | Lock | Limit | Dev | Margin | Held out | Margin |
|---|---|---:|---:|---:|---:|---:|
| Tissue | pooled | 2.39e-06 | 1.9476246e-06 | 18.51% | 1.9896236e-06 | 16.75% |
| Detail | pooled | 6.04e-05 | 4.9311237e-05 | 18.36% | 4.9107538e-05 | 18.70% |
| Intermediate | pooled | 9.1e-06 | 7.4323727e-06 | 18.33% | 7.367593e-06 | 19.04% |
| Risk | pooled | 0.00167 | 0.0013633751 | 18.36% | 0.0013478108 | 19.29% |
| Tissue | worst | 6.78e-06 | 5.5311034e-06 | 18.42% | 5.2534578e-06 | 22.52% |
| Detail | worst | 0.000131 | 0.00010660901 | 18.62% | 0.0001053703 | 19.56% |
| Intermediate | worst | 2.18e-05 | 1.8295694e-05 | 16.07% | 1.6636424e-05 | 23.69% |
| Risk | worst | 0.00194 | 0.0015861733 | 18.24% | 0.0015985839 | 17.60% |

| Run | Reward | Verify seconds | Timeout multiple | Cgroup peak MiB |
|---|---:|---:|---:|---:|
| Dev 1 | 1.0 | 16.58 | 36.2× | 669.0 |
| Dev 2 | 1.0 | 28.06 | 21.4× | 682.4 |
| Held out 1 | 1.0 | 25.14 | 23.9× | 660.7 |
| Held out 2 | 1.0 | 25.63 | 23.4× | 682.6 |

All 48 cases passed the hard conditions, including 32/32 calls per volume, finite signed coefficients, full density checks, valid query domain, displacement at most three standardized units at both times and integrated cost at least −5. Device memory usage was zero. The call allowance is a fixed discrete resource. It has no spare evaluations.

## Negative controls

Every control used the final dev image. Neither numerical control violated the hard bounds. Both were rejected by the accuracy checks. Entries below are pooled errors, with the last column counting cases exceeding at least two individual limits.

| Control | Reward | Tissue | Detail | Intermediate | Risk | Cases |
|---|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | unchanged modules | — | — | — | preflight |
| standalone_bypass | 0.0 | unchanged modules | — | — | — | preflight |
| decoupled_or_static | 0.0 | 0.044312042 | 0.39088477 | 0.14439888 | 0.031458513 | 12/12 |
| strong_competent_baseline | 0.0 | 1.9035286e-05 | 0.00033129088 | 0.00010282908 | 0.0078558845 | 12/12 |

- nop leaves the workspace untouched.
- standalone_bypass installs a working independent solver and inverse transform outside the required modules. Its outputs matched the integrated strong control to 8.89e-16 or better on the rectangular operator check. The unchanged source files still triggered rejection.
- decoupled_or_static follows the nominal Gaussian path with midpoint quadrature of the actual spatial diagnostic at 32 times. It omits context feedback.
- strong_competent_baseline analytically removes Gaussian drift, uses a logarithmic tail mesh, splits exactly at 0.9, and performs eight coupled classical fourth-order steps with risk evaluated at every stage. It spends three steps before and five after the monitor. This is a full-budget solver with no missing outputs. These results establish control discrimination only. An independent frontier agent trial remains a separate evaluation.

| Case | Strong control individual failures |
|---:|---|
| 0 | Tissue, Intermediate, Risk |
| 1 | Tissue, Detail, Intermediate, Risk |
| 2 | Tissue, Intermediate, Risk |
| 3 | Tissue, Detail, Intermediate, Risk |
| 4 | Tissue, Detail, Intermediate, Risk |
| 5 | Tissue, Intermediate, Risk |
| 6 | Tissue, Detail, Intermediate, Risk |
| 7 | Tissue, Intermediate, Risk |
| 8 | Tissue, Detail, Intermediate, Risk |
| 9 | Tissue, Intermediate, Risk |
| 10 | Tissue, Detail, Intermediate, Risk |
| 11 | Tissue, Detail, Intermediate, Risk |

## Contract audit

The contract specifies voxel and coefficient origins, parity and sign, orientation, scaling, absence of padding or cropping, all band indices, time endpoints, the intermediate instant, no causal ordering constraints, the continuous risk measure, masks, reduction order, exact ties, tensor types and tolerances. There is one dummy-field smoke check. PUBLIC-HANDOFF.md covers every public byte. The test distribution carries the original collective MIT notice outside the agent build context.
