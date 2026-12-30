# Role A verification report

## Design and execution

The paper's motivating question is whether a representation preserves functional connectivity within and across systems as well as temporal changes. The task inverts a compact frozen version of the encoder. A reconstruction must explain activations of long overlapping windows and recover fast changes between shorter windows. This is an engineering extension of the paper. The benchmark makes no claim about downstream diagnostic accuracy.

The full article and repository mapping are in PROVENANCE.md. The private links point directly to the prefetched artifacts. The upstream files were read only. The supplied ARM64 base includes CPU PyTorch, SciPy, NumPy and einops. Reference kernels and a vectorized one-state specialization remove the need for CUDA extensions. The task uses the CPU exception in the seed instructions and has no GPU reservation.

Each of 12 deterministic runs contains 16 calibrated components in four systems. The BOLD sources combine a slow process, a coherent oscillation, short-scale fluctuations and independent residuals. Residual sample gaps enter the temporal covariance. Common system signals, varying signed cross-system coupling and component amplitudes produce dynamic sample correlations. Long windows undergo spatial leakage and background plus time-varying rank-one residual motion contamination. The acquisition stores two noisy incomplete activation arrays, exact packet means and population deviations, and noisy decimated pilots. Settings vary jointly across the runs. The table uses one-based IDs in grader order. Period and coherence are in nominal TRs.

| ID | Packets × samples | Long width | Period | Coherence | Leakage | Background strength | Acquisition variation |
|---|---|---|---|---|---|---|---|
| 1 | 24 × 6 | 5 | 11.0 | 13 | 0.23 | 0.17 | gradual drift |
| 2 | 28 × 6 | 4 | 9.0 | 18 | 0.3 | 0.18 | alternating motion |
| 3 | 27 × 5 | 6 | 10.0 | 11 | 0.21 | 0.27 | structured band loss |
| 4 | 25 × 6 | 5 | 8.0 | 23 | 0.26 | 0.15 | central frame loss burst |
| 5 | 30 × 5 | 5 | 7.0 | 14 | 0.22 | 0.21 | rapid coupling reversal |
| 6 | 26 × 6 | 4 | 10.0 | 22 | 0.31 | 0.23 | structured band loss |
| 7 | 25 × 5 | 6 | 9.0 | 16 | 0.34 | 0.12 | alternating motion |
| 8 | 28 × 6 | 5 | 8.5 | 12 | 0.19 | 0.31 | rapid coupling reversal |
| 9 | 24 × 5 | 4 | 7.5 | 22 | 0.25 | 0.16 | gradual drift |
| 10 | 29 × 6 | 6 | 9.5 | 17 | 0.26 | 0.25 | central frame loss burst |
| 11 | 26 × 6 | 5 | 7.5 | 15 | 0.28 | 0.24 | structured band loss |
| 12 | 30 × 5 | 4 | 8.0 | 11 | 0.29 | 0.19 | rapid coupling reversal |

## Upstream execution and audit

The two archive scales and the missing-activation score both call the same authenticated Encoder. Its two strided projections use PatchEmbedSpatioTemporal. Each stage uses the original positional channel pairs, the grouped row partition, its reversal and the component shift. It applies gated state transitions to forward and reversed groups and temporal sequences, with an additional row-reset branch. The temporal inverse sign is corrected. Changing the frozen source fails verification. In a private Docker check, check_operators.py loaded the original selective_scan_ref from the read-only upstream mount and compared 10 × 64 × 4 values. The maximum absolute difference was 1.342e-7 against the upstream float32 path. Both positional round trips stayed within 8.89e-16, the grouping round trip was exact, and the two-stage directional gradient differed from a central difference by 1.19e-11. See runs/operators.log.

The oracle fills both existing modules. It conditions a temporal prior on packet means and pilot samples. A relaxed fit in the remaining covariance subspace estimates centered BOLD contrasts and residual motion powers jointly through the instrument. A continuation fit restores exact packet moments and temporal precision. Within-packet Gram factors enforce sample rank. The archive fit competes with stabilization of fast changes because many different packet trajectories yield nearly the same long windows. System pooling tests coherent error, the missing-code score tests generalization beyond the observed entries and the power score prevents fitting motion as neural correlation.

A separate scoring process regenerates truth from raw BOLD via direct Pearson correlations and verifies the two window outputs by within-packet scatter plus between-packet scatter. It requires feasible rank, unit diagonals, symmetry, PSD, finite bounded outputs and agreement to 1e-7. The worker only receives records as input. No clinical material or learned checkpoint is required. The verifier is an offline test harness in the shared container and assumes compliance with the prohibition on accessing grader files.

## Quality gates

Each score is an RMS error. Margin is 100 × (limit − score) / limit. The final column also gives the two margins relative to the achieved errors for comparison. No rounded values are used for grading.

| Axis | Pooled | Limit | Margin | Maximum | Limit | Margin | Relative to result, pooled / maximum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short | 0.029413448 | 0.0356 | 17.38% | 0.039371720 | 0.0476 | 17.29% | 21.03% / 20.90% |
| Archive | 0.010267654 | 0.0124 | 17.20% | 0.013405000 | 0.0162 | 17.25% | 20.77% / 20.85% |
| Change | 0.033392681 | 0.0404 | 17.34% | 0.044831680 | 0.0542 | 17.28% | 20.98% / 20.90% |
| System | 0.012375377 | 0.015 | 17.50% | 0.017095753 | 0.0207 | 17.41% | 21.21% / 21.08% |
| Missing | 0.007961865 | 0.00963 | 17.32% | 0.010865727 | 0.01315 | 17.37% | 20.95% / 21.02% |
| Motion | 0.016602220 | 0.0201 | 17.40% | 0.022524131 | 0.02725 | 17.34% | 21.07% / 20.98% |

Both oracle runs passed the frozen instrument and interface checks, all 12 physical feasibility checks, all 72 per-regime ceilings and all six pooled ceilings. These are hard binary gates. The unrounded JSON score lines matched byte for byte.

## Final Docker controls

The image was built with `docker build -t bmebench-a-bme-129-recomb-hierarchical-spatio-tempora:dev environment` from the task directory. The private check.sh uses a new container with --rm, --network none, --memory=3g and --cpus=2 per run. Tests and the selected solution are mounted read-only. Verification time includes interpreter startup and both processes. Peak is cgroup memory. The smoke test also passed. The gate used direct Docker runs, with no Harbor agent trial.

| Implementation | Reward | Pooled violations | Regimes failing any | Regimes failing ≥2 | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | entry failed | — | — | 3.583 | 675.45 |
| standalone_bypass | 0.0 | entry failed | — | — | 4.019 | 676.30 |
| decoupled_or_static | 0.0 | 6 | 12 | 12 | 3.505 | 681.76 |
| direct_map | 0.0 | 6 | 12 | 12 | 17.874 | 716.78 |
| strong_competent_baseline | 0.0 | 5 | 7 | 5 | 35.122 | 715.84 |
| oracle1 | 1.0 | 0 | 0 | 0 | 38.893 | 718.02 |
| oracle2 | 1.0 | 0 | 0 | 0 | 39.477 | 722.25 |

The 600 s timeout is 15.20× the slower clean verification. Both clean runs are below 120 s and 3 GiB. VRAM use is zero. See build.log and runs/*.log for detailed evidence.

* nop leaves the entry points untouched. standalone_bypass runs an independent cubic-spline example and produces all four array shapes outside the modules. Both fail at the unimplemented integrated entry.
* decoupled_or_static uses covariance interpolation of packet means, normalized packet Gram matrices and nominal power.
* direct_map uses an exact temporal precision penalty, pilot likelihood, nonlinear archive fit and packet-rank constraints at fixed nominal motion power. It isolates the cost of omitting the time-varying nuisance estimate.
* strong_competent_baseline conditions the full kernel on both means and pilots, then uses a joint 360-iteration L-BFGS-B fit of normalized BOLD factors and bounded motion parameters. It differentiates through both scales and scanner, accounts for erasures and observation noise and uses calibrated first- and second-difference regularization. The same verified window contract applies. The strong control failed 5 regimes on at least two axes each.

| Strong control | Short | Archive | Change | System | Missing | Motion | Failed limits |
|---|---:|---:|---:|---:|---:|---:|---|
| Pooled | 0.04616130 | 0.01457090 | 0.05651024 | 0.01982207 | 0.01049420 | 0.01960320 | Short, Archive, Change, System, Missing |
| 1 | 0.03923096 | 0.01099511 | 0.04740127 | 0.01753190 | 0.00891080 | 0.02302521 | none |
| 2 | 0.03533853 | 0.01531467 | 0.04380424 | 0.01495498 | 0.00867820 | 0.01030052 | none |
| 3 | 0.06312191 | 0.01654472 | 0.07081762 | 0.02826413 | 0.01135849 | 0.02182149 | Short, Archive, Change, System |
| 4 | 0.04354718 | 0.01275021 | 0.05585671 | 0.01753029 | 0.00974266 | 0.02379491 | Change |
| 5 | 0.05047276 | 0.01527104 | 0.06267116 | 0.02012573 | 0.01081877 | 0.01428940 | Short, Change |
| 6 | 0.03668117 | 0.01393948 | 0.04737085 | 0.01690139 | 0.01170109 | 0.02426354 | none |
| 7 | 0.05095636 | 0.01262299 | 0.06092326 | 0.02547777 | 0.00855064 | 0.00996908 | Short, Change, System |
| 8 | 0.05251043 | 0.01503212 | 0.06538206 | 0.01931690 | 0.01041485 | 0.01582866 | Short, Change |
| 9 | 0.03344337 | 0.01395021 | 0.04215993 | 0.01365082 | 0.00955976 | 0.01100392 | none |
| 10 | 0.04570912 | 0.01320216 | 0.05368766 | 0.01894825 | 0.00979878 | 0.02766180 | Motion |
| 11 | 0.05677667 | 0.01809895 | 0.07274141 | 0.02505889 | 0.01366185 | 0.02425337 | Short, Archive, Change, System, Missing |
| 12 | 0.03497850 | 0.01570706 | 0.04371301 | 0.01383808 | 0.01154539 | 0.01776144 | none |
