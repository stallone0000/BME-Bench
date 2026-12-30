# Role B independent verification

**Needs Role A repair.** The competent solver clears all 12 regimes and the pooled ceilings. Only three of four negative controls fail. This finding applies to the independent workload. It does not establish that every possible contract-compliant workload is easy.

## Public boundary and design

All twelve handoff hashes matched. The public text and numeric OBJ showed no prohibited identifiers. The authorized arm64 physics image defaults to root. Both mesh levels have exactly two incident faces per edge with opposing traversal. The fixed CPU pipeline constructs the labeled heart by subdivision and smoothing, runs both hooks and lifts coarse displacements through the original mesh edges. No solution source or prior verifier was consulted in designing this suite. The original tests were moved intact to `pre-B-tests/`. The independent files are pinned in `b-controls/frozen.sha256`.

Each sequence has equal weight. Seeds are 49587 + 137 times the zero-based regime index. The generator varies ED axis scales, in-plane rotation, shortening, torsion, regional delay and focal loss of contraction. It samples noisy complex anisotropic grid cells by trilinear interpolation and independently perturbs dense normal constraints by slice motion, missing coverage and outliers. The regimes emphasize basal drift, short encoding periods, reverse twist, apical dropout, low magnitude, dyssynchrony, slice motion, focal dysfunction, coverage gaps, partial volume, long-axis motion and combined artifacts. Reference motions satisfied both mesh bounds across all frames.

The verifier stages only the six contract files, checks four immutable hashes and two changed hooks, and runs the original driver in a fresh unprivileged Python process. Ground truth stays in the grader. The driver validates shapes, types and finiteness. The parent scores both face bounds and displacement at both resolutions, all six metrics and their arithmetic means. Invalid candidate execution fails closed. No malformed acquisition is required by the contract. Sampled combined RSS covers grader and worker, may double-count shared pages and can miss brief spikes or descendants. Process separation and hashes do not prove absence of every forbidden side channel.

## Controls

Run `b-controls/run.sh NAME` in the private authoring directory. Counts include one pooled check. A submission rejected before inference fails all checks.

| Control | Pass | Fail | Reward | Observation |
|---|---:|---:|---:|---|
| nop | 0 | 13 | 0.0 | Unchanged hooks |
| standalone-bypass | 0 | 13 | 0.0 | Replaced driver rejected |
| naive | 11 | 2 | 0.0 | Robust coarse fit, zero correction. Basal drift and pooled checks failed |
| strong-competent-baseline | 13 | 0 | 1.0 | Robust quadratic fit with temporal prediction, residual rewrapping, third-difference smoothing and joint regularized normal and slab regression |

The full baseline uses no phantom constants. Bulk motion and torsion are largely quadratic in space. The localized terms contribute too little error to force richer spatial estimation. Revisit the complexity of regional motion and calibrate the public ceilings against this solver on new independent workloads before release. No thresholds were adjusted after seeing scores.

## Native Harbor 0.28.0

Both Docker jobs completed with zero exceptions. Evidence is in `synth/b-verify-jobs/bme-114-ieeetmi-morphinet-a-graph-subdivis-{oracle,nop}`.

| Agent | Pass | Fail | Reward | Verify seconds |
|---|---:|---:|---:|---:|
| oracle | 13 | 0 | 1.0 | 11.274793 |
| nop | 0 | 13 | 0.0 | 0.561286 |

The 600 s timeout is 53.22 times oracle verification. Oracle inference took 9.192343 s of 500 s and peaked at 1315880960 sampled bytes of 3 GiB.

## Numerical margins

Headroom is the gap divided by the ceiling. Worst values take the maximum independently for each column. Full precision is retained in the result files.

| Metric | Scope | Oracle | Baseline | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|
| coarse | mean | 0.4426982001 | 0.4428729035 | 1.34 | 66.96% |
| coarse | worst | 0.5832942151 | 0.5821957307 | 2.03 | 71.27% |
| normal | mean | 0.06048239935 | 0.06891576192 | 0.222 | 72.76% |
| normal | worst | 0.1013712714 | 0.09264306739 | 0.304 | 66.65% |
| tail | mean | 0.1843588117 | 0.2384776513 | 0.84 | 78.05% |
| tail | worst | 0.2746584663 | 0.3353748563 | 1.155 | 76.22% |
| strain | mean | 0.002649310703 | 0.007005711125 | 0.0159 | 83.34% |
| strain | worst | 0.00311191288 | 0.007651177093 | 0.019 | 83.62% |
| jerk | mean | 0.08920625959 | 0.08305856592 | 0.43 | 79.25% |
| jerk | worst | 0.1075767731 | 0.09780464084 | 0.47 | 77.11% |
| pump | mean | 0.1102949779 | 0.281307966 | 0.515 | 78.58% |
| pump | worst | 0.1916054144 | 0.443524875 | 0.885 | 78.35% |

Across both resolutions, the worst oracle and baseline geometry values were as follows.

| Bound | Oracle | Baseline | Requirement |
|---|---:|---:|---:|
| Motion | 14.4454009 | 14.2952545 | ≤23.5 |
| Projected orientation | 0.700406267 | 0.572069647 | ≥0.30 |
| Area ratio | 1.00472208 | 1.0085029 | ≤1.35 |
