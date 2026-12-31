# Single-cell population dynamics

## Scope

Each panel is a separate differentiation experiment represented in five centered principal-component (PC) coordinates. Values are signed, in normalized expression units. A microculture has a measured entry maturity s in [−1,1]. This dimensionless covariate indexes the local dynamics and stays fixed for the two-day observation window. It is distinct from elapsed time. The operator can vary substantially across the maturity range. Expect a dominant coordinated commitment transition superimposed on slower drift. Its location, sharpness, direction and background vary by experiment. The response need not be symmetric or contractive.

These are synthetic assays. All channels are anonymous. The evaluation concerns dynamical reconstruction only and carries no clinical or causal interpretation.

## Submission

Keep the supplied code through `# Editable encoder below` intact. Implement `Encoder(Dynamics).encode(self, age, days, batch, cells, query)` below it in `lib/model.py`. Additional local modules may be imported. Leave the other supplied files intact. The verifier checks the decoder and kernel and uses its own process for scoring. A standalone executable has no effect.

For each independent panel the harness constructs a fresh `Encoder()` and calls the method once with NumPy arrays. All real arrays are float64, all integer arrays are int64. Indices start at zero.

| Input | Shape | Meaning |
|---|---|---|
| age | (N,) | Entry maturity per well, in arbitrary order |
| days | (T,) | Strictly increasing common elapsed times in days, from 0 through 2 inclusive |
| batch | (N,T) | Plate index at each well and visit. Labels start at 0 and are local to a visit |
| cells | (N,T,M,5) | Measured PC scores by well, visit, cell and coordinate |
| query | (Q,) | Requested entry maturities, in output order |

Graded panels have N=192, T=5, M=32, Q=16. The smoke check has smaller N, M and Q. Visit spacing can be irregular. There are no missing values, padding, periodicity or implicit boundary observations. Each visit is an instantaneous sample. All visits are available simultaneously, including observations on both sides of the scored times. New maturities can fall outside the observed sample range within [−1,1].

Cells in a well at a given visit are independent draws from that well's evolving population before technical contamination. There is no pairing, ordering, or equal-sample-mean guarantee across visits. Entry distributions differ by well and can correlate with maturity. Maturities can be unevenly sampled. Measurements include within-well variation, assay noise, individual outliers and occasional whole-aliquot displacements, including at entry. Visit zero is plate-calibrated (all labels 0). At each subsequent visit all wells with the same plate label share an unknown additive offset vector. There are at most five plates per visit. An index reused across visits conveys no shared calibration. PC axes and signs are fixed within a panel. No parameters or coordinate alignment are guaranteed across panels.

Return a finite NumPy float64 array of shape (Q,5,5), in inverse days. Entry [q,i,j] multiplies source PC j in the instantaneous derivative of target PC i for query q. The first PC is conserved in clean trajectories. Every first row must be exactly zero. Each matrix must have Frobenius norm at most 2. No projection, phase correction, clipping, or postprocessing is applied by the grader.

## Evaluation semantics

For each query, a held-out microculture supplies K=20 clean entry cells. The predicted and true systems start at the same hidden states. The grader uses column states z and the time-invariant local law dz/dt = A z over the window. It evaluates the supplied decoder at the exact elapsed times below, always from day zero. Only the matrix differs between prediction and truth. Target distributions therefore have no independent resampling noise. No per-query states, velocities, or expression loadings are needed from the submission.

Each panel yields five errors, all lower is better. A mean is arithmetic, with equal weight per indexed element. Use full float64 values without rounding.

1. **Early transport** at day 0.62. For each query minimize the mean Euclidean PC distance between predicted and true cells over all one-to-one assignments. Average that minimum over queries. All minimizing assignments give the same cost.
2. **Late discrepancy** at day 1.76. For each query let P and R be predicted and true cell sets. Let L(U,V) be the mean over all K² ordered pairs of exp(−max(sum_i |u_i−v_i| / 5, 10⁻⁸)). Include the diagonal for identical sets. Average L(P,P)+L(R,R)−2L(P,R) over queries, without a square root.
3. **Transition velocity** at day 1.18. Select the four queries closest in absolute maturity distance to the panel's hidden commitment midpoint, breaking ties by smaller query index. Take the square root of the mean squared difference of instantaneous velocities over those queries, cells and all five coordinates, with each system evaluated on its own evolved state.
4. **Excess contribution** at entry. Each panel has one hidden 14 by 5 loading matrix W with orthonormal columns. For each query and cell define C[i,j]=(W A Wᵀ)[i,j] (W z(0))[j]. Use all ordered off-diagonal entries. For each sign b in {−1,+1}, define d=max(b C_pred[i,j],0)−max(b C_true[i,j],0). Report sqrt(mean(max(d,0)²)) over both signs, queries, cells and entries, including zeros.
5. **Missing contribution** uses the same d and averaging domain and reports sqrt(mean(max(−d,0)²)). Reversing a sign incurs both excess and missing magnitude.

## Acceptance

Each of 12 regimes averages 32 independent panels elementwise. The pooled vector averages the 12 regime vectors. Both rows of limits below apply simultaneously, with inclusive comparisons and no rounding or tolerance. Every regime must individually obey the second row. Schema or invariant failures, exceptions, or exceeding the overall verifier budget fail the submission. Reward is binary.

| Scope | Early transport | Late discrepancy | Transition velocity | Excess contribution | Missing contribution |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.0254 | 0.00313 | 0.01755 | 0.001215 | 0.00117 |
| Each regime | 0.02905 | 0.00354 | 0.0217 | 0.001405 | 0.00135 |

Use deterministic offline CPU computation within two cores, 3 GiB total memory including the grader, and 600 seconds for the whole verifier. The harness uses Python 3 with the installed NumPy, SciPy and CPU PyTorch, in one persistent worker. Standard input and the output transport are reserved. Diagnostic prints go to the log. Do not access tests, grader state or other panels, modify the harness, or use external data.
