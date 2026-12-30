# Depth audit contract

## Integration

The lab supplies aligned human nanopore read windows. The target is the finite panel of resamples supplied for each window. All windows are independent audit problems. Sampling probabilities and underlying biological truth are outside the target.

The entry point is `pipeline.evaluate(obs, pos, paths, depths, k)`. Keep `pipeline.py` unchanged. In `features.py` and `labels.py`, replace the final `raise NotImplementedError` in each file. Preserve the existing code through the last method's signature and its docstring. Extra helpers may follow those methods or live in new files. Put imports inside the extensions or helpers. Both methods must run through the provided encoder and decoder. A separate executable alone receives no credit.

The verifier calls the pipeline repeatedly in one Python 3 worker in /workspace. Inputs are read-only. Reserve stdout and stdin for the harness. Send any diagnostics to stderr. Use only supplied arrays, local code and installed libraries. No network, access to tests or logs, harness changes, or state shared between windows that affects results. Prebuild native helpers in the workspace if needed. Runs must be deterministic on two CPU threads. The full verification including checks has 600 seconds. Keep peak combined memory below 3 GiB.

## Window and read coordinates

All indices start at zero. Counts, depths, lengths and distances are in reads or bases as applicable. There is no elapsed-time axis. The full window is available at once.

* `obs` is an R by M int8 array. Every row spans the whole window in reference order. Reverse observations are already oriented. Codes 0 to 3 are reverse A,C,G,T and 4 to 7 are forward A,C,G,T. Codes 8 and 9 are reverse and forward deletions. A missing insertion is -1.
* `pos` is M by 2 int32, sorted lexicographically by (major,minor). Major coordinates are local, consecutive from zero. Minor zero is the aligned reference column. Consecutive positive minors are inserted bases immediately after that major, including after the last major. Missing insertion slots belong to the strand of their parent and count as gaps. No external padding, trimming or flanking bases. An entire consensus may be empty.
* Each row of `paths` (N by R int64) is a permutation of read indices. Distinct row IDs remain distinct even with identical data. `depths` contains H strictly increasing int64 values in [1,R). At depth d the participating reads occupy path slots [0,d). The full bin includes all R reads exactly once.
* Supported sizes are 2 to 64 reads, 1 to 768 columns, 2 to 256 paths, 1 to 8 depths and 1 ≤ k < N. All four objectives use the same k distinct path indices. Each run has ten acquisition regimes with twenty windows each. Regimes differ in interval, strand representation and depth sampling. Each window counts equally.

## Encoder and decoder

`CountsFeatureEncoder.project(sample)` returns one row of five probabilities in **gap,A,C,G,T** order per row of `sample.features`. The input is float32 integer counts in code order 0 through 9. Missing insertion votes have already been filled as deletions. The pipeline packs whole major families containing variation, with all minors included. Rows are ordered by path then depth then column, with the full bin last. Packed major coordinates separate successive windows and can skip invariant families. Invariant families are restored by the harness at confidence one.

For a symbol with forward and reverse counts f and r, its required support is 2(f+r)+min(f,r). The probabilities are the five supports divided by their sum. Rows must be finite and nonnegative with absolute row-sum error at most 1e-8. The fixed decoder selects the first maximum in the stated order. Confidence is the winning probability. Each gap is denoted by `*`.

`HaploidLabelScheme.compress(gapped, confidence, depths, k)` receives two (NH+1) by M arrays, Unicode characters and float64 probabilities respectively. Row iH+j is path i at depth index j. The last row is the full bin. Return a pair `(Z, ids)` of real finite numeric diagnostics with shape (N,4,H,2) and a one-dimensional integer array of k distinct indices in [0,N). Order is immaterial. Every choice meeting the limits is accepted.

## Diagnostic definitions

For each path and depth let S be the decoded row with every gap removed, F the ungapped full bin and B the next deeper ungapped row on that same path. At the last depth B is F. Define e and t as the respective global Levenshtein distances from S to F and B. A substitution, insertion or deletion costs one, matching costs zero, and ends have no discount. Let l be the signed length |S|−|F|. Distances are independent of alignment ties.

Let q be one minus confidence at each of the M columns of the current row, **including** called gaps. Define u = ln(1+Σq) and v = ln(1+Σq²). For this depth, μ and σ are the mean and population standard deviation of u over all N paths. The confidence weight w = 1/(1+exp((u−μ)/max(σ,0.05))) belongs to the current row even for comparisons with the next depth.

The pairs in Z at indices [i,block,j,:] are as follows. Brackets around a condition mean 1 if true and 0 otherwise. All logarithms are natural.

| Block | First coordinate | Second coordinate |
|---|---|---|
| 0, full-bin error | w ln(1+e) | w [e=0] |
| 1, length drift | w asinh(l) | w ln(1+abs(l)) |
| 2, next-depth change | w ln(1+t) | w [t=0] |
| 3, support uncertainty | u | v |

Decoded symbols must be exact. Winning probabilities and **all** entries of Z, including discarded paths, must agree with the verifier within 1e-8 absolute error. Use double precision. The verifier independently computes the scores from its own diagnostic arrays and your indices.

## Binary acceptance

For each diagnostic coordinate separately take the mean over the k selected paths minus the mean over all N paths. Divide this difference by the larger of 0.15 and the population standard deviation over all N paths of that coordinate. No further confidence reweighting applies. For each block the window error is the square root of the mean of the squared standardized differences over its 2H coordinates. This root precedes averaging across windows.

For each block the pooled score is the arithmetic mean of its window errors over the suite. The regime score is the corresponding mean within one regime. Each listed limit is inclusive, with no rounding or extra tolerance.

| Block | Pooled maximum | Maximum in every regime |
|---|---|---|
| Full-bin error | 0.01155 | 0.01340 |
| Length drift | 0.01195 | 0.01645 |
| Next-depth change | 0.01315 | 0.01645 |
| Support uncertainty | 0.01105 | 0.01320 |

Reward is 1.0 only when the integrated implementation, dimensions, calls, diagnostics, selection budget and every numerical limit pass. Otherwise reward is 0.0. This research audit uses nanopore data. The source terms in LICENSE apply to the encoder and decoder, including modifications.
