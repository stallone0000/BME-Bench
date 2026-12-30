# Depth audit contract

## Integration

The lab supplies aligned human nanopore read windows. The target is the finite panel of resamples supplied for each window. All windows are independent audit problems. Sampling probabilities and underlying biological truth are outside the target.

The entry point is `pipeline.evaluate(obs, pos, paths, depths, k)`. Keep `pipeline.py` unchanged. In `features.py` and `labels.py`, replace the final `raise NotImplementedError` in each file. Preserve the existing code through the last method's signature and its docstring. Extra helpers may follow those methods or live in new files. Put imports inside the extensions or helpers. Both methods must run through the provided encoder and decoder. A separate executable alone receives no credit.

The verifier calls the pipeline repeatedly in a Python 3 worker in /workspace and also calls the two extensions directly. Inputs are read-only. Reserve stdout and stdin for the harness. Send any diagnostics to stderr. Use only supplied arrays, local code and installed libraries. No network, access to tests or logs, harness changes, or state shared between windows that affects results. Prebuild native helpers in the workspace if needed. Runs must be deterministic on two CPU threads. The full verification including checks has 600 seconds. Each fresh-worker determinism probe has a 60 second timeout including imports and input construction. Keep peak memory strictly below 3 GiB (larger of verifier process and completed child peak RSS, plus peak allocated CUDA tensor memory if used). The container has two CPUs and 4096 MiB RAM. No accelerator is required. All returned arrays, including ordered indices, must repeat exactly across calls, interleaving and fresh workers.

## Window and read coordinates

All indices start at zero. Counts, depths, lengths and distances are in reads or bases as applicable. The full aligned window and all candidate paths are available at export. The depth series is indexed by read count. Archive cutbacks occur after export.

* `obs` is an R by M int8 array. Every row spans the whole window in reference order. Reverse observations are already oriented. Codes 0 to 3 are reverse A,C,G,T and 4 to 7 are forward A,C,G,T. Codes 8 and 9 are reverse and forward deletions. A missing insertion is -1.
* `pos` is M by 2 int32, sorted lexicographically by (major,minor). Major coordinates are local, consecutive from zero. Minor zero is the aligned reference column. Consecutive positive minors are inserted bases immediately after that major, including after the last major. Missing insertion slots belong to the strand of their parent and count as gaps. No external padding, trimming or flanking bases. An entire consensus may be empty.
* Each row of `paths` (N by R int64) is a permutation of read indices. Distinct row IDs remain distinct even with identical data. `depths` contains H strictly increasing int64 values in [1,R). At depth d the participating reads occupy path slots [0,d). The full bin includes all R reads exactly once.
* Supported sizes are 2 to 64 reads, 1 to 768 columns, 2 to 256 paths, 1 to 8 depths and 1 ≤ k < N. All four objectives use the same k distinct path indices. The quality suite has four acquisition regimes with 140 windows each. Regimes can differ in strand representation and arrival order. The suite spans multiple intervals and depth schedules.

## Encoder and decoder

`CountsFeatureEncoder.project(sample)` returns one row of five probabilities in **gap,A,C,G,T** order per row of `sample.features`. The input is float32 integer counts in code order 0 through 9, with positive row totals. Only sample.features is guaranteed on direct calls. Every entry must match within 1e-8 absolute error. Missing insertion votes have already been filled as deletions. The pipeline packs whole major families containing variation, with all minors included. Rows are ordered by path then depth then column, with the full bin last. Packed major coordinates separate successive windows and can skip invariant families. Invariant families are restored by the harness at confidence one.

For a symbol with forward and reverse counts f and r, its required support is 2(f+r)+min(f,r). The probabilities are the five supports divided by their sum. Rows must be finite and nonnegative with absolute row-sum error at most 1e-8. The fixed decoder selects the first maximum in the stated order. Confidence is the winning probability. Each gap is denoted by `*`.

`HaploidLabelScheme.compress(gapped, confidence, depths, k)` receives two (NH+1) by M arrays, Unicode characters and float64 probabilities respectively. Row iH+j is path i at depth index j. The last row is the full bin. Return a pair `(Z, ids)` of real finite numeric diagnostics with shape (N,4,H,2) and a one-dimensional integer array of k distinct indices in [0,N). Order defines the archive as specified below. Every choice meeting the limits is accepted.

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

## Archive capacities and read representation

During integrated evaluation the decoder instance has `self.paths` equal to the supplied permutations. For direct decoder probes without that attribute, only exact Z and k valid distinct indices are required. Direct probes may use arbitrary decoded symbols from the five-symbol alphabet and confidence values in [0,1].

An archive window has k = 3R and both endpoint columns of `paths` balanced. In each of columns 0 and R−1 separately, every read occurs N/R times. All quality windows satisfy these conditions. Other windows test exact outputs and valid indices only. No uniqueness of endpoint pairs is assumed.

The initial archive contains all 3R returned IDs. The first cutback removes the final R entries. The second removes the final R of those remaining. A discarded path never returns. The archive retains all depths of each surviving path. For **each** m in {1,2,3} and **each** read, among the first mR IDs there must be exactly m paths starting with that read and exactly m ending with it. This preserves the distribution of single-read starts and of the read held out at depth R−1, including within each strand. It applies even when those depths are absent. IDs within the same R-entry batch may be in any deterministic order. No extra IDs or weights are allowed.

## Stopped replay and binary acceptance

Each archive is assessed under two review protocols. The uninterrupted record X is Z. For the second record, let s_i be the smallest j in [1,H−1] for which the ungapped calls at j−1 and j are identical. Set s_i = H−1 if no such pair exists. The stopped record is X[i,b,j,c] = Z[i,b,min(j,s_i),c]. The first repeat locks the complete diagnostic snapshot at its second observation, even if the call later changes. This includes that snapshot's retrospective next-depth comparison and original confidence weight. The full bin is excluded from the repeat test. Only Z and the ordered IDs are returned.

For each protocol p, capacity m, block b, depth j and coordinate c, let D[p,m,b,j,c] be the mean of the corresponding X coordinate over the first mR retained IDs minus its mean over all N paths, divided by max(0.15, population standard deviation of that X coordinate over all N paths). Each protocol has its own means and scales. For each block the window error is

```
sqrt( sum over p,m,j,c of m * D[p,m,b,j,c]^2 / (2 * 3 * H * 2) )
```

The multiplier m accounts for the different numbers of retained paths. Take the square root before averaging windows. Pooled scores are arithmetic means over all quality windows. Regime scores are arithmetic means within each acquisition regime. Every upper bound below is inclusive without rounding or extra tolerance.

| Block | Pooled maximum | Maximum in every regime |
|---|---|---|
| Full-bin error | 0.03590 | 0.03710 |
| Length drift | 0.03110 | 0.03235 |
| Next-depth change | 0.04500 | 0.04650 |
| Support uncertainty | 0.02970 | 0.03080 |

Reward is 1.0 only if the integrated implementation, exactness checks, reproducibility, budget and read representation rules, runtime and memory limits, and all pooled and regime ceilings pass. Otherwise reward is 0.0. This research audit uses nanopore data. The source terms in LICENSE apply to the encoder and decoder, including modifications.
