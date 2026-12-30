# Rolling cache and interval evidence contract

## Submission and execution

Replace only the body between the existing indented `# BEGIN COMPILER` and `# END COMPILER` lines in `layers.py`. Keep both unique marker lines and all other bytes of `layers.py`, `model.py` and `tokenizers.py` unchanged. Keep `MultiHeadAttention.plan(panel)` static. Put helpers and imports inside the region. Only those three modules are copied to isolated directories. The verifier independently replays the returned tensors using a pristine copy.

Use only the current panel (including its supplied history), local computation and installed libraries. No other files as inputs or outputs, checkpoints, external processes, network access, inspection of the caller or evaluator, state shared between calls, or advance knowledge of future requests. Dense diagnostics on the current panel are unrestricted. Do not modify inputs, module attributes, workspace, evaluator or process settings. Use deterministic CPU computation with at most two threads and fixed local seeds for any randomness. The compiler process starts PyTorch at one thread with deterministic algorithms enabled. Calls share a process. The workload includes the smoke panel, 96 scored calls and three interleaved repeats of scored calls. The repeats use the original inputs and do not advance any scan. Repeated identical requests, including after unrelated calls, must give identical ids and maximum absolute bias difference at most 1e-12.

Keep the sum of peak resident sizes of the replay worker and its compiler child below 3 GiB (Linux maximum RSS, in KiB, sum below 3145728). The compiler must exit within 10 seconds after input closes. The worker including all compiler calls has 560 seconds, the verification driver 580 seconds and the outer verifier 600 seconds. Speed carries no extra credit. Missing or invalid outputs, modifications of protected code or state, exceptions, nonfinite results, timeouts or any failed requirement earn 0.0. Passing everything earns 1.0. All comparisons use unrounded values.

Return a Python tuple `(ids, bias)` of two ordinary dense CPU torch.Tensor objects.

* `ids` has dtype int64 and shape [K]. These are strictly increasing zero-based **token positions**, with ids[0] = 0 and ids[K-1] < N. No duplicates.
* `bias` has dtype float64 and shape [2,3,K]. Every entry is finite and in [-5,5] inclusive. Entry [l,h,j] adds to the natural log attention score of key ids[j] in zero-based layer l and head h. It is common to all queries and views. The index set is common to both layers, every head and every view. There are no other cache entries or correction terms.

## Panel and coordinates

`model.Panel` supplies the following data.

* `dna` is an uppercase synthetic DNA string, 480–560 bases, alphabet A,T,C,G,N. Coordinates count bases from zero in the supplied order. There is no strand reversal, circular extension, window overlap convention or external context.
* `tokens` has int64 shape [4,N], 80 ≤ N ≤ 125. Row zero is intact. A leading class token at position 0 has no bases. In each maximal non-N run the tokenizer takes consecutive disjoint six-base words from the left, then each leftover base separately. Each N occupies its own token. Vocabulary indices are 0 for padding (absent), 1 for class, 2 for mask, 3 through 4098 for the six-base Cartesian product in A,T,C,G order with the last base changing fastest, then 4099 through 4103 for A,T,C,G,N. No end token or truncation. The other three rows each replace 12 distinct six-base tokens by 2, with overlaps between rows allowed. In scored scans each set of 12 spans at least two banks. All spans remain those of row zero.
* `intervals` contains four ordered disjoint nonempty integer pairs (a,b) in [0,len(dna)] denoting [a,b) in bases. Each token has a four-component membership indicator. A component is one for **any positive overlap** with its interval and zero otherwise. A boundary touch alone is zero. The class token has four zeros. Masking never changes membership.
* `capacity` gives K = 30 for scored panels.
* `model` is the frozen Encoder with accessible parameters. The supplied CPU float64 operations define the numerical target including all normalizations, projections, nonlinearities and table ordering.
* `epoch` is 0, 1, 2 or 3. Each four-call scan uses identical DNA, intact tokens, intervals, capacity and numerical encoder parameters. Masks may change arbitrarily at each call. Views are identified by row number. Scans are independent. The verifier may repeat an individual call with its original history.
* `history` is None at epoch 0. Otherwise it is a History object with the previous ids [K], sorted retired positions [R] (possibly empty), previous tokens [4,N], committed rows [4,K,18] in previous ids order, and previous final embedding error [4,N,18], named `ids`, `retired`, `tokens`, `rows`, `error` respectively. Index and token arrays are int64. Rows and error are float64. Additional history fields are the previous committed interval evidence `trace` [4,K,4], previous `bias` [2,3,K] (both float64), `pinned` [K] and `busy` [5] (both bool). The K dimension always follows previous ids. The last dimension of busy indexes banks from zero.
* The single smoke panel is exactly the one in smoke.py at epoch 0. Only interface, execution rules and successful finite replay apply to it. Its reduced size, K = 6 and one mask per masked view are exceptions to the scored dimensions. All rules below concern scored scans.

## Address commitments

At every epoch each of five banks must hold exactly six positions. Position i, including class, maps to bank i modulo 5. For each masked view individually, at least two distinct banks must contain a retained mask token of that view, providing two independent bank paths. Count current ids including new admissions. Epoch 0 starts with no retired positions and its initial fill is free. At later epochs the number of admissions is the count of current ids absent from previous ids. At most four admissions are allowed in one transition and at most nine in total across the scan. No current id may be in history.retired. After the call, append every previous id missing from current ids to the retired set. Thus R at the start of each transition equals the number of admissions already spent. An index surviving at a different sorted offset still counts as retained.

### Coefficient commitments

Each bank has one address write port. After initial fill, at most one admission per bank is allowed at any one transition. Two types of locks restrict writes to the coefficient tables.

* Initial fill leaves all pinned and busy flags false. At the end of each subsequent call, busy is true exactly for banks that received an admission in **that call**. This replaces all previous busy flags.
* Every post-fill admission pins the admitted position until eviction. At commitment a retained position keeps its previous pinned flag. A new position receives true. No pinned flag transfers from an evictee to another position.
* For a retained position i at current offset j and previous offset r, if history.pinned[r] **or** history.busy[i % 5] is true, require exact numeric equality of bias[:,:,j] to history.bias[:,:,r] across both layers and all heads. This applies even when the token changes. An admission does not lock any other coefficients in its own call. The busy flag restricts retained positions in the next call only. Eviction is permitted even for pinned positions and in busy banks.
* New positions always have free coefficients on entry. All coefficients outside these commitments may change freely within the submission bounds. Commit the entire returned bias tensor after each call. The restrictions are on coefficients themselves, including their absolute offsets.

## Independent replay and commitment

The dense target is `panel.model(panel.tokens)` computed afresh each epoch. Both replays have N queries in each view. Attention is bidirectional over all available keys including class and self when present. There is no dropout, causal exclusion within a sequence, padding or extra bias. The temporal restriction concerns successive mask batches.

For deployed replay let T be the current tokens. Use `model.table[T] + model.pos[:N]` as input to the first block with ids and bias[0]. Let X be its full output embeddings after both residual paths. Construct B of shape [4,K,18] as follows.

* For view v and offset j let i = ids[j]. If i was at offset r in history.ids and T[v,i] equals history.tokens[v,i], B[v,j] is history.rows[v,r]. This reuse is mandatory even if other tokens or weights have changed.
* In every other case, including initial fill, B[v,j] is X[v,i]. Changing a token at a retained position refreshes just that view's row without an address admission. Commit B as rows for the next epoch. A reused row may survive all four epochs.

Let U be `norm(B)`, using layers.norm on the last dimension. For the second block call its sa_layer with query `norm(X)`, key U, value U and bias[1]. Add its embeddings to X, then add the block's mlp applied to that sum. Apply model.head to the resulting full tensor with mask T == 2. Residual paths always use current queries. In the absence of history this is exactly `model(T, ids, bias)`.

In each replay Z is the head's normalized embeddings [4,N,18] and Y the raw masked logits [36,4104] in increasing (view, position) order. M [2,4,3,N,4] in block, view, head, query and interval order is the sum of attention probabilities over keys belonging to each interval, using original positions. Include all queries and both blocks, with no threshold, division by interval length or renormalization. A key can contribute to more than one interval.

For interval evidence let F be the [N,4] membership matrix. Let P be the second block's attention probabilities [4,3,N,S] where S is N for dense and K for deployed. Define the first-block trace C[v,i,:] as the arithmetic mean of M[0,v,:,i,:] over the three heads. The residual branch and the attention branch contribute equally to the interval evidence of a key.

* Dense evidence uses all positions i in order and D[v,i,:] = C[v,i,:] from dense replay.
* In deployed replay set D[v,j,:] to history.trace[v,r,:] exactly when B[v,j] reuses history.rows[v,r]. Otherwise use C[v,ids[j],:] from the current deployed replay. Commit D as history.trace. Token refresh, coefficient locks and row reuse follow their own rules. The old trace remains valid even when its original source keys leave the cache.
* In each replay define Q[v,h,q,:] = sum over offsets j of P[v,h,q,j] times (F[i,:] + D[v,j,:]) / 2, where i = j in dense and i = ids[j] in deployed. This is a two-block attention rollout through the residual and attention paths of the first block. It is a measurement only and does not change embeddings or logits.

Let E and L be deployed minus dense differences of Z and Y. Let A [3,4,3,N,4] be the deployed minus dense difference of the stack (M[0], M[1], Q) in this order. Commit E as history.error. All state transitions are owned by the evaluator. Only the current plan is returned.

## Per-epoch conservation

Every scalar in each of the following arrays must have absolute value at most 1e-6 at every scored call. Means are ordinary unweighted arithmetic means.

* Mean of E for intact view 0 over queries, separately for each channel [18].
* Mean of E over views 1 through 3 and queries, separately for each channel [18].
* Mean of A over all four views and queries, separately for planes 0 and 2, each head and each interval [2,3,4]. These are first-block direct mass and second-block rollout mass. Plane 1 enters the fidelity metric only.

## Fidelity limits

RMS means square root of the arithmetic mean of squares over all scalar entries selected. The following are per-call errors.

1. State is RMS(E).
2. Response is RMS of E[v,i] minus E[0,i] for v in {1,2,3} where T[v,i] differs from 2. Include class.
3. Occupancy is RMS(A) across all three planes.
4. Readout is the arithmetic mean of RMS(L) over all vocabulary entries and masks and the Response error of item 2.
5. Cache is RMS of U minus `norm(dense["embeddings_1"][:, ids])` over all views, slots and channels.
6. Drift is RMS of E[v,i] minus history.error[v,i] for v in {1,2,3} where both T[v,i] and history.tokens[v,i] differ from 2. Include class. Omit epoch 0 entirely from this metric.

There are six regimes of four independent scans each. The regime error is the arithmetic mean of the 16 per-call errors for each axis (12 for Drift). Pooled is the arithmetic mean of the six regime errors. Worst is their maximum for that axis. All six pooled errors and every regime error must be at or below the corresponding pooled and worst limits respectively.

| Error | Pooled limit | Worst limit |
|---|---:|---:|
| State | 0.158 | 0.174 |
| Response | 0.101 | 0.11 |
| Occupancy | 0.045 | 0.049 |
| Readout | 0.109 | 0.121 |
| Cache | 0.131 | 0.141 |
| Drift | 0.156 | 0.174 |
