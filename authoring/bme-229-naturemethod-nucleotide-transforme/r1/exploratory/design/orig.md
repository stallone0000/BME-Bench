# Shared cache contract

## Entry point

Replace only the text between the indented `# BEGIN COMPILER` and `# END COMPILER` lines in `layers.py`. Preserve both marker lines and every other byte of the three source modules. The method is static. Put any helpers and imports inside this region. Only this method is called to produce a plan. No other file, external process, network service, checkpoint or persistent state may be used to provide answers. Use installed libraries, CPU tensors and at most two CPU threads. The worker starts PyTorch with one thread and deterministic algorithms. Do not modify the panel, modules, process settings, or evaluation machinery. Use deterministic computation, with fixed local seeds for any randomness. The same process handles successive calls. No timing score applies. The entire verification has 600 seconds.

Return a Python tuple `(ids, bias)` of two ordinary dense CPU torch.Tensor objects.

* `ids` has dtype int64 and shape [K]. These are strictly increasing zero-based **token positions**, with ids[0] = 0 and ids[K-1] < N. No duplicates.
* `bias` has dtype float64 and shape [2,3,K]. Every entry is finite and in [-5,5] inclusive. Entry [l,h,j] adds to the natural log attention score of key ids[j] in zero-based layer l and head h. It is common to all queries and views. The index set is common to both layers, every head and every view. There are no other cache entries or correction terms.

A missing or invalid plan, modified protected code, exception or timeout fails verification. The verifier replays the tensors independently. There is no canonical subset or tie rule among valid answers. All comparisons use unrounded values.

## Panel and coordinates

`model.Panel` supplies the following data.

* `dna` is an uppercase synthetic DNA string, 480–560 bases, alphabet A,T,C,G,N. Coordinates count bases from zero in the supplied order. There is no strand reversal, circular extension, window overlap convention or external context.
* `tokens` has int64 shape [4,N], 80 ≤ N ≤ 125. Row zero is intact. A leading class token at position 0 has no bases. In each maximal non-N run the tokenizer takes consecutive disjoint six-base words from the left, then each leftover base separately. Each N occupies its own token. Vocabulary indices are 0 for padding (absent), 1 for class, 2 for mask, 3 through 4098 for the six-base Cartesian product in A,T,C,G order with the last base changing fastest, then 4099 through 4103 for A,T,C,G,N. No end token or truncation. The other three rows each replace 12 distinct six-base tokens by 2, with overlaps between rows allowed. All spans remain those of row zero.
* `intervals` contains four ordered disjoint nonempty integer pairs (a,b) in [0,len(dna)] denoting [a,b) in bases. Each token has a four-component membership indicator. A component is one for **any positive overlap** with its interval and zero otherwise. A boundary touch alone is zero. The class token has four zeros. Masking never changes membership.
* `capacity` gives K = 30 for scored panels. The small smoke invocation has reduced dimensions and mask count. It checks only callability and basic output schema.
* `model` is the fully specified frozen `Encoder` instance with accessible parameters. Each panel has its own fixed numerical weights. The provided CPU float64 operations define the target, including normalization, nonlinearities, scale and table order. This is an offline compilation problem. The entire panel and unrestricted dense diagnostic reads of that panel are available. The storage limit concerns deployed key/value positions, independent of compilation scratch space. Keep peak total memory under 3 GiB.

## Replay

The dense output is `panel.model(panel.tokens)`. The candidate output is `panel.model(panel.tokens, ids, bias)` on identical parameters. Both have N queries in every view. Every query, including class and masked tokens, may attend bidirectionally to every available key including itself if retained. There is no causal exclusion, padding, dropout, or extra attention bias. The second block consumes the actual first block output in that replay. Retained keys keep their original positions. Output maps have shape [4,3,N,S] with S = N or K. The last dimension follows token order or ids order respectively.

For each replay define Z as `embeddings` [4,N,18] after final normalization and Y as `logits` [36,4104] in increasing (view, position) order of mask tokens only. No softmax on Y. Define M [2,4,3,N,4] in layer, view, head, query and interval order. Each element sums the corresponding `attention_map_1` or `attention_map_2` row over available keys whose original token belongs to that interval. No division by interval length, threshold or renormalization.

## Scoring

For each panel compute the six errors below. For any individual array take the square root of the arithmetic mean of the squared candidate minus dense differences over **all scalar entries** of that array. Compute each array within its own replay before differencing. Every mean is unweighted over the stated indices.

1. **State** uses Z, including class and masked positions.
2. **Response** uses Z[v,i] − Z[0,i] for v in {1,2,3} and positions i where tokens[v,i] differs from 2. Include class. Exclude only the masks in that particular view.
3. **Occupancy** uses M.
4. **Readout** is the equal-weight arithmetic mean of the error on Y and the Response error from item 2.
5. **State bias** uses [2,18] means of Z over views and positions, separately for view group {0} and view group {1,2,3}.
6. **Occupancy bias** uses [2,2,4] means of M over views, heads and queries, separately for each view group, layer and interval. The two view groups carry equal weight in both bias scores.

There are 12 scored regimes of five panels each. The regime score is the arithmetic mean of the five panel errors for that axis. The pooled score is the arithmetic mean of the 12 regime scores. The worst score is the maximum of those 12 scores for that axis. All six pooled and all six worst scores must be at or below their respective limits. Success earns 1.0 and any failure earns 0.0.

| Error | Pooled limit | Worst limit |
|---|---:|---:|
| State | 0.142 | 0.164 |
| Response | 0.094 | 0.105 |
| Occupancy | 0.06 | 0.069 |
| Readout | 0.093 | 0.11 |
| State bias | 2.45e-07 | 2.5e-07 |
| Occupancy bias | 2.45e-07 | 2.5e-07 |
