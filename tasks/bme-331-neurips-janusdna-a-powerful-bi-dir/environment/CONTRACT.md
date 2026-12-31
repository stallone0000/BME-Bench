# Leave-one-cycle-out fluorescence inference

## Scientific question

Given a panel of homologous synthetic DNA templates and a noisy sequencing trace, how much can the surrounding cycles tell us about the withheld cycle? Infer a joint distribution over the active template, alignment phase and interfering dye. A confident but wrong correction is expensive. Missing a contamination tract and assigning stray light to a clean segment are scored separately.

All molecules are synthetic. Each run has its own optical response and error statistics. A labelled calibration batch from the same instrument and regime accompanies each batch of queries. Calibration and query molecules are independent draws. The calibration batch is the only source of ground truth available to the encoder.

## Interface

In `model.py`, replace the indented `raise NotImplementedError` line in `Fusion.encode(self, panel, signal, flags, calibration)`. Keep every byte before that line intact, including the docstring and newline. Helpers and imports may follow within this file. The grader copies this file alone into a fresh directory and calls the method on a new instance for every batch. It uses its own fixed copy of the supplied fusion code. Use the installed Python 3 packages on CPU. Write no output at import time. Do not access external files, network, grader internals or process state. Use only the supplied arrays as data. Do not mutate inputs or carry information between calls.

Arrays are NumPy arrays. Indices start at zero. Batch size B is 1 to 512, cycle count T is 7 to 128 and calibration size C is 64 to 384. Dimensions are fixed within one call. There is no batch padding, packed sequence or implicit token.

| Argument | Shape and dtype | Meaning |
|---|---|---|
| panel | (B,8,T+2) int64 | Eight candidate sequences per read in acquisition order. A,C,G,T are 0,1,2,3. |
| signal | (B,T,4) float64 | Four simultaneous detector intensities in arbitrary linear units. A dropped cycle has four NaNs. Otherwise all four entries are finite. |
| flags | (B,T,3) bool | Auxiliary boundary indicators for template, phase and dye respectively. Entry t concerns the edge from t−1 to t. Row 0 of each trace is all false. |
| calibration | tuple of four arrays | First three as above with C replacing B. Fourth is (C,T,3) int64 giving the true (s,h,d) at each calibration cycle. |

The state at cycle t is defined after any change on its incoming edge.

* Template s in 0..7 is the active row of that read's panel. Row numbers retain their meaning for transition statistics across reads within a run. Homologous rows can agree for many positions. Ground truth retains the source identity even when bases coincide.
* Phase code h in 0..2 is a displacement of h−1 bases from nominal. The physical nucleotide is exactly `panel[b,s,t+h]`. The extra flanking bases are real context. There is no clipping or circular indexing. A phase change applies immediately and has no additional accumulated displacement.
* Dye d is 0 for a clean optical path or 1..4 for stray light from A,C,G,T respectively. This refers to the interfering dye's identity even when its colour agrees with the template. The target nucleotide is always the physical panel base before optical errors.

Template switches, phase drift and interference persist in tracts. Any combination can change at one boundary. Flags are imperfect warnings with misses and false alarms. Individual sources may have preferred successors. The optical system can permute and mix channels, with gains, background and noise varying across runs. Detector values may be negative. An isolated erroneous dye incorporation can yield a well-resolved signal for a different base without changing any latent state. Persistent contamination superposes stray fluorescence. Dropouts can occur in bursts and never delete a cycle from the clock. Run statistics, parameter values and the realization of all errors are unknown.

## Direction and output invariants

Return a Python tuple `(left, right)` of two plain np.ndarray objects, each float32 with shape (B,T,120). Every component must be finite and within [−100,100]. Components are additive scores in natural log units. Channel `15*s + 5*h + d` represents one joint state. Both streams use increasing acquisition indices, with no complement or reversal of the returned right array.

For read b and index i, left may depend only on signal[b,0:i+1] and right only on signal[b,i:T]. This restriction includes the missingness pattern and any normalization statistics. Both may use all flags and panel entries of the same read, plus the entire calibration tuple. Query reads must be independent. Repeat calls must give identical values. The verifier probes changes outside the allowed interval and re-batches individual reads with absolute tolerance 1e−5 and zero relative tolerance. All components, including unused endpoints, are checked.

The fixed layer consumes the time concatenation of left then right. Its exact float32 operations in `Fusion.forward` and `final_fusion_repos_formasked` define the interface. For target t the eligible left positions are strictly earlier and right positions strictly later. Relative attention weight at eligible position i is exp(−2.6 (|i−t|−1)). Normalization covers both sets together. Interior targets sum two attention outputs, one queried from left at t−1 and one from right at t+1. At t=0 only the right query exists and at t=T−1 only the left. No padded positions participate. The model receives the complete trace once for simultaneous predictions. The verifier never blanks a target for you.

## Binary evaluation

Softmax the fused logits jointly across all 120 channels per cycle. The grader subtracts the row maximum and exponentiates and normalizes in float64. For each scored event sum probabilities over all joint states satisfying the event. Its loss in nats is −ln(max(1e−12,min(1,event probability))). No hard calls, ranking, ties or rounding enter the decision.

| Event | Included cycles | Mean limit | Any run limit |
|---|---|---:|---:|
| Correct template s | all | 0.327 | 0.648 |
| Correct phase h | all | 0.156 | 0.251 |
| Clean optical path | true d=0 | 0.057 | 0.098 |
| Correct interfering dye d | true d>0 | 0.0655 | 0.116 |
| Correct physical nucleotide | all | 0.234 | 0.328 |

For the last event include every state whose indexed base equals the true indexed base. For each of 12 hidden runs, average each loss over all included read-cycle pairs with equal weight, including dropped cycles and endpoints. Both dye strata are populated. The mean column bounds the unweighted average of the 12 run means per metric. The last column bounds every individual run mean. Equality passes. Reward is 1 only if all ten bounds and every interface and independence check pass, otherwise 0.

Budget for the entire verifier is 600 seconds including startup, with a 560 second evaluation subprocess limit. Stay within two CPU threads and 3 GiB total memory including verification. No GPU or online training data are available. The tiny smoke input checks layout only and has no statistical significance.
