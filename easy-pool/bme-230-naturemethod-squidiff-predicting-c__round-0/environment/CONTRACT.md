# Longitudinal pooled transcript panels

## Scope and entry points

Each well contains three labeled lineages. Aliquots represent the lineages at successive visits. Cell identity means lineage slot within well, with no permutation freedom. All expression values are synthetic. The paired anchors are calibration data, not observations at the first and last visits. Kinetic state and capture bias are unobserved. Reconstruct their probability distributions using the complete record, including future visits. This is offline estimation. Wells are independent conditional on the supplied tables.

Only change the bodies of these three existing methods. Local imports and nested helpers are allowed. The verifier compares the rest of the syntax trees to the originals and checks engine.py and frozen.npz byte for byte. The engine runs under torch.no_grad() with the model in evaluation mode. Use the supplied CPU modules and weights. For each batch the encoder forward pass and both directions of the sampler must actually execute. No file, process, network, verifier or interpreter manipulation, replacement model, hardcoded answers or data outside the given inputs and weights. Keep results deterministic. Run within 3 GiB total and two CPU cores. A single Python worker processes all regimes with a 530 second limit inside a 600 second verifier.

* In network.py, EncoderMLPModel.trajectory_codes(start, finish, levels) receives two CPU float32 tensors [3N,24] and levels=11. Return a CPU float32 tensor [3N,11,60]. Row 3n+c is lineage c in well n. Coordinates at phase 0 and 10 are the supplied encoder's outputs for start and finish respectively. All phases are equally spaced on the straight segment in these coordinates.
* In diffusion.py, GaussianDiffusion.atlas(model, start, codes) receives the model, the same flattened starts and the codes above. Return a CPU float32 tensor [3N,11,24] in nonnegative natural log(1 + normalized abundance) units. The exact calibration convention is below.
* In diffusion.py, GaussianDiffusion.resolve(profiles, batch) receives the atlas reshaped as a NumPy float64 array [N,3,11,24] and the dictionary below. Return a pair of floating NumPy arrays (cell, capture) shaped [N,T,3,11,2] and [N,T,3]. The last two cell axes form **one joint distribution** over phase and activity. The last capture axis is one distribution over instrument modes. Report probabilities, not logits. Do not mutate inputs.

## Atlas calibration

The trusted atlas uses the schedule in engine.load(). Clock indices j=0,...,12 correspond to original network times 40j. Every model evaluation uses that original time per row as an int64 tensor, with the semantic coordinates supplied as z_mod. The clock methods themselves take compressed int64 indices j. Use their default nonnegative clean estimate, no auxiliary functions, no random component and no clipping to a unit interval.

A source profile occupies clock index 0 exactly as given. Its detail code at index 12 is defined by the supplied ddim_reverse_sample transitions from j to j+1 under its phase-0 coordinates. There is no transition out of index 12 toward higher noise. For every phase, the reconstructed profile is the clean endpoint of the supplied ddim_sample transitions from that same detail code under that phase's fixed coordinates. Include the transition at j=0 to the clean boundary. The transition state is the returned sample. The phase-0 profile also goes through this calibration. No row renormalization, padding, interpolation of output genes or resampling of noise applies. The two clocks, maturation phase and sampling index, are independent of visit number.

## Batch model

All axes are zero-based, all ranges inclusive. N is 1–320, T is 1–12, and K is 1–24 panel channels. Every regime has the same number of wells and visits. The dimensions follow from y. The dictionary contains only these arrays. Table entries other than the float32 anchors and int64 panel and counts are float64.

| Key | Shape | Meaning |
|---|---|---|
| start, finish | N,3,24 each | Paired log(1 + normalized abundance) anchors in fixed gene order |
| prior | N,3,22 | State probabilities immediately before visit 0 |
| initial | 3 | Capture probabilities immediately before visit 0 |
| step | T,3,22,22 | Lineage transition probabilities by visit, lineage, old state, new state |
| switch | T,3,3 | Capture transition probabilities by visit, old mode, new mode |
| mix | T,3,3 | Fractions by visit, current mode, lineage, each row sums to one |
| panel | T,K | Integer gene indices 0–23 in detector order, distinct within visit |
| gain | T,K | Positive expected counts per normalized abundance unit |
| background | T,K | Positive expected ambient counts |
| y | N,T,K | Observed nonnegative integer counts |

The state index is 2p+v for phase p in 0–10 and activity v in {0,1}. Activity describes the maturation program, not a guarantee of movement. The tables include all endpoint behavior. No terminal state is imposed. All transition matrices are row stochastic, including rows for phase 10. Before the first transition each lineage and the mode are independently distributed as specified. At visit t, all four processes transition independently given their preceding states using the matrices indexed by t. Visit 0 therefore includes a transition. Measurements follow the transition. All time dependence is in the inputs. Even a low-gain visit is observed. There are no missing-value sentinels or unlisted observations. The inputs and weights completely specify the conditional model. No biological prior outside these tables is assumed.

Given the paths, counts are conditionally independent Poisson draws. In well n at visit t and channel k let g=panel[t,k], m be the current mode, p_c the current phase of lineage c and X the atlas. The expected count is

    background[t,k] + gain[t,k] * sum_c mix[t,m,c] * expm1(X[n,c,p_c,g])

The sum runs over all three lineages. Counts are integer observations with no saturation correction. Fractions operate on normalized abundance before the detector adds ambient background.

## Grading

Every atlas value must be finite and nonnegative with absolute error at most 0.0002 against the calibrated float32 model. All probabilities must be finite in [0,1], with each distribution summing to 1 within absolute tolerance 0.00001. No rounding, thresholding, matching, tie-breaking or choice of a most likely class is used by the grader. Invalid shapes, domains, protected edits, missing calls, exceptions or timeouts give zero.

For each well, visit and lineage, let P be the submitted joint distribution, q its phase marginal, p and v the realized phase and activity. Let h be the submitted capture distribution for that well and visit and m the realized mode. X is the trusted calibrated atlas for this well and lineage. All logarithms are natural. All losses are arithmetic means with equal weights.

* Expression loss averages the absolute value of sum_i q[i] X[i,g] − X[p,g] over wells, visits, lineages and all 24 genes, including unmeasured genes.
* Phase loss averages the ranked probability score over wells, visits and lineages. For each distribution it is the sum over j=0 through 9 of (sum_{i≤j} q[i] − 1{p≤j})², without dividing by ten.
* Activity loss averages (sum_i P[i,1] − v)² over wells, visits and lineages.
* Capture loss averages sum_j (h[j] − 1{j=m})² over wells and visits. There is no division by three inside this score.
* State loss averages −log(max(1e-9, P[p,v])) over wells, visits and lineages.

A score of 1 requires every invariant and every limit below. Any failure gives 0. The pooled value is the unweighted mean of the 12 regime losses. The second limit applies separately to each regime. All comparisons use ≤ with no rounding.

| Loss | Pooled limit | Per-regime limit |
|---|---:|---:|
| Expression | 0.080 | 0.106 |
| Phase | 0.390 | 0.525 |
| Activity | 0.146 | 0.201 |
| Capture | 0.0995 | 0.169 |
| State | 1.31 | 1.60 |
