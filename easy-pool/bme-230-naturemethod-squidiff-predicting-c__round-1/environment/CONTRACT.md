# Longitudinal pooled transcript panels

## Scope and entry points

Each well contains three labeled lineages. Aliquots represent the lineages at successive visits. Cell identity means lineage slot within well, with no permutation freedom. All expression values are synthetic. The paired anchors are calibration data, not observations at the first and last visits. Kinetic state and capture bias are unobserved. Reconstruct their probability distributions using the complete record, including future visits. This is offline estimation. Report all estimates in physical well order. Only the pulse reader has uncertain registration.

Only change the bodies of these three existing methods. Local imports and nested helpers are allowed. The verifier compares the rest of the syntax trees to the originals and checks engine.py and frozen.npz byte for byte. The engine runs under torch.no_grad() with the model in evaluation mode. Use the supplied CPU modules and weights. For each batch the encoder forward pass and both directions of the sampler must actually execute. No file, process, network, verifier or interpreter manipulation, replacement model, hardcoded answers or data outside the given inputs and weights. Keep results deterministic. Run on two CPU cores. A single worker has a peak RSS limit of 2048 MiB and a 400 second wall limit including startup for all batches. The whole verifier has 600 seconds.

* In network.py, EncoderMLPModel.trajectory_codes(start, finish, levels) receives two CPU float32 tensors [3N,24] and levels=11. Return a CPU float32 tensor [3N,11,60]. Row 3n+c is lineage c in well n. Coordinates at phase 0 and 10 are the supplied encoder's outputs for start and finish respectively. All phases are equally spaced on the straight segment in these coordinates.
* In diffusion.py, GaussianDiffusion.atlas(model, start, codes) receives the model, the same flattened starts and the codes above. Return a CPU float32 tensor [3N,11,24] in nonnegative natural log(1 + normalized abundance) units. The exact calibration convention is below.
* In diffusion.py, GaussianDiffusion.resolve(profiles, batch) receives the atlas reshaped as a NumPy float64 array [N,3,11,24] and the dictionary below. Return a pair of floating NumPy arrays (cell, capture) shaped [N,T,3,11,2] and [N,T,3]. The last two cell axes form **one joint distribution** over phase and activity. The last capture axis is one distribution over instrument modes. Return probabilities. Do not mutate inputs.

## Atlas calibration

The trusted atlas uses the schedule in engine.load(). Clock indices j=0,...,12 correspond to original network times 40j. Every model evaluation uses that original time per row as an int64 tensor, with the semantic coordinates supplied as z_mod. The clock methods themselves take compressed int64 indices j. Use their default nonnegative clean estimate, no auxiliary functions, no random component and no clipping to a unit interval.

A source profile occupies clock index 0 exactly as given. Its detail code at index 12 is defined by the supplied ddim_reverse_sample transitions from j to j+1 under its phase-0 coordinates. There is no transition out of index 12 toward higher noise. For every phase, the reconstructed profile is the clean endpoint of the supplied ddim_sample transitions from that same detail code under that phase's fixed coordinates. Include the transition at j=0 to the clean boundary. The transition state is the returned sample. The phase-0 profile also goes through this calibration. No row renormalization, padding, interpolation of output genes or resampling of noise applies. The two clocks, maturation phase and sampling index, are independent of visit number.

## Plate and data types

Indices start at zero. N is the number of wells (1–12), T the number of visits (1–10), K the number of transcript channels (1–24), Q the integer supply per well (1–10) and R = Q+1. Shapes of y and accept determine these dimensions. The batch contains the following NumPy arrays. Anchors are float32. Panel, y, meter, pulse and window are int64. The rest are float64. Inputs are finite.

| Key | Shape | Meaning |
|---|---|---|
| start, finish | N,3,24 each | Paired log(1 + normalized abundance) reference profiles |
| prior | N,3,22 | Lineage distributions before visit 0 |
| initial | 3 | Valve distribution before visit 0 |
| step | T,3,22,22 | Base probabilities indexed by visit, lineage, old and new state |
| switch | T,3,3 | Valve probabilities indexed by visit, old and new mode |
| accept | T,R,3,8 | Positive relative uptake weights by visit, spent units before the visit, old mode and new activity pattern |
| mix | T,3,3 | Fractions by visit, new mode and lineage |
| panel | T,K | Distinct gene indices 0–23 within each visit |
| gain | T,K | Positive expected counts per normalized abundance unit |
| background | T,K | Positive ambient means |
| y | N,T,K | Nonnegative transcript counts in physical well order |
| meter | N,T | Cumulative units spent through this visit, or −1 for no reading |
| signal | T,R,3,3,2,8,2 | Positive pulse means by visit, previous spend, old mode, new mode, residue flag, new activity pattern and color |
| pulse | N,T,2 | Nonnegative pulse counts in reader order |
| window | T | 1 during a single contiguous handover interval, 0 otherwise |
| routing | N,N | Nonnegative relative weights by physical well and reader row, at most four positive entries per physical well |

Each last axis of prior, initial, step, switch and mix sums to one and has nonnegative entries. The tables specify the full model, including the behavior at phase 10. Phase reversals are allowed. The supplied records have positive joint probability.

## Dynamics and metering

The following law applies independently to each physical well before registration of the observations. The lineage state index is 2p+v with phase p in 0–10 and activity v in {0,1}. Activity denotes consumption of one unit of medium during the visit. It need not coincide with phase advancement. At entry the three lineage states and the valve mode are mutually independent draws from prior and initial, with zero previous spend. Entry activities affect the first transition and residue only.

At **every** visit t, including visit 0, let s be the old triple of lineage states, m the old valve mode and r the cumulative spent units before this visit. For a possible new triple d define

    v_c = d_c mod 2
    b(d) = 4 v_0 + 2 v_1 + v_2
    a(d) = v_0 + v_1 + v_2
    F(d) = 1{r + a(d) ≤ Q} accept[t,r,m,b(d)] ∏_c step[t,c,s_c,d_c].

The probability of d and new mode j given this history is

    switch[t,m,j] F(d) / (Σ_e F(e)).

The denominator ranges over all triples e at this particular old state, mode, spend and visit. It is positive for all such inputs. Spend becomes r + a(d) irreversibly. The next visit starts from d, j and this updated spend. A nonnegative meter entry observes the updated spend exactly. The final visit is always metered. Readings are observations of this process and have no effect on its transition probabilities.

## Detectors and registration

Conditional on the complete paths and reader assignment, all counts are independent Poisson observations, including zeros. A Poisson count k of mean μ has probability exp(−μ) μ^k / k!. Let X be the calibrated atlas. In physical well n at visit t the mean of y[n,t,k] for g = panel[t,k] is

    background[t,k] + gain[t,k] Σ_c mix[t,j,c] expm1(X[n,c,floor(d_c/2),g]).

The previous valve mode m identifies the lineage whose residual activity contributes to the pulse reader. The residue flag is h = s_m mod 2. The two means for the current physical pulse are

    signal[t,r,m,j,h,b(d),:].

One bijection π from physical wells to reader rows applies throughout the handover. It is drawn independently of the paths, with probability proportional to ∏_n routing[n,π(n)] over all bijections. At least one such product is positive. For well n the pulse is stored at pulse[π(n),t,:] when window[t] is 1 and pulse[n,t,:] otherwise. All other arrays retain their listed indexing.

The target for cell[n,t,c,p,v] is the conditional probability of d_c = 2p+v. The target for capture[n,t,j] is the conditional probability of the new valve mode j. Both condition on all supplied observations across all visits and wells, including uncertainty in the assignment. Each batch is a separate plate.

## Hard requirements

* The supplied encoder forward pass, reverse sampler at indices 0–11, forward sampler at indices 0–12 and network at the corresponding original times must run on every batch as specified above. The verifier checks calls and the complete atlas against a separate float32 calibration. Every atlas value must be finite, nonnegative and within 0.0002 absolute error.
* All reported probabilities must be finite in [0,1]. Each joint distribution over the last two cell axes and each distribution over the last capture axis must sum to 1 within 0.00001 absolute error.
* At each metered (n,t), the absolute difference between meter[n,t] and Σ_{u=0..t,c,p} cell[n,u,c,p,1] must be at most 0.00001.
* Repeated identical inputs must give bitwise reproducible numerical values. The verifier includes unscored interface and boundary batches, an identical-input replay and a direct resolve input immutability check. Hard requirements also apply to those batches. Any protected edit, violation, exception or timeout gives zero.

## Conditional scores

The six scored regimes have equal weight. Scores integrate outcome uncertainty under the complete conditional law above, including the unknown bijection. Each loss is the conditional expectation of the following score, averaged uniformly over wells and visits and also over lineages for all scores except capture. For each lineage write P for its submitted joint distribution, q for its phase marginal and (p,v) for the random true state. H denotes the submitted valve distribution and j the random true mode. X uses the trusted calibration for this well and lineage.

* Expression is the mean over all 24 genes g of (Σ_i q[i] X[i,g] − X[p,g])².
* Phase is Σ_{k=0..9} (Σ_{i≤k} q[i] − 1{p≤k})².
* Activity is (Σ_i P[i,1] − v)².
* Capture is Σ_{k=0..2} (H[k] − 1{j=k})².
* State is −ln(max(10⁻¹², P[p,v])).

For regime r and score s, let L[r,s] be this loss and B[r,s] the same loss evaluated with the exact conditional distributions in place of the submissions, including the same logarithm floor. B is positive on scored plates. The reference uses float64 probability calculations with the calibrated atlas. Each regime ratio is L[r,s]/B[r,s]. The pooled ratio is Σ_r L[r,s] / Σ_r B[r,s]. Ratios allow different amounts of intrinsic ambiguity across panels. Comparisons use unrounded values.

| Score | Pooled maximum | Maximum in every regime |
|---|---:|---:|
| Expression | 1.24 | 1.30 |
| Phase | 1.24 | 1.30 |
| Activity | 1.24 | 1.30 |
| Capture | 1.24 | 1.30 |
| State | 1.24 | 1.30 |

Reward is 1 exactly when all hard requirements hold and every ratio is at or below its maximum. Otherwise it is 0.
