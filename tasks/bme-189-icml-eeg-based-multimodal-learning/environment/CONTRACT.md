# Two-track physiological replay

## Interface and constraints

The verifier imports `nets.HMultimodalNet.HMultimodalNet` on CPU in inference mode (gradients disabled, deterministic PyTorch operations, two threads). Edit only the bodies of these three methods. The verifier checks the syntax tree of the supplied model files with those bodies removed. Import any added helper modules locally inside a method. Leave the package initializers and other starter files intact.

* `lib/lorentz/manifold.py` · `CustomLorentz.mid_point(self,x,w=None,eps=1e-8)`
* `nets/HMultimodalNet.py` · `CurvatureAwareCrossAttention.similarity(self,inner_products)`
* `nets/HMultimodalNet.py` · `HMultimodalNet.recover(self,case,bank)`

Each call uses a new model instantiated with `case["curvature"]`. The calibration bank is the tuple of three NumPy float64 arrays from its forward pass on `case["waves"]`. Return a single NumPy int64 array of shape (B,T+1,2). Values are joint motif codes 0 through 26. Column 0 of the time axis is a pre-roll. The two track slots keep their identity across time. Both may contain the same code. Any ties in reconstruction are valid. Swapping entire tracks leaves scoring unchanged. Only output values matter, with no rounding before comparisons.

Use only the supplied data and local numerical code. No hidden-file access, process inspection, test manipulation, external services, model replacement, hardcoded test answers, or cross-record information leakage. Treat the arguments as read-only. Each recording is independent and offline. All its packets, including future packets, are available. No state carries between records or regimes. Use deterministic computation. The suite has 12 regimes, each with B up to 192 and T up to 48. Budget the full verification for 600 s on two CPU cores and keep combined working memory under 3 GiB. No GPU is needed.

## Acquisition law

Arrays in the case dictionary use zero-based indices, float64 except for int64 `delay` and `mask`. Probabilities are categorical along the last axis. All draws are conditionally independent given their stated parents. The calibration arrays are known exactly. No training data or labels are supplied.

| Key | Shape | Meaning |
|---|---|---|
| waves | 3,3,100 | source lead, motif, sample |
| curvature | 3 | positive curvature magnitudes by source |
| y | B,T,3,100 | recorded packets in sensor order |
| gain | B,T,3 | known positive source gains |
| mask | B,T | integer in 0…7, bit m set iff sensor m was received |
| delay | 4,3 | source delay in whole samples, 1…99, by hardware state |
| mix | 4,3,3 | hardware state, output sensor, input source |
| cov | 4,300,300 | positive definite packet noise covariance by hardware state |
| retain | 4,8 | hardware state to mask probabilities |
| p0 | 5 | initial physiological microstate |
| renew | 5,5 | old to new microstate on renewal |
| dwell | 5,4 | durations 1,2,3,4 packets for the entering microstate |
| init | 5,27 | pre-roll code conditional on initial microstate |
| source | 5,27,27 | current microstate, previous code, current code |
| h0 | 4 | hardware state before packet zero |
| contact | 5,4,4 | current microstate, previous hardware state, current hardware state |

The source and nominal sensor order is EEG, EOG, chin EMG. One amplitude unit corresponds respectively to 20, 60 and 10 microvolts. All matrices, signal values and scores already use these scaled units. A code `9*i+3*j+k` selects motif indices (i,j,k) for the three sources. Let W(c,m) be its 100-sample vector on lead m.

At the start of each record the microstate has law `p0`, its duration has law `dwell` for that state, and pre-roll code C[-1] has law `init` for that state. The initial hardware state H[-1] has independent law `h0`. Packet 0 is the first packet of that dwell. At every subsequent dwell boundary the next microstate is distributed according to `renew`, with a new duration conditional on the entering state. The last dwell can be cut off by the end of the record, with no terminal condition. For packet t, H[t] has law `contact` given the active microstate and H[t−1]. Code C[t] has law `source` given the same microstate and C[t−1]. This includes both transitions at t=0. The mask has law `retain` given H[t]. Gains are observed exogenous settings independent of the latent record.

The clean source clock starts at sample zero of C[0], at 100 Hz. Motifs are concatenated without gaps, interpolation, or overlapping endpoints. Sample n of source m in packet t comes from clean absolute index `100*t+n-delay[H[t],m]`, n=0…99. The pre-roll covers indices −100…−1. The same packet gain for m applies on both sides of a motif boundary. The noiseless sensor vector is the current mixing matrix times the three gained source values at that sample. Noise is additive, zero-mean Gaussian with the current full covariance, independently drawn for each packet. Index `100*m+n` is sensor m, sample n. Missing sensors are omitted from the observation and stored as zeros. The mask itself remains observed, including when zero. There is no additional tail packet, clipping, filtering, padding or wraparound.

## Clean calibration

The supplied network defines all filter, initialization, padding, normalization, projection, head and classifier conventions outside the editable methods. Its two-second clean input always consists of complete previous and current motifs in that order, before acquisition effects. Each row e=27*i+j of the bank corresponds to previous code i and current code j. The bank contains directed attention A (729,2,2,3,3) in layer, head, query, key order after the row axis, a fused point Z (729,9), and five signed readouts R (729,5). These are fixed engineering probes without diagnostic interpretation.

A valid point has time coordinate first and positive, with time squared minus the squared spatial norm equal to the manifold's `k` (reciprocal curvature magnitude). The fusion magnitude is the arithmetic mean of the three input magnitudes. Distances are intrinsic shortest-path lengths on this upper sheet, using the ambient spatial dot product minus the time product as metric. `similarity` receives the ambient query-key inner products. Its required value is negative squared intrinsic distance, with the same shape and dtype. Coincident points have zero distance. Treat roundoff beyond the coincident endpoint as coincidence.

For `mid_point`, return the upper-sheet minimizer of the weighted sum of squared intrinsic distances to the input points. The scale of weights is immaterial. With x of shape (N,P,D) and w absent, all P points have equal weight and the result has shape (N,D). For w of shape (N,1,P), the weights are nonnegative with positive total, and output shape is (N,1,D). The call sites use P=2 or 3. Keep CPU float64 throughout. The eps argument does not change the target.

All three bank arrays must have maximum absolute error at most 0.000002 against the calibrated model. Every element must be finite. The existing forward checks must also succeed. Attention must be nonnegative with row sums within 1e−9 of one and diagonal magnitudes at most 1e−9. Final points must have positive time and absolute squared-constraint residual below 1e−7. Scoring uses the returned validated bank.

## Losses

For each packet, each track supplies one edge from its time slots t and t+1. For any table F on edges let D(F) denote the arithmetic mean of its two selected rows. Let U(F) be the conditional expectation of its clean row for (C[t−1],C[t]) under the acquisition law, given that record's entire y, mask, gain and calibration. This full-information target includes all latent uncertainty. In particular, nonlinear features refer to expectations of decoded rows. The pre-roll participates only through edges.

MSE means the arithmetic mean of squared component differences over all records, packets and indicated coordinates in one regime. Wave and gap use the current waveform table F_m(i,j)=W(j,m). For either, divide each squared sample error by the mean square over all 300 entries of waves[m] before averaging. For a general table F, V(F) is the mean across its flattened coordinates of the population variance of each coordinate over the 729 equally weighted rows. Variance uses divisor 729.

| Loss | Definition | Pooled ceiling | Each regime ceiling |
|---|---|---:|---:|
| Wave | normalized MSE of D(F_m) against the actual W(C[t],m) over all leads | 0.205 | 0.260 |
| Gap | normalized MSE of D(F_m) against U(F_m) only for leads m with packet mask bit m clear, pooled over all such samples | 0.0336 | 0.0452 |
| Change | MSE of D(J) against U(J), where J has three indicators of motif change from i to j | 0.0185 | 0.0240 |
| Routing | MSE of D(A) against U(A) divided by V(A), including diagonal entries | 0.0485 | 0.0662 |
| Latent | MSE of D(L) against U(L) divided by V(L) | 0.0353 | 0.0446 |
| Readout | MSE of D(R) against U(R) divided by V(R) | 0.0309 | 0.0384 |

L is the eight-dimensional spatial coordinate vector of the intrinsic logarithm of Z at the fusion origin. For spatial part s and radius r=sqrt(k), its direction is s and its length is r times asinh(norm(s)/r), with zero mapped to zero. Every scored regime has missing samples and strictly positive normalizers. Pooled scores are unweighted arithmetic means of regime scores. Reward is 1.0 exactly when all structural and numerical checks pass and all twelve ceilings hold inclusively. Any failure gives 0.0.
