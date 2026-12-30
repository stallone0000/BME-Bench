# Functional connectivity recovery

This is an offline research phantom. The signal represents fractional BOLD response in percentage points at a reference echo time of 30 ms. A value of 1 means a one percent change. The target is the clean response before regional transit and slice sampling on a common time grid and the signed functional connectivity (FC) of its atlas parcels. There are no diagnostic labels.

## Entry points

The fixed instrument in `acquisition.py` and `experts.py` calibrates three log echoes with a polarity-specific navigator and network gains. These two files must remain byte-for-byte unchanged. Its output is the only measurement supplied to the model. The evaluator calls `acquisition.reconstruct(signal, scan)`. Repair the following methods in the supplied modules. Both classes must be constructible without arguments. The evaluator checks that extraction, both correlation calls and refinement execute through this wrapper. The calibrated masked signal must agree with the simulated readout to maximum absolute error strictly below 1e-10.

* `Connect_gen.Conn_gen.coff(self, signal, scan)` returns `(series, context)`. The complete estimate `series` has shape (T,V), including censored samples. The context may be any in-memory object needed by the refinement stage, including None.
* `Connect_gen.Conn_gen.batch_corrcoef(self, x)` takes (B,N,V) in time-major order within each batch element and returns (B,V,V) temporal Pearson correlations. It is called with (1,T,V) and (5,T/5,V).
* `Connect_gen_f.generator` is callable as a PyTorch module. Its `forward(self, individual, scan, series, context)` returns `(subject, cohort)`. Here `individual` stacks the six preliminary correlations above. Each returned array has shape (6,V,V). Index 0 always refers to the entire scan. Indices 1 through 5 are disjoint consecutive windows in acquisition order, each 40 samples in evaluation. The subject output estimates the correlations of this particular clean run. The cohort output estimates reproducible connectivity in matched independent runs.

The wrapper returns `series, individual, subject, cohort`. All four must be finite NumPy ndarrays of dtype float64, with the stated shapes. Array indices start at zero. Use inputs read-only. Do not access the verifier, other cases, targets or any external services. Process scans independently, deterministically and in memory. An exact replay after intervening scans must produce elementwise identical arrays. All frames within one scan are available together. Helpers may live under /workspace. No alternate script or saved prediction file is evaluated.

## Measurements

Each scored scan has T=200 frames at TR=1 s, V=160 parcels, L=60 event columns, B=12 recruitment blocks, K=14 library members, G=5 slice packets, R=5 vascular territories, Q=9 nuisance channels and six networks. Numeric inputs and outputs are evaluated in double precision. The miniature call has smaller dimensions and arbitrary synthetic input for interface checks only. Arrays use NumPy float64 for real values, int64 for indices and bool for masks. Scalars in the scan dictionary are zero-dimensional float64 arrays. Parcel order is consistent within a scan. All time indices and event indices increase in acquisition order.

| Input | Shape | Meaning |
|---|---|---|
| signal | T,V | Calibrated mixed response in percentage points, zero where censored |
| scan['network'] | V | Network ID per parcel, 0 to 5 for cerebellar, cingulo-opercular, default mode, occipital, frontoparietal and somatomotor, counts 18,32,34,22,21,33 |
| scan['basis'] | T,L | Common-grid temporal response profiles including overlapping tails and undershoots |
| scan['block'] | L | Block ID from 0 through B−1, five successive events per scored block |
| scan['library'] | K,V,V | Positive definite spatial covariances, unit diagonal in squared percentage points |
| scan['gate'] | B,6 | Variance fraction in [0,1] of the first recruitment component by block and network |
| scan['memory'] | L,6 | Event carry coefficient in [0,1) by event and network, zero for event zero |
| scan['mate'] | V | Paired parcel index, a fixed-point-free involution |
| scan['link'] | B,V | Signed coupling coefficient, absolute value below 1, opposite values on paired parcels |
| scan['region'] | V | Vascular territory ID from 0 through R−1 per source |
| scan['persist'] | scalar | Vascular tone persistence in (0,1) |
| scan['response'] | V | Signed background susceptibility response in percentage points per unit tone |
| scan['diversion'], scan['swing'] | scalar each | Mean and modulation of the diverted fraction, with 0 < swing < diversion and diversion + swing < 1 |
| scan['storage'] | scalar | Fraction of reservoir content retained per frame in (0,1) |
| scan['drain'] | V | Downstream destination of each source, a permutation |
| scan['saturation'] | V | Positive signal loss coefficient per squared unit of packet history |
| scan['span'] | scalar | Upper bound of regional transit delay in TR |
| scan['shift'] | V | Slice offset in [0,1) TR of each source |
| scan['index'] | T,V,3 | Three source indices per observed row |
| scan['mix'] | T,V,3 | Nominal partial volume fractions, nonnegative, summing to one |
| scan['slope'] | T,V | Signed fractional transfer per unit packet displacement |
| scan['packet'] | V | Acquisition row's packet ID in 0 through G−1 |
| scan['ar'], scan['sd'] | scalar each | Displacement persistence and innovation standard deviation in normalized displacement units |
| scan['decay'] | G | Spin-history retention per TR in (0,1) |
| scan['sensitivity'] | V | Signed spin-history response per unit history in percentage points |
| scan['nuisance'] | T,Q | Drift, motion and physiology regressors in percentage points |
| scan['sigma'] | T,V | Positive ordinary noise standard deviation in percentage points |
| scan['valid'] | T,V | True for retained rows, which may include spikes |

## Clean response and repeat population

Write n(v) for the network of parcel v. For each block b an ordered pair of distinct library indices is drawn uniformly without replacement within the pair, independently across blocks. Pairs are unknown and can recur. Each event l in b has two independent zero-mean Gaussian atlas vectors U_l and W_l with respective covariances given by these two members. Vectors are fresh for every event and realization. Set a = gate[b,n(v)] and h = memory[l,n(v)]. Each block also draws one independent hidden orientation o[b] uniformly from {−1,1}. Let m(v) = mate[v] and c = o[b] link[b,v]. The paired response mixes the two simultaneous innovations, conserving their combined squared amplitude. Ordered pairs have no rank or tie convention beyond which member receives weight a. The preceding event vector is initially zero. The innovation, coupled recruitment, event amplitude and clean series are

    e[l,v] = sqrt(a) U_l[v] + sqrt(1−a) W_l[v]
    C[l,v] = sqrt(1−c²) e[l,v] + c e[l,m(v)]
    z[l,v] = h z[l−1,v] + sqrt(1−h²) C[l,v]
    X[t,v] = sum_l basis[t,l] z[l,v]

The recurrence continues through block and reporting boundaries. X excludes transit delay and all instrument effects. Frame t refers to t seconds from the first common-grid sample. Each native window j = 1,…,5 includes frames 40(j−1) through 40j−1, without padding or tapering. Event columns are sampled as supplied, with no periodic extension. The subject target is the six temporal Pearson matrices of X. For the cohort target, 24 independent clean runs share the subject's profiles, memberships, gate, memory, library, pairing, link, orientations and ordered pair schedule. For each time range subtract each run's own per-parcel temporal mean over that range. Stack those centered rows from all 24 runs, then normalize each stacked column by its Euclidean norm and take the column Gram matrix. The held-out realizations and the subject's clean X are unavailable to the model.

## Readout order

1. Each source v has one unknown independent transit delay τ_v drawn uniformly on [0,span]. Let Z[t,v] be the linear interpolation of X[:,v] at t−τ_v, with time clamped to [0,T−1]. For a fractional index m+f between adjacent integers, the lower and upper weights are 1−f and f. Next, with s = shift[v], set F[t,v] = (1−s) Z[t,v] + s Z[min(t+1,T−1),v]. At an exact integer use that sample alone, including either clamped endpoint. The two interpolations are successive operations on sampled arrays.
2. Each vascular territory k has an unobserved dimensionless tone P[t,k]. Set P[−1,k] = 0 and start each source reservoir S[−1,v] at zero. For independent standard normal draws ε[t,k], the dynamics with b = persist, ρ = storage, p = P[t,region[v]] and u the unique upstream parcel satisfying drain[u] = v are

       P[t,k] = b P[t−1,k] + sqrt(1−b²) ε[t,k]
       α[t,v] = diversion + swing tanh(p)
       S[t,v] = ρ S[t−1,v] + α[t,v] F[t,v]
       D[t,v] = (1−α[t,v]) F[t,v] + (1−ρ) S[t−1,u]
       H[t,v] = D[t,v] + response[v] p

   This is a discrete transport model for signed contrast in the phantom. Freshly diverted contrast can first emerge on the next frame. Sum over parcels of D[t] + S[t] equals the sum of F[t] + S[t−1]. The simulator checks absolute discrepancy strictly below 1e−10 per frame. The background response lies outside this balance. Unreleased contrast stays in storage at the end. No extra frames are appended.

3. Each packet g has unknown displacement d and history r. Both are zero at t=−1. With independent standard normal draws ξ[t,g] the state at each acquired frame follows

       d[t,g] = clip(ar d[t−1,g] + sd ξ[t,g], −1, 1)
       r[t,g] = decay[g] r[t−1,g] + d[t,g] − d[t−1,g]

   Both vascular and packet state updates include every frame, even fully censored frames. No resets occur at reporting or recruitment boundaries.
4. For observed row v, let g = packet[v], q = slope[t,v] d[t,g] and w = mix[t,v,:] + (−q,q,0). These fractions stay nonnegative and sum to one. Repeated source indices contribute separately. With independent standard normal nuisance coefficients β[j,v] constant throughout the run, the pre-censor readout is

       A[t,v] = exp(−saturation[v] r[t,g]²)
       Y[t,v] = A[t,v] sum_i w[i] H[t,index[t,v,i]]
                + sensitivity[v] r[t,g] + sum_j nuisance[t,j] β[j,v] + sigma[t,v] η[t,v] + spike[t,v]

   Here η is independent standard normal. Unmarked independent spikes occur at a fixed probability within each regime, between 0 and 0.04 per sample. The probability is unavailable to the model. Nonzero spikes have equally likely signs and uniform magnitude from 0.9 to 4 percentage points. All Gaussian draws, transit delays and spike draws are mutually independent conditional on the scan parameters and recruitment schedule, except for the stated spatial covariances.
5. For echo i with relative time te[t,i], the log echo is a common intercept per sample plus te[t,i] times (gain[n(v)] Y[t,v] + polarity[t] navigator[t,v]). The fixed scanner obtains the slope across the three echoes with an intercept, subtracts the signed navigator and divides by the network gain. The model receives Y where valid and zero elsewhere. Censoring can cover individual measurements, complete frames and long network gaps. It acts on acquisition rows. No value of X is defined by zero fill.

## Acquisition envelope

Regimes jointly fix the ordinary noise scale, length of the network outages, impulse rate, delay bound, motion persistence and innovation scale, upper carry bound, partial volume scale, spin retention center, storage, tone persistence, diversion, swing and saturation scale. Only combinations from a fixed ten-row design are tested. All three independent scans in each row share those settings. All scan arrays and latent draws are fresh. There is no input row label or dependence on earlier scans.

Scored profiles have a positive Gaussian lobe followed four frames later by a negative Gaussian lobe. Event centers have spacing 200/60 TR before independent jitter of at most 0.38 TR. Primary widths (standard deviations) are 1.04 to 1.39 TR. Network membership, balanced territory assignments and balanced packet assignments are shuffled independently. Each library member includes a same-network indicator matrix with weight 0.11 and the identity with weight 0.015. The remaining 0.875 is distributed over a factor Gram matrix and a coherent signed mode. Members 0–6 use the Gram matrix alone for this portion. Members 7–13 assign 0.285 to the Gram matrix and 0.59 to the outer product of a vector of independent fair signs. Each factor matrix has 12 independent standard Gaussian coordinates per parcel before row normalization to unit length. Modes and factors are fresh for every member. Pairing and drainage are independent of these labels. Paired links vary by block, while the same drain permutation applies throughout. Source zero is the row parcel, source one is a fixed neighbor at circular distance one or two in supplied order and source two varies per sample. Each mask combines independent sample drops, three complete frames (one endpoint and two interior frames), and four contiguous outages of 4 to 6 frames each per network. Overlapping drops are counted once. Ordinary noise scales vary by sample even within a scan. None of these censoring events resets time or changes the clean target.

## Acceptance

For a time-by-parcel matrix, Pearson correlation is the inner product of the two time columns after each has been centered on its own temporal mean and divided by its Euclidean norm. The preliminary matrices must agree entrywise with that definition on `series` to absolute tolerance 1e-7. A constant time column in any range is invalid. Every absolute series value must be at most 10 percentage points. The reported common-grid series must lie in the supplied response space. The maximum absolute entry of series − basis @ np.linalg.lstsq(basis, series, rcond=None)[0] must be at most 1e-7. Each subject and cohort matrix must have absolute entries at most 1+1e-7, unit diagonal and transpose agreement to maximum absolute error 1e-7, and minimum eigenvalue at least −1e-7 (symmetric eigensolver, lower triangle). Every scan must satisfy all checks.

RMS means square root of the arithmetic mean of squared entries, giving each selected scalar equal weight. In this section let D be subject output minus the six target Pearson matrices of X. Let E be cohort output minus the six pooled repeat targets. Use strict upper triangles for edges. The retained and censored sets select the same (time, parcel) indices on the common grid as in the observation mask, irrespective of mixing. Define A as the V by 6 membership indicator with each column divided by its sum.

| Axis | Error for one scan, smaller is better |
|---|---|
| Retained | RMS of series − X at true entries of valid |
| Censored | RMS of series − X at false entries of valid |
| Run | RMS of edges of D[0] |
| Windows | RMS of all edges of D[1] through D[5] together |
| Change | For j from 1 through 4 square each entry of D[j+1] − D[j] to get M[j]. Take the square root of the mean over all 4 × 6 × 6 entries of Aᵀ M[j] A. This weights ordered network pairs equally, including within-network pairs and diagonal parcels |
| Cohort | RMS of all edges of E[0] through E[5] together |

Each of ten hidden acquisition regimes contains three scans. For every axis take the RMS of the three scan errors for each regime. The pooled error is the RMS of the ten regime errors. All six pooled limits and all 60 regime limits are inclusive and mandatory. No rounding before comparison. The model receives no regime label. The verifier can fail early after one scan from every regime if even assigning zero error to every remaining scan would exceed any limit. Otherwise it scores all 30 scans and then replays the first scan once for the equality check only.

| Regime | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|
| R01 | 0.084857 | 0.109993 | 0.017243 | 0.040268 | 0.056392 | 0.071359 |
| R02 | 0.092739 | 0.130980 | 0.019770 | 0.046620 | 0.064238 | 0.074381 |
| R03 | 0.103249 | 0.128625 | 0.020439 | 0.048271 | 0.068019 | 0.072084 |
| R04 | 0.089537 | 0.121608 | 0.018484 | 0.043597 | 0.061078 | 0.072203 |
| R05 | 0.092342 | 0.117768 | 0.018600 | 0.043838 | 0.061503 | 0.073725 |
| R06 | 0.103311 | 0.132003 | 0.021309 | 0.050539 | 0.070240 | 0.074753 |
| R07 | 0.103843 | 0.138907 | 0.021922 | 0.051422 | 0.071725 | 0.073905 |
| R08 | 0.097822 | 0.131128 | 0.020290 | 0.048143 | 0.067354 | 0.074387 |
| R09 | 0.103086 | 0.132034 | 0.021755 | 0.050823 | 0.070901 | 0.074811 |
| R10 | 0.100989 | 0.138757 | 0.021165 | 0.050365 | 0.070440 | 0.073424 |
| Pooled | 0.097396 | 0.128484 | 0.020154 | 0.047528 | 0.066383 | 0.073515 |

Every comparison uses the supplied ordering. There is no ranking or preference among tied valid estimates. The score is binary. Any failed check, exceeded limit, exception or timeout yields 0.0. Meeting all requirements yields 1.0. Use CPU only, at most two cores, and stay within 1.75 GiB total including evaluation. The verifier samples container anonymous plus shared memory every 0.2 s (summed process RSS if cgroup statistics are unavailable), failing above 1,879,048,192 bytes. The verifier allows 570 seconds for the entire evaluation inside a 600-second outer timeout. The supplied image has Python 3, NumPy, SciPy and CPU-accessible PyTorch. The single miniature `python3 smoke.py` example checks the call and returned array schema and finiteness only.
