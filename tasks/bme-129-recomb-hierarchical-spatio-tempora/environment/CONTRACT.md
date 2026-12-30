# Archive recovery contract

## Code and evaluation boundary

Implement both entry points in place. The grader constructs a fresh `models.Encoder().eval()` on CPU for each record.

* `Encoder.reconstruct(self, record)` in `models.py` returns the pair `(blocks, power)`.
* `windows(blocks, mean, sd, width)` in `patch_embed.py` returns the clean sliding Pearson matrices for that width.

Keep each definition line and all bytes before it unchanged, including blank lines. Replace the bodies and append helpers as needed. New local Python modules are allowed. The entire files `rotary.py` and `acquisition.py` are fixed. The grader authenticates the frozen source and uses its own instance for acquisition and scoring. Only the two entry points feed the score. Do not alter the instrument, intercept verification, read grader files, communicate between records or use external inputs. Use reproducible CPU computation, one numerical thread and less than 3 GiB total container memory. The full verification timeout is 600 seconds. The assessment process has a 570 second guard within that budget. There is no speed score.

All record and output tensors are CPU torch.float64. Returned values must be finite. Preserve inputs. Indices start at zero. Run `python3 smoke.py --instrument-only` on the starter or `python3 smoke.py` after implementation. The smoke values exercise shapes only.

## A record

Each archive covers one simulated run of component BOLD fluctuations in percent signal change. The original sequence contains P consecutive packets of L retained samples, in acquisition order. The nominal repetition time is 1.2 s. Censoring may leave irregular intervals. All widths, offsets and differences count retained packets, with no interpolation. N = 16 components are ordered by system. System g contains indices 4g through 4g+3. P is 20–24, L is 5–6 and the archive width W is 4–6. There are K = P-W+1 archive windows. Packet p contains retained sample indices pL through (p+1)L−1. Window t of width d contains packets t through t+d−1 inclusive. Only complete windows are used, without padding or wraparound. You have the entire run, including future samples. No state carries between runs.

The record is a dict with these keys.

| Key | Type or shape | Meaning |
|---|---|---|
| length, width | Python int each | L and W |
| mean, sd | each [P,N] | Exact clean packet means and positive population standard deviations with divisor L |
| pilot | [P,N] | First retained clean sample of each packet plus independent zero-mean Gaussian error |
| pilot_sd | positive Python float | Pilot error standard deviation in percent signal change |
| kernel | [PL,PL] | Positive definite unit-scale temporal covariance from site calibration, indexed by retained sample |
| mixing | [K,N,N] | Leakage from standardized clean components (columns) into measured components (rows) |
| nuisance, motion | each [K,N,N] | Known additive background covariance and covariance per unit residual motion power, in standardized component units squared |
| sigma | positive Python float | Activation noise standard deviation in encoder units |
| fine | [K,16,16] | First-scale archive |
| coarse | [K,8,8,2] | Second-scale archive, channels last |

Clean sources have smoothed broadband and oscillatory low-frequency fluctuations. The calibration describes the covariance of independent, zero-mean Gaussian source traces before subject-dependent amplitude scaling, within-system mixing and changing signed coupling across systems. It includes acquisition gaps. It is neither a measured realization nor the exact empirical covariance of a component. No component identity or sample order changes between fields.

## Measurements

For each complete window beginning at packet t, the clean entry (i,j) is the ordinary Pearson correlation of components i and j over **all** retained samples in that window, centered separately for that window. Both the short and archive windows start at packet zero and advance by one packet. The archive sees the length-W matrices R. It uses a standardized component basis in each window.

The canonical measured correlation stack C is the output of `acquisition.scanner(R, mixing, nuisance + power[:,None,None] * motion)`. Power is an unknown fraction in [0,1] for each archive window. Both covariance terms are positive semidefinite. The reported blocks and windows describe clean components before leakage, nuisance or motion.

The archive uses locally oriented component maps. For each window t, each adjacent pair (2q,2q+1) shares one unknown polarity, independently drawn with equal probability from −1 and +1 across q and t. Let s[t,i] denote the polarity of component i. The archive encoder input at (t,i,j) is C[t,i,j] times s[t,i] times s[t,j]. This convention applies **after** the scanner, only at the encoder input. No polarity changes apply to the packet statistics, pilots, calibration or requested outputs. A simultaneous reversal of all signs in a window has no effect. You need not report polarities.

Call the frozen encoder on the entire oriented stack in chronological order, starting at index zero, to define the two noiseless archive arrays. The supplied source defines all scan boundaries, weights, phases and patches. Each scan starts from zero in its own direction. The second scale uses nonoverlapping 2 by 2 spatial patches starting at (0,0) with no padding and retains the same time index. Coarse indices are patch indices, with row and column in the same order as at the fine scale. There is no independent restart at a polarity change. Each retained scalar receives independent zero-mean Gaussian noise of standard deviation sigma. NaN marks an erasure. Opposite sides of a matrix are separate measurements.

For evaluation of missing entries the target is a **canonical re-encoding**. This is the noiseless output of the same encoder on C without the local sign changes, at exactly the scalar indices erased in the archive. The verifier uses the submitted archive matrices and power to construct the corresponding canonical prediction.

### Acquisition envelope

Pilot error SD is 0.24 percentage points. Activation error SD is 0.0204–0.0272. Independent base retention probabilities are 0.15–0.24 for fine scalars and 0.52 for coarse scalars. Some recordings also lose regularly spaced rows or have both retention probabilities divided by 1.8 for two consecutive windows. A lost row removes all its columns and channels. For a two-window dip the first affected index is the floor of the burst center. Masks in the record specify the actual losses. These probabilities describe sampling before those losses, with no fixed count. At least one scalar is missing overall.

The first retained sample defines time zero. Successive separations are 1, 2 or 3 nominal repetitions with probabilities 1−q, 3q/4 and q/4 respectively, where q is 0.04–0.11 per run. The first sample has no preceding interval. All reported arrays use retained order, even across a gap. The supplied kernel combines a slow Gaussian covariance (scale 5 repetitions, weight 0.24–0.46) with a complementary Gaussian-envelope oscillation (period 7–11, coherence scale 11–23 repetitions), plus a short Gaussian term (scale 1.4, weight 0.008) and white variance 0.0008. Gaussian scale is the standard deviation in the lag coordinate. Component amplitudes range from 0.6 to 1.4 before accounting for shared activity. Within-system loadings span 0.53–0.86. Some systems share a further source with changing relative sign.

Mixing interpolates between identity and a fixed permutation with leakage fraction at most 0.34. Background covariance includes an isotropic floor of 0.05 and two unit-scale Gaussian spatial profiles with total outer-product weight 0.12–0.31. Motion has a separate Gaussian spatial profile normalized to unit RMS over the 16 entries. The same profile outer product is used throughout a run, with weight 2.4–3.5 before multiplication by power. Motion power is a dimensionless fraction of that calibration. A quiet floor independently uniform on [0.012,0.048] per archive window is augmented by one Gaussian-shaped burst with peak increment 0.53–0.90, standard deviation 1.0–1.9 archive steps and real center between indices 1 and K−2. Sample the burst at integer window starts with no boundary renormalization. Neither the motion profile nor the burst clock changes under a local polarity reversal. The supplied calibration tensors specify each run exactly.

## Physical consistency

* `blocks` is [P,N,N]. Each matrix estimates the within-packet Pearson correlations of L clean samples. It must have rank at most L-1, counting eigenvalues of the symmetric part strictly above 1e-7.
* `power` is [K] and must lie in [0,1] inclusive.
* For width d in {2,W}, `windows` returns [P-d+1,N,N]. Each value must agree within absolute 1e-7 with the Pearson result implied by the submitted blocks and given packet means and standard deviations. Equivalently this is the result for any clean samples realizing those packet statistics. All dL samples have equal weight.
* For blocks and both returned window stacks, entry magnitudes must be at most 1+1e-7, maximum absolute transpose difference and diagonal error from one at most 1e-7, and the minimum eigenvalue of the symmetric part at least −1e-7.

## Binary grading

Twelve deterministic regimes have equal weight. For one regime let S and A be submitted short and archive matrices minus their clean sample truths. RMS means square root of the arithmetic mean of squared entries, with every listed index combination equally weighted. All correlation scores are dimensionless. For the three individual limits marked × F, define F = 1.25 if WL > 30 and F = 1 otherwise using that run’s archive width and packet length. The allowance for short-window errors increases when the encoder averages over more than 30 retained samples. All pooled scores use the original unscaled errors.

| Error | Per-regime definition | Pooled limit | Every regime limit |
|---|---|---:|---:|
| Short | RMS of S over all t and i < j | 0.0271 | 0.036 × F |
| Archive | RMS of A over all t and i < j | 0.0081 | 0.0101 |
| Change | RMS of S[t+1] − S[t] over all adjacent pairs and i < j, per packet | 0.03205 | 0.045 × F |
| System | For each t and system pair g ≤ h take the mean S[t,i,j] over i in g and j in h excluding i=j. RMS over t and those ten means | 0.012 | 0.015 × F |
| Missing | RMS in encoder units of predicted minus true canonical activations over all erased scalar entries of both arrays pooled together. Both use the canonical convention above | 0.0115 | 0.0171 |
| Motion | RMS of sqrt(submitted power) − sqrt(actual power) over K windows, in normalized artifact amplitude | 0.00262 | 0.00412 |

For each row the pooled statistic is the RMS of the twelve per-regime scores. Scores use float64 without rounding. There is no ranking or tie-breaking. All six pooled limits and every individual limit are inclusive. Reward is 1.0 only when the interface, frozen source, physical constraints and all quantitative limits pass. Any failure earns 0.0.
