# Mixed-array telemetry contract

## Scope and entry points

Each invocation represents a separate two-second synthetic recording. The task is offline. Both methods can use the entire current recording. No state, data or timing information from other invocations may be used. This benchmark is for signal reconstruction research only.

Complete the existing instance methods inside the two edit regions. Keep everything else byte-identical, including the boundary comments. Use UTF-8 and the original line endings. Each region starts with its original four-space-indented `def recover(` or `def pack(` line (blank lines and comments may precede it) and contains just that method with the exact positional arguments shown below, no defaults and no decorators. Put imports and helpers inside the methods. The verifier assembles a fresh worker from these regions and the installed modules. Other files will have no effect. The worker runs without root privileges. Use deterministic CPU computations with the installed Python libraries, no files, network, subprocesses, printing or changes to the runner, calibration or decoder. Do not mutate inputs. Each worker response has a 30 s timeout including startup on the first call. Peak worker resident memory must be at most 3072 MiB. The suite has a 600 s overall timeout on two CPU cores with 4096 MiB container memory and no GPU. The agent time limit is 3600 s.

* `spatial.BackWardSolution.recover(self, p)` returns a finite NumPy float64 array Z of shape (16,T). It estimates the clean source currents J. The absolute value of every estimated current must be at most 10.
* `codec.RVQ.pack(self, p, z)` receives the same dictionary and a copy of Z. Return a NumPy int64 array of shape (16,T/8,4). The receiver decodes **only** these words. No other data from the encoder enter the receiver.

The worker calls both methods via `run.run(p)`. Array order is fixed for each recording. Indices start at zero. T = 512 with sampling times t/256 seconds for t = 0 through 511. C = 64 sensors. The single unscored smoke fixture uses smaller arrays and need only preserve the interfaces.

## Calibration and recording

All dictionary values are NumPy arrays, with scalars represented by zero-dimensional arrays in the worker. Values are float64 unless marked otherwise. Each source unit represents one standard deviation of the calibrated current process, not an absolute dipole moment. Each channel uses its own dimensionless acquisition scale throughout, including its noise and reference. The common reference for each type uses that same scale.

| Key | Shape | Meaning |
| --- | --- | --- |
| x | C,T | Recorded field, with numeric zero at missing entries |
| valid | C,T bool | True exactly where a sample was delivered |
| kind | C int64 | 0 scalp potential, 1 axial field difference, 2 magnetic field |
| query, gain | C,34 and C | Fixed calibrated sensor signatures and positive scales for the installed receiver |
| L | C,16 | Signed instantaneous field per source unit, supplied by the runner using device.field(query,gain) |
| tap | C | Delayed fraction between 0 and 0.5 |
| lag | C int64 | Positive delay in samples, at most 4 |
| sigma | C | Positive background noise standard deviation |
| psd | 16,T | Prior variance of each real orthonormal cosine coefficient, in squared source units |
| pairs | 4,2 int64 | Four ordered pairs of distinct, entirely absent leads, matched by kind within each pair. All eight indices are different |
| start | scalar int64 | First sample of the requested interval, a multiple of eight in [0,384] |
| budget | scalar int64 | Maximum total optional bytes, between 1024 and 1536 inclusive |

The coordinate system is already registered. L includes position, orientation, sensitivity, polarity and the clean within-type mean reference of the full array. No channel ordering by position is implied. Its rows follow x and its columns follow J and psd with no permutations. Geometry and source orientation can change between recordings. The signatures are internal calibration parameters. The returned L is authoritative.

## Acquisition

The target is the nominal clean field Y = L J. For a delivered sample in calibration interval e, with k = kind[c], the measurement is

    M[c,t] = (1-tap[c]) Y[c,t] + tap[c] Y[c,max(0,t-lag[c])]
    x[c,t] = g[c,e] M[c,t] + a[c,e] r[k,t] + noise[c,t].

Memory uses the true earlier field even across losses and range switches. It never wraps or crosses recording boundaries. A switch changes the sensitivity of the field path g and the common reference coupling a. Both act after memory. The input named `gain` belongs to the nominal field calibration. It stays fixed.

Two or three unlogged switches affect all types simultaneously. Each calibration interval lasts at least six complete 16-sample blocks. Switches occur at block boundaries measured from sample zero. Neither switch count nor locations are given. Each path has a separate mismatch per sensor and interval. For each path, draw independent uniform deviations in [−b,b], subtract their arithmetic mean over the connected leads of the same kind in that interval and add one. Connected means delivered at least once **anywhere in the recording**, even if temporarily missing throughout that interval. The half-widths are fixed within a recording, in [0.20,0.31] for g and [0.08,0.20] for a. The resulting positive factors each average one per connected type and interval. The factors of entirely absent sensors have no role.

Each unknown reference r is shared within type before coupling. It contains a slow sinusoid (0.3–1.8 Hz), random walk and independent broadband Gaussian fluctuations. Its value can change at every sample. The sinusoid amplitude ranges from 2.5 to 15, the walk has Gaussian increments with standard deviation 0.08 times that amplitude, and the broadband standard deviation ranges from 1.5 to 9. Neither references nor mismatch belong in Y. The requested interval is an external playback request. It places no condition on source amplitude or on switch locations.

J has independent, zero-mean Gaussian coefficients with the supplied variances in the orthonormal type-II discrete cosine transform along time (SciPy `dct(..., type=2, norm="ortho")`). Bin k has frequency k/4 Hz. Variance zero means the coefficient vanishes. Variances sum to T per source. There is no sample-wise normalization of J. The bands may overlap. No periodic extension or window applies to this definition.

There are 16 entirely absent channels. Remaining losses and contact faults are aligned to disjoint blocks of 16 samples starting at t = 0. Background noise is independent centered Gaussian with standard deviation sigma[c] in [0.025,0.098]. Faults add independent centered Gaussian samples with a shared additional standard deviation for one sensor block. The additional deviation ranges from 0.5 to 2 in field units. Faults affect fewer than half of delivered blocks in a recording and need not be isolated in time. The mask identifies erasures only. At least two sensors of each type deliver each block. The fully absent set H consists of exactly those rows with no true mask entries.

## Packet and hard limits

Packet (s,b) describes source s at samples 8b through 8b+7 inclusive. No windowing, overlap, padding or prediction. Stages 0 and 1 are required bytes. Stages 2 and 3 are optional bytes, with stage 3 permitted only if stage 2 is present. A byte is an integer from 0 through 255 inclusive. Use exactly -1 for each absent stage. Each transmitted optional byte costs one unit regardless of value. Sum these costs across every source and packet in this recording. It must not exceed budget. Mandatory bytes and framing have separate capacity. Unused capacity cannot carry over.

The installed decoder adds one signed contribution for each present stage. At intra-packet sample i it uses bit i, least significant first. A set bit contributes the positive stage gain and a clear bit its negative. Gains in stage order are 1.6, 0.8, 0.4 and 0.2. Missing stages contribute zero. The authoritative implementation is `RVQ.decode` with a CPU int64 tensor. Its float32 sum is promoted to float64 for the field projection. The result is the decoded current Q. No nearest-entry condition or tie rule is imposed on the encoder. Any legal words are accepted subject to all scores.

## Evaluation

Eight equally weighted regimes each contain ten independent recordings. They vary geometry, source spectrum, front-end mismatch, range changes, acquisition response, noise, faults, losses and capacity. The regime identity and random draws are private. Every error below is computed per recording using the nominal calibration. Define P = L Q, where Q is decoded from the submitted words. MAE means mean absolute entry and RMS means square root of mean squared entry. Entries have equal weight, including erased positions. Use float64 except for the decoder and window generation specified here.

| Error per recording | Pooled maximum | Maximum for each regime |
| --- | ---: | ---: |
| RMS(Z − J) | 0.068 | 0.088 |
| RMS of L(Z − J) restricted to rows H | 0.0575 | 0.074 |
| MAE(P − Y) | 0.183 | 0.190 |
| MAE of abs(F(P)) − abs(F(Y)) | 0.106 | 0.113 |
| MAE of D(P) − D(Y) | 0.060 | 0.068 |

F multiplies each full row by `torch.hamming_window(512, periodic=True, dtype=torch.float32)` then takes `torch.fft.rfft` along time with length 512 and `norm="ortho"`. Include all 257 bins, DC through Nyquist, without doubling. Absolute values inside the spectral error are complex magnitudes.

For pair index h with (i,j) = pairs[h] and u = 0 through 127, the normalized differential trace is

    D(V)[h,u] = (V[i,start+u] − V[j,start+u]) / ||L[i,:] − L[j,:]||₂.

The denominator is strictly positive. Count all 512 entries of these four traces. The full-field and spectrum errors also include the entire requested interval.

Average the ten recording errors for each regime, then take the arithmetic mean of the eight regime averages for each pooled error. Compare without rounding. Equality passes. After a complete regime the verifier may report 0.0 early if the same pooled calculation with zeros for every outstanding regime already exceeds any pooled maximum. All errors are nonnegative. No early pass is possible. Three additional boundary recordings check hard limits and purity only. A recording is repeated in a fresh process and after the scored batch. Words must agree exactly and Z must agree within absolute and relative tolerances of 1e-11 each. Reward is 1.0 exactly when both methods are present, all interface, isolation and hard constraints hold on every call and all five pooled and forty regime comparisons pass. Otherwise reward is 0.0.
