# Mixed-array telemetry contract

## Scope and entry points

Each invocation represents a separate two-second synthetic recording. The task is offline. Both methods can use the entire current recording. No state, data or timing information from other invocations may be used. This benchmark is for signal reconstruction research only.

Complete the existing instance methods inside the two edit regions. Keep everything else byte-identical, including the boundary comments. Use UTF-8 and the original line endings. Each region starts with its original four-space-indented `def recover(` or `def pack(` line (blank lines and comments may precede it) and contains just that method with the exact positional arguments shown below, no defaults and no decorators. Put imports and helpers inside the methods. The verifier assembles a fresh worker from these regions and the installed modules. Other files will have no effect. The worker runs without root privileges. Use deterministic CPU computations with the installed Python libraries, no files, network, subprocesses, printing or changes to the runner, calibration or decoder. Do not mutate inputs. Each worker response has a 30 s timeout including startup on the first call. Peak worker resident memory must be at most 3072 MiB. The suite has a 600 s overall timeout on two CPU cores with 4096 MiB container memory and no GPU. The agent time limit is 3600 s.

* `spatial.BackWardSolution.recover(self, p)` returns a finite NumPy float64 array Z of shape (16,T). It estimates the clean source currents J. The absolute value of every estimated current must be at most 10.
* `codec.RVQ.pack(self, p, z)` receives the same dictionary and a copy of Z. Return a NumPy int64 array of shape (16,T/8,4). Both receivers decode from this one array. No other data from the encoder enter either receiver.

The worker calls both methods via `run.run(p)`. Array order is fixed for each recording. Indices start at zero. T = 512 with sampling times t/256 seconds for t = 0 through 511. C = 64 sensors. The single unscored smoke fixture in smoke.py has C = 12 and T = 32. It checks both interfaces, hard limits and purity only. Its zero field and placeholder calibration are exempt from the recording model. The marker strings must each occur exactly once in their original files. The installed modules are device.py, losses.py, run.py, spatial.py and codec.py. The worker has an empty read-only working directory and imports these staged modules. Normal Python library loading is allowed. Array values, keys and shapes must be preserved. Both standard output and standard error must remain empty.

## Calibration and recording

All dictionary values are NumPy arrays, with scalars represented by zero-dimensional arrays in the worker. Values are float64 unless marked otherwise. Each source unit represents one standard deviation of the calibrated current process, not an absolute dipole moment. Each channel uses its own dimensionless acquisition scale throughout, including its noise and reference. The common reference for each type uses that same scale.

| Key | Shape | Meaning |
| --- | --- | --- |
| x | C,T | Recorded field, with numeric zero at missing entries |
| valid | C,T bool | True exactly where a sample was delivered |
| kind | C int64 | 0 scalp potential, 1 axial field difference, 2 magnetic field |
| query, gain | C,34 and C | Fixed calibrated sensor signatures and positive scales for the installed receiver |
| L | C,16 | Signed instantaneous field per source unit, supplied by the runner using device.field(query,gain) |
| jac | 3,C,16 | Calibrated derivative of the clean lead field with respect to head displacement in helmet coordinates, per unit helmet radius |
| aux | 2,T | Synchronous artifact monitors in unit RMS scales |
| tap | C | Delayed fraction between 0 and 0.5 |
| lag | C int64 | Positive delay in samples, at most 4 |
| sigma | C | Positive background noise standard deviation |
| psd | 16,T | Prior variance of each real orthonormal cosine coefficient, in squared source units |
| pairs | 4,2 int64 | Four ordered pairs of distinct, entirely absent leads, matched by kind within each pair. All eight indices are different |
| start | scalar int64 | First sample of the requested interval, a multiple of eight in [0,384] |
| budget | scalar int64 | Maximum total optional bytes, between 1024 and 1536 inclusive |

The coordinate system is already registered. L includes position, orientation, sensitivity, polarity and the clean within-type mean reference of the full array. No channel ordering by position is implied. Its rows follow x and its columns follow J and psd with no permutations. Geometry and source orientation can change between recordings. The signatures are internal calibration parameters. The returned L is authoritative.

## Acquisition

The target is the nominal clean field Y = L J. This is the field at zero displacement. The acquisition uses a local linear head movement calibration. Scalp electrodes move with the head, so jac vanishes on kind 0. Magnetic sensors are fixed in helmet coordinates. For sample t let b = floor(t/16), k = kind[c] and e be the calibration interval. With d the unobserved three-component displacement, define

    V[:,t] = Y[:,t] + sum_i d[i,b] (jac[i] @ J[:,t])
    M[c,t] = (1-tap[c]) V[c,t] + tap[c] V[c,max(0,t-lag[c])]
    x[c,t] = g[c,e] M[c,t] + a[c,e] r[k,t] + sum_j w[c,e,j] aux[j,t] + noise[c,t].

The x equation applies only where valid is true. Indices i and j run over all three axes and both monitors respectively. Memory uses the earlier displaced field with its own earlier pose even across losses, movement and range switches. It never wraps or crosses recording boundaries. A switch changes the sensitivity of the field path g and the common reference coupling a. Both act after memory. The input named `gain` belongs to the nominal field calibration. It stays fixed.

Two or three unlogged switches affect all types simultaneously. Each calibration interval lasts at least six complete 16-sample blocks. Switches occur at block boundaries measured from sample zero. Neither switch count nor locations are given. The g and a paths each have separate mismatch per sensor and interval. For each of these two paths, draw independent uniform deviations in [−b,b], subtract their arithmetic mean over the connected leads of the same kind in that interval and add one. Connected means delivered at least once **anywhere in the recording**, even if temporarily missing throughout that interval. The half-widths are fixed within a recording, in [0.20,0.31] for g and [0.08,0.20] for a. The resulting positive factors each average one per connected type and interval. The factors of entirely absent sensors have no role.

Displacement is constant within a 16-sample block. Each axis is an independent unit Gaussian AR(1) process before scaling. The first value is standard normal. The next value equals rho times its predecessor plus an independent normal innovation of variance 1 − rho². Multiply by a common displacement scale and clip each component to [−0.10,0.10] to obtain d. The unobserved correlation rho lies in [0.5,0.97] and the scale lies in [0.03,0.06]. Both stay fixed within a recording. Displacement continues across switches.

The two recorded monitor traces model ocular and muscle interference. Each contains independent standard Gaussian orthonormal cosine coefficients in its passband and zeros elsewhere before conversion to time and scaling to unit RMS. The bands are 1–12 and 1–45 Hz inclusive in row order. Each trace also has a signed transient of the form ±3 exp(−0.5 ((t−c)/s)²) added after that scaling, with center c from 40 to 471 samples and width s from 8 to 26 samples. Rescale the sum to unit RMS. Couplings w are independently uniform on [−h,h] per sensor, interval and monitor, with one unknown h in [0.35,0.8] per recording. They have no centering constraint. This path is additive after sensor memory and independent of g and a. Neither monitor reports d.

Each unknown reference r is shared within type before coupling. It contains a slow sinusoid (0.3–1.8 Hz), random walk and independent broadband Gaussian fluctuations. Its value can change at every sample. The sinusoid amplitude ranges from 2.5 to 15, the walk has Gaussian increments with standard deviation 0.08 times that amplitude, and the broadband standard deviation ranges from 1.5 to 9. Neither references nor mismatch belong in Y. The requested interval is an external playback request. A playback request can straddle a switch. Its start is independent of source amplitude.

J has independent, zero-mean Gaussian coefficients with the supplied variances in the orthonormal type-II discrete cosine transform along time (SciPy `dct(..., type=2, norm="ortho")`). Bin k has frequency k/4 Hz. Variance zero means the coefficient vanishes. Variances sum to T per source. There is no sample-wise normalization of J. The bands may overlap. No periodic extension or window applies to this definition.

There are 16 entirely absent channels. Remaining losses and contact faults are aligned to disjoint blocks of 16 samples starting at t = 0. Background noise is independent centered Gaussian with standard deviation sigma[c] in [0.025,0.098]. Faults add independent centered Gaussian samples with a shared additional standard deviation for one sensor block. The additional deviation ranges from 0.5 to 2 in field units. Faults affect fewer than half of delivered blocks in a recording and need not be isolated in time. The mask identifies erasures only. At least two sensors of each type deliver each block. The fully absent set H consists of exactly those rows with no true mask entries.

## Packet and hard limits

Packet (s,b) describes source s at samples 8b through 8b+7 inclusive. No windowing, overlap, padding or prediction. Stages 0 and 1 are required bytes. Stages 2 and 3 are optional bytes, with stage 3 permitted only if stage 2 is present. A byte is an integer from 0 through 255 inclusive. Use exactly -1 for each absent stage. Each transmitted optional byte costs one unit regardless of value. Sum these costs across every source and packet in this recording. It must not exceed budget. Mandatory bytes and framing have separate capacity. Unused capacity cannot carry over.

The installed decoder adds one signed contribution for each present stage. At intra-packet sample i it uses bit i, least significant first. A set bit contributes the positive stage gain and a clear bit its negative. Gains in stage order are 1.6, 0.8, 0.4 and 0.2. Missing stages contribute zero. The authoritative implementation is `RVQ.decode` with a CPU int64 tensor. Its float32 sum is promoted to float64 for the field projection. The result is the decoded current Q. No nearest-entry condition or tie rule is imposed on the encoder. Any legal words are accepted subject to all scores.

The archive receives all present stages. A backup monitor receives exactly the same stages 0 and 1. To obtain its decoded current Q0, set both optional stages of every packet to −1 and apply the same decoder. No extra words or independent mandatory codes are available to the monitor. Both paths use the nominal array for playback.

## Evaluation

Four equally weighted regimes each contain sixteen independent recordings. They vary movement, auxiliary coupling, geometry, source spectrum, front-end mismatch, range changes, acquisition response, noise, faults, losses and capacity. The regime identity and random draws are private. Every error below is computed per recording using the nominal calibration. Define P = L Q, where Q is decoded from the submitted words. MAE means mean absolute entry and RMS means square root of mean squared entry. Entries have equal weight, including erased positions. Use float64 except for the decoder and window generation specified here.

The regimes emphasize rapid movement (slip), strong monitor pickup (ocular), persistent contact faults with interval losses (burst), and delayed response (memory). Each contains all nuisance processes. The recovery error stacks the 16 current errors and 16 missing-channel field errors vertically in their calibrated units. Compute one RMS across all 32 rows and all 512 samples. All limits below are upper bounds.

| Error per recording | Pooled | Slip | Ocular | Burst | Memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| RMS of stacked Z − J and L[H,:] (Z − J) | 0.082 | 0.0785 | 0.0855 | 0.087 | 0.085 |
| MAE(P − Y) | 0.210 | 0.214 | 0.214 | 0.214 | 0.214 |
| MAE of abs(F(P)) − abs(F(Y)) | 0.118 | 0.121 | 0.121 | 0.121 | 0.121 |
| MAE of D(P) − D(Y) | 0.076 | 0.078 | 0.078 | 0.080 | 0.080 |
| MAE of D0(P0) − D0(Y) | 0.264 | 0.271 | 0.271 | 0.271 | 0.271 |

F multiplies each full row by `torch.hamming_window(512, periodic=True, dtype=torch.float32)` then takes `torch.fft.rfft` along time with length 512 and `norm="ortho"`. Include all 257 bins, DC through Nyquist, without doubling. Absolute values inside the spectral error are complex magnitudes.

For pair index h with (i,j) = pairs[h] and u = 0 through 127, the normalized differential trace is

    D(V)[h,u] = (V[i,start+u] − V[j,start+u]) / ||L[i,:] − L[j,:]||₂.

The denominator is strictly positive. Count all 512 entries of these four traces. For the monitor, define D0(V)[h,t] by the same normalized difference using time t directly in place of start+u. Count all 2048 entries over the full two seconds. P0 = L Q0. The full-field and spectrum errors also include the entire requested interval.

Average the sixteen recording errors for each regime, then take the arithmetic mean of the four regime averages for each pooled error. Compare without rounding. Equality passes. After a complete regime the verifier may report 0.0 early if the same pooled calculation with zeros for every outstanding regime already exceeds any pooled maximum. All errors are nonnegative. No early pass is possible. Three additional boundary recordings check hard limits and purity only. A recording is repeated in a fresh process and after the scored batch. Words must agree exactly and each repeated Z entry must differ from its first value v by at most 1e-11 + 1e-11 abs(v). Reward is 1.0 exactly when both methods are present, all interface, isolation and hard constraints hold on every call and all five pooled and twenty regime comparisons pass. Otherwise reward is 0.0.
