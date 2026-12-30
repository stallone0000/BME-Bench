# Mixed-array telemetry contract

## Scope and entry points

Each invocation represents a separate two-second synthetic recording. The task is offline. Both methods can use the entire current recording. No state, data or timing information from other invocations may be used. This benchmark is for signal reconstruction research only.

Complete the existing instance methods inside the two edit regions. Keep everything else byte-identical, including the boundary comments. Each region contains just its original method with the same name and arguments, four-space definition indentation and no decorators. Put imports and helpers inside the methods. The verifier assembles a fresh worker from these regions and the installed modules. Other files will have no effect. The worker runs without root privileges. Use deterministic CPU computations with the installed Python libraries, no files, network, subprocesses, printing or changes to the runner, calibration or decoder. Do not mutate inputs. Each worker response has a 30 s timeout including startup on the first call. Peak worker resident memory must be at most 3072 MiB. The suite has a 600 s overall timeout.

* `spatial.BackWardSolution.recover(self, p)` returns a finite NumPy float64 array Z of shape (16,T). It estimates the clean source currents J. The absolute value of every estimated current must be at most 10.
* `codec.RVQ.pack(self, p, z)` receives the same dictionary and a copy of Z. Return a NumPy int64 array of shape (16,T/8,4). The receiver decodes **only** these words. No other data from the encoder enter the receiver.

The worker calls both methods via `run.run(p)`. Array order is fixed for each recording. Indices start at zero. T = 512 with sampling times t/256 seconds for t = 0 through 511. C = 64 sensors. The single unscored smoke fixture uses smaller arrays and need only preserve the interfaces.

## Calibration and recording

All inputs are NumPy arrays. Values are float64 unless marked otherwise. Each source unit represents one standard deviation of the calibrated current process, not an absolute dipole moment. Each channel uses its own dimensionless acquisition scale throughout, including its noise and reference. Reference signals are expressed on that same scale within type.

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
| budget | scalar int64 | Maximum total optional bytes, between 1024 and 1536 inclusive |

The coordinate system is already registered. L includes position, orientation, sensitivity, polarity and the clean within-type mean reference of the full array. No channel ordering by position is implied. Its rows follow x and its columns follow J and psd with no permutations. Geometry and source orientation can change between recordings. The signatures are internal calibration parameters. The returned L is authoritative.

The clean field Y = L J is the target **before** sensor memory, reference drift, noise and erasures. For each valid sample the recorded value is

    x[c,t] = (1-tap[c]) Y[c,t] + tap[c] Y[c,max(0,t-lag[c])]
             + r[kind[c],t] + noise[c,t].

Thus the delayed term uses the true field even at an erased time. There is no wrap or inter-record history. The three unknown additive references can vary every sample. They include a drifting component and broadband fluctuation. They occur after sensor memory and have no part in the desired field.

J has independent, zero-mean Gaussian coefficients with the supplied variances in the orthonormal type-II discrete cosine transform along time (SciPy `dct(..., type=2, norm="ortho")`). Bin k has frequency k/4 Hz. Variance zero means the coefficient vanishes. Variances sum to T per source. There is no sample-wise normalization of J. The bands may overlap. No periodic extension or window applies to this definition.

There are 16 entirely absent channels. Remaining losses and contact faults are aligned to disjoint blocks of 16 samples starting at t = 0. Background noise is independent centered Gaussian. Faults add independent centered Gaussian samples with a shared additional standard deviation for one sensor block. The additional deviation ranges from 0.5 to 2 in field units. Faults affect fewer than half of delivered blocks in a recording and need not be isolated in time. The mask identifies erasures only. All three sensor types are present. The fully absent set H consists of exactly those rows with no true mask entries.

## Packet and hard limits

Packet (s,b) describes source s at samples 8b through 8b+7 inclusive. No windowing, overlap, padding or prediction. Stages 0 and 1 are required bytes. Stages 2 and 3 are optional bytes, with stage 3 permitted only if stage 2 is present. A byte is an integer from 0 through 255 inclusive. Use exactly -1 for each absent stage. Each transmitted optional byte costs one unit regardless of value. Sum these costs across every source and packet in this recording. It must not exceed budget. Mandatory bytes and framing have separate capacity. Unused capacity cannot carry over.

The installed decoder adds one signed contribution for each present stage. At intra-packet sample i it uses bit i, least significant first. A set bit contributes the positive stage gain and a clear bit its negative. Gains in stage order are 1.6, 0.8, 0.4 and 0.2. Missing stages contribute zero. The authoritative implementation is `RVQ.decode` with a CPU int64 tensor. Its float32 sum is promoted to float64 for the field projection. The result is the decoded current Q. No nearest-entry condition or tie rule is imposed on the encoder. Any legal words are accepted subject to all scores.

## Evaluation

Thirteen equally weighted regimes each contain six independent recordings. They vary sensor mix, geometry, neural spectra, acquisition response, noise, contact faults and available capacity. All axes are errors. For each recording let P = L Q. MAE means mean absolute entry and RMS means square root of mean squared entry. Every entry in the indicated array counts equally, including erased positions. All operations use float64 except the stated decoder and window generation.

| Error per recording | Pooled maximum | Maximum for each regime |
| --- | ---: | ---: |
| RMS(Z − J) | 0.0645 | 0.0818 |
| RMS of L(Z − J) restricted to rows H | 0.0575 | 0.0785 |
| MAE(P − Y) | 0.172 | 0.182 |
| MAE of abs(F(P)) − abs(F(Y)) | 0.0975 | 0.104 |
| MAE of ΔP − ΔY | 0.208 | 0.218 |

F multiplies each full row by `torch.hamming_window(512, periodic=True, dtype=torch.float32)` then takes `torch.fft.rfft` along time with length 512 and `norm="ortho"`. Include all 257 bins, DC through Nyquist, without doubling. The absolute values inside the spectral error are complex magnitudes. Δ uses consecutive differences X[:,1:] − X[:,:-1], with 511 entries per row, no boundary term and no sampling-rate multiplier.

The regime score is the arithmetic mean of the six recording errors for each column of results. The pooled score is the arithmetic mean of the thirteen regime scores. Additional repeated and boundary recordings check hard limits and isolation only. On repeat calls the words must match exactly and Z must agree within absolute and relative tolerances of 1e-11 each. Compare scores without rounding. Equality passes. Reward is 1.0 exactly when both implementations are present, every call satisfies the interface and hard limits, and all five pooled and all sixty-five regime comparisons pass. Otherwise reward is 0.0.
