# Paired-event analysis contract

## Recording model

Each call contains a block from one simulated participant at 200 Hz. An observation is the samplewise sum of two evoked scalp fields and ongoing electrical activity. Each field has its own stimulus clock. Field 0 occupies rows `[0,200)` of the observation, field 1 occupies `[gap,gap+200)`. Contributions outside these spans are zero. Rows 40 and `40+gap` mark the onsets. All indices are zero-based. In either recovered epoch, row t is at `5*(t-40)` ms. The last row is +795 ms. The first 40 samples of each isolated field are zero, even though its observed pre-stimulus period may be contaminated. Recover each event at its actual latency and strength. There is no time warping, sorting, channel rescaling, sign correction or realignment by the grader.

The channels in order are Fp1, Fp2, Fz, C3, Cz, C4, Pz and Oz. Samples are signed microvolts relative to the simultaneous eight-lead arithmetic mean. Each block has a labeled library of isolated noise-free responses from a separate population in the same paradigm. A target is label 1, a standard is 0. Occurrences are independent with about 30 percent targets in either position. No pairing of library rows to observations is implied. Both kinds have sensory and late components. Target differences include a stronger late parietal positivity and changes in the preceding negative deflection. The library represents the range of response morphologies, including coupled latency variation. Expect changes in scalp distribution across participants, varying component gains, latency drift and possible attenuation of the second response. Library amplitudes are in the same units but have no paired-stimulus adaptation.

Background-only epochs sample the same block's interference distribution independently. It can include slow spatially correlated activity, oscillations, eye movement and muscle transients. The signals are already sampled and referenced. No associated continuous data, missing leads, annotations or signal outside the arrays are available. Trials are in acquisition order and are separate records. Processing is offline. All rows and trials of the current block may be used together. No data or fitted parameters may carry over between calls.

## Source and interface

Edit only the suffix following `# === editable extension ===` in each of the following Python files. Preserve the marker line and everything above it byte for byte. Imports and helpers belong in those suffixes. The verifier loads only these two modules and the unchanged `data_provider/uea.py` in empty packages, using the installed Python libraries. Use deterministic CPU code. Do not read files for data, access the network, inspect tests or process state, change the fixed pipeline at runtime or write to standard output. No external assets. The verifier calls the paired branch of Model exactly as in `smoke.py`.

1. In `layers/ERP_Feature.py`, implement `separate(x, gap, rest, atlas, labels)`. Inputs are NumPy arrays of finite float64 values except for labels and gap. Treat them as read-only.

   | Argument | Shape or type | Meaning |
   |---|---|---|
   | x | (N,200+gap,8) | recorded pairs |
   | gap | Python int, 15 through 60 | onset separation in samples, fixed within a block |
   | rest | (R,200+gap,8) | independent background-only records |
   | atlas | (A,200,8) | isolated reference fields |
   | labels | (A,) int64 | library stimulus labels |

   Grading uses N = 144, R = 144 and A = 448. The smoke call uses smaller batches and arbitrary values. Return `(signal, state)`. Signal is a real floating NumPy array (N,2,200,8) in the order trial, event, time, lead. State is your in-memory context for the corresponding readout. It may include anything computed from these inputs.

2. In `models/ERPFeatures.py`, implement `readout(features, state)`. The supplied features are float64 (N,2,91,8) from your recovered signals, in the order trial, event, descriptor, lead. Return a real floating NumPy array (N,2) giving the target probability for each event in original order. No hard decision or thresholding is required.

Every output must be finite. Require probabilities in [0,1], absolute field values at most 35 µV, absolute pre-onset values at most 1e-7 µV and absolute mean across leads at every sample at most 1e-7 µV. These are hard checks before scoring. A missing implementation, invalid output, fixed-code change or execution failure earns zero.

## Measurement

The verifier uses float64 outputs and computes descriptors independently from both submitted and true fields. Each trial-event-lead is centered over its full 200 samples and divided by its population standard deviation plus 1e-8, as in `normalize_batch_ts`. This normalization applies only to descriptor metrics. The normative descriptor implementation is the unmodified `erp_agnostic_feature_extractor` at 200 Hz with default levels. Its 15 intervals use nearest-integer endpoints with ties to even, left inclusive and right exclusive, no padding. Peak ties select the earliest sample. The frequency window covers the whole 200 samples with no extension. Use the source for exact window weights, band endpoints, stabilizers, derivative boundaries and median-bin conventions.

For one block let S and Y denote the recovered and true fields, P and L the probabilities and binary labels, F and G the corresponding normalized-field descriptor arrays. For descriptor j define

`D(j) = mean(abs(F_j - G_j)) / (mean(abs(G_j)) + 1e-6)`

where both means run over all trials, both events and all leads. All other means below also run over every indicated entry with equal weight. The norm is the Euclidean norm over all entries of its argument.

* Field error is `norm(S-Y) / norm(Y)`.
* Interval error is the arithmetic mean of D(j) for j = 0 through 74.
* Timing error in milliseconds is `995 * mean(abs(F_j-G_j))` jointly over j = 76 and 78 and all trials, events and leads. These are the positive and negative peak positions divided by 199.
* Spectrum and dynamics error is the arithmetic mean of D(j) for j = 79 through 90.
* Probability error is `sqrt(mean((P-L)**2))`.
* Condition contrast error is `norm(C(S)-C(Y)) / norm(C(Y))`. For event position e, C(Z)[e] is the arithmetic mean field of Z[:,e] among trials with true L[:,e] = 1 minus the mean among those with true L[:,e] = 0. Stack both position-specific differences before taking norms. Use raw microvolts, without normalization. Both classes occur at each position.

Each of 12 hidden regimes contains six independent recording blocks. Compute all six errors in each block, then take the unweighted arithmetic mean across the six blocks of a regime. Pool by taking the unweighted arithmetic mean of those 12 regime vectors. The worst column applies separately to every regime. No rounding or additional tolerance. All inequalities are inclusive. Reward is 1 only if every check passes and every error is within both limits, otherwise 0.

| Error | Pooled maximum | Every regime maximum |
|---|---:|---:|
| Field | 0.279 | 0.313 |
| Interval | 0.273 | 0.292 |
| Timing (ms) | 42.1 | 49.6 |
| Spectrum and dynamics | 0.164 | 0.183 |
| Probability | 0.254 | 0.301 |
| Condition contrast | 0.225 | 0.264 |

The entire verification runs under a 600 second timeout on two CPUs. Stay within 3 GiB including the verifier. There is no time-based component of the score.
