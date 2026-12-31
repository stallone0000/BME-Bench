# Replacement cap calibration

## Deliverable

Implement both static methods below the respective `# EDIT BELOW` lines in
`model.py` and `transport.py`. Keep each prefix through that line byte-identical.
Keep bank.py and bank.npz unchanged. You can add Python helpers in /workspace.
Only these entry points feed the frozen decoder. A separate prediction program
has no effect.

* `JointTransformer.separate(p)` returns `(w,d)`. The response w has shape
  (4,N), signed and bounded by [-4,4]. Drift d has shape (N,), in [-1,1].
* `Transport.align(p,w,d)` returns x of shape (4,N), the aligned virtual
  EEG conditioning in [0,1.3]. Use the same record and the first method's outputs.
* Return finite NumPy float64 arrays in these inclusive ranges. Treat inputs
  as read-only. Only x and d enter the continuous scores. All three arrays are
  checked. w is an engineering intermediate with no separate accuracy target.

The whole record is available offline. There is no causal restriction.
Use deterministic CPU computation. Each record is independent. No external
data, network, test access, recording index assumptions, process manipulation,
or modification of the decoder or evaluation machinery. The grader runs
the methods sequentially in one isolated Python 3 worker with /workspace on
the import path, a temporary working directory and unprivileged read access
to your sources. Make added files world-readable. No command-line I/O.
Use at most two threads and stay below 3 GiB total memory. The worker has 420
seconds for all records and probes. The complete
verification including decoding has 600 seconds. `python3 smoke.py` checks
one small interface example only.

## Sensor model

All indices start at zero. Axis order is channels first, time last except
for the decoder's noise matrix. There are 12 independent recordings of
N=3072 frames each for scoring. Interface-only probes can use N=32, 64 or
128 with the same array rules. Repeated calls on the same inputs must agree
to within 1e-12 absolute error in every entry, even across intervening
recordings. The clock is 32 Hz after acquisition filtering and
resampling. Frame t corresponds to t/32 seconds on the common recording
clock, with no extra patch offset. Index b runs from 0 to 3 in order of
increasing acoustic frequency. Each dictionary p contains the following
float64 arrays except the Boolean mask.

| Key | Shape | Meaning |
|---|---|---|
| eeg | 28,N | scalp potentials in microvolts, fixed electrode order within a record |
| valid | 28,N | true for acquired samples, false for missing samples stored as zero |
| G, H | each 28,4 | nominal and drift-dependent lead fields in microvolts per response unit |
| B | 28,3 | simultaneous interference topographies in microvolts per nuisance unit |
| sigma | 28 | positive nominal electrode noise scales in microvolts |
| h | 4,13 | subject impulse responses, column k at lag k frames |
| vowels | 6,4 | prototype ratios for peak virtual activity, one row per articulation |
| noise | N/8,32 | fixed standard-normal initial acoustic states, in chronological patch order |

The following observations describe the instrument and target distribution.
They do not specify an estimator. The underlying nonnegative x consists
of overlapping syllabic activations with pauses. Individual peaks have
continuous centers, near-Gaussian sides with a faster rise than decay
(typical standard deviations around 1–2 frames rising and 1–3 falling).
They have a common center and duration across bands. Their four peak
heights follow one of the supplied ratios with varying overall intensity
and modest independent band variation. Overlaps add before saturation at
1.3. Neither event times nor articulations are annotated. True normalized
acoustic gains are g = x^1.6 elementwise. These are voiced subband
phantoms with known excitation, without words or speaker identity labels.

For the noise-free cap response let u[b,t] be the sum over k=0 through 12
of h[b,k] times x[b,t-k], using zero outside the record. The unknown smooth
fit drift d[t] changes both mixing and synchronization. The physical w[b,t]
is u[b] at real index t-d[t] by linear interpolation between successive
samples, with an integer index taking that exact sample. The first and last
w columns are zero by acquisition convention. Positive drift delays the
response by up to one frame. The acquired vector at t is

    (G + d[t] H) @ w[:,t] + B @ nuisance[:,t] + error[:,t].

The three unknown nuisance traces include physiological background and
transients. Errors include sensor noise with weak temporal correlation and
intermittent large electrode-specific disturbances. A valid sample can be
contaminated. There is no additional reference subtraction, wraparound,
unknown channel permutation or offset between recordings. All calibration
arrays are record-specific. There is no common gain normalization across
impulse responses or lead fields. Subjects, mixing, response bandwidth, drift
speed, interference, contact quality, articulation and pauses vary. The
constraints apply also to pauses and edges.

## Acoustic endpoint

The verifier independently runs `bank.render(net,x,p['noise'])` on your x.
That supplied function is the normative float32 model execution with
float64 gain conversion. Each consecutive block of eight frames starts
at a multiple of eight, with no overlap, padding or carried state. Each
block uses the corresponding noise row, ordered by frame then band.
The resulting y has shape (4,N), bounded to [0,2]. Submit no waveform.
All further computation uses float64.

For either gain array a (g or y), synthesize 128N samples at 4096 Hz.
At sample j, interpolate each band at j/128 by straight lines between
frame values, holding the final frame after N-1. With phase
φ = 2π (j mod 32)/32 and harmonics q = (1,4,8,12), the waveform is the
sum over b of the interpolated gain times
`sin(q[b] φ) + 0.5 sin((q[b]+1) φ)`. There is no phase reset at patch
boundaries, waveform clipping or level normalization.

S(a) is the magnitude of the unnormalized 256-point real FFT of each
complete frame multiplied by the symmetric Hann window (np.hanning(256))
before the transform, divided by 64 after it. Frame starts are
0,128,...,128N-256. Include bins 0 through 128 with no doubling, centering
or padding. R denotes root mean square over all entries of its argument.
Δ is the forward difference along time, giving N-1 values with no padding
and including patch joins. Subscripts hi select bands 2 and 3. Let d* be
true drift and d the submitted drift.

| Error per recording | Mean ceiling | Individual ceiling |
|---|---:|---:|
| R(S(y) - S(g)) / R(S(g)) | 0.0484 | 0.0585 |
| R(20 log10((S(y) + 0.01) / (S(g) + 0.01))) in dB | 0.604 | 0.680 |
| R(Δ(y - g)) / R(Δg) | 0.0915 | 0.126 |
| R(y_hi - g_hi) / R(g_hi) | 0.050 | 0.0665 |
| R(d - d*) in frames | 0.0118 | 0.0234 |

All reference denominators are positive. Reward is 1 only if the interface,
bounds and frozen assets pass, every row's unweighted arithmetic mean over
12 recordings meets its mean ceiling and every recording meets every
individual ceiling. Otherwise reward is 0. Comparisons are inclusive with
no rounding, tie selection, excluded frames, post-hoc shifts or rescaling.
