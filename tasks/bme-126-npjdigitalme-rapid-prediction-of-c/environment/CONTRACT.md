# Ventricular recovery and pacing contract

## Execution

Implement `edge_features` in `integral_transform.py` and the three unfinished
methods of `predict.ModelInference`. Keep both module prefixes through the
`# EDIT BELOW` lines byte-for-byte unchanged. Use the supplied execution path
including both parameter setters, sample cloning and the supplied predictor.
Keep the functions and methods defined in those prefixes intact, including
their bindings. The edge function must be Python code defined in its indicated
module. You can import additional local helpers.

The evaluator calls `model = ModelInference(case)`, then `out = model.run()`
once per heart in a shared Python worker. All calibration data for the current
heart are available together. Commit to the complete plan on this call.
Each answer must be deterministic, independent of subject order, and based
only on the current input. Leave all input keys, types, shapes and bytes
unchanged. Do not access the evaluator, other processes, external data or
the network.

There are 40 hearts, ten in each of four regimes. Use at most two CPU cores.
The worker has 540 seconds including imports. Total verification has a
590-second internal deadline within a 600-second harness timeout. During
worker execution, sampled container working memory including the evaluator
must stay below 3 GiB. Sampling occurs about every 80 ms using cgroup memory
less inactive file cache, or parent plus worker RSS without a cgroup.
The worker runs unprivileged on a copy of the workspace without bytecode
caches, external symlinks or version control metadata. Use an ordinary
numeric result, with at most 150,000 elements per array and at most 5,000,000
bytes in the worker's uncompressed NumPy archive for one heart. The tiny
smoke fixture checks the interface only. Its measurements and sizes have no
statistical significance.

## Input

All input arrays are NumPy float64 or int64. Indices are zero-based. Units
are mm, ms and microjoules. The wall has N nodes in arbitrary order and E
undirected segments. The basal plane is approximately horizontal and +z
points from apex to base. Sizes lie within N = 500–2000, E = 4000–20000,
M = 80–240 recording contacts, F = 50–300 possible intrinsic foci and
L = 12–64 leads. K is the number of available pulse programs.

| key | shape | meaning |
|---|---|---|
| xyz | N × 3 | wall coordinates |
| edges | E × 2 | distinct segments, listed once, connected |
| moment | N × 3 × 3 | local second moment of unit fiber directions |
| fractions | N × 6 | nonnegative regional fractions with unit row sums |
| apd | N | local recovery duration parameter in [200,270] |
| foci | F | possible endocardial intrinsic node IDs |
| probes | 2 | known resting calibration sites |
| train | 6 | ordered rapid calibration sites |
| gaps | 6 | intervals before the rapid calibration beats |
| contacts | M | endocardial recording node IDs |
| picks | M × 3 × 3 | candidate times in ascending rank order for each resting beat |
| telemetry | M × 6 | times for the rapid calibration beats |
| route | M × 6 | acquisition bank ID 0 through 7 for each telemetry entry |
| leads | L | accessible epicardial node IDs in output order, disjoint from foci |
| delay | L | standard lead capture latencies in [0,12] |
| cycle | 5 | intervals before the five treatment beats |
| modes | K × 5 | allowed programs, each entry 0 for standard or 1 for high output |
| cost | L | positive energy of a standard pulse at each lead |
| budget | 3 | capacity C, initial energy B and recharge rate R in microjoules/ms for R |

Both interval arrays are in [230,400]. The fixed projection in
`integral_transform.py` supplies the fiber moments and fractions from
irregular imaging samples. Fiber signs have no significance. All regional
arrays use the same order within a heart.

## Wavefront and memory

The six dimensionless conductivity multipliers d in [0.1,2] and six
dimensionless recovery gains g in [0,0.8] are unknown and constant for a
heart. Write Fᵢ for node i's row of fractions and Qᵢ for its moment.
For segment e joining i and j, use its full displacement v at both ends.

* ℓᵢ = sqrt(vᵀ(I − 0.8 Qᵢ)v) and likewise for j.
* The six transit coefficients Aₑ = (ℓᵢ Fᵢ + ℓⱼ Fⱼ) / (2 × 0.75 mm/ms).
  Rest transit time wₑ = sum over regions r of Aₑᵣ / sqrt(dᵣ).
* All rested beats have node memory h = 0. For each subsequent beat,
  let Δ be the trigger-to-trigger interval, T the previous **clean**
  activation map measured from its own trigger and h the preceding memory.
  At every node the new memory is
  h′ᵢ = 0.45 hᵢ + 0.55 / (1 + exp((Δ − apdᵢ − Tᵢ)/24)).
  Use this h′ as the current memory and carry it into the next update.
* With the current memory, define uᵢ = hᵢ (Fᵢ · g). The segment takes
  wₑ (1 + (uᵢ + uⱼ)/2) in either direction throughout this beat.
  Only listed segments conduct. At each node the activation time is the
  minimum over all paths from all active sites of capture time plus total
  segment time, including paths of length zero. There is no further
  interaction after first arrival. Peak time is the largest node activation.

The three resting beats each start fully recovered, with a single capture at
6 ms. Their sites, in order, are the unknown intrinsic focus, probes[0] and
probes[1]. Rapid calibration starts from the **last probe's** rested field
and zero memory. Each rapid beat b follows interval gaps[b] and has just
one capture at train[b] at 6 ms. No reset occurs within this sequence.

## Recordings

Every contact m has one additive shift aₘ shared across all nine recordings.
It is a centered Gaussian field with covariance
s² (0.72 exp(−‖xₘ−xₙ‖²/200) + 0.28 𝟙[m=n]) between contacts m and n
at positions xₘ and xₙ. The heart-specific scale s lies in [4,7] ms.

For a resting beat, the center at m is its clean activation there plus aₘ.
Each list has one local detection with independent Gaussian jitter of
standard deviation in [0.9,1.2] ms, unless it drops out with probability
in [0.1,0.2]. Every other entry is the center plus a signed offset of
uniform magnitude in [2.2,19] ms. The probability of a positive offset
lies in [0.2,0.8]. Jitter has zero mean. These probabilities and the jitter
scale are fixed within a heart. Dropout, signs, magnitudes and jitter are
independent across draws. Sorting includes all three entries. A list can
have no local detection and times can be negative.

Each rapid beat b has a new vector S[b] of eight bank timing errors. Eight
independent zero-mean Gaussian draws with standard deviation 3.5 ms have
their arithmetic mean subtracted, giving zero row sum. Routing can change
on every beat. Telemetry[m,b] equals clean activation at contacts[m] plus
aₘ plus S[b,route[m,b]] plus independent error. This error is uniform on
[−24,24] ms with probability 0.16 and otherwise zero-mean Gaussian with
standard deviation 0.85 ms. Recording errors never drive tissue recovery.

## Treatment

Each lead and program pair starts independently from the **rested intrinsic**
map with zero memory and B stored energy. Use the five intervals cycle[b].
Commit to that lead and program throughout. With bit p = modes[k,b], update
energy before each stimulus by

    energy = min(C, energy + R × cycle[b]) − cost[j] × (1 + 1.5 p)

Every updated energy must be nonnegative. Check the full prefix history
without rounding. Energy cannot be borrowed or reset. Every lead admits
at least program 0, which uses standard output throughout.

On each treatment beat the intrinsic focus captures at 6 ms and leads[j]
at 6 + delay[j] × (1 − 0.8 p) ms. Both stimuli are scheduled even if
one site is reached early. All pulses incur their energy cost. For a pair,
the train map is the arithmetic mean of its five activation maps at each
node. Let P be the five individual peak times. Risk in ms is
0.6 × mean(P) + 0.4 × max(P). All optima below range over feasible
programs only.

## Required results and hard checks

All results must be finite real numbers in integer or floating NumPy
dtypes after conversion with np.asarray. Integer-valued results must be
exact. Absolute tolerances apply elementwise. The evaluator reads the
return dictionary and the model attributes below after run(). Missing
attributes default to zero arrays of the indicated shapes. This convention
represents zero gain, uncorrected clocks and standard pacing.

* `edge_features(xyz, edges, moment, fractions)` returns the E × 6 matrix
  A in edge order within 1e−7 ms. The class stores this as `self.coeff`.
* `estimate(self)` returns `(focus, d, picks)`. The scalar node ID must
  equal the true intrinsic focus on **every** heart. Supply a length-six
  d and set `self.recovery` to length-six g within their stated bounds.
  The M × 3 integer picks array gives a local candidate rank 0, 1 or 2
  per resting list, or −1 for dropout. Set `self.offset` to length-M a
  and `self.skew` to 6 × 8 S. Each row sum of S must have absolute value
  at most 1e−7 ms.
* `propagate(self, sample)` returns an (L+1) × N matrix. Row 0 is the
  rested intrinsic map. Row j+1 is the train map for leads[j] under
  program index `self.program[j]`. Set this length-L integer vector in
  input lead order. Every program must be feasible and have risk within
  1e−5 ms of that lead's minimum predicted risk. The maps must agree with
  the specified physics for the reported focus, d, g and programs within
  1e−5 ms. The provided CPU sample contains xyz in `input_geom`, d in
  `regions`, and the site union mask and local arithmetic conductivity
  average in the two `a` columns. Full inputs remain in `self.case`.
* `select(self, maps)` returns a scalar node ID in leads. Its assigned
  program must achieve risk within 1e−5 ms of the global minimum for the
  predicted tissue. Its risk under the true tissue must be at most 0.45 ms
  above the true global minimum. Ties satisfying all conditions are accepted.

## Error limits

Each error below is computed per heart against clean simulation truth.
Hats denote submissions. RMS denotes square root of the mean of squares
over every entry of the indicated array. In the map error, U stacks the
rested intrinsic map and all L train maps with the **submitted** programs
held fixed between prediction and truth. Natural logarithms are used.

Define material error D = 100 × RMS(ln(d̂/d)) and field error
V = 100 × sum(abs(Û−U)) / sum(U). Define contact error A = RMS(â−a)
and bank error B = RMS(Ŝ−S), both in ms. The maximum in each paired
metric enforces both component limits. For example, a conduction cap
of 2.40 requires D ≤ 2.40 and V ≤ 0.40.

Let G = 100 × RMS(ĝ−g). Let W stack the six full clean rapid calibration
maps in trigger order, excluding the rested probe. The prediction Ŵ uses
the reported d and g, including their own predicted last-probe field.
No contact shifts, bank errors or recording noise enter W or Ŵ. Define
R = RMS(Ŵ−W) over all 6N times in ms. The recovery score converts each
percentage point of gain error to 0.05 ms. In addition to the table,
the equally weighted mean of G across all hearts must be at most 1.43.

| Axis | Per-heart error | Pooled ceiling | Worst heart in each regime |
|---|---|---:|---:|
| Conduction | max(D, 6 × V) | 0.98 | 2.40 |
| Recovery (ms) | max(R, 0.05 × G) | 0.132 | 0.245 |
| Timing (ms) | max(A, 2 × B) | 0.48 | 0.61 |
| Deflections (%) | 100 × fraction of unequal labels over all 3M entries | 3.40 | 4.90 |

A missing local detection has true label −1. A wrong rank, an erroneous
dropout call and accepting a spurious detection each count once.
Take the per-heart maxima in the formulas **before** aggregation.
For each axis the pooled value is the equally weighted mean over all 40
hearts. Each regime must also pass the ceiling on its largest per-heart
value for that axis. The regimes vary ventricular anatomy, regional
contrast, fiber rotation, cycle intervals and acquisition conditions.
All error ceilings and absolute tolerances are inclusive on unrounded
values. Reward is 1 only if every execution, individual, regime and pooled
check passes. Any failure gives 0.
