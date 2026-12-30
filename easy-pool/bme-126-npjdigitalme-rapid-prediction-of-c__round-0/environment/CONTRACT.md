# Ventricular activation contract

## Execution

Use Python 3 with the installed CPU libraries. The verifier calls
`predict.ModelInference(case).run()` once per subject in a shared worker.
Keep both module prefixes through the `# EDIT BELOW` lines byte-for-byte
unchanged. The inverse, field and selection methods belong to that class.
Implement the edge response in `integral_transform.py`. Additional local
imports are allowed. Keep the case immutable. Use only the supplied case,
with deterministic results independent of order or other subjects. Do not
access the evaluator, other processes, external data or the network.

The full suite has 12 regimes with two independent hearts each. The worker
has 540 seconds for all 24, including imports. The overall verification
limit is 600 seconds. Use at most two CPU cores and keep total memory under
3 GiB including the verifier. The tiny smoke example checks shapes and finite
outputs only. Its measurements have no statistical meaning.

## Input arrays

All arrays are NumPy float64 or int64. All indices are zero-based. Distances
are in mm, times in ms. The origin is near the basal center, +z points from
apex toward base, and x and y span the basal plane. The point order has no
anatomical significance. Hidden sizes are within 500–2000 nodes, 4000–20000
edges, 80–240 contacts, 50–300 possible foci and 12–64 lead sites.

| key | shape | meaning |
|---|---|---|
| xyz | N × 3 | wall node coordinates |
| edges | E × 2 | distinct undirected conducting segments, each listed once, connected network |
| moment | N × 3 × 3 | local second moment of unit fiber directions, symmetric with trace 1 |
| fractions | N × 6 | nonnegative regional volume fractions with unit row sums |
| foci | F | allowed endocardial intrinsic node IDs |
| leads | L | accessible epicardial node IDs in required output order, disjoint from foci |
| delay | L | individual lead capture delays in [0,12] |
| probes | 2 | known endocardial sites for two separate calibration beats |
| contacts | M | endocardial recording node IDs |
| picks | M × 3 × 3 | candidate times by contact, beat, ascending candidate rank |

The fixed projection in `integral_transform.py` supplies the wall fields from
irregular imaging samples. Fiber signs have no meaning. The regional order is
the same in all fields of a subject. The six unknown conductivity multipliers
`d` lie in [0.1,2] and stay fixed across beats. All regions can contribute on
the same edge.

## Required physical predictions

The phantom represents conduction by first arrival along wall segments.
The physical quantities have these definitions.

* At either endpoint i of a segment, its effective length is the norm of the
  full displacement in the metric `I - 0.8 moment[i]`. A norm in metric G
  means `sqrt(vᵀ G v)`. Both endpoints use the same full displacement.
* The regional transit coefficient for an edge and region is the arithmetic
  mean of the two endpoint products (effective length times regional
  fraction), divided by 0.75 mm/ms. This is a time at unit conductivity.
* The segment transit time is the sum over regions of each coefficient
  divided by the square root of its conductivity multiplier. Only listed
  segments conduct. Traversal in either direction costs the same time.
* A capture time plus total segment time along a path is its arrival time.
  Local activation is the earliest arrival over all paths from all active
  sites, including paths of length zero. There is no propagation outside
  the wall, refractory delay or interaction after first arrival.
* Beat 0 has one unknown focus with capture at 6 ms. Beats 1 and 2 each have
  only the corresponding probe with capture at 6 ms. A lead trial retains
  beat 0 and adds just that lead with capture at 6 ms plus its delay.
  Completion time is the largest activation time among all N nodes.

## Measurement conditions

Each contact has a common additive time error across its three beats.
It includes a spatially smooth component on roughly a centimeter scale and
independent contact variation. The errors are centered in the population,
with typical scale 4–7 ms. A subject can have a nonzero mean offset. All
candidate times include this common error and can be negative.

In each contact-beat list there is either one local candidate or none.
A local candidate records the activation time with the common error and
independent zero-mean Gaussian jitter (standard deviation 0.35–0.65 ms).
Local detections drop out independently with subject-specific probability
between 0.05 and 0.2. Every other candidate is an extraneous deflection.
Its time differs from the activation time plus common error by a signed
offset with uniform magnitude from 4 to 27 ms. Each sign is drawn independently
with a common unknown probability of being positive for that heart, in
[0.1,0.9]. There is no extra jitter on these offsets. The verification set
varies anatomy, fiber orientation, regional contrast, sampling and acquisition
conditions. No calibration beat or contact has trusted candidate labels.

## API and hard checks

Produce real numeric arrays or scalars with the stated shapes. Integer-valued
outputs must be exact. No NaNs or infinities are accepted. Absolute tolerances
apply elementwise, with no relative allowance.

* `edge_features(xyz, edges, moment, fractions)` returns the E × 6 transit
  coefficients in input order within 1e-7 ms. Available as `self.coeff`.
* `estimate(self)` returns `(focus, d, picks)`. Supply a scalar node ID in
  `foci`, a length-six vector within the conductivity bounds and an M × 3
  integer array. Each entry is the chosen rank 0, 1 or 2 in the corresponding
  list, or −1 to declare no local detection. The intrinsic focus must equal
  the true node on every subject.
* `propagate(self, sample)` returns an (L+1) × N array in ms. Row 0 is the
  intrinsic map. Row j+1 is the dual-site trial for `leads[j]`. These must
  agree with the physical predictions for **your** reported focus and d
  within 1e-5 ms. The fixed inference code provides CPU tensors. The
  `input_geom` field holds xyz, `regions` holds d, and the two `a` columns
  contain a binary union of all requested sites (focus and leads) and a
  local arithmetic conductivity average for metadata. The latter is not
  the segment conductivity. Full inputs remain available in `self.case`.
* `select(self, maps)` returns a scalar node ID in `leads`. Its predicted
  completion time must be within 1e-5 ms of the best predicted lead trial.
  Its **true** completion time must be at most 0.41 ms above the best
  achievable true completion time over all allowed leads for that heart.
  Multiple choices satisfying both conditions are accepted.

## Quantitative acceptance

The verifier evaluates each heart against its clean simulated truth. Hats
denote predictions. Let T be the baseline map, U the dual-site map at the
submitted lead, and P the length-L vector of dual-site completion times for
all leads. The same lead ID indexes predicted and true U. Let H count exactly
correct nonnegative candidate ranks, A count all reported nonnegative ranks
and R count all present local detections. A wrong rank on a present detection
is both a false acceptance and a miss.

| error | per-heart definition | pooled ceiling | ceiling on every heart |
|---|---|---:|---:|
| Material | 100 × sqrt(mean over six regions of (ln(d̂/d))²) | 1.007 | 2.23 |
| Baseline | 100 × sum(abs(T̂−T)) / sum(T) | 0.222 | 0.64 |
| Paced | 100 × sum(abs(Û−U)) / sum(U) | 0.235 | 0.77 |
| Peaks (ms) | sqrt(mean over leads of (P̂−P)²) | 0.26 | 1.07 |
| False acceptance (%) | 100 × (1−H/max(1,A)) | 1.85 | 4.35 |
| Miss (%) | 100 × (1−H/R) | 1.55 | 4.90 |

Pool by arithmetic mean of the 24 per-heart errors with equal weight. The
second ceiling applies to the worse heart in each regime for each axis.
All comparisons are inclusive using unrounded values. Reward is 1 only when
every hard check and both sets of ceilings pass. All other outcomes score 0.
