# Role A • Round 1 ventricular recovery and pacing

## System boundary

The public task retains the sparse neighborhood and integral projection and
the ModelInference code path documented in PROVENANCE.md. The local paper,
source checkout and license remain private. I checked the setters, nearest
point lookup and forward dispatch against the upstream electrophysiology
predictor. The comparator is a discrete first-arrival engineering phantom
with synthetic observations. The recurrence, sensing hardware and energy
model below are benchmark extensions. There is no claim of training the
upstream neural operator, solving a cellular monodomain system or validating
a clinical device.

Four strata cover a slow sector with high contrast, reversed fiber rotation,
short coupling intervals and ventricular remodeling. The projected dyads and
regional fractions affect every path throughout the wall. Each heart has
three rested beats, six consecutive rapid calibration beats and five treatment
beats for each feasible lead and program. Calibration starts from the last
probe. Treatment starts from the intrinsic beat. Local time since activation
and the recovery-duration field determine a nonlinear memory update that
changes edge weights and the next wavefront. Timing noise never enters that
recurrence.

The same six regional conductivities and six recovery gains must explain the
recordings and all lead trials. Each recording contact has a correlated
timing offset. The calibration multiplexers change routes and draw a new
zero-sum timing vector on every rapid beat. Resting lists have dropout and
spurious deflections, including overlap with the local timing distribution.
The therapy lead is fixed. Each high-output pulse uses additional stored
energy to shorten capture latency. Capacity clipping, recharge and
nonnegative energy apply on every prefix. A valid plan minimizes a
combination of mean and maximum completion time across five beats, with
a separate true risk check.

## Reference and independent checks

The reference differentiates the active shortest-path trees, including the
effect of previous wavefronts on later transit times. It estimates 42 bank
contrasts, the material and recovery vectors and a correlated clock field.
It handles uncertain local detections and contaminated telemetry jointly by
integrating over contact times. It reuses identical stimulus prefixes in
the forward search. There are no subject identifiers, fixture checks, stored
answers or seeds in the solver.

The parent builds truth and solves the forward problems for the reported
tissue independently. It verifies all coefficient values and program energy
histories, the selected mean fields, per-lead optimality, global optimality,
and true regret. Its unprivileged worker checks bound methods, execution of
the retained path, input immutability and numeric types. Source prefixes
are pinned. Cgroup sampling can miss short spikes and a shared container
is not a security boundary against a hostile root process.

The private audit compares all 40 exact-tissue plans to the reference and
tests malformed outputs. A separate heap-based propagation uses Cholesky
metric lengths, a joint multi-source queue and the equivalent hyperbolic
tangent recovery formula. It checks all six rapid fields and the best
five-beat program on each development heart. See audit.log and
independent.log in r1.

## Original winner and controls

The original trial was a successful Harbor submission. I replayed its six
source-writing steps on the archived starters. The three final files in
a-controls/r0_winner match the original session listing. On the archived
task all 24 heart records and the pooled row match the original results
exactly, with 26/26 checks and reward 1.0. Only execution time and memory
differ. The trial evidence and Docker replay are in r1/legacy.

Round 1 retains the frozen class prefix and result shapes. A predictor that
omits the new attributes represents zero gain, uncorrected clocks and the
standard program. This lets the original code run unchanged through all
40 hearts. The previous solution assumed independent rested propagation,
a single contact clock, wider separation of extraneous candidates and a
one-beat lead objective. Its failures can be inspected directly in
r1/r0_winner/results.json.

* The strong control differentiates the entire causal recurrence, alternates
  robust bank medians with contact offsets, estimates the focus and both
  regional vectors with robust reweighting, and solves the full constrained
  forward problem. Its pooled timing and rank errors both exceed their caps.
* The static control retains the complete reference inverse and energy
  constraints. It approximates treatment by a stationary recovery response
  at the average interval. This breaks the coupled forward prediction.
* The standalone solver uses the full inverse and pacing logic outside
  the retained predictor. It passes smoke and fails the predictor prefix.
* The untouched starter stops at the unfinished coefficient function.
  Missing rows in blocked executions count as failures.

## Measurements

The image is bmebench-a-bme-126-npjdigitalme-rapid-prediction-of-c:r1 on
native linux/arm64. All runs use automatic container removal, disabled
network, two CPUs and a 3 GiB memory and swap-inclusive cap. The recorded
times are wall time for test.sh including generation and grading. The
Docker image ID is in r1/image.txt. These are direct Docker trials.
No new native Harbor trial is claimed.

The development seeds start at 176150. A separate set starts at 860320.
Each set has four contiguous groups of ten hearts, with subject index added
to the starting seed. Evaluation uses permutation seed 1847. The private
runner changes only the seed in a temporary verifier copy. Worst means the
largest heart error across the four separate maximum tests. Each percent
margin uses 100 × (1 − unrounded error / ceiling). The discrete risk
constraint and exact physical tolerances are separate from the continuous
error axes.
