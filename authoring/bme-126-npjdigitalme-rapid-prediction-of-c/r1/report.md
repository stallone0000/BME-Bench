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

| Docker run | Reward | Pass / total | Verifier s | Peak bytes |
|---|---:|---:|---:|---:|
| devFinal | 1.0 | 46 / 46 | 79.907 | 826609664 |
| dev2 | 1.0 | 46 / 46 | 73.079 | 826302464 |
| freshFinal | 1.0 | 46 / 46 | 61.837 | 825171968 |
| fresh2 | 1.0 | 46 / 46 | 83.133 | 826011648 |
| r0_winner | 0.0 | 1 / 46 | 404.193 | 1137438720 |
| strong_competent_baseline | 0.0 | 29 / 46 | 65.162 | 754868224 |
| decoupled_or_static | 0.0 | 1 / 46 | 49.882 | 825643008 |
| standalone_bypass | 0.0 | 0 / 46 | 5.325 | 320950272 |
| nop | 0.0 | 0 / 46 | 21.968 | 699867136 |

The slowest of the four oracle verifications had 7.22× time headroom. The slowest worker had 9.98×.

| Error | Scope | Limit | Dev | Fresh |
|---|---|---:|---:|---:|
| conduction | mean | 0.98 | 0.787562 (19.64%) | 0.779845 (20.42%) |
| recovery | mean | 0.132 | 0.108701 (17.65%) | 0.103911 (21.28%) |
| timing | mean | 0.48 | 0.392898 (18.15%) | 0.383037 (20.20%) |
| deflections | mean | 3.4 | 2.796538 (17.75%) | 2.707113 (20.38%) |
| conduction | worst | 2.4 | 1.918259 (20.07%) | 1.954665 (18.56%) |
| recovery | worst | 0.245 | 0.190378 (22.29%) | 0.201934 (17.58%) |
| timing | worst | 0.61 | 0.505634 (17.11%) | 0.479893 (21.33%) |
| deflections | worst | 4.9 | 4.057971 (17.18%) | 3.886398 (20.69%) |
| gain | mean | 1.43 | 1.131810 (20.85%) | 1.166862 (18.40%) |

Numerical rows agree exactly between repeats for all hearts, regimes and
the pooled checks. Maximum true risk regret was 0.03014 ms on development
and 0.37095 ms on the second set, below 0.45 ms.

The unmodified Round 0 winner produced 40 complete results. All 40 exceeded
every continuous axis, 39 missed a per-lead program optimum, and 18
exceeded the true risk tolerance. Maximum regret was 7.73503 ms. The
worker passed execution and the physical reconstruction of the zero-gain
model agreed with its maps. The failure was substantive.

The strong control failed 12 individual hearts in four regimes. Pooled
timing was 0.57271 ms and deflections 3.43347%. Every regime exceeded
the timing ceiling. Both scar and tachy exceeded the deflection ceiling.
The largest true regret was 0.48657 ms. The static control failed every
heart. The standalone and nop controls produced no graded heart records.

The audit accepted 40 clean plans and rejected 400 mutations. Of 3,408
lead and program pairs, 1,953 were feasible. Checking only the sum of
initial energy and nominal recharge would have admitted 735 unsafe pairs.
For 99 leads no one-beat optimum was optimal at five beats. The corresponding
count was 187 for two beats, allowing any tie and requiring feasible
five-beat programs throughout. The independent heap check differed by
at most 8.53 × 10⁻¹⁴ ms.

## Calibration history and limitations

The nonoverlapping challenge set at 860320 was first evaluated after
freezing the inverse code, then used with development measurements to
calibrate limits. Those initial results are in bank2 and freshcheck.
Calibration is empirical. The two evaluations are not independent
estimates of success on arbitrary new seeds.

An extra set at 628410 exposed a numerical problem in the contact prior
when local weights approached zero. The stable fit puts the prior diagonal
in the denominator and centers the log density before exponentiation.
The original failure is retained in holdout. Final trials use the stabilized
fit on every heart.

The pre_response folder retains the previous loss definition and runs.
On a separate test at 441930 two hearts exceeded the former individual
gain ceiling of 2.74 percentage points. Weakly traversed sectors could
have substantial parameter error despite accurate full rapid fields.
The final contract therefore adds a physical check on the six calibration
wavefronts under the reported parameters. It retains the pooled gain
ceiling of 1.43, and replaces the individual gain ceiling with simultaneous
bounds of 4.9 percentage points on gain RMS and 0.245 ms on full rapid
field RMS. The pooled recovery axis takes the maximum within each heart,
so a high gain error cannot be canceled by a small field error. The
physical scaling factors are benchmark utility weights, without clinical
interpretation. No hearts were filtered, substituted or excluded. The
full-regime and pooled metrics in the table are the binding scopes. Raw
component errors and the individual regime rows are retained in each
results.json.

The labels blind and holdout2 in the final runs refer to replays of those
diagnostic draws. They were known during revision. The unseen draw at
580710 was reserved until the final source, thresholds and verifier were
frozen in final.sha256.

The 15–24% calibration target holds on every continuous gate on the
two primary suites. It does not hold uniformly on the additional draws.
The final untouched draw passed 46/46. Its pooled conduction and gain
margins were 12.65% and 10.75%. Its maximum conduction and recovery
margins were 27.80% and 6.49%. Of the earlier stress replays, 441930
had a nonbinding maximum conduction gap of 41.15% and 628410 had an
8.12% pooled conduction gap. These are significant cohort effects. Do
not treat the primary margins as a guarantee for arbitrary reseeding.
No limits were changed after the final validation draw.

Additional draws are listed in conduction, recovery, timing and deflection order. Their margins are diagnostic.

| Additional draw | Starting seed | Reward | Seconds | Pooled errors | Worst errors |
|---|---:|---:|---:|---|---|
| blind | 441930 | 1.0 | 83.362 | 0.73364, 0.10101, 0.38305, 2.74576 | 1.41241, 0.22634, 0.47740, 3.80117 |
| holdout2 | 628410 | 1.0 | 64.341 | 0.90044, 0.10890, 0.38571, 2.74315 | 1.75341, 0.21897, 0.51839, 4.20420 |
| unseen | 580710 | 1.0 | 76.464 | 0.85602, 0.10953, 0.38019, 2.78346 | 1.73285, 0.22909, 0.48338, 4.11160 |

## Reproduction

Run `./run-gate.sh` from this authoring directory. It checks the source
manifest, builds the one approved image, runs both primary suites twice
and five private controls, executes both audits, checks the repeat
records and removes the image. The verifier emits 46 records, including
an execution check, 40 hearts, four worst-case rows and one pooled row.
A negative control can pass execution while earning reward zero.

Use `bash r1/gate.sh blind holdout2 unseen` while the same image exists
to reproduce the supplementary challenges. Each run directory under r1
contains a reward file, JSON records and a runner log. The archived task
and earlier B and C reports concern Round 0. Role B should freeze and
review the current files independently.
