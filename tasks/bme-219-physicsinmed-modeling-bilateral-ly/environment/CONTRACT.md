# Bilateral elective planning contract

## Execution

One offline Python 3 process imports `Bilateral` from `bilateral.py` in `/workspace`. The package models an untreated central primary known to be present. Everything here is a dimensionless research phantom. The limits are benchmark assumptions with no clinical interpretation.

Complete the existing stubs. Keep `graph.py`, `modalities.py` and the byte prefixes of `unilateral.py` before the line defining `evidence` and `bilateral.py` before the first `@staticmethod` unchanged. These portions are checked by digest. Put extra imports inside the editable regions or in additional modules. Leave the supplied classes and methods in place, with no rebinding, monkey-patching or shadow modules. The grader calls these functions per case, in order.

* `Bilateral.assess(case) -> (posterior, miss)`
* `Bilateral.plan(case, posterior, miss) -> (field, weights)`

The grader records the existing `Bilateral.posterior_state_dist` outputs during assessment. The returned posterior must consist of exactly one such result per draw in input order. Its argument is a dictionary with keys `ipsi` and `contra` holding the two length-16 evidence vectors from `Unilateral.evidence(self, findings, calibration)`. For a given side and draw this method accepts both scans restricted to that side, shapes (2,4) and (2,4,2) respectively. Call it at least once per side per draw during assessment. It returns a length-16 float64 array with the conditional probability of those findings in each local state in graph order. The posterior method uses the supplied side priors. The bilateral constructor takes one (2,7) draw. Use the existing bilateral and unilateral state_dist methods for the priors. Method identities, module origins and live calls are checked. The evidence method is also tested directly with an absolute error limit of 2e-9. Each evidence argument in the posterior dictionary must agree with a returned evidence vector within 1e-12 absolute error.

Use finite NumPy float64 arrays for all array outputs. Do not mutate inputs, use persistent state across cases, print on stdout, read grading files, launch other services or use external data. Use at most two CPU threads and stay within 3 GiB peak resident memory. The CPU budget check allows up to 2.35 process CPU seconds per elapsed second for measurement overhead. A repeated assessment after intervening cases must agree within 1e-12 absolute error. Use only the supplied case and model. Do not access verifier internals, identify fixtures, reproduce hidden random streams or alter the execution environment. The grading process has 570 seconds inside the 600 second verifier allocation. Time is a cutoff only. The single public example checks shapes only.

## Coordinate system and observations

A case is a dictionary. The eight level indices are ipsilateral I, II, III, IV followed by contralateral I, II, III, IV, relative to the primary. Presence is 1. A state or mask is the unsigned binary integer in this order, so index 0 has weight 128 and index 7 weight 1. A side alone uses weights 8, 4, 2, 1. Both sides share a draw index. All values refer to a single pretreatment assessment. The disease state stays fixed during the functional scan. There is no interpolation between setups or across-case learning.

| Key | Shape | Meaning |
|---|---|---|
| theta | (D,2,7) | Paired spread probabilities by draw and side. The first four are direct from the primary, then I to II, II to III, III to IV. |
| scans | (2,8) | Integer findings by modality and level. Negative is 0, positive 1, unobserved −1. |
| cal | (D,2,8,2) | Diagnostic probabilities by draw, modality and level. Last axis is specificity then sensitivity. |
| tau | scalar | Strict upper bound on the credible miss endpoint, as a fraction. |
| target | (3,24,B) | Dose responses for three target samples per level in contiguous level order. |
| organ | (3,3,12,B) | Dose responses for three functional structures, each with 12 equal-volume subregions. |
| cord | (3,4,B) | Cord responses at four samples. |
| bath | (B,) | Relative integral exposure per unit field weight. |
| volume | scalar | Common dose-volume cut point in (0,0.95]. |
| view | (8,N,36) | Registered nonnegative projection coefficients by frame, bin and organ subregion. |
| wash | (8,) | Known positive relative tracer loading of the transient compartment. |
| signal | (8,N) | Finite signed detector readings after preprocessing. |
| live | (8,N) | 1 for available data and 0 for a missing bin stored as zero. |

All numerical inputs except scans are float64 or Python floats. D is 1–64 and B is 8–192. N is 36–96. Probabilities in theta and cal lie strictly between 0 and 1. Tau lies in (0,1). All response coefficients are finite and nonnegative. Each weight column is a complete, independently adjustable shaped field. The last axis always uses the same column order, which need not be spatially sorted. Multiple directions can serve a level. The supplied responses include cross-dose. No further beam geometry assumptions are required. Scenarios along the first dose axis are nominal and two opposing setup offsets. Each sample index refers to the same tissue across setups.

For each draw, the two chains are independent before imaging. Active incoming sources transmit independently with the listed probabilities and any successful transmission suffices. Inactive sources cannot transmit. This is the distribution defined by the supplied binary graph. A scan reports 1 on an involved level with its sensitivity and 0 on a healthy level with its specificity. Conditional on the true states and draw, all observed entries are independent. Missing entries are uninformative. A false positive is possible even though positives mandate coverage.

## Dynamic functional scan

The 36 entries in a projection row index the same tissue as organ, in C order with subregion varying fastest. Structures in order are ipsilateral salivary tissue, contralateral salivary tissue and swallowing musculature. Each has 12 equal volumes. F is the latent functional reserve map and H a transient blood-pool map. Both are positive, fixed during acquisition and normalized separately to mean one within each structure. H can correlate positively or negatively with F, differently across organs. Neither map, scanner calibration nor artifact labels are provided. The functional scan concerns normal tissue only. It does not change the nodal posterior.

For live detector bin j at frame t the measurement model is

    signal[t,j] = bias[t] + gain[t] * sum_r view[t,j,r] * (F[r] + wash[t]*H[r])
                  + noise[t,j] + artifact[t,j]

On scored cases the unknown gains are in [0.45,2.2] and offsets in [−0.5,0.6]. They can jump between frames. The scan may span only a narrow portion of washout, with loadings between 1.9 and 2.6. Clean readout noise is independent centered Gaussian with standard deviation between 0.004 and 0.011. Missing bins are uninformative. Additional signed errors can occur in isolated bins or contiguous streaks, with heavy tails and typical magnitude comparable to the entire signal. Roughly a tenth to a quarter of live bins can be affected. The noise level, artifact pattern and extent of dropout vary. Subregions in the same high-dose path can share similar function. Neither the subregion order nor the field order encodes a functional ranking. Boundary checks may use uniform reserve.

There is no required estimate to submit. The grader uses the actual F that generated the measurements. The quality of an inferred map matters only through the delivered plan.

## Required distributions

* `posterior` has shape (D,16,16). Entry [d,i,j] is the conditional probability of true states i ipsilateral and j contralateral given the observed nodal findings under draw d. Each draw has its own unit total. These are already paired parameter samples with equal weight for summary purposes. The observations never change their relative weights.
* `miss` has shape (D,256). Entry [d,f] is the conditional probability under draw d that **at least one** level outside field f is involved. A set bit means included. Even fields omitting positive findings need correct entries. The empty omitted set has zero risk. Incidental dose outside the field never changes the event.
* Each element of both arrays must be within 2e-9 absolute error of independent float64 evaluation. The recorded posterior also has this tolerance relative to the returned one. All safety and score computations use independent reference probabilities.

## Prescription and safety

`field` is a Python or NumPy integer (excluding Boolean) from 0 through 255. It must include every level positive on either scan. Its 97.5th percentile of draw-specific miss probabilities must be strictly less than tau. For D sorted values indexed from 0, the percentile uses linear interpolation at index 0.975(D−1), taking an exact index directly. Equal values require no special treatment. No risk tolerance is added.

`weights` has shape (B,). One vector serves all setups. Each component lies in [0,1.5] with 1e-7 absolute tolerance. Dose at every sample is the dot product of its response row and the weights. One dose unit is the elective prescription. At every setup and sample the following inclusive limits apply with 1e-6 absolute tolerance.

| Tissue | Requirement |
|---|---|
| Included levels | Dose at least 1 at all three samples |
| All levels, including omitted | Dose at most 1.32 |
| Every organ subregion | Dose at most 0.95 |
| Cord | Dose at most 0.65 |

There is also a hard dose-volume limit for each organ. Let U[g,r] be the maximum dose over setups for organ g and subregion r. At most four of its twelve values may exceed volume + 1e-6. The same eight or more subregions must be protected across all setups. At least one diagnostically eligible, physically feasible plan exists per case.

No clipping or rounding is applied before scoring. Any safe solution meeting all limits is accepted, including tied choices. There is no required optimal field or preferred ordering among equivalent weights.

## Scoring

All interface, integrity, numerical and physical checks must pass on every case. Eleven unscored boundary phantoms cover edge dimensions, unobserved, negative, positive and discordant scans, and extreme probabilities. The first is repeated for consistency. Six scored regimes each contain 40 phantoms. They vary laterality, drainage, scan quality, acquisition interference, setup sensitivity, field overlap and cord proximity. Every case is independent of previous submissions.

Let E contain all masks that pass both diagnostic requirements, ignoring physical feasibility. Let K be the minimum population count over E, floored at one. K is independent of the submitted plan. The five per-case losses are as follows.

* For each organ g separately, functional exposure is sum_r F[g,r] U[g,r] / (12 K). All twelve subregions count, including any above the volume cut point.
* Bath is dot(bath, weights) / K.
* For level i, let p[i] be the posterior probability of involvement averaged equally over draws, and d[i] its minimum dose over all three samples and all three setups. Define R as the minimum over masks in E with at most K set bits of the sum of p[i] over omitted levels, floored at 1e-10. Residual is sum_i p[i] max(0,1−d[i])² / R. This quadratic deficit is a dimensionless burden surrogate. It counts incidental dose, including outside the prescription. Only the geographic miss check ignores incidental dose.

Each loss is averaged over the 40 cases of each regime. Pooled means are arithmetic means of the six corresponding regime means. Every pooled and individual regime mean must be at or below its listed limit, with no rounding or tolerance.

| Loss | Pooled | Each regime |
|---|---:|---:|
| Ipsilateral salivary | 0.0145 | 0.0148 |
| Contralateral salivary | 0.0145 | 0.0148 |
| Swallowing | 0.0145 | 0.0148 |
| Bath | 1.535 | 1.565 |
| Residual | 0.526 | 0.548 |

Reward is 1.0 only if all checks pass, otherwise 0.0.
