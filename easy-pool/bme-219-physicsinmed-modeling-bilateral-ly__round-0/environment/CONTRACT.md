# Bilateral elective planning contract

## Execution

One offline Python 3 process imports `Bilateral` from `bilateral.py` in `/workspace`. The package models an untreated central primary known to be present. Everything here is a dimensionless research phantom. The limits are benchmark assumptions with no clinical interpretation.

Complete the existing stubs. Keep `graph.py`, `modalities.py` and the byte prefixes of `unilateral.py` before the line defining `evidence` and `bilateral.py` before the first `@staticmethod` unchanged. These portions are checked by digest. Put extra imports inside the editable regions or in additional modules. Leave the supplied classes and methods in place, with no rebinding, monkey-patching or shadow modules. The grader calls these functions per case, in order.

* `Bilateral.assess(case) -> (posterior, miss)`
* `Bilateral.plan(case, posterior, miss) -> (field, weights)`

The grader records the existing `Bilateral.posterior_state_dist` outputs during assessment. The returned posterior must consist of exactly one such result per draw in input order. Its argument is a dictionary with keys `ipsi` and `contra` holding the two length-16 evidence vectors from `Unilateral.evidence(self, findings, calibration)`. For a given side and draw this method accepts both scans restricted to that side, shapes (2,4) and (2,4,2) respectively. Call it at least once per side per draw during assessment. It returns a length-16 float64 array with the conditional probability of those findings in each local state in graph order. The posterior method uses the supplied side priors. The bilateral constructor takes one (2,7) draw.

Use finite NumPy float64 arrays for all array outputs. Do not mutate inputs, use persistent state across cases, print on stdout, read grading files, launch other services or use external data. Use at most two CPU threads and stay within 3 GiB total memory. The grading process has 570 seconds inside the 600 second verifier allocation. Time is a cutoff only. The single public example checks shapes only.

## Coordinate system and observations

A case is a dictionary. The eight level indices are ipsilateral I, II, III, IV followed by contralateral I, II, III, IV, relative to the primary. Presence is 1. A state or mask is the unsigned binary integer in this order, so index 0 has weight 128 and index 7 weight 1. A side alone uses weights 8, 4, 2, 1. Both sides share a draw index. All values refer to a single pretreatment assessment. There is no time evolution, padding, interpolation between setups or across-case learning.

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

All numerical inputs except scans are float64 or Python floats. D is 1–64 and B is 8–192. Probabilities in theta and cal lie strictly between 0 and 1. Tau lies in (0,1). All response coefficients are finite and nonnegative. Each weight column is a complete, independently adjustable shaped field. The last axis always uses the same column order, which need not be spatially sorted. Multiple directions can serve a level. The supplied responses include cross-dose. No further beam geometry assumptions are required. Scenarios along the first dose axis are nominal and two opposing setup offsets. Each sample index refers to the same tissue across setups.

For each draw, the two chains are independent before imaging. Active incoming sources transmit independently with the listed probabilities and any successful transmission suffices. Inactive sources cannot transmit. This is the distribution defined by the supplied binary graph. A scan reports 1 on an involved level with its sensitivity and 0 on a healthy level with its specificity. Conditional on the true states and draw, all observed entries are independent. Missing entries are uninformative. A false positive is possible even though positives mandate coverage.

## Required distributions

* `posterior` has shape (D,16,16). Entry [d,i,j] is the conditional probability of true states i ipsilateral and j contralateral given all observed findings under draw d. Each draw has its own unit total. These are already paired parameter samples with equal weight for summary purposes. The observations never change their relative weights.
* `miss` has shape (D,256). Entry [d,f] is the conditional probability under draw d that **at least one** level outside field f is involved. A set bit means included. Even fields omitting positive findings need correct entries. The empty omitted set has zero risk. Incidental dose outside the field never changes the event.
* Each element of both arrays must be within 2e-9 absolute error of independent float64 evaluation. The recorded posterior also has this tolerance relative to the returned one. All safety and score computations use independent reference probabilities.

## Prescription and safety

`field` is a Python or NumPy integer from 0 through 255. It must include every level positive on either scan. Its 97.5th percentile of draw-specific miss probabilities must be strictly less than tau. For D sorted values indexed from 0, the percentile uses linear interpolation at index 0.975(D−1), taking an exact index directly. Equal values require no special treatment. No risk tolerance is added.

`weights` has shape (B,). One vector serves all setups. Each component lies in [0,1.5] with 1e-7 absolute tolerance. Dose at every sample is the dot product of its response row and the weights. One dose unit is the elective prescription. At every setup and sample the following inclusive limits apply with 1e-6 absolute tolerance.

| Tissue | Requirement |
|---|---|
| Included levels | Dose at least 1 at all three samples |
| All levels, including omitted | Dose at most 1.32 |
| Every organ subregion | Dose at most 0.95 |
| Cord | Dose at most 0.65 |

No clipping or rounding is applied before scoring. Any safe solution meeting all limits is accepted, including tied choices. There is no required optimal field or preferred ordering among equivalent weights.

## Scoring

There are 12 hidden regimes with 40 independent phantoms apiece. Diagnosis, spread, observation quality, projected trajectories, scatter and setup sensitivity can vary. Every case must pass all interface, probability and safety checks.

Let K be the smallest number of set bits among masks satisfying both diagnostic requirements (positive inclusion and credible miss), floored at one. This reference size is independent of delivered dose and of the submitted mask. The quadratic exposure normalization accounts for the increasing overlap of field paths with larger target sets. The following five losses are computed per case.

* For each structure separately, each subregion's dose is its **maximum across setups**. Its spared-volume score is the arithmetic mean of the eight lowest such doses out of twelve, multiplied by 100/K². Ties at the boundary have identical contribution. The structures in input order represent the two salivary regions (ipsilateral, contralateral) and swallowing musculature.
* Bath is the dot product of bath and weights divided by K.
* Residual is the arithmetic mean of miss probabilities for the selected field across draws divided by tau.

Each column is averaged across cases within each regime. The pooled score is the arithmetic mean of the twelve regime means. Every pooled and regime mean must be at or below its listed limit, without rounding or tolerance.

| Loss | Pooled | Each regime |
|---|---:|---:|
| Ipsilateral salivary | 0.159 | 0.194 |
| Contralateral salivary | 0.162 | 0.187 |
| Swallowing | 0.151 | 0.178 |
| Bath | 1.378 | 1.440 |
| Residual | 0.580 | 0.741 |

Reward is 1.0 only if all checks pass, otherwise 0.0.
