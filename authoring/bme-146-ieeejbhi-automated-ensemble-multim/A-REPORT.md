# Round 2 private verification report

Task `bme-146-ieeejbhi-automated-ensemble-multim` · T11_BHI · neuro-signal · linux/arm64

## What changed

The scored execution remains in the frozen CPU PyTorch pipeline. The original classifier, joint fusion head, camera and probability fusion code are unchanged from the archive. Review and shift signatures are preserved. The runner now commits independent copies of outputs, enforces return types and shapes, and checks input integrity at call boundaries. The private source mapping is in `PROVENANCE.md`. I read the prior B report before editing. Its 54 checks describe the earlier task.

* Image evidence advances linearly and chart evidence advances as `2t − t²`. A hidden gate may open and close within the same camera interval. The oracle integrates progress separately by modality. The reference subdivides by the roots and evaluates each active piece independently. An explicit early-fusion example has preactivation `t − t² − 3/16` and opposite contributions of magnitude 0.5 even though its logit difference is zero.
* Each 256-variant audit commits a maximum of 19 captures, with initial weights capped at 0.095. Two sequential reader outcomes produce seven distributions. All routing probabilities must survive compression within 1e-6. The maximum error over those distributions is taken independently for each of five channels before pooling. The oracle searches support exchanges under the routing equalities and refines the exact central moment errors under 35 simultaneous constraints. The grader independently constructs every posterior and recomputes reference quantiles, scales, central moments and interactions.
* Each of twelve clinic regimes runs three independent 24-day shifts across all three camera sizes and adjudication delays of 1, 2 and 4 days. Imaging, chart–photo disagreement and sets spanning both diagnosis groups consume a shared calendar at offsets 0, 1, 3 and 5 days. The grader reconstructs the full 29-day load, volume floors and malignant escalation for each shift. It scores residual log loss and Brier loss against four-day full-imaging comparators, set cardinality and two severity-weighted omission windows. Five prefix probes change future encounters, pending outcomes and unacquired images. Short interfaces and narrow caps are checked separately.
* These are synthetic deployment stressors. They do not establish clinical efficacy. The base image, task limits and minimal public smoke fixture are unchanged. Public content and SHA-256 digests are in `PUBLIC-HANDOFF.md`. The previous B and C reports remain historical.

## Winner reconstruction and replay

The winning trajectory was recovered from the supplied Harbor trial. `a-controls/r1_winner/recover.py` reads literal source writes and replays successful patch hunks in order from the original archived starter. One unsuccessful patch is excluded using its recorded error. The three recovered modules are hashed in `winner.sha256`. The same files ran without changes in both containers. The replay on archived tests earned 54/54 and 1.0. Both complete score summaries and all 52 non-resource case details matched the supplied trial exactly. Only runtime and peak memory differed. See `runs-r2/archived/comparison.json`.

On Round 2 the prior winner passed calibration, integrity, causality and execution checks. Its maximum attribution error was 0.539230 even though completeness passed. It lost routing mass on all 72 lesions with maximum error 0.034543, and failed nine of ten review score checks. It spent 432 acquisitions per shift, yet exceeded capacity in 34 shifts and reached 59 staff slots against 42. These failures independently separate it from the new objective.

## Docker evidence

The image tag was `bmebench-a-bme-146-ieeejbhi-automated-ensemble-multim:r2`. `runs-r2/image.txt` records its immutable ID and architecture. All runs used automatic removal, no networking, two CPUs, 3 GiB cgroup memory and single-thread BLAS/OpenMP. The task itself allows 4 GiB container memory and caps summed peak RSS at 3072 MiB. `runs-r2/frozen.sha256` covers the entire final task. Two fresh cohort offsets were drawn after freezing the task. They regenerate the adjudication cohorts, patients, capture populations, edge inputs and mutations with the same fixed trained panels. The only verifier parameter varied was `COHORT_OFFSET` in a private copy. Validation measures generalization to new examinations on these panels.

| Run | Passed / 57 | Reward | Verifier seconds | Peak summed MiB |
| --- | ---: | ---: | ---: | ---: |
| `oracle` | 57 | 1.0 | 45.887 | 2432.53 |
| `fresh` | 57 | 1.0 | 47.695 | 2430.87 |
| `validation` | 57 | 1.0 | 49.244 | 2433.14 |
| `repeat` | 57 | 1.0 | 62.101 | 2431.06 |
| `fresh-repeat` | 57 | 1.0 | 51.381 | 2432.28 |
| `validation-repeat` | 57 | 1.0 | 59.244 | 2431.77 |
| `r1_winner` | 42 | 0.0 | 70.359 | 2432.11 |
| `strong_competent_baseline` | 54 | 0.0 | 50.342 | 2430.69 |
| `decoupled_or_static` | 51 | 0.0 | 58.959 | 2431.65 |
| `standalone_bypass` | 26 | 0.0 | 41.634 | 2431.73 |
| `nop` | 26 | 0.0 | 44.388 | 2432.10 |

Fresh offsets were `3247897461583` and `731765356782`. Each pair of runs agreed exactly on every review and shift summary, including the daily service loads. The slowest complete verifier shell invocation was 63.703 s, giving 9.10× headroom against the 580 s limit. Summed peak RSS was at most 2433.14 MiB. The image was removed and its absence confirmed. The removal record is in `runs-r2/cleanup.log`.

The competent baseline shares exact calibration and curved attribution with the oracle. It uses ten starts of equality-constrained support exchange, fully corrective bounded quadratic fits over all seven populations, delayed rolling simplex fits with exponential smoothing, entropy acquisition, the shared calendar, adaptive RAPS and the malignant veto. All routing, support and operational constraints passed. Covariance RMS was 0.154582 pooled against 0.133. All twelve regimes failed the 0.143 ceiling, ranging from 0.143943 to 0.167708. Late omission in the compound surge and symptom-collapse regime reached 0.146455 against 0.143. The static control preserves the entire oracle review but uses fixed shift weights and daily entropy quotas independent of follow-up demand. It overbooked nine shifts. The standalone control successfully executed the full implementation in a separate directory. The installed pipeline still evaluated the starter. Nop ran the untouched starter smoke test.

## Continuous margins

Each cell gives pooled / worst regime. Each headroom number uses `100 × (1 − measured / ceiling)` before rounding. Numerical equalities, exact protocol invariants and discrete staff limits are hard constraints. They are excluded from the continuous performance margins. All 108 scored shifts across three distinct cohorts spent exactly 432 acquisitions. The calendar reached 42 slots on 78 shifts. The maximum routing error over all oracle runs was below 7.3e-10.

| Axis | Limits | Dev | Fresh | Validation | Dev margin % | Fresh margin % | Validation margin % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Diagnosis | 0.169 / 0.181 | 0.138140 / 0.147249 | 0.137501 / 0.145884 | 0.137298 / 0.145622 | 18.26 / 18.65 | 18.64 / 19.40 | 18.76 / 19.55 |
| Exceedance | 0.155 / 0.172 | 0.125756 / 0.137027 | 0.129360 / 0.139994 | 0.124032 / 0.136717 | 18.87 / 20.33 | 16.54 / 18.61 | 19.98 / 20.51 |
| Spatial | 0.172 / 0.184 | 0.138800 / 0.147249 | 0.140524 / 0.152095 | 0.137293 / 0.145034 | 19.30 / 19.97 | 18.30 / 17.34 | 20.18 / 21.18 |
| Chart | 0.170 / 0.182 | 0.136918 / 0.145351 | 0.137546 / 0.143663 | 0.135223 / 0.140492 | 19.46 / 20.14 | 19.09 / 21.06 | 20.46 / 22.81 |
| Covariance | 0.133 / 0.143 | 0.108850 / 0.114633 | 0.110047 / 0.118406 | 0.107862 / 0.113367 | 18.16 / 19.84 | 17.26 / 17.20 | 18.90 / 20.72 |
| NLL residual | 0.446 / 0.626 | 0.360451 / 0.493566 | 0.366301 / 0.499261 | 0.356038 / 0.498390 | 19.18 / 21.16 | 17.87 / 20.25 | 20.17 / 20.39 |
| Brier residual | 0.480 / 0.636 | 0.387441 / 0.504764 | 0.395039 / 0.514786 | 0.383271 / 0.512493 | 19.28 / 20.63 | 17.70 / 19.06 | 20.15 / 19.42 |
| Set size | 2.980 / 3.700 | 2.403405 / 2.940683 | 2.410880 / 2.869792 | 2.418547 / 3.004630 | 19.35 / 20.52 | 19.10 / 22.44 | 18.84 / 18.79 |
| Omission | 0.095 / 0.114 | 0.077158 / 0.088893 | 0.078434 / 0.092014 | 0.078039 / 0.090941 | 18.78 / 22.02 | 17.44 / 19.29 | 17.85 / 20.23 |
| Late omission | 0.111 / 0.143 | 0.090955 / 0.118769 | 0.091667 / 0.112690 | 0.090217 / 0.116431 | 18.06 / 16.94 | 17.42 / 21.20 | 18.72 / 18.58 |

All 20 continuous limits were within the requested margin range on each run. Individual margins ranged from 16.54% to 22.81%. Unrounded values and regime failures are recorded in `runs-r2/audit.json`.

## Reproduction

Build from the task's `environment/` with the tag above. From this authoring directory use `./check oracle`, `./check oracle fresh "$(cat runs-r2/fresh.seed)"` and `./check oracle validation "$(cat runs-r2/validation.seed)"`. Use output labels `repeat`, `fresh-repeat`, `validation-repeat` for the second runs with the same offsets. Use `./check NAME` for each negative control and `./a-controls/r1_winner/replay` for the archived positive. Run `python3 audit-r2.py` to check the manifests, results, margins, failed regimes and repeated score identity. Each run directory contains the raw results, reward and console log. Development pilots have separate labels and are excluded from the final evidence. Remove the tagged image after testing.
