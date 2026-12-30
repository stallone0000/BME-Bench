# Multisite clonal dissemination

## Execution

Python 3 loads the workspace from its root. The driver in `pipeline.py` expands tumor trees and calls the two functions below. Keep that driver and the bytes before the missing function definitions in both modules unchanged. Replace each stub from its `def` line onward. Helpers may live in other workspace files. Preserve the module names, argument order and execution path. Leave any compiled helpers ready to use. All calls run offline on CPU with two cores available, a 3 GiB total working budget, and one numeric library thread per process. The entire inference process including imports and audits has 480 seconds. The verifier allows 600 seconds overall. There is no speed bonus.

Use only the supplied in-memory data. No test inspection, interprocess interference, import replacement, persistent answer caches or edits to the driver or scoring code. Do not mutate inputs. A process may handle several cohorts. Patients within a cohort share one calibration. Cohorts are independent. This is retrospective inference on research phantoms with no time axis or prospective decisions.

## Observations and coordinates

A patient has a rooted directed tree of N clones, including root 0, and K sites numbered 0 through K−1. Site 0 is the primary. Clone parents have smaller indices. The raw fields in the smoke case have the following meanings.

* `parent` has one parent per clone, with −1 for the root only. `snv` gives the number of distinct new mutations on each incoming branch, zero at the root and a positive integer otherwise. Branch distance is the count divided by the sum of all counts.
* `U` is a K by (N+1) matrix of cellular fractions per tumor sample. Column 0 is normal tissue. Column i+1 measures clone i itself, excluding descendants. Every entry in a clone column **strictly greater than 0.05** supplies one terminal observation, called a witness. Fractions are compared in float64 without rounding. Each site and each terminal clone has at least one witness. Observations constrain witness labels only.
* `O` is a length K vector of primary seeding frequencies. Its first entry is zero, all others are positive and sum to one.

Each witness adds a separate leaf at distance zero, attached directly to its clone. They follow all clones in ascending order of (clone, site). This tree is fixed, including multifurcations. No artificial root, node contraction, reattachment or padding. The interface supports 2–7 sites, 2–30 clones, 1–28 witnesses and 1–24 patients per cohort. The scored batch has 12 cohorts of 24 patients. No cases are streamed between calls.

## Required functions

`v_optimizer.infer(trees, organs)` receives two parallel lists. For W witnesses and D=N+W nodes, each tree is a tuple of CPU tensors `(A,G,L)`.

| Tensor | Type, shape | Meaning |
|---|---|---|
| A | float64 D × D | A[i,j] is one on a direct parent i to child j edge, zero elsewhere |
| G | float64 D × D | branch distance on each such edge, zero elsewhere |
| L | int64 K × W | one-hot witness site by column |
| organs[p] | float64 K | frequency vector for patient p |

Return `(theta, panels)` with native Python numbers and lists. `theta` is a three-element probability vector in (migrations, comigrations, seeding sites) order. `panels` has one list per patient in input order. A list contains one to six pairs `(labels, weight)`. Each labels list contains exactly N Python integers giving the sites of origin of clones in index order. Root origin must be 0. All other sites of origin are free within range. Do not include witnesses in this list. Each weight must be strictly positive, with no repeated labeling in a panel. Probability vectors are nonnegative and sum to one within absolute 1e-7, including the vector of panel weights. All numbers must be finite. Order within a panel is immaterial. No particular ordering or selection among ties is required.

`vertex_labeling_util.temporal(A, V)` receives one expanded adjacency as above and a hard float64 CPU one-hot tensor of shape B × K × D including the witnesses. Return a real numeric CPU tensor of shape (B,) giving the exact integer recurrence counts defined below. This is also audited on batches of up to 96 valid labelings that need not be parsimonious. The driver independently constructs full one-hot panels and computes their five scores. Each score must agree with the definitions below within absolute 1e-7. Returned data including driver certificates must serialize to at most 4 MiB as compact JSON over the batch.

## History scores and eligibility

A history is one assignment of all clone origins with all witness sites fixed. Every tree edge with different endpoint sites is a migration, including edges into witnesses. Each migration has a directed route (parent site, child site). Site-to-site cycles and return to the primary are allowed.

* m counts migration edges with multiplicity.
* The recurrence count is the number of migration edges whose child has a **strict descendant** that is the child of another migration with the identical directed route. Count each qualifying earlier edge once even with several later matches. Incomparable edges cannot induce recurrence in one another. There is no restriction on intervening sites or path length.
* c counts distinct directed routes plus that recurrence count.
* s counts distinct sites with outgoing migrations.
* g is the arithmetic mean of −ln(0.01 + branch distance) over migration edges.
* o is the arithmetic mean of −ln(0.01 + O[destination]) over migration edges leaving site 0. Both means have nonempty denominators. Keep multiplicities. No clipping or renormalization of the shifted arguments.

Write x=(m,c,s). A history is ineligible if another history for that patient has no larger value in any coordinate of x and a strictly smaller value in at least one. Every reported history must be eligible. The population H for each patient contains **all** eligible histories, with distinct labelings counted separately even when all their scores coincide. There is no preference for a specific representative of equal scores.

## Calibration and report target

All distributions below are over H of a single patient. The notation P(f) means probability proportional to exp(−f) with one term per history. Natural logarithms and unrounded real-valued costs apply throughout. These definitions specify the target irrespective of how it is computed.

For each patient the biological target is the equal mixture R = (P(7g) + P(4o))/2. The cohort parameter θ is the unique minimizer on the closed probability simplex of

    0.04 ||θ||₂² + mean over patients of [ −sum over h in H of R(h) ln P(θ·x)(h) ].

Zero components are allowed. Returned theta must be within 0.0001 per coordinate of this optimum. For each patient the reference distribution Q is P(3 θ·x + 2g + o) at the cohort optimum. The report represents a distribution B with its supplied weights on its listed histories and zero elsewhere. The score uses Q irrespective of the submitted theta.

## Measurements and grading

For a single history define the following arrays. An outgoing edge always belongs to its **parent clone**, even when the child acquired new mutations or is a witness.

| Measurement | Entries | Divisor d |
|---|---|---|
| Origin | N × K indicator of site of origin for each clone | N |
| Seeding clone | N indicators of at least one outgoing migration | N |
| Route | K × K counts of migrations for each ordered site pair, diagonal zero | K |
| Clone to destination | N × K counts of outgoing migrations from each clone to each site | N |

For each array F the patient error is the square root of the **sum** of squared entrywise differences between its expectation under B and its expectation under Q, divided inside the root by d. Include every entry. Cohort errors are arithmetic means of patient errors. Pooled errors are arithmetic means of cohort errors. The four pooled errors must each be at most the respective pooled maximum. Each cohort separately has a joint error ceiling. For each of its four mean errors eᵢ let bᵢ be the scale from the last column. The largest cohort risk must be at most 1, where

    risk = (sum over the four measurements of (eᵢ / bᵢ)^8)^(1/8).

There is no division by four. This puts a hard upper bound on every individual component and penalizes simultaneous degradation. All comparisons include equality and use unrounded values.

| Error | Pooled maximum | Cohort risk scale |
|---|---:|---:|
| Origin | 0.066 | 0.096 |
| Seeding clone | 0.043 | 0.064 |
| Route | 0.057 | 0.110 |
| Clone to destination | 0.0435 | 0.062 |

Reward is one exactly when all limits, calibration checks, recurrence audits, eligibility and interface requirements pass. Otherwise it is zero. The public smoke case checks interface shapes only.
