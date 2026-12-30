# Multisite clonal dissemination under serial lineage assays

## Execution

Python 3 loads the workspace from its root. The driver in `pipeline.py` expands tumor trees and calls the two functions below. Keep that driver and the bytes before the missing function definitions in both modules unchanged. Replace each stub from its `def` line onward. Helpers may live in other workspace files. Preserve the module names, argument order and execution path. Leave any compiled helpers ready to use. All calls run offline on CPU with two cores available, a 3 GiB working budget (peak resident memory of the worker or any helper, whichever is larger), and one numeric library thread per process. The main run including imports, boundary checks and recurrence audits has 480 seconds. A fresh process has 60 seconds to repeat a scored cohort. For the same cohort, each theta coordinate and each labeling’s probability (zero if absent) must reproduce within absolute 1e-7. The verifier allows 600 seconds overall. There is no speed bonus.

Use only the supplied in-memory data. No test inspection, interprocess interference, import replacement, persistent answer caches or edits to the driver or scoring code. Do not mutate inputs. A process may handle several cohorts. Patients within a cohort share one calibration. Cohorts are independent. The scoring protocol simulates lineage tracing on research phantoms. The team must archive the histories before any assay result is known. The verifier conditions that same archive on every observation prefix. There are no calls to revise it, exchange histories or transfer capacity between cohorts. The assay parameters are benchmark conventions with no clinical interpretation.

## Observations and coordinates

A patient has a rooted directed tree of N clones, including root 0, and K sites numbered 0 through K−1. Site 0 is the primary. Clone parents have smaller indices. The raw fields in the smoke case have the following meanings.

* `parent` has one parent per clone, with −1 for the root only. `snv` gives the number of distinct new mutations on each incoming branch, zero at the root and a positive integer otherwise. Branch distance is the count divided by the sum of all counts.
* `U` is a K by (N+1) matrix of cellular fractions per tumor sample. Column 0 is normal tissue. Column i+1 measures clone i itself, excluding descendants. Every entry in a clone column **strictly greater than 0.05** supplies one terminal observation, called a witness. Fractions are compared in float64 without rounding. Each site and each terminal clone has at least one witness. Observations constrain witness labels only.
* `O` is a length K vector of primary seeding frequencies. Its first entry is zero, all others are positive and sum to one.

Each witness adds a separate leaf at distance zero, attached directly to its clone. They follow all clones in ascending order of (clone, site). This tree is fixed, including multifurcations. No artificial root, node contraction, reattachment or padding. The interface supports 2–7 sites, 2–30 clones, 1–28 witnesses and 1–24 patients per cohort. The scored batch contains 30 cohorts of 24 patients. There are also two interface cohorts of one and two patients. They are subject to all functional checks including calibration, capacity and marker probabilities, and excluded from the performance averages.

## Required functions

`v_optimizer.infer(trees, organs)` receives two parallel lists. For W witnesses and D=N+W nodes, each tree is a tuple of CPU tensors `(A,G,L)`.

| Tensor | Type, shape | Meaning |
|---|---|---|
| A | float64 D × D | A[i,j] is one on a direct parent i to child j edge, zero elsewhere |
| G | float64 D × D | branch distance on each such edge, zero elsewhere |
| L | int64 K × W | one-hot witness site by column |
| organs[p] | float64 K | frequency vector for patient p |

Return `(theta, panels)` using Python lists or tuples for sequences and native Python integers or floats for numbers. Booleans are excluded. `theta` is a three-element probability vector in (migrations, comigrations, seeding sites) order. `panels` has one list per patient in input order. Each patient receives 1 to 20 pairs `(labels, weight)`. For a cohort of P patients, the **total** number of pairs across patients must be at most **12P**. Each labels list contains exactly N Python integers giving the sites of origin of clones in index order. Root origin must be 0. All other sites of origin are free within range. Do not include witnesses in this list. Each weight must be strictly positive, with no repeated labeling in a panel. Probability vectors are nonnegative and sum to one within absolute 1e-7, including the vector of panel weights. All numbers must be finite. Order within a panel is immaterial. No particular ordering or selection among ties is required.

`vertex_labeling_util.temporal(A, V)` receives one expanded adjacency as above and a hard float64 CPU one-hot tensor of shape B × K × D including the witnesses. Return a real numeric CPU tensor of shape (B,) giving the exact integer recurrence counts defined below. This is also audited on batches of up to 96 valid labelings that need not be parsimonious. The driver independently constructs full one-hot panels and computes their five scores. Each score must agree with the definitions below within absolute 1e-7. Returned data including driver certificates must serialize to at most 4 MiB as compact JSON over the 30 scored calls. The size is the UTF-8 byte length of Python json.dumps on the list of pipeline.evaluate results with separators=(",", ":").

## History scores and eligibility

A history is one assignment of all clone origins with all witness sites fixed. Every tree edge with different endpoint sites is a migration, including edges into witnesses. Each migration has a directed route (parent site, child site). Site-to-site cycles and return to the primary are allowed.

* m counts migration edges with multiplicity.
* The recurrence count is the number of migration edges whose child has a **strict descendant** that is the child of another migration with the identical directed route. Count each qualifying earlier edge once even with several later matches. Incomparable edges cannot induce recurrence in one another. There is no restriction on intervening sites or path length.
* c counts distinct directed routes plus that recurrence count.
* s counts distinct sites with outgoing migrations.
* g is the arithmetic mean of −ln(0.01 + branch distance) over migration edges.
* o is the arithmetic mean of −ln(0.01 + O[destination]) over migration edges leaving site 0. Both means have nonempty denominators. Keep multiplicities. No clipping or renormalization of the shifted arguments.

Write x=(m,c,s). A history is ineligible if another history for that patient has no larger value in any coordinate of x and a strictly smaller value in at least one. Every reported history must be eligible. The population H for each patient contains **all** eligible histories, with distinct labelings counted separately even when all their scores coincide. There is no preference for a specific representative of equal scores. Inference inputs have at most 12,000 eligible histories per patient.

## Calibration and report target

All distributions below are over H of a single patient. The notation P(f) means probability proportional to exp(−f) with one term per history. Natural logarithms and unrounded real-valued costs apply throughout. These definitions specify the target irrespective of how it is computed.

For each patient the biological target is the equal mixture R = (P(7g) + P(4o))/2. The cohort parameter θ is the unique minimizer on the closed probability simplex of

    0.04 ||θ||₂² + mean over patients of [ −sum over h in H of R(h) ln P(θ·x)(h) ].

Zero components are allowed. Returned theta must be within 0.0001 per coordinate of this optimum. For each patient the reference distribution Q is P(3 θ·x + 2g + o) at the cohort optimum. The report represents a distribution B with its supplied weights on its listed histories and zero elsewhere. The score uses Q irrespective of the submitted theta.

## Joint lineage frequencies

The seeding indicator Sᵢ for clone i is one if it has any outgoing migration and zero otherwise. An outgoing migration belongs to its **parent clone**, including a migration into a witness. The tracer panel uses three binary markers of this activity. Marker choice is a property of the full unweighted eligible population H.

For a prefix of j selected marker indices, two histories agree if their seeding indicators match at every index in the prefix. The empty prefix makes every pair agree. The next marker is the clone i maximizing the number of **unordered pairs of distinct histories** in H that agree on the prefix and differ at Sᵢ. All clones including the root are candidates at every selection. Ties go to the smallest index, even when every count is zero. Repeated indices are allowed. The markers in selection order are α, β and γ.

The signature of a history is the ordered triple of indicator bits at α, β and γ. The submitted probability of **each of the eight signatures** must equal its probability under Q within absolute 0.00001, separately for each patient. Use sums of original weights before any assay. This preserves joint lineage frequencies for subsequent review.

## Serial observations

Each observation is a noisy binary readout of the corresponding seeding indicator in one fixed history. A specimen has one latent quality for all three assays, independent of the history. The probabilities of intact and degraded quality are 0.72 and 0.28. The first assay reads α. If it is negative the next two read β then γ. If it is positive they read γ then β. Marker names here denote the three positions even if their clone indices coincide.

For a fixed history, quality and prior outcomes, let r count prior positive readouts for that patient. Each positive irreversibly consumes a fraction of the remaining specimen. The probability of a positive at the next assay is **0.74^r times** the table entry. The probability of a negative is one minus this product. There is no other dependence given the history, quality and past outcomes.

| Current marker bit | Intact | Degraded |
|---|---:|---:|
| 0 | 0.04 | 0.12 |
| 1 | 0.95 | 0.54 |

For a binary outcome prefix y of length t, Lᵧ(h) is the sum over the two qualities of their prior probabilities times the product of the t conditional readout probabilities for history h. The empty prefix has likelihood one. For either starting distribution D (the full reference Q or submitted archive B), its conditional distribution at y is

    Dᵧ(h) = D(h) Lᵧ(h) / sum over h' in H of D(h') Lᵧ(h').

Quality is shared across rounds. Each distribution has its own normalizer. Calibration, eligibility, marker indices and the original archive remain fixed. Only the observed prefix affects conditioning.

## Measurements and grading

For a history h define five arrays. Counts retain multiplicity and include migrations to witnesses.

| Measurement | Array F(h) | Divisor d | Pooled maximum | Regime scale b |
|---|---|---:|---:|---:|
| Origin | N × K one-hot site of origin for every clone | N | 0.142 | 0.142 |
| Seeder | N seeding indicators Sᵢ | N | 0.0915 | 0.0915 |
| Route | K × K migration counts by source and destination site, diagonal zero | K | 0.135 | 0.170 |
| Carrier | N × K outgoing migration counts by parent clone and destination site | N | 0.113 | 0.113 |
| Joint seeding | N × N products Sᵢ Sⱼ for all ordered clone pairs, including the diagonal | N² | 0.0915 | 0.0915 |

For one patient and one array let Δᵧ be the expectation of F under Bᵧ minus its expectation under Qᵧ. The patient error is

    sqrt( (1 / (4d)) sum over t=0..3 of [ 2^(−t) sum over all y of length t of ||Δᵧ||²_F ] ).

The squared Frobenius norm sums squared differences over all entries. The four epochs have equal weight. Within each epoch, every possible prefix receives equal weight, including rare outcomes. Take the square root once per patient and array.

The pooled errors are the five arithmetic means over all 720 scored patients. Each must meet its pooled maximum. There are six evaluation regimes of five complete cohorts each. For regime j let eᵢ be the arithmetic mean of patient error i over its 120 patients. Each regime independently requires

    risk(j) = (sum over i=1..5 of (eᵢ / bᵢ)^8)^(1/8) / aⱼ  ≤  1.

| Regime | Spread or observation setting | aⱼ |
|---|---|---:|
| 1 | Organ preference | 1.25 |
| 2 | Ancestral return | 1.23 |
| 3 | Multifurcation | 1.23 |
| 4 | Parallel spread | 1.27 |
| 5 | Scale and observation threshold | 1.05 |
| 6 | Calibration contrast | 1.20 |

Regime membership is used only for scoring. It is not an input. All limits include equality and apply to unrounded values. Reward is one exactly when every functional, resource, integrity, pooled and regime requirement passes. Otherwise it is zero. The public smoke case checks interface shapes only.
