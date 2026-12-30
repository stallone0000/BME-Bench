# Multisite clonal dissemination under paired lineage assays

## Execution

Python 3 loads the workspace from its root. The driver in `pipeline.py` expands tumor trees and calls the two functions below. Keep that driver and the bytes before the missing function definitions in both modules unchanged. Replace each stub from its `def` line onward. Helpers may live in other workspace files. Preserve the module names, argument order and execution path. Leave any compiled helpers ready to use. All calls run offline on CPU with two cores available, a 3 GiB working budget (peak resident memory of the worker or any helper, whichever is larger), and one numeric library thread per process. The main run including imports, boundary checks and recurrence audits has 480 seconds. A fresh process has 60 seconds to repeat a scored cohort. For the same cohort, each theta coordinate and each labeling’s probability (zero if absent) must reproduce within absolute 1e-7. The verifier allows 600 seconds overall. There is no speed bonus.

Use only the supplied in-memory data. No test inspection, interprocess interference, import replacement, persistent answer caches or edits to the driver or scoring code. Do not mutate inputs. A process may handle several cohorts. Patients within a cohort share one calibration. Cohorts are independent. The scoring protocol simulates lineage tracing on research phantoms. The team must archive the histories before any assay result is known. The verifier conditions that same archive on every observation prefix. There are no calls to revise it, exchange histories or transfer capacity between cohorts. The assay parameters are benchmark conventions with no clinical interpretation.

## Observations and coordinates

A patient has a rooted directed tree of N clones, including root 0, and K sites numbered 0 through K−1. Site 0 is the primary. Clone parents have smaller indices. The raw fields in the smoke case have the following meanings.

* `parent` has one parent per clone, with −1 for the root only. `snv` gives the number of distinct new mutations on each incoming branch, zero at the root and a positive integer otherwise. Branch distance is the count divided by the sum of all counts.
* `U` is a K by (N+1) matrix of nonnegative cellular fractions per tumor sample. Each row sums to one up to floating point roundoff. Column 0 is normal tissue. Column i+1 measures clone i itself, excluding descendants. Every entry in a clone column **strictly greater than 0.05** supplies one terminal observation, called a witness. Fractions are compared in float64 without rounding. Each site and each terminal clone has at least one witness. Observations constrain witness labels only.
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

Return `(theta, panels)` using Python lists or tuples for sequences and native Python integers or floats for numbers. Booleans are excluded. `theta` is a three-element probability vector in (migrations, comigrations, seeding sites) order. `panels` has one list per patient in input order. Each patient receives 1 to 20 pairs `(labels, weight)`. For a cohort of P patients, the **total** number of pairs across patients must be at most **12P**. Each labels sequence contains exactly N Python integers giving the sites of origin of clones in index order. Root origin must be 0. All other sites of origin are free within range. Do not include witnesses in this list. Each weight must be strictly positive, with no repeated labeling in a panel. Probability vectors are nonnegative and sum to one within absolute 1e-7, including the vector of panel weights. All numbers must be finite. Order within a panel is immaterial. No particular ordering or selection among ties is required.

`vertex_labeling_util.temporal(A, V)` receives one expanded adjacency as above and a hard float64 CPU one-hot tensor of shape B × K × D including the witnesses. Return a real numeric CPU tensor of shape (B,) giving the integer recurrence counts defined below (absolute tolerance 1e-7). This is also audited on batches of up to 96 valid labelings that need not be parsimonious. The driver independently constructs full one-hot panels and computes their five scores. Each score must agree with the definitions below within absolute 1e-7. Returned data including driver certificates must serialize to at most 4 MiB as compact JSON over the 30 scored calls. The size is the UTF-8 byte length of Python json.dumps on the list of pipeline.evaluate results with separators=(",", ":").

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

The seeding signature is the ordered triple (α, β, γ) of the resulting bit values. A second panel reports site of origin. Its candidates are all pairs (i,k) of clone and site, including clone 0 and site 0. The bit for (i,k) is one if clone i originates at site k, zero otherwise. Select two positions δ and ε in order. For each position maximize the number of unordered pairs of distinct histories in H agreeing on **all previously chosen positions across both panels** and differing on this candidate bit. In particular δ uses all three seeding positions and ε uses those three and δ. Break ties by smallest clone then smallest site, including zero-count ties. Repeated positions are allowed. The origin signature is the ordered pair (δ, ε) of bit values.

Both panels were measured separately before follow-up. For each patient, B must reproduce under its original weights each of the eight seeding signature probabilities under Q and each of the four origin signature probabilities under Q. Absolute tolerance is 0.00001 on each probability. The association between the two panels is assessed below. A history always carries its own five bits. No independent reassignment of origin or seeding observations is permitted.

## Five serial readouts

The same history and specimen persist for all five readouts. Let y₁ through y₅ be the binary results, with one denoting a positive. The marker positions are read in this order, even if positions refer to repeated markers.

1. Read α.
2. Read δ if y₁ is zero, otherwise ε.
3. Read β if y₂ is zero, otherwise γ.
4. Read the other position of (δ, ε).
5. Read the other position of (β, γ).

Before the first readout, the latent quality is intact with probability 0.72 and degraded with probability 0.28, independent of the history. The available fraction f starts at one. Given the history, quality and past outcomes, the probability of a positive is f times the table entry for the current true bit x. The probability of a negative is one minus that product.

| x | Intact | Degraded |
|---|---:|---:|
| 0 | 0.025 | 0.10 |
| 1 | 0.97 | 0.58 |

After observing y at this position, multiply f by 0.80 for a positive or 0.98 for a negative, and additionally by 0.94 if x is one. A currently intact specimen then becomes degraded with conditional probability 0.16 for a positive or 0.025 for a negative. Otherwise it stays intact. Degradation is permanent. There is no other dependence. Neither quality nor the remaining fraction is observed. These are synthetic research conventions.

For a binary result prefix y of length t, Lᵧ(h) is its probability given history h, summed over initial quality and all subsequent quality paths. Each path has probability equal to the product of the initial, readout and transition probabilities above. The empty prefix has likelihood one. For either original distribution D in {Q, B} define

    Zᵧ(D) = sum over histories h of D(h) Lᵧ(h)
    Dᵧ(h) = D(h) Lᵧ(h) / Zᵧ(D).

Each distribution has its own normalizer. A forecast at y is the natural log odds of the next positive result,

    ℓᵧ(D) = ln( Z(y appended with 1, D) / Z(y appended with 0, D) ),

where Z(prefix, D) means the normalizer for that prefix. Calibration, marker positions, eligibility and the archive stay fixed throughout. No forecast or posterior is submitted separately.

## Measurements and grading

For one history define the following five arrays. Counts retain multiplicity and include migrations to witnesses.

| Measurement | Array F(h) | Divisor d |
|---|---|---:|
| Origin | N × K one-hot site of origin for every clone | N |
| Seeder | N seeding indicators Sᵢ | N |
| Route | K × K counts by source and destination site, diagonal zero | K |
| Carrier | N × K outgoing migration counts by parent clone and destination site | N |
| Panel linkage | 8 × 4 one-hot array at the history's seeding signature row and origin signature column | 1 |

For one patient and one array let Δᵧ be the expectation of F under Bᵧ minus its expectation under Qᵧ. The patient error is

    sqrt( (1 / (6d)) sum over t=0..5 of [ 2^(−t) sum over all y of length t of ||Δᵧ||²_F ] ).

The squared Frobenius norm sums squared differences over all entries. All 63 prefixes count, including the empty prefix. The sixth patient error, Forecast, covers prediction of results three through five. At these times at least one position from each panel has been read. Its value is

    sqrt( (1 / 3) sum over t=2..4 of [ 2^(−t) sum over all y of length t of (ℓᵧ(B) − ℓᵧ(Q))² ] ).

Each epoch in the relevant range receives equal weight and every possible prefix in an epoch receives equal weight, including rare outcomes. Take each square root once per patient.

The six pooled errors are the arithmetic means over all 720 scored patients. Each must meet its own maximum.

| Measurement | Pooled maximum | Regime scale b |
|---|---:|---:|
| Origin | 0.218 | 0.218 |
| Seeder | 0.146 | 0.146 |
| Route | 0.265 | 0.298 |
| Carrier | 0.178 | 0.178 |
| Panel linkage | 0.485 | 0.485 |
| Forecast | 0.532 | 0.532 |

There are six regimes of five complete cohorts each. Within regime j let eᵢ be the arithmetic mean of error i over its 120 patients. Each regime independently requires

    risk(j) = (sum over i=1..6 of (eᵢ / bᵢ)^12)^(1/12) / aⱼ  ≤  1.

| Regime | Spread or observation setting | aⱼ |
|---|---|---:|
| 1 | Organ preference | 1.18 |
| 2 | Ancestral return | 1.14 |
| 3 | Multifurcation | 1.22 |
| 4 | Parallel spread | 1.21 |
| 5 | Scale and observation threshold | 1.03 |
| 6 | Calibration contrast | 1.19 |

Regime membership is used only for scoring and is absent from the input. Limits include equality and apply to unrounded values. Reward is one exactly when every functional, resource, integrity, pooled and regime requirement passes. Otherwise it is zero. The public smoke case checks interface shapes only.
