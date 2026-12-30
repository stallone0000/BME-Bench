# Streaming findings review API

## Scope and commitment

One stream is an ordered series of batches of paired synthetic echo findings. Each sentence is a distinct review field. Fields can come from different examinations. Never merge facts between fields or infer a patient trajectory. The shared state belongs to the extraction and review service.

The viewer accepts exactly 16 equal-weight interpretations. One call reveals an entire batch. It reveals zero fields from later batches. The return commits all choices in the batch irrevocably. Row j extends row j of the preceding batch. No reordering of committed history, resampling of past rows, resetting a ledger or borrowing capacity from another row is possible. All calls are self-contained and may be repeated. Independent streams begin from scratch.

## Python boundary

Use the image's system Python 3 in `/workspace`. Edit `relation.py` and `rewards.py` in place. Local helpers and offline compiled extensions are allowed. Keep `utils.py` and `reader.py` byte-identical, preserve the PyTorch module and fixed scoring head (maximum absolute float64 logit difference strictly below 1e-12), and preserve exact legacy reward behavior including empty inputs. A clean copy of the supplied scorer and reader generates the evidence. The evaluator imports these two entry points directly.

* `relation.RelationExtractor().decode(report)` returns a Python list of 16 lists. Each contains one list per **current** sentence in input order. Each sentence list contains one ordinary Python int per group in input order. Return the zero-based index of the selected alternative, or -1 for an allowed omission. Repeated rows are legal. No tie preference applies.
* `rewards.compute_reward(hypothesis_annotation_list, reference_annotation_list, "audit")` receives two individual annotation dictionaries, hypothesis first. Return an ordinary Python list of three ordinary Python ints `[matched_mass, hypothesis_mass, reference_mass]` for this sentence. Counts must be exact for all interpretations. The evaluator uses `reader.materialize(sentence, choices)` and `reader.materialize(sentence)` and also checks standalone annotations. Those may have arbitrary string IDs, reordered entities, repeated facts, unequal masses or no entities. On standalone inputs the measurement rule below still applies even if a measurement attaches to an ordinary root.

Leave arguments unchanged, write nothing to stdout and return deterministic results. Use only supplied inputs, local code and CPU. No outside services, future data, evaluator access, interpreter or system modifications, or communication outside these APIs. The verifier has 2 CPUs, a 560 second budget from grader module startup through input preparation and grading (600 second outer timeout), and a 3 GiB limit on the sum of the grader's and completed worker's peak RSS (3,145,728 KiB). Candidate code runs in one persistent worker. The image has 4096 MB RAM and no GPU. Time is a guard only.

## Evidence

`report` contains the current batch fields below plus `history`, `ledger` and `callbacks`.

* `history` is a list of the 0 through 3 earlier batch dictionaries in chronological order, without nested history, ledger or callbacks. It contains only their evidence.
* `ledger` is a list of 16 integer lists `[q,h,U,S]`, in committed row order, supplied by the service at the start of this batch. All start at zero. The state equations below specify the exact updates. There is no need to return these lists.
* `callbacks` is a parallel list of 16 integer lists `[a,b]` in the same order, initially all zero. These bits indicate delayed second reads due now and one field later. The service advances them along with the ledger. Return choices only.
* Every batch has `sentences` of length N from 2 through 5, `initial`, `pressure`, `escalation`, `recheck`, `excess` and `penalty` each of length 3, `bridge` a 3 by 3 matrix, `links` a list of N-1 such matrices and `service` a length-N list of integer capacities from 0 through 4. The integer `quota` is in [1,12]. It is a threshold for cumulative diversions since stream start and can change at every batch boundary. All entries of mode vectors and matrices are finite natural-log potentials in [-12,12], with `penalty` entries nonnegative. A stream in the scored population also carries a constant string `profile` in each batch identifying its column of the ceiling table. Interface fixtures may omit it.

Positions and indices are zero-based except entity IDs. Each sentence has these fields.

* `text` is the hypothesis and `reference` is the approved phrase. Tokenize each independently using `utils.tokenize`. Both have the same token grid, up to 48 tokens. Whitespace separates words, trailing periods are removed from each word, and a slash inside a word separates tokens with the slash discarded. No empty tokens, greater-than signs or other split rules occur. All spans are inclusive sentence-local token indices `[first,last]`. A unit or laterality is literal evidence. Never convert, round, expand abbreviations, equate synonyms or correct a number.
* `roots` holds exactly two fixed findings shared by the two grids, each `[first,last,entity_label]`. The texts at those positions may be different. Root ordinals are 0 and 1 in list order. Roots never have outgoing edges.
* `gold` lists the reference dependents, each `[first,last,entity_label,kind,destination]`. Each entry is a single span and one directed edge from that span to the root at ordinal `destination`. The reference graph is fixed.
* `groups` contains G from 1 through 6 hypothesis candidate groups, each with 1 to 3 alternatives. An alternative is `[first,last,entity_label,kind,destination,node,edge]` with the same first five fields as above but on the hypothesis grid. The last two fields are length-3 vectors of finite natural-log potentials for span and relation evidence. The supplied edge values already include the mention contributions. Each potential, including initial and link entries, is in [-12,12]. Use the numbers as received.
* `optional` is a length-G list of booleans. Each group requires exactly one selection unless its flag permits omission. `ports` has one string per group, denoting the role that its dependent occupies on its destination. Within each sentence no two selected dependents may use the same (port string, destination ordinal). This holds across edge kinds and entity types. Choices obeying those rules are legal and at least one exists. Different groups and roots have disjoint token ranges. Different alternatives in a single group can overlap. No unlisted annotation, reversal, cross-sentence edge or second attachment is allowed.
* Entity labels are `ANAT`, `MEAS`, `OBS-DP`, `OBS-DA`, `OBS-UC` for anatomy, measurement, present, absent and uncertain. Edge kinds are `Modify`, `Gauge`, `Located_at`, `Suggestive_of`. The supplied alternatives define compatibility. No other linguistic or medical rule filters the distribution.

## Clinical content accounting

In each annotation the key `entities` maps local string IDs to dictionaries. Materialized IDs start at "1". In standalone annotations IDs may be arbitrary strings. `tokens` is the original span joined with single spaces. `label`, `start_ix`, `end_ix` describe the span. `relations` is a list of outgoing `[kind, target_string_id]`. IDs are local to one annotation and only resolve links.

A fact consists of a root's (lowercased token string, label) and the **unordered multiset** of its directly attached dependents' (lowercased token string, label, edge kind). Use Python str.lower only on token strings. Include a root with no dependents. Fact equality includes every component and multiplicity. Positions, IDs, port names, group ordinals and root order do not enter fact equality. No partial credit within a fact. A fact weighs 10 if any included entity has label MEAS, otherwise 1. Sentence mass is the sum of fact weights with multiplicity. Matched mass M is the weight of the multiset intersection of hypothesis and reference facts, using the smaller multiplicity for each fact, within this sentence only. In the decoder evidence a MEAS dependent can only attach to a MEAS root, in both grids. For decoder inputs the sentence mass B is thus fixed and equal for both grids.

## Delayed second reads

The service checks for unsupported anatomy, measurements, absent or uncertain assertions, and gauge relations. This check is slot-specific even when two roots have identical text.

On each grid form a multiset of **dependent** keys for which the entity label differs from `OBS-DP` or the edge kind is `Gauge` (include a qualifying dependent once). Each key is

    (lowercased dependent token string, entity label, edge kind, destination ordinal)

Use the selected dependents and hypothesis text on one side and gold dependents and reference text on the other. Set C to 1 if any key has greater multiplicity on the hypothesis side, otherwise 0. Omissions alone do not trigger a callback. Regardless of how many additions trigger it, C schedules exactly one extra work unit two fields later when C = 1. The second read is additional to ordinary disagreement review. This rule never changes audit counts or graph legality.

## Review state and target law P

Fields run in chronological order, continuing across batch boundaries. All service variables start at zero. Before a field, q is queued work (0 through 5), h is remaining escalation duration (0 through 3), U is cumulative work diverted to external review, S is cumulative matched mass and a,b are the two callback bits. The hidden extraction mode takes values 0, 1, 2. The following law defines the target independently of submitted rows.

1. For each possible current mode z, define a base logit L(z). For the first field of the stream use `initial[z]`. For the first field of a later batch use `initial[z] + bridge[y][z]`, where y is the preceding field's realized mode. For field i > 0 within the batch use only `links[i-1][y][z]`. Conditional on the path so far the mode probabilities are proportional to exp of the following logits, normalized over all three modes. Use real division, the current batch parameters and state **before service**. Bracketed predicates in equations are 0 or 1.

       L(z) + (q/5) pressure[z] + (h/3) escalation[z]
            + a recheck[z] + [U >= quota] excess[z]

2. Given z and the incoming state, the probability of a legal choice vector x is proportional to exp of

       sum over selected alternatives of (node[z] + edge[z]) - a penalty[z] C(x)

   The penalty applies once per vector. Normalize over all legal vectors for this field given z and a. Roots and omissions add zero. Distinct vectors count separately even when their facts coincide.

3. Compute matched mass M against this field's reference. For deficit d = B − M, new disagreement work is `w = 2 floor(d/10) + (d mod 10)`. An unmatched measurement fact needs two work units and an unmatched ordinary fact needs one. The callback due now joins the incoming queue before service. Unused service expires. New disagreement work enters after service. Excess above five goes to external review permanently. The exact updates are simultaneous.

       served = min(q + a, service[i])
       v = q + a - served + w
       e = max(0, v - 5)
       q' = v - e
       h' = 3 if e > 0 else max(0, h - 1)
       U' = U + e
       S' = S + M
       a' = b
       b' = C(x)

   The next field inherits all six updated variables and the realized mode. The diversion threshold is tested anew at each field, including during escalation. No reset at a quota change and no extra service or callback flush at batch or stream end.

P uses the product of these conditional probabilities, marginalizing hidden modes and all other unobserved choices. Future fields never reweight past outcomes. The supplied ledger and callback bits describe **only** the submitted histories and never condition P. The submitted law Q gives probability 1/16 to each committed row including duplicates, applying the same service equations to its actual choices. The verifier maintains all row states and checks audit counts independently.

## Losses and acceptance

For a fixed field and key k, D(k) is the expected count under Q minus the expected count under P. Counts include multiplicity. Missing keys have count zero. Event counts are indicators. Compare keys separately within each field. For each of the first two losses take the square root of the arithmetic mean of the specified field errors across the evaluated population.

1. **Annotation** uses `(sum_span D(k)^2 + sum_edge D(k)^2)/(2G)`. Span keys are selected dependent (first,last,label) triples. Directed edge keys are (dependent first,dependent last,root first,root last,kind). The two sums have distinct key spaces.
2. **Fact** uses `sum_k weight(k) * D(k)^2 / B` over full facts.

The next two losses measure the excess Brier error introduced by committing a consistent set of paths. For each field and loss let p be the event distribution under P and r the event distribution under Q on the union of their keys. Define the field error as

    sum_k (r[k] - p[k])² - min_y sum_k (y[k] - p[k])²

where y ranges over probability vectors on the same keys with each entry in {0, 1/16, ..., 1} and sum exactly 1. The minimum is local to that field and axis, with no history or other marginal constraint. Take the square root of the arithmetic mean of field errors for each axis.

3. **Flow** uses joint events (q, h, M, C), with q and h immediately before the field.
4. **Diversion** uses joint events (q', U', a') immediately after the field, including the callback due at the next field.

At each batch end let T be the sum of B over the entire stream prefix through this batch. The cumulative content agreement is S'/T. For each of the last two losses use every integer k from 0 through T **inclusive**. Form arrays p under P and r under Q at that batch end.

5. **Breach** includes three entries per k. Use the probability of S' ≤ k, and the two joint probabilities of S' ≤ k and [U' ≥ quota] = j for j in {0,1}. Use the ending batch's quota.
6. **Handoff** includes four entries per k. Use the joint probabilities of S' ≤ k, [h' > 0] = j and a' = l for every pair (j,l) in {0,1}².

Use all entries of each array together. No conditioning or separate normalization within strata. Each batch contributes

    A = mean over entries of |p - r|
    F = mean over entries of min over j=0,...,16 of |p - j/16|
    loss = A / (0.00050 + F)

Take the arithmetic mean of batch losses on each axis. F accounts for finite resolution entry by entry. The constant keeps the scale finite for concentrated distributions. Clamp any negative field or batch error due to rounding to zero.

The pressure, cascade and drift profiles each contain 80 independent streams. The contention profile contains 144 independent streams. Each scored stream has four batches of five fields. Pooled losses give equal weight to each field for axes 1 through 4 and each batch for axes 5 and 6 across all 384 streams. Every profile separately and the pooled population must satisfy every applicable ceiling. All comparisons use float64 before rounding and are inclusive. Separate interface, boundary and audit fixtures have no statistical gates. Repeated calls for determinism count only once.

|Maximum loss|Pooled|pressure|cascade|contention|drift|
|---|---:|---:|---:|---:|---:|
|Annotation|0.0330|0.0346|0.0348|0.0325|0.0344|
|Fact|0.0960|0.1025|0.1020|0.0925|0.0995|
|Flow|0.0915|0.1000|0.1050|0.0745|0.1000|
|Diversion|0.1160|0.1210|0.1230|0.1090|0.1250|
|Breach|1.3000|1.3400|1.3400|1.2700|1.4150|
|Handoff|1.2500|1.3050|1.3000|1.2450|1.2950|

Reward is binary. A failed ceiling, illegal choice, wrong count, malformed output, failed integrity check, resource violation or exception fails the task. The public smoke script checks only interface sanity.
