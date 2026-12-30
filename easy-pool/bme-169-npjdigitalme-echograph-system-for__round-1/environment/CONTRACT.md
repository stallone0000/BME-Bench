# Streaming findings review API

## Scope and commitment

One stream is an ordered series of batches of paired synthetic echo findings. Each sentence is a distinct review field. Fields can come from different examinations. Never merge facts between fields or infer a patient trajectory. The shared state belongs to the extraction and review service.

The viewer accepts exactly 16 equal-weight interpretations. One call reveals an entire batch. It reveals zero fields from later batches. The return commits all choices in the batch irrevocably. Row j extends row j of the preceding batch. No reordering of committed history, resampling of past rows, resetting a ledger or borrowing capacity from another row is possible. All calls are self-contained and may be repeated. Independent streams begin from scratch.

## Python boundary

Use the image's system Python 3 in `/workspace`. Edit `relation.py` and `rewards.py` in place. Local helpers and offline compiled extensions are allowed. Keep `utils.py` and `reader.py` byte-identical, preserve the PyTorch module and fixed scoring head (maximum absolute float64 logit difference strictly below 1e-12), and preserve exact legacy reward behavior including empty inputs. A clean copy of the supplied scorer and reader generates the evidence. The evaluator imports these two entry points directly.

* `relation.RelationExtractor().decode(report)` returns a Python list of 16 lists. Each contains one list per **current** sentence in input order. Each sentence list contains one ordinary Python int per group in input order. Return the zero-based index of the selected alternative, or -1 for an allowed omission. Repeated rows are legal. No tie preference applies.
* `rewards.compute_reward(hypothesis_annotation_list, reference_annotation_list, "audit")` receives two individual annotation dictionaries, hypothesis first. Return an ordinary Python list of three ordinary Python ints `[matched_mass, hypothesis_mass, reference_mass]` for this sentence. Counts must be exact for all interpretations. The evaluator uses `reader.materialize(sentence, choices)` and `reader.materialize(sentence)` and also checks standalone annotations. Those may have arbitrary string IDs, reordered entities, repeated facts, unequal masses or no entities. On standalone inputs the measurement rule below still applies even if a measurement attaches to an ordinary root.

Leave arguments unchanged, write nothing to stdout and return deterministic results. Use only supplied inputs, local code and CPU. No outside services, future data, evaluator access, interpreter or system modifications, or communication outside these APIs. The verifier has 2 CPUs, a 560 second budget from interpreter startup through input preparation and grading (600 second outer timeout), and a 3 GiB limit on the sum of the grader's and completed worker's peak RSS (3,145,728 KiB). Candidate code runs in one persistent worker. The image has 4096 MB RAM and no GPU. Time is a guard only.

## Evidence

`report` contains the current batch fields below plus `history` and `ledger`.

* `history` is a list of the 0 through 3 earlier batch dictionaries in chronological order, without nested history or ledger. It contains only their evidence.
* `ledger` is a list of 16 integer lists `[q,h,U,S]`, in committed row order, supplied by the service at the start of this batch. All start at zero. The state equations below specify the exact updates. There is no need to return these lists.
* Every batch has `sentences` of length N from 2 through 5, `initial`, `pressure` and `escalation` each of length 3, `bridge` a 3 by 3 matrix, `links` a list of N-1 such matrices and `service` a length-N list of integer capacities from 0 through 4. All mode vectors and matrix entries are finite natural-log potentials in [-12,12].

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

## Review state and target law P

Fields run in chronological order, continuing across batch boundaries. Use the following service model on every path. It defines the target distribution independently of any submitted answers.

1. At the start of a field, q is queued work (0 through 5), h is the remaining escalation duration (0 through 3), U is cumulative work diverted to external review and S is cumulative matched mass. They are initially zero. The hidden extraction mode z takes values 0, 1, 2.
2. For each possible current mode b, define base logit L(b). For the first field of the stream use `initial[b]`. For the first field of a later batch use `initial[b] + bridge[a][b]`, where a is the preceding field's mode. For field i > 0 within the batch use only `links[i-1][a][b]`. Add `(q/5) * pressure[b] + (h/3) * escalation[b]` to L(b) in all cases, using real division and the state **before service**. Conditional on this path so far, z=b has probability proportional to exp of that adjusted logit, normalized over the three modes.
3. Given z=b, each legal sentence choice vector x has probability proportional to `exp(sum(node[b] + edge[b]))`, summed inside the exponential over all selected alternatives. Normalize over all legal vectors for this sentence and this mode. Roots and omissions contribute zero to the exponent. Distinct choices count separately even when their facts coincide.
4. Compute this field's matched mass M against its reference. For deficit d = B − M, new work is `w = 2 * floor(d/10) + (d mod 10)`. Each unmatched measurement fact needs two work units and each unmatched ordinary fact needs one. Service uses up to `service[i]` units from the incoming queue only, with unused capacity expiring. Let `v = max(0,q-service[i]) + w` and `e = max(0,v-5)`. The exact state after the field is

       q' = v - e
       h' = 3 if e > 0 else max(0,h-1)
       U' = U + e
       S' = S + M

   Diverted work never re-enters the queue. A diversion renews escalation for the next three fields. The next field inherits this updated state and the realized mode.

The target P uses the product of these conditional probabilities, marginalizing hidden modes and all other unobserved choices. Future fields do not reweight past outcomes. The supplied ledger contains **only** states of the submitted paths. It never conditions P. The submitted law Q gives probability 1/16 to each row including duplicates, applying the same state equations to its actual choices. Return only the graph choices. The verifier maintains the ledger and checks the audit counts independently.

## Losses and acceptance

For a fixed field and key k, D(k) is the expected count under Q minus the expected count under P. Counts include multiplicity. Missing keys have count zero. Event counts are indicators. Compare keys separately within each field. For each of the first four losses below, take the square root of the arithmetic mean of the indicated field errors across the evaluated population.

1. **Annotation** uses `(sum_span D(k)^2 + sum_edge D(k)^2)/(2G)`. Span keys are selected dependent (first,last,label) triples. Directed edge keys are (dependent first,dependent last,root first,root last,kind). The two sums have distinct key spaces.
2. **Fact** uses `sum_k weight(k) * D(k)^2 / B` over full facts.
3. **Flow** uses `sum_k D(k)^2` over the joint events (q,h,M) with q and h immediately before the field.
4. **Diversion** uses `sum_k D(k)^2` over the joint events (q',U') immediately after the field.

For each batch end let T be the sum of B over the entire stream prefix through this batch. The cumulative content score is S'/T. The next two losses use arrays p under P and corresponding arrays r under Q. Each batch contributes

    A = mean over entries of |p - r|
    F = mean over entries of min over j=0,...,16 of |p - j/16|
    loss = A / (0.00050 + F)

Take the arithmetic mean of the batch losses for each axis. The denominator scales error by finite ensemble resolution, including a constant for concentrated distributions.

5. **Prefix** uses the probabilities of S' ≤ k for integer k from 0 through T−1.
6. **Escalation** uses the joint probabilities of S' ≤ k and 1[h' > 0] = b, for both b in {0,1} and integer k from 0 through T **inclusive**. Use all 2(T+1) entries together without conditioning or separate normalization by b.

Four regimes each contain 68 independent streams of four batches of five fields. Pooled losses use all streams together. Every regime separately and the pooled population must satisfy every applicable ceiling. All comparisons use float64 before rounding and are inclusive. Separate interface, boundary and audit fixtures have no statistical gates. Repeated calls for determinism count only once.

|Loss|Pooled maximum|Maximum in each regime|
|---|---:|---:|
|Annotation|0.0370|0.0378|
|Fact|0.1345|0.1370|
|Flow|0.1150|0.1185|
|Diversion|0.1375|0.1410|
|Prefix|1.215|1.240|
|Escalation|1.230|1.260|

Reward is binary. A failed ceiling, illegal choice, wrong count, malformed output, failed integrity check, resource violation or exception fails the task. The public smoke script checks only interface sanity.
