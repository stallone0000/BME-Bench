# Findings review API

## Scope

One input is an ordered audit packet of aligned pairs of synthetic echocardiography findings. Each sentence is a separate review field. Repeated measurements can come from different examinations. Never merge fields or assume a single patient's trajectory. Only the extraction uncertainty is correlated across fields. There is no sampling clock, physical coordinate system, causal restriction, lookahead limit or padding. The entire packet is available. No evidence may carry across calls.

The downstream viewer accepts exactly 16 equally weighted, internally consistent interpretations per packet. Preserve the distribution of annotations, the frequency of whole clinical facts, local clustering of agreement with the reference, and the distribution of the packet score. Output space is limited on purpose. Exact real-valued probabilities cannot in general be represented.

## Python boundary

Run with the image's system Python 3 on CPU. Edit `relation.py` and `rewards.py` in place. Additional helper modules in the same directory are fine. Keep `utils.py`, `reader.py`, the fixed scoring head and the legacy reward levels unchanged. The grader uses its own copy of the supplied feature scorer, tokenizer and annotation conventions. It imports the two entry points below from the workspace. A separate application is never invoked.

* `relation.RelationExtractor().decode(report)` returns a Python list of 16 lists. Each contains one list per sentence, in input order. Each sentence list contains one ordinary Python int per candidate group, also in input order. Return the zero-based index of the selected alternative, or -1 for an allowed omission. Replicas may repeat. Their ordering is immaterial, but the same replica index links choices throughout a packet. There is no tie-breaking preference between valid outputs.
* `rewards.compute_reward(hypothesis_annotation_list, reference_annotation_list, "audit")` receives **two individual annotation dictionaries**, hypothesis first, for one aligned sentence. Return a list of three ordinary Python ints `[matched_mass, hypothesis_mass, reference_mass]` as defined below. All counts for every submitted interpretation must be exact. The evaluator calls this branch on the outputs of `reader.materialize(sentence, choices)` and `reader.materialize(sentence)`. It verifies the counts independently.
* Expect repeated calls in one process. Return data directly, leave inputs unchanged, and keep stdout clear. Use deterministic code, no external services, accelerators or hidden data access. Do not modify the evaluator, interpreter, fixed components or system configuration. The verification budget is 560 seconds including input preparation, scoring and checks, within a 600 second outer limit. Target at most 3 GiB for the whole run. Time is a guard, never a ranking metric.

## Evidence supplied to decode

A report is a dict with `sentences` (length N from 2 through 16), `initial` (length 3) and `links` (N-1 matrices of size 3 by 3). Positions and indices are zero-based except the string entity IDs below. A sentence dict has these fields.

* `text` is the hypothesis and `reference` is the approved phrase. Tokenize each independently using `utils.tokenize`. Both have the same token grid, up to 48 tokens. Whitespace separates words, trailing periods are removed from each word, and a slash inside a word separates tokens with the slash discarded. No empty tokens, greater-than signs or other split rules occur. All spans are inclusive sentence-local token indices `[first,last]`. A unit or laterality is literal evidence. Never convert, round, expand abbreviations, equate synonyms or correct a number.
* `roots` holds exactly two fixed findings shared by the two grids, each `[first,last,entity_label]`. The texts at those positions may be different. Root ordinals are 0 and 1 in list order. Roots never have outgoing edges.
* `gold` lists the reference dependents, each `[first,last,entity_label,kind,destination]`. Each entry is a single span and one directed edge from that span to the root at ordinal `destination`. The reference graph is fixed.
* `groups` contains G from 1 through 6 hypothesis candidate groups, each with 1 to 3 alternatives. An alternative is `[first,last,entity_label,kind,destination,node,edge]` with the same first five fields as above but on the hypothesis grid. The last two fields are length-3 vectors of finite natural-log potentials for span and relation evidence. The supplied edge values already include the mention contributions. Each potential, including initial and link entries, is in [-12,12]. Use the numbers as received.
* `optional` is a length-G list of booleans. Each group requires exactly one selection unless its flag permits omission. `ports` has one string per group, denoting the role that its dependent occupies on its destination. Within each sentence no two selected dependents may use the same (port string, destination ordinal). This holds across edge kinds and entity types. Choices obeying those rules are legal and at least one exists. Different groups and roots have disjoint token ranges. Different alternatives in a single group can overlap. No unlisted annotation, reversal, cross-sentence edge or second attachment is allowed.
* Entity labels are `ANAT`, `MEAS`, `OBS-DP`, `OBS-DA`, `OBS-UC` for anatomy, measurement, present, absent and uncertain. Edge kinds are `Modify`, `Gauge`, `Located_at`, `Suggestive_of`. The supplied alternatives define compatibility. No other linguistic or medical rule filters the distribution.

For each legal document graph X and every hidden mode sequence z in {0,1,2}^N, the joint log weight is the following sum, with i indexing sentences from 0.

* `initial[z[0]]` once.
* `links[i-1][z[i-1]][z[i]]` for each i from 1 through N-1.
* `node[z[i]] + edge[z[i]]` once for **each selected alternative** in sentence i. Omitted groups and fixed roots add zero. There is no terminal term or link back to the start.

The joint probability is the exponential of that log weight divided by the sum of such exponentials over all legal (X,z) for the packet. The target law P of X marginalizes z. There is no separate normalization of individual heads, transitions or sentences. Reference annotations affect review scores only. The output defines law Q with mass 1/16 per submitted graph including repetitions.

## Clinical content accounting

In each annotation the key `entities` maps local string IDs starting at "1" to dictionaries. `tokens` is the original span joined with single spaces. `label`, `start_ix`, `end_ix` describe the span. `relations` is a list of outgoing `[kind, target_string_id]`. IDs are local to one annotation and only resolve links.

A fact consists of a root's (lowercased token string, label) and the **unordered multiset** of its directly attached dependents' (lowercased token string, label, edge kind). Use Python str.lower only on token strings. Include a root with no dependents. Fact equality includes every component and multiplicity. Positions, IDs, port names, group ordinals and root order do not enter fact equality. No partial credit within a fact. A fact weighs 10 if any included entity has label MEAS, otherwise 1. Sentence mass is the sum of fact weights with multiplicity. Matched mass M is the weight of the multiset intersection of hypothesis and reference facts, using the smaller multiplicity for each fact, within this sentence only. All candidates guarantee that a MEAS dependent can only attach to a MEAS root, in both grids. The sentence mass B is thus fixed and equal for both grids.

## Quantitative gates

All five losses are lower-is-better. For a sentence observable key k use D(k) = expected count under Q minus expected count under P. Keys absent in a realization have count zero. Sum over all distinct possible keys, **separately per sentence**.

1. **Span** is the mean over sentences of the sum of D(k) squared divided by that sentence's G. Keys are selected dependent (first,last,label) triples.
2. **Edge** uses the same definition with keys (dependent first,dependent last,root first,root last,kind). Entity labels do not enter this key.
3. **Fact** is the mean over sentences of the sum of weight(k) times D(k) squared divided by that sentence's B. Keys are full facts. Repetitions contribute to the count before squaring.
4. **Adjacent** is the mean over the N-1 consecutive sentence pairs of the sum, over all integer pairs (a,b) in [0,20] squared, of the squared difference between Q and P probabilities of the event (M_i=a, M_{i+1}=b). Maintain replica identity. No wraparound.
5. **Packet** measures the difference in score distributions relative to finite ensemble resolution. Let T be the sum of sentence masses B and S the sum of the sentence matched masses M. The packet content score is S/T. For each integer k from 0 through T-1 let p_k and q_k be the P and Q probabilities of S ≤ k. Define A as the sum of |p_k − q_k| divided by T. Define F as the sum of the distances of p_k to the nearest element of {0,1/16,...,1} divided by T. Either nearest element gives the same distance at a tie. The loss is A / (0.00050 + F). The additive constant keeps nearly deterministic packets well conditioned.

There are 12 regimes with 12 packets each. Regime errors are arithmetic means of the packet losses, and pooled errors are arithmetic means of regime errors. All limits are inclusive and checked in double precision without decimal rounding. Every regime must meet every individual regime limit. The pooled vector must also meet every pooled limit.

|Loss|Pooled maximum|Individual regime maximum|
|---|---:|---:|
|Span|0.000930|0.001005|
|Edge|0.001525|0.001625|
|Fact|0.01062|0.01295|
|Adjacent|0.00597|0.00860|
|Packet|1.105|1.200|

Reward is binary. Any failed quantitative check, illegal graph, wrong count, invalid return, exception or timeout fails the task. The tiny smoke script checks only that the interfaces run.
