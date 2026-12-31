# Evidence restoration contract

## Scope and interface

Each call is a separate synthetic literature collection. The target at entry is the reading that a human reviewer would assign to each sentence and highlighted concept pair. The same pair can have several findings within one article, including opposite findings. There is no single biological truth label shared by all articles. Observations begin after extraction. No sentence text, external language model, network or additional training corpus is needed.

The verifier imports `pipeline` with `/workspace` on the Python path. Implement `pipeline.postprocess_relations(df)`. The input is a pandas DataFrame with a zero-based RangeIndex. Return a pandas DataFrame with the same index in the same order and a unique column named `processed_relation` whose NumPy dtype is signed or unsigned integer. Extra columns are ignored. Use one code in 0 through 9 per row. An abstention is invalid at output. You may mutate your copy. Helper modules under /workspace are allowed. The verifier starts one fresh Python worker for the suite and may reuse it between calls. Each call must be independent and deterministic. Only use the supplied data for inference. Leave standard streams for the harness, use stderr for diagnostics, and do not read verifier files, inspect other processes or alter the scoring environment.

The CPU budget is two cores. Stay below 3 GiB total memory, including the pipeline. The verifier has 600 seconds overall. There is no timing score. Only the verifier and its retained input determine graph membership. The supplied `evidence.py` is checked byte for byte and used for both reference and submission.

## Data dictionary

| Column | Meaning |
| --- | --- |
| PMCID | Nonnegative integer article ID, unique to one extraction batch. Articles may discuss more than one pair. |
| batch | Nonnegative integer archive/version ID. IDs restart per collection. |
| section | 0 results or conclusion, 1 abstract or title, 2 contextual passage such as introduction or discussion. |
| e1_text, e2_text | Mention strings in source order. |
| e1_type, e2_type | Each is foodRelated, diseasePhenotype, proteinEnzyme, metabolite or microbiome. At least one endpoint is foodRelated. |
| e1_annotation_id, e2_annotation_id | Comma-separated nonempty identifiers in a collection-wide namespace. Joint mentions bridge synonyms transitively. |
| e1_rep_aid, e2_rep_aid | Representative strings in mention order. The corresponding columns with suffix _to_all are sets of member identifiers. |
| e1_str_norm, e2_str_norm | Same two representatives in ascending Python string order. |
| edge | Contiguous integer starting at zero for the unordered concept pair. |
| block | Contiguous integer starting at zero for (edge, PMCID). |
| r0 through r4 | Five integer extractor codes. −1 is a missing reading, including possible complete dropout. |
| audit | −1 for unlabeled rows, otherwise a binding adjudicated code. |

Each row is one distinct sentence observation. Even equal rows count separately. The full table is available at once with no temporal or causal ordering, padding, windows, positional features or boundary samples. Never pool identifiers across calls. Endpoint order has no bearing on sign. All numeric columns at input are ordinary integer columns. A collection has at most 30,000 rows, 64 batches, 6,000 blocks and 512 edges. A block has one to eight rows. Integer IDs other than edge and block need not be dense. The small interface fixture can have fewer classes, batches or endpoints than scored collections.

## Labels and constraints

| Code | Name | Reported meaning | Sign |
| --- | --- | --- | --- |
| 0 | association | Link without explicit direction or causality | 0 |
| 1 | increaseAssociation | Higher level, prevalence or activity with exposure | +1 |
| 2 | decreaseAssociation | Lower level, prevalence or activity with exposure | −1 |
| 3 | positiveCorrelation | Both quantities vary together | +1 |
| 4 | negativeCorrelation | Opposing variation | −1 |
| 5 | consists | Ingredient or component | +1 |
| 6 | causalEffect | Causation asserted without explicit increase or decrease | 0 |
| 7 | substitution | Replacement or alternative | −1 |
| 8 | NoAssociation | Explicit absence of an effect or explicit exclusion | 0 |
| 9 | Unrelated | Co-mention without a claim | 0 |

Codes 0–7 are associated. Codes 8 and 9 are negative for detection. These are labels of reported claims, including the graph convention for composition and replacement. They make no statement about benefit or harm.

**Hard constraints** apply to every row. Preserve all supplied adjudications exactly. Only food–food pairs can receive 5 or 7. A missing call, exception, failed integrity check, nonconforming output or any hard violation fails the suite.

## Observation conditions

The five exports cover the same rows. Their reliability changes by class and batch. Some adapters in some batches interchange the two directional association codes and the two correlation signs together. A separate mapping error can interchange explicit null and unrelated. Either error can affect several exports at once, even a majority. Neither changes ingredient or replacement semantics. These are consistent conventions within a given adapter and batch. Ordinary errors also occur on individual rows, including confusion between a higher level and positive co-variation, ambiguous causal language and missed negation. The first two exports share an extraction family, as do the next two. Related exports can repeat the same mistake. Difficult sentences may affect all readers.

There is a small random adjudication sample in each scored batch. It need not cover all codes or resolve either convention by itself. Within one study the principal finding tends to recur most in results and least in contextual passages. Context can describe other studies or merely list entities. Across studies the same pair tends to have a recurring interpretation, with varying degrees of conflict. Frequency, case mix, background material, source quality and completeness vary between collections. The observations and audit are the only evidence for which tendencies hold locally. Real-world nutritional expectations do not determine the reference labels.

## How the graph is scored

Both the clean adjudication target and your proposed readings go through the same locked graph builder. The following definitions specify the evaluation, including boundary cases. No document or edge predictions are submitted separately.

The document label for a block is 9 if all its readings are 9. Otherwise 9 is excluded. Code 8 wins only with strictly more votes than all associated codes combined. In the other cases the associated family with the largest count wins. Ties favor correlation (3,4), then association (0,1,2,6), then composition (5,7). Inside correlation, a sign wins with at least twice the opposite count, otherwise the label is 0. Inside association, code 6 wins with a positive count at least as large as the combined count of 0,1,2. Failing that, a directional code (1 or 2) needs a positive count at least twice its opposite count to win. Otherwise the label is 0. Inside composition, 5 wins ties. These rules correspond to the supplied document reducer after removal of code 9 and separate handling of empty blocks.

Each article contributes exactly one document label per edge. Let A be the number of associated document labels, N the number labeled 8 and S the sum of the signs of associated labels. The support fraction is A/(A+N). The direction score is S/A. Set each undefined ratio to zero. This includes an edge with only unrelated mentions. Round each ratio with Python float `round(value, 4)` before taking differences. Edges with the same names in different collections are distinct. All rows, including audits, count in document and edge construction.

## Acceptance

All losses are dimensionless. Each row of the table defines a numerator and denominator. Accumulate both separately within each hidden regime and again over the entire suite before dividing. All regime and pooled denominators are positive. Compare without further rounding using inclusive upper bounds. A stated gold label below always means the corresponding clean sentence or clean reduced document label.

| Loss | Numerator | Denominator | Pooled cap | Cap in every regime |
| --- | --- | --- | ---: | ---: |
| Sentence error | Wrong code on unaudited rows | Unaudited rows | 0.0545 | 0.0615 |
| Miss | Gold associated blocks predicted 8 or 9 | Gold associated blocks | 0.0111 | 0.0203 |
| False support | Gold 8 or 9 blocks predicted associated | Gold 8 or 9 blocks | 0.0319 | 0.0404 |
| Direction loss | Blocks with different predicted and gold signs, including changes to or from zero | All blocks | 0.0377 | 0.0425 or 0.0525 |
| Support error | Sum of absolute support fraction differences | All edges | 0.01395 | 0.0253 |
| Effect error | Sum of absolute direction score differences | All edges | 0.0605 | 0.0820 |

For direction loss the regime cap is 0.0425 when fewer than one third of all rows in that regime belong to section 2. Otherwise it is 0.0525. Count rows across all four collections, including audited rows. This distinguishes collections dominated by primary findings from those with substantial contextual material. The pooled cap always applies unchanged.

Reward is 1.0 only when every constraint and every bound holds. Otherwise it is 0.0. The suite has 12 regimes with four collections each. Regime IDs are withheld. The smoke example checks only the output interface.
