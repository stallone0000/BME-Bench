# Round 0 engineering report

## Scope and execution

Theme 11, clinical NLP and decision support. The task evaluates synthetic paired echocardiography Findings at the pruned extraction stage. The upstream implementation contains a real span-pair scorer and prediction-to-graph conversion. It also has a reward dispatcher, but the paper's weighted comparison is missing from the pinned release. That gap is directly assessed. See PROVENANCE.md for the source map and preprint versus publication details.

The evaluator uses the fixed image copy of the two upstream PyTorch pair operations on mode-specific span tensors. It adds the two mention logits and takes the channel of the proposed relation. Those scores enter the exact target law and the decoder input. The tokenizer and get_entity assemble the actual linked annotations used for audit. A separate process imports the workspace RelationExtractor.decode and the extended compute_reward. A runnable solver in another directory leaves these calls unimplemented. The verifier independently reconstructs and grades every submitted graph and mass triple. Direct imports plus the trusted score and graph path enforce integration.

The implementation uses an offline CPU head instead of loading the transformer and its external assets. It measures downstream extraction and uncertainty preservation, with no claims about patient performance, learned language understanding or clinical safety. The fixed 16-graph review limit, mode uncertainty and association constraints are benchmark extensions. Synthetic paired snippets may come from different examinations. A single packet is an ordered review workload.

## Evaluation design

Each suite has 144 packets, 2,124 paired fields and 33,984 graph audits. Each packet covers 13–16 fields. Exact spans, directed relations, weighted incoming facts, adjacent match dependence and packet score distributions compete for the same 16 interpretations. Matched mass is within-field multiset overlap with weight ten on measurement-bearing facts. The distribution loss scales integrated absolute CDF error by finite-ensemble resolution plus a fixed floor. Every regime has all five ceilings, in addition to five pooled gates.

The 12 indexed regimes, in order, cover bilateral chamber measurements, numeric valve perturbations, left/right confusion, observation-heavy reporting, complete measurement replacement, valve attachment drift, directional reversal, phrase truncation, dense paired quantitative findings, sparse assertion cues, mixed corruption and persistent mode shifts. Each uses a different mix of content and evidence conditions. Reference and hypothesis grids align. Exact side, numeric and unit text, polarity and attachment determine credit. A missing optional mention is legal. Invented options, missing mandatory evidence and competing attachments on the same port fail outright.

The oracle computes local sufficient statistics, sums over latent mode sequences and propagates matched-mass distributions. Local moment balancing and exchange give an initial ensemble. Cross-replica swaps, conditional graph replacement and a final path optimization over cumulative mass trade local accuracy against joint and distribution errors. The verifier uses separate code for the probability calculations and an independent fact extractor. Private a-controls/check.py also directly sums every graph and mode pair on six reduced packets, checks rejection of perturbed audit counts, and scans both suites' candidate dimensions and logits. See results/check.log.

## Reproducibility

Built the environment with the authorized development tag and ran the entry points through verify.sh with docker run --rm, no network, two CPUs, 3 GiB memory and no swap allowance beyond that limit. Only the CPU path is used. No compose override or GPU slot is needed. The one public smoke passed with the oracle. Seed 938717 was used for development. A new random seed was drawn after threshold selection and stored in holdout.seed. Only the seed differs for the fresh suite. The checks below include a final strict type check and restrict the CDF sum to its exact stated support. Each digest covers the complete serialized graphs and audit outputs.

|Suite|Seed|Run seconds, including interpreter|Peak cgroup bytes|Reward both|Output SHA-256, identical on both|
|---|---|---|---|---|---|
|dev|938717|43.619, 43.273|640315392|1.0|af668f7f38b70369ce6d8c66710c807d902663896c633757890fad881bcd1d93|
|fresh|1162310862|43.829, 44.168|638160896|1.0|c54cdb8ab7e39fc87b654ad8a267822905093e2e11452daab7955d73e0b3b98c|

Slowest reference took 44.168 s. The 600 s verifier allowance is 13.6× that duration and the internal 560 s guard is 12.7×. GPU allocation and VRAM usage are zero.

## Headroom

Headroom is 100 × (limit − loss) / limit. The individual regime column is evaluated at the largest of the 12 means for that metric. All errors are lower-is-better. Legality, cardinality and exact mass checks allow zero violations and had zero violations on both repetitions of both suites.

|Gate|Axis|Ceiling|Dev|Dev margin|Fresh|Fresh margin|
|---|---|---:|---:|---:|---:|---:|
|Pooled|Span|0.00093|0.0007529358|19.04%|0.0007458701|19.80%|
|Pooled|Edge|0.001525|0.0012356435|18.97%|0.0012370727|18.88%|
|Pooled|Fact|0.01062|0.0086022854|19.00%|0.0085497871|19.49%|
|Pooled|Adjacent|0.00597|0.0048372597|18.97%|0.0049616049|16.89%|
|Pooled|Packet|1.105|0.8949033366|19.01%|0.9023412633|18.34%|
|Worst regime|Span|0.001005|0.0008127610|19.13%|0.0008241810|17.99%|
|Worst regime|Edge|0.001625|0.0013110230|19.32%|0.0013082370|19.49%|
|Worst regime|Fact|0.01295|0.0104807060|19.07%|0.0106435830|17.81%|
|Worst regime|Adjacent|0.0086|0.0070746710|17.74%|0.0070832450|17.64%|
|Worst regime|Packet|1.2|0.9746605840|18.78%|0.9739189020|18.84%|

## Mechanical controls

Each control is installed from a-controls into a new container. The static and strong versions reuse the oracle's correct upstream integration and exact audit implementation. The strong comparator shares exact local statistics and full posterior inference, including the score distribution. It balances the complete local feature space with greedy construction and coordinate exchange. Five initializations, quantile targets, linear assignment and exact transposition improvements jointly optimize the ordering for adjacent and total-score accuracy. Its main limitation is that it fixes the per-field ensemble before optimizing across fields. It is competitive on all three local axes.

|Control|Reward|Span|Edge|Fact|Adjacent|Packet|Regimes failed|Cause|
|---|---:|---:|---:|---:|---:|---:|---:|---|
|nop|0.0|—|—|—|—|—|API failure|Untouched decoder raises|
|standalone_bypass|0.0|—|—|—|—|—|API failure|Working package installed separately, active decoder still raises|
|decoupled_or_static|0.0|0.1610087401|0.3002675648|0.6078689938|0.6781923276|26.2328394740|12|Repeated independent maximum-marginal local graph|
|strong_competent_baseline|0.0|0.0007394095|0.0012046621|0.0083543779|0.0130252102|1.3294490960|11|Both adjacent and packet limits|

The strong control breached both ceilings in 11 regimes (0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, zero-based). It passed local gates. Full per-regime vectors and timings are in results/. These trials establish the mechanical gate. A blind frontier-model trial remains a separate evaluation.
