# Round 1 engineering report

## Scope

T11_BHI, neuro-signal, native Linux ARM64 CPU. The previous independent review was checked before edits. The archived version and the three original source links remain intact. See PROVENANCE.md for the upstream mapping. The original reader, tokenizer, annotation builder, span-pair head, legacy reward dispatcher and license ship unchanged. Each scored field runs the fixed PyTorch span pair, product, projection, relation and mention operations on synthetic candidate features. The decoder receives the resulting edge evidence. The active reward branch is called on linked annotation dictionaries from the reader, with exact incoming multiset intersection and measurement weights. No checkpoint, external data, training or patient-level clinical prediction is involved.

A source comparison in audit_surface.py confirms the executable bodies of both scoring methods and the echo tokenizer against the supplied upstream checkout. The inherited entity builder narrows an exception handler to ValueError when an edge points to a missing span. The Day-1 scan covers all task paths. Only the original MIT notice contains the required organizational attribution. The public manifest is in PUBLIC-HANDOFF.md.

## Structural change

The previous winner solved an offline posterior and balanced one document at a time. The new mode probabilities depend on unresolved review work and a three-field escalation window. The incoming queue is serviced before new review work arrives. Overflow transfers permanently and changes how later evidence is read. This makes the reference comparison affect future mode probabilities. The target integrates over its own histories. Committed graph selections instead determine the 16 service ledgers supplied on the next call. The verifier generates a batch only after receiving the preceding answers and scoring them. The worker has no future batch in its request and cannot replace past rows.

Each suite has 272 streams, 1,088 commitments, 5,440 paired fields and 87,040 audited graphs before extra fixtures and repeats. Chamber persistence, cyclic valve handoffs, clustered assertion discrepancies and mixed reporting drift have distinct site mixes, corruptions, mode transitions and service cadences. They exercise literal sides, unit boundaries, quantitative disagreement, assertion polarity, competing destinations and optional qualifiers. Six accuracy obligations use one ensemble. The service model, work units, pressure and capacities are synthetic extensions for testing an audit system. They have no clinical deployment interpretation.

## Verification

The independent grader enumerates legal graphs and propagates the two additive distributions with shared queue, escalation and latent mode. It compares exact fact counts and scores each emitted row. An isolated Python worker checks fixed files, logits, legacy behavior, types, input preservation and stdout. Repeated calls cover the boundaries and the last batch in each regime. Fixed gates operate on unrounded values. The public smoke has just one deterministic two-field call.

The reference implementation uses a separate fact representation and array-based probability propagation. It balances graph choices using local feature inner products, whole-path conditional replacement and joint exchanges across replica pairs. Those exchanges account for all affected downstream queue events and the two terminal CDF losses. A separate private exhaustive check traverses all 1,296 paths for each of six short two-batch cases, including carry, diversion and recovery. Both probability implementations agree with direct summation within 1e-12. See results/check.log.

## Reproduction

Build environment/ under the tag bmebench-a-bme-169-npjdigitalme-echograph-system-for:r1. Run crosscheck.sh, replay.sh, then verify.sh with each control directory name, or with dev or fresh plus the receipt name below. Run report.py after all receipts exist. Every run uses a disposable container, two CPUs, no network, no GPU and a 3 GiB cgroup with no additional swap. results/frozen.sha256 covers the final task. Development seed 418271 and a separate seed from system randomness drawn after locking the ceilings differ in only the SEED assignment. Earlier calibration runs are kept separately. The digest covers the complete worker response stream, including choices and audit triples. Wall times include Python startup and the test wrapper. The solution installer runs before the verifier clock.

|Run|Seed|Reward|Checks passed|Wall s|Sum of peak RSS MiB|Output SHA-256|
|---|---:|---:|---:|---:|---:|---|
|dev1|418271|1.0|294|90.126|1039.89|7affb26c70df6b4fc6e2a85088df77e3047f7653a51ff6723d243b27ca387137|
|dev2|418271|1.0|294|86.343|1039.86|7affb26c70df6b4fc6e2a85088df77e3047f7653a51ff6723d243b27ca387137|
|fresh1|1952319221|1.0|294|90.536|1033.35|639ecd10bd9527f727e617cf431a3cbc1f4abd2ff134f01dd2880b12465852b1|
|fresh2|1952319221|1.0|294|81.359|1033.83|639ecd10bd9527f727e617cf431a3cbc1f4abd2ff134f01dd2880b12465852b1|

The slowest run used 90.536 s, giving 6.19× margin to the internal guard and 6.63× to the outer deadline. Both pairs were deterministic.

## Headroom

Each cell gives the observed loss and 100 × (1 − loss / ceiling). The first four losses take square roots after averaging field errors. The last two average the resolution-normalized errors at batch ends. Pooled and individual ceilings both apply.

|Population|annotation|fact|flow|diversion|prefix|escalation|
|---|---:|---:|---:|---:|---:|---:|
|dev1 chamber_persistence|0.0302220 (20.05%)|0.1107806 (19.14%)|0.0956251 (19.30%)|0.1142974 (18.94%)|0.9999258 (19.36%)|1.0222412 (18.87%)|
|dev1 valve_handoff|0.0306239 (18.98%)|0.1141429 (16.68%)|0.0957419 (19.21%)|0.1148873 (18.52%)|0.9967274 (19.62%)|1.0130250 (19.60%)|
|dev1 assertion_bursts|0.0301608 (20.21%)|0.1061789 (22.50%)|0.0970510 (18.10%)|0.1133132 (19.64%)|1.0119737 (18.39%)|1.0209436 (18.97%)|
|dev1 mixed_drift|0.0305210 (19.26%)|0.1098085 (19.85%)|0.0915138 (22.77%)|0.1124485 (20.25%)|0.9988459 (19.45%)|1.0126954 (19.63%)|
|dev1 pooled|0.0303825 (17.89%)|0.1102642 (18.02%)|0.0950057 (17.39%)|0.1137404 (17.28%)|1.0018682 (17.54%)|1.0172263 (17.30%)|
|fresh1 chamber_persistence|0.0299364 (20.80%)|0.1107118 (19.19%)|0.0959111 (19.06%)|0.1154255 (18.14%)|0.9966575 (19.62%)|1.0167414 (19.31%)|
|fresh1 valve_handoff|0.0305819 (19.10%)|0.1130520 (17.48%)|0.0963353 (18.70%)|0.1143021 (18.93%)|1.0042566 (19.01%)|1.0179114 (19.21%)|
|fresh1 assertion_bursts|0.0301119 (20.34%)|0.1057826 (22.79%)|0.0994535 (16.07%)|0.1172776 (16.82%)|1.0058417 (18.88%)|1.0262228 (18.55%)|
|fresh1 mixed_drift|0.0304239 (19.51%)|0.1103793 (19.43%)|0.0932638 (21.30%)|0.1103600 (21.73%)|0.9918632 (20.01%)|1.0035029 (20.36%)|
|fresh1 pooled|0.0302646 (18.20%)|0.1100130 (18.21%)|0.0962660 (16.29%)|0.1143694 (16.82%)|0.9996548 (17.72%)|1.0160946 (17.39%)|

All 60 measured margins span 16.07% through 22.79%. Hard integrity, graph and integer accounting checks admit zero errors.

## Private controls

The original solver workspace was reconstructed from the actual winning rollout edits. The archived 174-check replay earned 1.0 with identical pooled results and maximum regime deviation below 1e-12. See a-controls/r0_winner and results/replay.json. The exact same Python files were installed for the hardened run.

|Control|Reward|Completed streams|Failed regime gates|Failed pooled axes|Wall s|
|---|---:|---:|---:|---|---:|
|r0_winner|0.0|272|4|annotation, fact, flow, diversion, prefix, escalation|117.835|
|strong_competent_baseline|0.0|272|4|flow, prefix|80.831|
|decoupled_or_static|0.0|272|4|flow, diversion, prefix, escalation|76.734|
|standalone_bypass|0.0|0|—|API failure|3.240|
|nop|0.0|0|—|API failure|2.437|

### Pooled control losses

|Control|annotation|fact|flow|diversion|prefix|escalation|
|---|---:|---:|---:|---:|---:|---:|
|r0_winner|0.2893191|0.2909069|0.3380707|0.3379995|12.9000496|13.8227393|
|strong_competent_baseline|0.0301604|0.1097079|0.1154261|0.1223601|1.3673242|1.1805776|
|decoupled_or_static|0.0301705|0.1101220|0.1888022|0.2140449|2.9089616|3.8059769|

The archived winner failed every axis in all four regimes and in the pool. The strong comparator uses the full new target, exact audits, local weighted balancing with coordinate refinement and four starts of nine sweeps over every pair. It evaluates all subsets of score-changing field swaps per pair, respecting commitments and recomputing both terminal distributions. It preserves the independently selected field multisets. Its prefix error exceeds 1.240 in every regime and its pooled flow error exceeds 0.1150. The decoupled version also computes exact targets and balances local features but links the rows without joint refinement. Both keep the real interfaces. The standalone installation passes the public smoke in its own directory while leaving the imported package untouched. The no-op leaves the starter as supplied. The last two fail on the missing workspace audit branch.

Full values, gate decisions and diagnostics are in the JSON and log files under results/. These are mechanical discrimination checks. A new blind solver trial and independent review are still separate stages.
