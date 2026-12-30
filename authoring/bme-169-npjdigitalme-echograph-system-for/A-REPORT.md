# Round 2 engineering report

## Service and scope

The live task extends the CPU echocardiography report review service in T11_BHI on the neuro-signal stack. The archived Round 1 files and prior independent review remain available. The source record in PROVENANCE.md separates the upstream report extraction and weighted fact evaluation from the synthetic service model.

The verifier constructs every statistical field through the clean reader and PyTorch relation head. It uses token spans, span-pair products, relation scores, mention contributions and typed directed attachments. The service scores complete incoming fact multisets with literal text, multiplicity and measurement weighting. It calls the submitted audit on standalone and materialized graphs. There are no patient records or downloaded weights.

The unchanged modules and MIT notice were checked against the archived package. audit_surface.py compares the scorer and tokenizer bodies directly with the source checkout and checks the frozen hashes and identifier scan. The inherited entity builder narrows the missing-span exception to ValueError. The required notice retains the original organizational copyright. PUBLIC-HANDOFF.md lists the ten public files. Only one deterministic two-field sanity call ships in smoke.py.

## Structural changes

The winning decoder tracked separate distributions of diverted work and cumulative agreement, then adjusted rows and exchanged field selections. Two paths with equal matched mass can now schedule different second reads. A slot-specific unsupported assertion, measurement, anatomy or gauge addition can send a callback across a batch boundary. Two fields later it consumes capacity, shifts mode probabilities and changes the within-mode distribution of legal graphs. The same service capacity covers both stages. Excess work transfers irreversibly and renews a three-field escalation.

A threshold on cumulative transfers can change at every boundary. The threshold affects routing and partitions the cumulative agreement distribution. The handoff distribution also depends on the next callback and escalation together. The old separate distributions no longer determine these targets. For both laws the service accounts for every unit of incoming work, callbacks, service, new work and transfers. The worker receives only the current batch, earlier evidence and its own fixed row histories. The grader owns the ledger. No future batches enter worker requests. The independent target never conditions on candidate rows.

One suite comprises 384 streams, 1,536 commitments, 7,680 scored fields and 122,880 row-level graph decisions. Pressure, cascade, contention and drift differ in evidence, contention, service, recovery and overflow routing. Local annotation and weighted fact errors compete with queue and diversion distributions and two joint cumulative score requirements. The two event losses discount unavoidable rounding to a legal 16-vote histogram per field. The two cumulative losses use the entrywise resolution scale. Each axis has a pooled ceiling stricter than the aggregate implied by the four individual limits. All limits use the same 16 rows.

## Independent checks

The grader propagates the joint law by sparse scatter over reachable service states, mode and cumulative mass. The oracle uses a separate graph representation and a compiled transfer on contiguous mass distributions. It optimizes complete continuations and paired subpath exchanges, accounting for the effect on both endpoint partitions. The objective uses residuals since the independent histogram minimum is fixed for any one field.

The private crosscheck enumerated 6,561 paths for each of six two-batch fixtures, including two choices with the same matched mass but different callback bits. The largest discrepancy from direct summation was 2.45e-15 or less. The Brier floor matched exhaustive enumeration of all 153 three-event histograms on each of 20 targets. See results/check.log.

## Reproduction and oracle runs

Build environment/ as bmebench-a-bme-169-npjdigitalme-echograph-system-for:r2 on Linux ARM64. Use crosscheck.sh, replay.sh and verify.sh in this directory. The latter takes dev, fresh or a control directory name followed by an optional receipt name. The wrappers specify automatic removal, two CPUs, four thread variables at two, 4 GiB RAM, no network and no GPU. The grader separately caps combined peak RSS at 3 GiB. Run report.py to check the receipts.

The hashes in results/frozen.sha256 cover the task before drawing the fresh seed. Development uses seeds 720187 through 720190. The holdout differs only in the four workload seeds. Earlier pilot measurements in calibration/ used provisional metrics and limits and do not count toward the verdict. Wall times include the verifier wrapper and Python startup after installation. Each digest covers returned audit triples and graph choices, including repeated calls.

|Run|First seed|Reward|Checks|Wall s|Peak sum MiB|Output SHA-256|
|---|---:|---:|---:|---:|---:|---|
|dev1|720187|1.0|64/64|119.488|1191.4|445d355518cd12375cdfb453805901620d20aa1f5c921b07d78b6be94dffd9d6|
|dev2|720187|1.0|64/64|118.016|1191.2|445d355518cd12375cdfb453805901620d20aa1f5c921b07d78b6be94dffd9d6|
|fresh1|1754669371|1.0|64/64|132.703|1185.9|c55fe7e01b3f666fc738685f9887b3954190a680dadbb32e4e8c809163298952|
|fresh2|1754669371|1.0|64/64|105.962|1174.9|c55fe7e01b3f666fc738685f9887b3954190a680dadbb32e4e8c809163298952|

Both pairs matched exactly on all graph choices, audit triples, pooled metrics and pass/fail decisions. The fresh metrics matched exactly. The pressure Annotation loss in the development repeat varied by one float64 step (3.47e-18), consistent with the grader summing over unordered keys. This diagnostic difference has no effect on acceptance. The frozen verifier is unchanged. The slowest verifier run had 4.22× headroom against the internal 560 s limit and 4.52× against the outer deadline.

## Continuous headroom

Each cell shows the loss and 100 × (1 − loss / ceiling). Integer, integrity and legality checks admit zero errors.

|Suite and scope|Annotation|Fact|Flow|Diversion|Breach|Handoff|
|---|---:|---:|---:|---:|---:|---:|
|dev1 regime_valve_pressure|0.0279608 (19.19%)|0.0820481 (19.95%)|0.0813196 (18.68%)|0.0966424 (20.13%)|1.0664085 (20.42%)|1.0518394 (19.40%)|
|dev1 regime_escalation_cascade|0.0280302 (19.45%)|0.0815125 (20.09%)|0.0852860 (18.78%)|0.0996540 (18.98%)|1.0771691 (19.61%)|1.0424283 (19.81%)|
|dev1 regime_port_contention|0.0263481 (18.93%)|0.0751805 (18.72%)|0.0611778 (17.88%)|0.0877726 (19.47%)|1.0022369 (21.08%)|0.9759597 (21.61%)|
|dev1 regime_nonstationary_drift|0.0275070 (20.04%)|0.0796202 (19.98%)|0.0793319 (20.67%)|0.1006148 (19.51%)|1.1056832 (21.86%)|1.0360731 (19.99%)|
|dev1 pooled_sla_and_resources|0.0272860 (17.32%)|0.0789110 (17.80%)|0.0748847 (18.16%)|0.0949356 (18.16%)|1.0527682 (19.02%)|1.0181392 (18.55%)|
|fresh1 regime_valve_pressure|0.0275906 (20.26%)|0.0825523 (19.46%)|0.0833811 (16.62%)|0.0983355 (18.73%)|1.0553823 (21.24%)|1.0481387 (19.68%)|
|fresh1 regime_escalation_cascade|0.0281390 (19.14%)|0.0823951 (19.22%)|0.0858629 (18.23%)|0.1039676 (15.47%)|1.0778117 (19.57%)|1.0487440 (19.33%)|
|fresh1 regime_port_contention|0.0265156 (18.41%)|0.0745843 (19.37%)|0.0614817 (17.47%)|0.0893538 (18.02%)|1.0200964 (19.68%)|0.9893197 (20.54%)|
|fresh1 regime_nonstationary_drift|0.0275737 (19.84%)|0.0813589 (18.23%)|0.0801218 (19.88%)|0.1004181 (19.67%)|1.1268045 (20.37%)|1.0257717 (20.79%)|
|fresh1 pooled_sla_and_resources|0.0273057 (17.26%)|0.0793675 (17.33%)|0.0757578 (17.20%)|0.0967539 (16.59%)|1.0617025 (18.33%)|1.0215479 (18.28%)|

The 60 margins span 15.47% to 21.86%. Initial testing with 80 streams per profile showed 26.73% headroom on contention Flow in the first validation draw. That suite is retained as calibration evidence. The final design increases the sample for this higher-variance profile to 144 independent streams and retains all other profiles at 80. The final holdout uses seeds 1754669371 through 1754669374, drawn after the revised freeze.

## Discrimination

The ten workspace edits from the successful rollout were replayed on the archived starter. The reconstructed workspace passed 64/64 archived checks with the exact 30 archived metric values. See a-controls/r1_winner/README.md, replay.sh and results/replay.json. The identical code is tested on Round 2 without any compatibility changes. All statistical controls complete every stream with valid graphs.

|Control|Reward|Passed|Profiles missing a limit|Wall s|
|---|---:|---:|---:|---:|
|r1_winner|0.0|34/64|4|105.297|
|strong_competent_baseline|0.0|54/64|4|138.953|
|decoupled_or_static|0.0|44/64|4|108.654|
|standalone_bypass|0.0|8/35|API failure|11.220|
|nop|0.0|8/35|API failure|11.695|

|Pooled control|Annotation|Fact|Flow|Diversion|Breach|Handoff|
|---|---:|---:|---:|---:|---:|---:|
|r1_winner|0.3696415|0.4116154|0.4623784|0.3647985|21.4039703|15.6822834|
|strong_competent_baseline|0.0282904|0.0834186|0.0989090|0.1235323|1.1288028|1.0972533|
|decoupled_or_static|0.0266112|0.0802115|0.1997627|0.2374189|4.8629195|3.8854795|

|Strong baseline|Annotation|Fact|Flow|Diversion|Breach|Handoff|
|---|---:|---:|---:|---:|---:|---:|
|regime_valve_pressure|0.0289648|0.0876203|0.1065211|0.1292182|1.1590326|1.1586740|
|regime_escalation_cascade|0.0289820|0.0862891|0.1162729|0.1288871|1.1477459|1.1320784|
|regime_port_contention|0.0273172|0.0792609|0.0761737|0.1118786|1.0621257|1.0341045|
|regime_nonstationary_drift|0.0286277|0.0834883|0.1079251|0.1319455|1.1996489|1.1146754|

The previous winner misses all 30 statistical ceilings. The strong control shares the exact Round 2 target, independent graph initialization and all six objective terms. It tries six deterministic starts and ten sweeps of randomized cell order. It exactly minimizes each graph edit with full recomputation of the affected path through the end of the batch. The oracle can also replace entire continuations and jointly exchange multiple fields between rows. The control misses operational distribution ceilings in each profile despite valid audit, graph and resource checks.

The decoupled control uses the same target and minimizes field-local graph error without downstream assignments. The standalone control installs the full working solution in its own application directory and passes its smoke test there, leaving the required package unchanged. The no-op uses the supplied starter. Both of these fail at the required APIs. Per-case diagnostics and numeric limits are in results/ under the run names above.
