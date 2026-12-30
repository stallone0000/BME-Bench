# Round 1 independent challenge and verification

The task preserves the existing Python interface, signed repeat classes, callable depth rule, protected code and CPU-only ARM64 base. Each simulated family has two G3 children with sequenced G4 offspring. A parental assembly reversal changes both the reported marker phase and the assignment of repeat lengths to canonical grandparental homologs. Its consequences extend across rows, children, both measurement types and a separate generation of meiosis. Endpoints of relative phase assays can be shared on the same parent and interleaved between parents. An earlier phase decision can invalidate a later span. Crossover coherence constrains the same origin and interval values scored on both ordered inheritance pairs and net changes.

The other three losses use the same event distribution. They test calibrated class probabilities, discrete calls including both false calls and misses, and per-child per-motif haplotype rates. A concentration of errors on one child can no longer disappear in a pooled family rate. All 25 ceilings apply simultaneously to ground-truth simulated transmissions. No fitted targets, stored answer tensors or reference predictions are used for grading.

## Grounding

I verified the checked-out revision and both publisher file hashes against PROVENANCE.md. The source revision is e12aca6b49ee7208952467db4a2a9e2f79b98efb. The two protected prefixes preserve the inheritance subset, complement and transition operators and the two diploid residual assignments. The oracle consumes the installed membership vectors, transition distances, local marker calls and repeat residuals. Only pure repeats are simulated. See the existing source map for file paths and the published methods.

The new measurements extend the phase-block and parent-of-origin workflow (published text lines 2574–2615), G4 transmission checks (2480–2487), independent read support and trio filters (2488–2549), and orthogonal validation (2616–2651). The linked phase measurements, binomial support model, genetic maps, enriched risks, observation errors and score thresholds are synthetic engineering choices. No participant data, clinical interpretation or claim of matching population rates is involved.

## Reference and resource budget

The repeat stage retains the assayed offspring's two transmission choices, evaluates both observed orders and dropout, and combines independent spanning support with each of the 13 event hypotheses. The inheritance stage maintains two canonical sibling subsets, two current reversal bits, two stored left endpoints and two offspring bits. It checks a closing link against the old endpoint before saving a new one. It handles shared offset and parental orientation once per family. The edge distributions use both chromosome flanks. Local evidence is removed before computing posterior event masses, so the same read is not counted twice.

The largest joint state has 65,536 configurations. A dense float64 transition alone would occupy 32 GiB. The implementation applies the smaller transitions separately within a 512 MiB worker limit. It uses smoothing with access to the entire chromosome. There is no online constraint. The single-thread worker runs unprivileged on CPU. The grader holds truth, stages only the three approved regular files, checks protected hashes, observes operator execution, validates binary outputs again in the parent and checks peak RSS and elapsed time. Tracing cannot prove how much a submission relies on an intermediate. The 4 GiB container also covers the verifier.

## Private controls

* **r0_winner** was recovered by applying both actual solver patch hunks to the matching easy-pool sources. The original patches, reconstructed modules and installer are in a-controls/r0_winner. The call IDs and reconstructed SHA-256 hashes are in r1/recovered.log. On the archived task it reproduced 85/85 and the six supplied pooled losses exactly (r1/r0-replay.log). On the new task the identical files run through every panel. Their independent per-row phase and offspring assumptions misassign long canonical stretches and omit the targeted spanning evidence.
* **strong_competent_baseline** computes the correct marginal switch probability for each gap under a single parity measurement and the independent toggle priors. It then factors that posterior across gaps. It retains the full sibling, assembly, read count, G4 and assay model, including smoothing and edge inference. The discarded dependence between switches is decisive in all four regimes.
* **decoupled_or_static** smooths marker data per child and calls repeats with local parental and assay uncertainty. **local_confirmation** keeps the full linked parental model but uses only the consensus assays, treating each offspring marker as local evidence.
* **standalone_bypass** installs a working standalone predictor as the driver. It passes smoke and fails the protected driver hash. **nop** reaches the missing measure function. Neither receives numerical credit. Failed or blocked checks are counted as failures.

## Design and calibration

Assembly has frequent phase switches. Gaps includes a contiguous marker blackout. Stutter combines high primary error, dropout and shared offsets. Overlap includes parental length collisions and ties. Each has 180 chromosomes including the two-row boundary, 2–5 siblings and nontrivial tracking orders. Each run scores 206,608 child rows over 720 chromosomes. Every group uses summed denominators. The axes within a group must all pass for the group to count as a passed check.

The prototype uncovered a worker output size failure at 108 panels per regime. The 32 MiB file cap now covers the full 28,098,688-byte stream. Pilot runs with varying cohort sizes and thresholds are retained separately from acceptance results. Seeds 431967 and 431968 were used for development. A first validation run at 2078177 earned 1.0 but had only 9.43% assembly margin on the old pointwise origin score. It became calibration data. The final inheritance loss tests the full ordered interval pair, retaining absolute homolog identity and charging impossible combinations through the hard feasibility bounds. A separate switch metric prevents a good estimate of membership from masking poor crossover localization.

The acceptance runs use development seed 431967 and fresh seed 6743277 drawn after freezing the 17 task files. Both were replayed from clean containers. The fresh seed changes the measurements and latent states within the same four cohort designs. These are empirical margins on those two seeds. They do not guarantee a margin on every possible future draw. The acceptance logs are under r1/logs. Calibration runs are under r1/pilot, including the first validation experiment in first/. The final ceiling checks use only the frozen test files.

The old winner passed all 720 structural checks but failed 24 of 25 numerical gates. Its only numerical pass was the overlap rate. The upgraded baseline fails inheritance on every cohort and pooled. The local confirmation control passes all inheritance and crossover gates but fails event and call error on each cohort, as well as pooled event, call error and rate. Together these controls exercise both halves of the system.

## Docker results

|Run|Reward|Passed checks / 725|Gates passed / 25|Seconds|Worker KiB|Container peak bytes|
|---|---:|---:|---:|---:|---:|---:|
|dev1|1.0|725|25|86.081|80680|228663296|
|dev2|1.0|725|25|54.392|80184|228401152|
|fresh1|1.0|725|25|76.311|79604|220803072|
|fresh2|1.0|725|25|50.604|79388|220569600|
|r0_winner|0.0|720|1|53.730|76388|191205376|
|strong|0.0|720|18|70.150|76384|193916928|
|decoupled_or_static|0.0|720|0|28.365|76360|186654720|
|local_confirmation|0.0|720|12|83.020|78056|225189888|
|standalone_bypass|0.0|0|0|0.001|0|18350080|
|nop|0.0|0|0|2.688|76376|146067456|

The full margin range is 16.445% to 23.716%. The longest oracle time leaves 6.74× against 580 seconds. Figures include grading. Both repeats returned identical per-panel sufficient statistics and scores for their respective seeds.

## Loss detail

The ceiling fraction remaining is 100 × (1 − loss / limit). Full precision determines acceptance. Each control column shows its development loss. A star marks a failed gate.

|Scope|Axis|Limit|Dev|Margin|Fresh|Margin|Round 0|Strong|Static|Local confirmation|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|assembly|inheritance|0.335|0.25555250|23.72%|0.26743228|20.17%|0.98367452 ⋆|0.44234854 ⋆|0.89708366 ⋆|0.25994972|
|assembly|crossover|0.163|0.13009264|20.19%|0.13257727|18.66%|0.26015101 ⋆|0.16521512 ⋆|0.29426738 ⋆|0.13306693|
|assembly|event|0.116|0.09200130|20.69%|0.09200849|20.68%|0.15645182 ⋆|0.09271021|0.17844655 ⋆|0.15252704 ⋆|
|assembly|call_error|0.082|0.06453665|21.30%|0.06529561|20.37%|0.11365997 ⋆|0.06483346|0.12826764 ⋆|0.11039498 ⋆|
|assembly|rate|0.0235|0.01870687|20.40%|0.01837699|21.80%|0.02432205 ⋆|0.01876747|0.02575031 ⋆|0.02416987 ⋆|
|gaps|inheritance|0.374|0.29347955|21.53%|0.30326061|18.91%|0.98758493 ⋆|0.44950617 ⋆|0.88032628 ⋆|0.29602883|
|gaps|crossover|0.161|0.12767119|20.70%|0.12804821|20.47%|0.23790442 ⋆|0.15262430|0.27746274 ⋆|0.13098344|
|gaps|event|0.087|0.06857111|21.18%|0.07078117|18.64%|0.11898680 ⋆|0.06920539|0.14171513 ⋆|0.11531358 ⋆|
|gaps|call_error|0.064|0.04952559|22.62%|0.05347503|16.45%|0.08924393 ⋆|0.05029145|0.10724163 ⋆|0.08554227 ⋆|
|gaps|rate|0.0197|0.01547527|21.45%|0.01595607|19.00%|0.02111457 ⋆|0.01550233|0.02236129 ⋆|0.02094982 ⋆|
|stutter|inheritance|0.3|0.24030507|19.90%|0.24166692|19.44%|0.98734758 ⋆|0.39628734 ⋆|0.90644752 ⋆|0.24449648|
|stutter|crossover|0.151|0.12107922|19.82%|0.12585222|16.65%|0.26419667 ⋆|0.15234159 ⋆|0.28697362 ⋆|0.12438613|
|stutter|event|0.152|0.12328979|18.89%|0.12315345|18.98%|0.17962250 ⋆|0.12381882|0.20537916 ⋆|0.17610827 ⋆|
|stutter|call_error|0.106|0.08588644|18.98%|0.08476124|20.04%|0.12667930 ⋆|0.08643999|0.14256212 ⋆|0.12363474 ⋆|
|stutter|rate|0.027|0.02225467|17.58%|0.02195702|18.68%|0.02706680 ⋆|0.02224555|0.02857618 ⋆|0.02697285|
|overlap|inheritance|0.391|0.32099264|17.90%|0.30592994|21.76%|0.99336736 ⋆|0.45990193 ⋆|0.92889908 ⋆|0.32687949|
|overlap|crossover|0.203|0.16270572|19.85%|0.16620547|18.13%|0.26508646 ⋆|0.18784377|0.29750894 ⋆|0.16686757|
|overlap|event|0.122|0.09814111|19.56%|0.09757897|20.02%|0.15453114 ⋆|0.09892417|0.18527061 ⋆|0.14982972 ⋆|
|overlap|call_error|0.091|0.07346730|19.27%|0.07313490|19.63%|0.11427535 ⋆|0.07385127|0.13554333 ⋆|0.11030761 ⋆|
|overlap|rate|0.0235|0.01826170|22.29%|0.01879221|20.03%|0.02346042|0.01828714|0.02560127 ⋆|0.02334376|
|pooled|inheritance|0.346|0.27938331|19.25%|0.28083939|18.83%|0.98799969 ⋆|0.43768752 ⋆|0.90335957 ⋆|0.28365281|
|pooled|crossover|0.168|0.13634273|18.84%|0.13913673|17.18%|0.25707381 ⋆|0.16513892|0.28915579 ⋆|0.13980358|
|pooled|event|0.117|0.09549057|18.38%|0.09588822|18.04%|0.15239472 ⋆|0.09615437|0.17769290 ⋆|0.14844176 ⋆|
|pooled|call_error|0.084|0.06834379|18.64%|0.06917049|17.65%|0.11096160 ⋆|0.06884374|0.12839592 ⋆|0.10746729 ⋆|
|pooled|rate|0.0231|0.01882898|18.49%|0.01889267|18.21%|0.02408521 ⋆|0.01885312|0.02566626 ⋆|0.02395588 ⋆|

## Independent checks and reproduction

The private check in r1/check.py computes single-length probabilities directly and enumerates whole phase histories on two-child four-row cases. It uses a dense 64 by 64 transition for canonical and descendant transmissions, with explicit assignment sums and no installed factorization. The cases include crossing spans, an end reused as a start, unequal initial reversal priors and uncallable rows. The largest absolute difference across all three outputs was below 1.6 × 10⁻¹⁵. The companion r1/negative.py checks the 720 development inputs, the tie and exact threshold scoring fixture, interval feasibility and seven malformed predictions. See r1/check.log.

Run these commands at repository root to rebuild, replay and verify the receipts. All Docker executions use automatic removal. The private runner changes only the seed in a temporary copy of the validation generator. The original test tree is unchanged. The task files, public inputs and all control code are frozen by the manifests in r1. The image workspace was checked in r1/image.log. The final verifier is based on the existing independent grader with updated model, limits and scoring. Round 0 B and C records are historical. Round 1 still needs independent review.

```bash
id=bme-130-nature-human-de-novo-mutation-rate
r=authoring/$id/r1
python3 "$r/recover.py"
"$r/start.sh"
"$r/controls.sh"
"$r/repeat.sh"
docker rmi -f "bmebench-a-$id:r1" || true
```
