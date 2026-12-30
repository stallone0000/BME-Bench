# Round 0 engineering report

## Scope and integration

The candidate-enriched autosomal experiment tests three generations of transmissions after grandparental labeling. It focuses on the paper's recombination and repeat analysis. The platform observations are noisy lengths in bp from two assays plus a sparse transmitted allele in generation four. The primary assay has correlated slippage, with separate dropout and outlier errors. There is no use of participant data, commercial callers, external weights, training or network access. The observations are synthetic, and incidence in these panels has no population interpretation. See PROVENANCE.md for the supplied preprint versus the final article.

Every chromosome goes through panel.run. The trimmed Python inheritance code builds the sibling state basis, complements B/D carriage and computes the transition distance matrix from the original likelihood operator. The repeat helper computes both residual orderings for pure repeat lengths. Its general edit-distance dependency disappears because same-length copies of the same motif are identical. The learner extends both files, with the original operators retained in protected prefixes. Only these two sources and the pinned driver are imported from the submission. The verifier rejects unchanged starters. Isolated workers see the measurement panels and return bounded binary arrays. Only the parent process grades against simulated transmissions.

The reference marginalizes the assay errors, dropout, G4 evidence and possible signed changes. A locus shares orientation and bias across all children. Each parental marker can also be reversed for the whole family. The reference combines the two parental subset chains with a joint family likelihood at each locus. It factors the transitions by parent instead of forming a full 4096 by 4096 transition matrix for every gap. Forward and backward evidence give edge and origin probabilities. Removing the local likelihood before reweighting its conditional event hypotheses avoids counting a measurement twice. Rate calibration uses expected event counts, while exact calls require the correct parent and signed size. This creates competing incentives for smoothing and crossover localization, false discoveries and missed events, and hard calls and rate estimation.

The 12 fixed regimes each contain six independent chromosomes of 144 loci, alternating five and six siblings. Across the 72 chromosomes there are 114,048 origin labels, 113,256 interval labels, 55,962 callable trios and 6,265 true events. There are 1,062 masked trios. Marker coverage, per-sample quality, linkage gaps and assay reliability vary within chromosomes. Only a three-row schema check is public.

## Calibration

All losses are smaller-is-better. Margin is 100 × (limit − observed) / limit. The last two columns also show the excess of each limit over its corresponding score relative to the score. No metric is rounded for grading.

|Metric|Pooled|Limit|Margin|Worst regime|Worst score|Ceiling|Margin|Pooled excess|Worst excess|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Inheritance|0.001847678582|0.00225|17.88%|11|0.005253109224|0.0064|17.92%|21.77%|21.83%|
|Crossover|0.0025553248|0.00311|17.84%|11|0.005155508692|0.00625|17.51%|21.71%|21.23%|
|Event|0.08362034418|0.102|18.02%|4|0.1095593945|0.134|18.24%|21.98%|22.31%|
|False discovery|0.1558194774|0.19|17.99%|10|0.2233676976|0.272|17.88%|21.94%|21.77%|
|Miss|0.4327214685|0.528|18.05%|6|0.6030828516|0.735|17.95%|22.02%|21.87%|
|Rate|0.004475182324|0.00546|18.04%|4|0.00562180146|0.00685|17.93%|22.01%|21.85%|

Discrete gates all pass on every reference chromosome. Both required edits, protected sources, shape, bounds, finite values, probability mass, first-interval zero, coverage mask and both marginal consistency bounds are mandatory. Every regime has positive calls. The reference makes 4,210 calls. The private invariants.log records one accepted valid response and eight rejected corruptions. In crosscheck.py, independent scalar enumeration over all 256 two-locus, two-child histories in each of four panels gives less than 8 × 10⁻¹⁶ maximum absolute disagreement for all three outputs.

## Control results

|Submission|Inheritance|Crossover|Event|False discovery|Miss|Rate|Failed pooled metrics|Regimes failing ≥2|Reward|
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
|nop|—|—|—|—|—|—|Unmodified modules|N/A|0.0|
|standalone_bypass|—|—|—|—|—|—|Unmodified modules|N/A|0.0|
|decoupled_or_static|0.04415423843|0.0111403199|0.110172339|0.1899968544|0.5889864326|0.005525668081|Inheritance, Crossover, Event, Miss, Rate|12|0.0|
|strong_competent_baseline|0.009336766127|0.006635561816|0.08525521033|0.158986731|0.443575419|0.004482603075|Inheritance, Crossover|7|0.0|
|oracle1|0.001847678582|0.0025553248|0.08362034418|0.1558194774|0.4327214685|0.004475182324|None|0|1.0|
|oracle2|0.001847678582|0.0025553248|0.08362034418|0.1558194774|0.4327214685|0.004475182324|None|0|1.0|

The nop leaves the image unchanged. The standalone control computes a real trio estimate and runs the public smoke interface in its own process, leaving the installed modules untouched. Both fail before numerical grading. The decoupled control smooths markers with site-specific probabilities and assigns repeats per trio downstream. The strong control uses the full conditional assay and descendant model, exact four-state inference per child, genetic distances, marginal marker reversal and orientation uncertainty. It also reconciles shared orientation and slippage across siblings at each repeat using flanking evidence. Its chromosome trajectories treat siblings independently. This approximation preserves most mutation accuracy but loses inheritance and breakpoint accuracy. Every numerical control passes the format gates. No frontier model trial was run.

|Regime|Main perturbation|Reference inheritance|Reference crossover|Strong inheritance|Strong crossover|Strong failed per-regime gates|
|---:|---|---:|---:|---:|---:|---|
|0|Variable coverage|0.00091160|0.00116510|0.00533066|0.00438804|None|
|1|Sparse markers|0.00084764|0.00153347|0.00380550|0.00352705|None|
|2|Marker reversals|0.00257224|0.00384284|0.00892088|0.00763566|Inheritance, Crossover|
|3|Weak parental phase|0.00094753|0.00166479|0.01283899|0.00811788|Inheritance, Crossover|
|4|Repeat stutter|0.00173511|0.00250345|0.00431268|0.00426194|None|
|5|Allelic dropout|0.00118125|0.00185975|0.00531386|0.00440808|None|
|6|Sparse orthogonal assay|0.00107731|0.00172930|0.00813672|0.00671252|Inheritance, Crossover|
|7|Shared slippage|0.00083452|0.00156739|0.00374828|0.00390887|None|
|8|Extended genetic gaps|0.00315534|0.00409228|0.01211229|0.01040863|Inheritance, Crossover|
|9|Similar parental lengths|0.00223320|0.00325738|0.01554494|0.00789785|Inheritance, Crossover|
|10|Combined error|0.00142331|0.00229263|0.01385323|0.00806735|Inheritance, Crossover|
|11|Sparse, closely spaced alleles and high error|0.00525311|0.00515551|0.01812317|0.01029287|Inheritance, Crossover|

## Execution evidence

The dev image was built offline with the authorized ARM64 base. The image runs as root with no GPU or extra packages. The verifier uses a separate unprivileged child for submitted code. See build.log and image-files.log. The private run.sh accepts a control directory name or oracle1 or oracle2. Each run uses a fresh auto-removed container, two CPUs, a 3 GiB memory plus swap cap and disabled networking. Logs include the cgroup memory peak and complete per-regime values. Timing is diagnostic only.

|Run|Verifier seconds|Container peak bytes|600 s / measured time|Reward|
|---|---:|---:|---:|---:|
|decoupled_or_static|2.538|62,164,992|236.4×|0.0|
|strong_competent_baseline|2.585|62,365,696|232.1×|0.0|
|oracle1|6.009|79,163,392|99.9×|1.0|
|oracle2|5.731|79,265,792|104.7×|1.0|

Harbor 0.28.0 also completed a fresh local oracle trial with reward 1.0 and zero exceptions in jobs/verify-local. Its verifier took 5.955 seconds. The two Docker runs and Harbor produced this same SHA-256 digest of every prediction in order.

`41e650fe665037f53299bfca91d9477dea202a4abdbd1e11bb61c3130d0e0173`

The full task scan and public hashes are recorded in PUBLIC-HANDOFF.md. The final dev image contains exactly the six workspace files listed in image-files.log. The Dockerfile, instructions and task metadata complete the nine public files.
