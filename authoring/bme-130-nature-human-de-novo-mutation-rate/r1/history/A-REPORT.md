# Role A repair verification

## Scope and integration

The candidate-enriched autosomal experiment tests three generations of transmissions after grandparental labeling. It focuses on the paper's recombination and repeat analysis. The platform observations are noisy lengths in bp from two assays plus a sparse transmitted allele in generation four. The primary assay has correlated slippage, with separate dropout and outlier errors. There is no use of participant data, commercial callers, external weights, training or network access. The observations are synthetic, and incidence in these panels has no population interpretation. See PROVENANCE.md for the 2025 publisher edition, hashes and source mapping.

Every chromosome goes through panel.run. The trimmed Python inheritance code builds the sibling state basis, complements B/D carriage and computes the transition distance matrix from the original likelihood operator. The repeat helper computes both residual orderings for pure repeat lengths. Its general edit-distance dependency disappears because same-length copies of the same motif are identical. The learner extends both files, with the original operators retained in protected prefixes. Only these two sources and the pinned driver are imported from the submission. The verifier rejects unchanged starters. Isolated workers see the measurement panels and return bounded binary arrays. Only the parent process grades against simulated transmissions.

The reference marginalizes the assay errors, dropout, G4 evidence and possible signed changes. A locus shares orientation and bias across all children. Each parental marker can also be reversed for the whole family. The reference combines the two parental subset chains with a joint family likelihood at each locus. It factors the transitions by parent instead of forming a full 4096 by 4096 transition matrix for every gap. Forward and backward evidence give edge and origin probabilities. Removing the local likelihood before reweighting its conditional event hypotheses avoids counting a measurement twice. Rate calibration uses expected event counts, while exact calls require the correct parent and signed size. This creates competing incentives for smoothing and crossover localization, false discoveries and missed events, and hard calls and rate estimation.

## Repair and calibration

The private seed and symlinks now resolve to the 31-page published edition and its complete text. The public contract states the outer 600 s timeout and the 580 s monotonic deadline that begins before staging and panel generation. Worker checks occur about every 50 ms. The sampled worker memory watermark can miss a final spike. Each Docker run also enforces a 3 GiB cgroup limit with swap disabled.

The current generator has 12 regimes with six chromosomes each, 2–160 rows and 2–6 siblings. The first replay of the original limits passed all gates on seed 831071 and an additional seed 831072. On 831072 the single regime had only 13.01% Event and 5.33% Rate margin. Both seeds therefore serve as calibration data. The revised limits tighten four pooled and four local bounds, retain pooled Event and Crossover, and allow more local variation in Event and Rate. Only the constants in metrics.py differ from the B freeze. No change to the oracle, generator, observations, gate definitions, worker or timing. The previous Harbor receipts cover the earlier limits.

An interim check on 831073–831075 (18 chromosomes per regime, receipts in interim/) returned 30.29% pooled Inheritance margin at 0.00175. Tightening that bound to 0.00167 gives 26.95% on those measurements. A second check on 831076–831077 (12 chromosomes per regime, receipts in second/) gave 14.12% pooled False discovery margin at 0.152. The final 0.155 bound yields 15.78% on the same losses. All five of those seeds are calibration data. For an independent check of the final limits, the holdout combines three new seeds 831078–831080 with the same six replicate designs per seed. It sums counts over 18 chromosomes per regime before division. It tests aggregate stability and does not certify each seed separately. The private run.sh changes only temporary container copies for extra suites. All receipts are under repair/, with the original calibration logs in prior/.

## Oracle results

Each margin is 100 × (1 − loss / limit). The worst local loss is the maximum over the twelve regimes. All 78 loss values must repeat exactly. Each chromosome must pass source protection, operator tracing, read-only input, shape, bounds, normalization, exact sentinel, zero start and interval feasibility checks. Each regime must have positive calls.

| Suite | Axis | Pooled | Limit | Margin | Worst regime | Loss | Limit | Margin |
|---|---|---:|---:|---:|---|---:|---:|---:|
|Dev|Inheritance|0.001338380704|0.00167|19.86%|desert|0.002373872185|0.0029|18.14%|
|Dev|Crossover|0.002432931161|0.00311|21.77%|desert|0.004257143481|0.00515|17.34%|
|Dev|Event|0.08060280547|0.102|20.98%|single|0.1119573532|0.14|20.03%|
|Dev|False discovery|0.115916955|0.155|25.21%|single|0.2009345794|0.248|18.98%|
|Dev|Miss|0.3300357569|0.425|22.34%|single|0.4910714286|0.655|25.03%|
|Dev|Rate|0.004342806487|0.0054|19.58%|phase|0.005437198059|0.0077|29.39%|
|Calibration|Inheritance|0.001399276236|0.00167|16.21%|slippage|0.001948826669|0.0029|32.80%|
|Calibration|Crossover|0.002535603187|0.00311|18.47%|slippage|0.003510430251|0.00515|31.84%|
|Calibration|Event|0.08250634734|0.102|19.11%|single|0.1165637706|0.14|16.74%|
|Calibration|False discovery|0.127965963|0.155|17.44%|single|0.1957104558|0.248|21.08%|
|Calibration|Miss|0.3509135201|0.425|17.43%|single|0.552238806|0.655|15.69%|
|Calibration|Rate|0.004128227823|0.0054|23.55%|single|0.006485123874|0.0077|15.78%|
|Holdout|Inheritance|0.001264262059|0.00167|24.30%|desert|0.001791866676|0.0029|38.21%|
|Holdout|Crossover|0.002291888501|0.00311|26.31%|slippage|0.003149680303|0.00515|38.84%|
|Holdout|Event|0.08181826852|0.102|19.79%|single|0.1084939502|0.14|22.50%|
|Holdout|False discovery|0.1245753715|0.155|19.63%|single|0.1804635762|0.248|27.23%|
|Holdout|Miss|0.3378432632|0.425|20.51%|single|0.5047523762|0.655|22.94%|
|Holdout|Rate|0.004442343437|0.0054|17.73%|single|0.005146452433|0.0077|33.16%|

| Run | Gates passed | Reward | Grader seconds | Worker peak KiB | Container peak bytes |
|---|---:|---:|---:|---:|---:|
|Dev 1|78/78|1.0|20.991|75892|113799168|
|Dev 2|78/78|1.0|16.429|75896|113385472|
|Calibration 1|78/78|1.0|23.775|76724|112246784|
|Calibration 2|78/78|1.0|20.837|76844|112267264|
|Holdout 1|78/78|1.0|63.220|84160|175284224|
|Holdout 2|78/78|1.0|87.440|83824|171601920|

The pooled ceiling is the tighter constraint on Rate in development. Its worst local margin is 29.39% there and 15.78% on the additional calibration seed. On the aggregate holdout the pooled constraints bind more tightly than the worst local losses on all six axes. Four pooled holdout margins and five pooled development margins lie in the 15–24% range. Each pooled margin stays below 28%.
The longest recorded grader interval was 87.440 s, giving 6.6× headroom against the worker deadline. The Docker memory limit covers the entire process group.

## Negative controls

| Control | Passed | Failed | Reward | Pooled failures or staging rejection | Regimes failing ≥2 axes |
|---|---:|---:|---:|---|---:|
|nop|0|78|0.0|ValueError: unextended consistency|—|
|standalone_bypass|0|78|0.0|ValueError: unextended consistency|—|
|decoupled_or_static|52|26|0.0|Inheritance, Crossover|12|
|strong_competent_baseline|56|22|0.0|Inheritance, Crossover|9|

The starter and standalone control both leave the two required extensions absent. The latter runs an independent trio estimator outside the installed path. Neither reaches numerical grading. The decoupled solver smooths markers before scoring repeats by trio. The strong solver integrates both assays, dropout, descendant transmission, event priors and shared orientation and bias. Its four-state smoother treats sibling trajectories separately. It loses joint information about shared phase reversals.

| Scope | Strong inheritance | Strong crossover | Failed axes |
|---|---:|---:|---|
|linked|0.005171310744|0.009101426368|Inheritance, Crossover|
|phase|0.009288735676|0.01178851168|Inheritance, Crossover|
|desert|0.007767999402|0.01092042646|Inheritance, Crossover|
|hotspots|0.003443237089|0.006067981619|Inheritance, Crossover|
|slippage|0.0050248988|0.007683315378|Inheritance, Crossover|
|dropout|0.003506088136|0.006074299692|Inheritance, Crossover|
|stutter|0.003297342235|0.005096387699|Inheritance|
|single|0.003955451945|0.006383667408|Inheritance, Crossover|
|collision|0.003213718056|0.004692431595|Inheritance|
|orientation|0.01559030367|0.01709844426|Inheritance, Crossover|
|depth|0.002785388459|0.004741220813|None|
|asymmetric|0.004926921163|0.0086991288|Inheritance, Crossover|
|pooled|0.005677653711|0.00817100466|Inheritance, Crossover|

## Independent implementation check

Role B’s joint and strong implementations were also replayed in Docker at the interim limits. Reapplying the final ceilings to the saved unrounded losses gave 78/78 for the independent joint solver and 52/78 for the strong approximation. Maximum absolute joint loss difference from the native oracle was 2.08e-17. These checks are separate from the four Role A controls.

## Reproduction

Build the environment with Docker using the tag bmebench-a-bme-130-nature-human-de-novo-mutation-rate:dev. Run ./run.sh once per control and for oracle1, oracle2, oracle_fresh1, oracle_fresh2, oracle_holdout1 and oracle_holdout2. The runner uses two CPUs, no GPU, no network and automatic container removal. The holdout repeats the six replicate designs for each new seed. Check repair/verifier.sha256 from the repository root. Run python3 audit.py and python3 report.py here. Remove the dev image after verification. The published paper and all control data remain private. No frontier agent trial was performed.
