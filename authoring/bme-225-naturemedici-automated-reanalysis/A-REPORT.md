# Role A • Round 2 family reanalysis

## What changed

The upstream filters still determine reviewable sites. The partner index and parental check still determine admissible pairs. All eleven normalized function comparisons with commit `1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29` passed again. See `PROVENANCE.md` for the paper and source map and `r2/source.log` for the comparison. The pedigree uncertainty, sample demultiplexing, synthetic assays, queue policy and losses are engineering extensions. No participant data, model download, clinical inference service or GPU was used.

The previous solver tracked every open molecule but had fixed sample labels. It kept pairwise marginals and selected a maximum-weight matching for one release. Those marginals alone cannot predict how testing one pair will change the phase risks of other pairs.

In the added panel, M/F/S assignments form a correlated sequence of six permutations. Barcode likelihoods and genotype evidence from other targets can both resolve ambiguous channel labels. The solution carries the permutation jointly with the active molecules and phase sets, separately for each sibling sharing state. Backward likelihoods normalize transitions and forward probabilities yield the joint law over up to six focus origins. Independent audits enumerate compatible genotypes and integrate the rack sequence and molecules separately. The joint law is checked against exact small cases and submitted marginals and scored with a multiclass Brier loss on every family-wave.

The assay queue evaluates three stages of noisy phase tests. Loss includes every open focus pair, even after its remaining material is gone. The first choice minimizes expected cumulative phase decision loss with contingent later actions. The solution sums probabilities along a tree. The verifier instead groups equivalent histories by unordered assay outcomes and computes conditional risks in batches. No projected observation is exposed. The real first action consumes both aliquots, a phase observation returns after one wave and read counts after two. Withdrawn libraries are absent from the next request. Each batch ends before the next wave is released. The original routine matching, classification and ticket rules remain under test.

Each of A through D contains 1,650 families observed four times. A has relatively stable labels and lower de novo rates. B stresses low depths, artifacts and new mutations. C puts more long molecules in the sibling channel. D combines higher reset and template-switch rates with classification churn. The four regimes and the pool each have six binding ceilings. Tests also check a 480 s combined driver deadline, a 600 s verifier budget, 180 s per batch, 3 GiB peak RSS, responses under 32 MB and a separate 30 s core spy. The smoke case is unchanged.

## Replay and negative controls

The original Harbor session is `bme-sol-bme-225-naturemedici-aut-r1-a1-1798637553`, suffix `BWibewz`. The recovery script in `a-controls/r1_winner` replays the six recorded edits on pristine archived files. The original implementation scored 125/125 and 1.0 on the archive. Check `r2/trajectory.sha256`, `r2/recovered.sha256` and `r2/replay.json`. It runs through the unchanged calling convention for routine cases in the new driver. It omits the joint law. Even the five losses it does return fail in all four regimes and pooled. Invalid orders receive no follow-up. Missing losses do not count as measured overruns in the table.

The stronger baseline smooths the entire barcode trajectory in both directions, uses these uncertain assignments as site priors and does full molecule inference and three-stage planning. It misses feedback from genotypes to assignments at other targets. The static control infers a single shared rack assignment. The standalone implementation independently rebuilds events and partner eligibility and keeps the full numerical and policy solution. The untouched starter is nop. Two further controls change only the planning depth.

| Trial | Reward | Passed | Driver s | Wall s | Peak RSS MiB | Measured overruns A / B / C / D / pool |
|---|---:|---:|---:|---:|---:|---|
| dev1 | 1.0 | 155/155 | 81.70 | 102.97 | 367.1 | 0 / 0 / 0 / 0 / 0 |
| dev2 | 1.0 | 155/155 | 87.45 | 111.48 | 366.9 | 0 / 0 / 0 / 0 / 0 |
| fresh1 | 1.0 | 155/155 | 78.38 | 98.93 | 366.7 | 0 / 0 / 0 / 0 / 0 |
| fresh2 | 1.0 | 155/155 | 88.54 | 112.18 | 366.9 | 0 / 0 / 0 / 0 / 0 |
| replicate1 | 1.0 | 155/155 | 85.74 | 108.07 | 363.4 | 0 / 0 / 0 / 0 / 0 |
| replicate2 | 1.0 | 155/155 | 91.76 | 116.08 | 363.9 | 0 / 0 / 0 / 0 / 0 |
| replicate3 | 1.0 | 155/155 | 92.99 | 116.20 | 367.4 | 0 / 0 / 0 / 0 / 0 |
| replicate4 | 1.0 | 155/155 | 95.10 | 118.06 | 369.6 | 0 / 0 / 0 / 0 / 0 |
| replicate5 | 1.0 | 155/155 | 85.37 | 108.68 | 361.9 | 0 / 0 / 0 / 0 / 0 |
| replicate6 | 1.0 | 155/155 | 92.85 | 114.96 | 364.5 | 0 / 0 / 0 / 0 / 0 |
| replicate7 | 1.0 | 155/155 | 86.35 | 109.02 | 363.2 | 0 / 0 / 0 / 0 / 0 |
| paired1 | 1.0 | 155/155 | 93.75 | 120.30 | 367.4 | 0 / 0 / 0 / 0 / 0 |
| r1_winner | 0.0 | 96/155 | 24.24 | 36.83 | 345.5 | 5 / 5 / 5 / 5 / 5 |
| strong_competent_baseline | 0.0 | 104/155 | 89.42 | 110.31 | 368.8 | 6 / 6 / 6 / 6 / 6 |
| decoupled_or_static | 0.0 | 104/155 | 85.15 | 108.26 | 368.9 | 6 / 6 / 6 / 6 / 6 |
| standalone_bypass | 0.0 | 153/155 | 87.58 | 109.60 | 367.8 | 0 / 0 / 0 / 0 / 0 |
| nop | 0.0 | 6/131 | 0.35 | 4.95 | 244.3 | no scores |
| horizon_1 | 0.0 | 149/155 | 85.71 | 109.42 | 368.7 | 0 / 0 / 0 / 0 / 0 |
| horizon_2 | 0.0 | 150/155 | 88.58 | 111.38 | 367.0 | 0 / 0 / 0 / 0 / 0 |

horizon_1 gave 783 wrong dispatches over the four cohorts, split [175, 265, 163, 180].

horizon_2 gave 199 wrong dispatches over the four cohorts, split [39, 80, 47, 33].

## Calibration and scope

Pilots checked implementation and throughput. Development and calibration then used base seeds 91352480 and 324515 with a stride of 65537 between cohorts. The first holdout at 620264177 earned 155/155, but its observed margins ranged from 12.84% to 27.48%. This run is calibration evidence only. See `r2/initial/`. Cohort C had substantial variation in segregation and review burden. Its development draw now uses 620264177 plus twice the stride, closer to the average burden across calibration than the original draw. A, B and D keep the original development streams.

The new caps in `r2/caps.py` use 33% of the first development loss and 33.5% from each other calibration stream, divided by 0.805 and rounded to six places, with a guard for development margins of 15.2–23.8%. No adjustment is made by the grader. The same absolute caps apply to all new draws. The first cap set and result files are retained separately.

After freezing those caps, the independent draw 15242259 passed all 155 checks but gave a 9.01% A review margin. We repeated it for determinism and fixed seven more independent base seeds in `r2/replicates.seed` to measure sampling variation. Each draw uses the same stride, 6,600 new families and all four waves. No draw is discarded, reweighted or used to retune a ceiling. Validation estimates below are arithmetic means of the eight independent full-suite losses, one value per draw for each of the 30 metrics. The deterministic rerun contributes no extra weight. Each individual suite must pass all 30 raw ceilings with the same constants. This estimates typical headroom per metric. The requested 15–24% band does not hold for every individual seed.


As an additional paired check we held starting families and library histories fixed and redrew all hidden phase reports and follow-up reads using seed 156764941 plus the cohort stride. The observed range was 15.004% to 20.091%. This isolates assay randomness from case mix and is excluded from independent-family validation.

| Holdout | Base seed | Minimum % | Maximum % | In band / 30 |
|---|---:|---:|---:|---:|
| fresh1 | 15242259 | 9.013 | 24.714 | 23 |
| replicate1 | 705526030 | 6.085 | 26.452 | 23 |
| replicate2 | 687052640 | 9.510 | 23.920 | 25 |
| replicate3 | 135363805 | 13.890 | 22.717 | 28 |
| replicate4 | 54109534 | 11.871 | 28.280 | 16 |
| replicate5 | 619254487 | 13.150 | 26.293 | 25 |
| replicate6 | 755354323 | 14.018 | 25.447 | 25 |
| replicate7 | 557471372 | 16.533 | 25.323 | 26 |

A single ceiling cannot satisfy the requested band on all of these independent draws. For A Review, the largest loss requires a ceiling of at least 0.085681 for 15% headroom. The smallest requires at most 0.077284 for 24%. A Joint on replicate4 also reached 28.280%, above 28%. These exceptions are recorded for blind review.

All repeated oracle metrics agree exactly within each suite. The minimum runtime factor across both budgets is 4.988×. Headroom is 100 × (1 − loss / ceiling). The range over development and the eight-draw validation means is 15.710% to 23.192%.

| Population | Loss | Ceiling | Dev | Margin | Validation mean | Margin | Previous winner | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | origin | 0.021784 | 0.018204 | 16.436% | 0.016732 | 23.192% | 0.103843 | 0.047161 |
| A | spurious | 0.029638 | 0.024651 | 16.827% | 0.024137 | 18.560% | 0.164607 | 0.059736 |
| A | missed | 0.030215 | 0.024171 | 20.002% | 0.023581 | 21.956% | 0.160380 | 0.060534 |
| A | segregation | 0.023264 | 0.018456 | 20.668% | 0.019566 | 15.898% | 0.128187 | 0.040881 |
| A | review | 0.077548 | 0.063411 | 18.231% | 0.065053 | 16.112% | 0.460032 | 0.138692 |
| A | joint | 0.150105 | 0.126523 | 15.710% | 0.118375 | 21.139% | missing | 0.283991 |
| B | origin | 0.050568 | 0.040709 | 19.497% | 0.040541 | 19.828% | 0.120851 | 0.063511 |
| B | spurious | 0.070181 | 0.058447 | 16.720% | 0.056432 | 19.590% | 0.179354 | 0.083939 |
| B | missed | 0.068072 | 0.055757 | 18.092% | 0.055013 | 19.185% | 0.173438 | 0.081105 |
| B | segregation | 0.046423 | 0.037192 | 19.884% | 0.038731 | 16.569% | 0.126485 | 0.052986 |
| B | review | 0.157049 | 0.124970 | 20.426% | 0.130665 | 16.800% | 0.445167 | 0.180045 |
| B | joint | 0.340132 | 0.275269 | 19.070% | 0.267225 | 21.435% | missing | 0.375477 |
| C | origin | 0.032119 | 0.025490 | 20.639% | 0.024778 | 22.857% | 0.108694 | 0.057408 |
| C | spurious | 0.043552 | 0.033629 | 22.784% | 0.034584 | 20.591% | 0.169622 | 0.070916 |
| C | missed | 0.043012 | 0.034180 | 20.535% | 0.033924 | 21.128% | 0.164725 | 0.073215 |
| C | segregation | 0.029787 | 0.024517 | 17.692% | 0.024063 | 19.215% | 0.117514 | 0.046301 |
| C | review | 0.097887 | 0.080324 | 17.942% | 0.080689 | 17.569% | 0.411146 | 0.157970 |
| C | joint | 0.206866 | 0.167079 | 19.233% | 0.169093 | 18.259% | missing | 0.324545 |
| D | origin | 0.035353 | 0.029044 | 17.846% | 0.027994 | 20.814% | 0.114082 | 0.053826 |
| D | spurious | 0.048664 | 0.039603 | 18.620% | 0.039087 | 19.680% | 0.169597 | 0.067632 |
| D | missed | 0.048144 | 0.039218 | 18.540% | 0.038736 | 19.541% | 0.165923 | 0.066075 |
| D | segregation | 0.034410 | 0.028017 | 18.578% | 0.027113 | 21.206% | 0.124156 | 0.043137 |
| D | review | 0.114389 | 0.094198 | 17.651% | 0.091768 | 19.775% | 0.441913 | 0.148495 |
| D | joint | 0.235976 | 0.193495 | 18.002% | 0.195781 | 17.034% | missing | 0.319202 |
| Pooled | origin | 0.035414 | 0.028669 | 19.045% | 0.027901 | 21.214% | 0.112080 | 0.055781 |
| Pooled | spurious | 0.047999 | 0.039114 | 18.511% | 0.038577 | 19.629% | 0.170803 | 0.070567 |
| Pooled | missed | 0.047308 | 0.038296 | 19.050% | 0.037843 | 20.007% | 0.166098 | 0.070168 |
| Pooled | segregation | 0.033457 | 0.027046 | 19.163% | 0.027383 | 18.154% | 0.124101 | 0.045811 |
| Pooled | review | 0.111667 | 0.090732 | 18.748% | 0.092096 | 17.526% | 0.439642 | 0.156250 |
| Pooled | joint | 0.233270 | 0.190592 | 18.296% | 0.187618 | 19.570% | missing | 0.325803 |

## Reproduction

Build `tasks/bme-225-naturemedici-automated-reanalysis/environment` as `bmebench-a-bme-225-naturemedici-automated-reanalysis:r2`. From this authoring directory run `bash check2.sh replay dev1 dev2 fresh1 fresh2 r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop horizon_1 horizon_2 replicate1 replicate2 replicate3 replicate4 replicate5 replicate6 replicate7 paired1`. The harness uses fresh offline ARM64 Docker containers, two CPUs, all four thread caps, a 4 GiB memory limit, automatic removal and signal cleanup. The input and result directories are separate from the public build context. Records in `r2/` include full precision metrics, process budgets, failures, build log and frozen digests. The public handoff lists only public files. These checks extend the previous verifier and do not constitute a new blind Role B review.
