# Round 1 authoring report

**Ready for Role B.** The task remains one C++17 function on the derivative genome engine. It runs on ARM64 using the compbio-gpu base with two CPUs and no accelerator. The previous B and C reports cover Round 0 only. I read the complete B report before editing. The Round 1 verifier reuses the earlier graph generator and file guards and has a new lineage simulator, assay, history scorer and limits. Role B still needs to independently assess this round.

## What changed

The earlier winner exploited the quadratic paired Gaussian assay. It reduced evidence to pairwise path and phase terms, then used elimination or a tempered sampler. A single rupture and a static flip were sufficient to describe each derivative and chromosome.

Round 1 follows the retained product through three divisions. The second and third breaks occur on the current folded arm, which can traverse an inverted translocation more than once. A lost segment cannot reappear. Intact two-copy products of linear acentrics and individual G1 circles have different extinction and replication laws. At every base the other daughter receives twice the parent count minus the retained count. Rows span only physically admissible histories and determine the dosage score without any independent adjustable dosage output.

The paired first assay is followed by two late libraries, one from the side daughter at division two and one from the retained granddaughter of the first retained daughter. One latent order applies to every late record, and phase may change across batches. The log depth and background-normalized allelic contrast depend nonlinearly on the summed profile. Independent Gaussian errors in measurement space no longer imply pairwise quadratic factors in path states. No future information restriction is claimed. This is a retrospective assay.

The pinned upstream revision is abf15184551167449d3770e5d84dd2122c090fbc. The real alternating edge walk and path typing remain in path.hpp. PROVENANCE.md maps replication, sister fusion, acentric segregation and interval dosage to upstream functions and distinguishes the synthetic assay extensions. There are no patient data or experimental prescriptions.

## Winner replay and controls

The source in a-controls/r0_winner/genome.cpp was recovered from the original trajectory, including both patches. Its SHA-256 is 98234992ee115d69b7de96089fe81d69daedcf3be9fc1254bbd2b53451b25f77. The archived Docker replay scored 1.0 on all 14 gates. The 60 panel metrics and five pooled metrics match the winning trial at its recorded precision. The unmodified translation unit also compiled under Round 1 and failed on row width. For a substantive comparison the adapted control preserves each early marginal exactly and supplies the contractual conditional priors for the later states. It passed format and determinism checks and failed all six panels and all five pooled losses.

| Docker run | Reward | Failed panels | Bridge | Linear | Circle | Phase pair | Dosage |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 oracle | 1.0 | 0 | .34063 | .19238 | .38440 | .16250 | .09148 |
| fresh2 oracle | 1.0 | 0 | .34035 | .19073 | .39035 | .15844 | .09150 |
| r0_winner | 0.0 | 6 | .85641 | .50640 | .76346 | .52568 | .66407 |
| strong_competent_baseline | 0.0 | 5 | .39950 | .23922 | .42208 | .20305 | .18525 |
| decoupled_or_static | 0.0 | 6 | .63396 | .41581 | .67505 | .67557 | .48205 |
| standalone_bypass | 0.0 | 6 | .93896 | .70834 | .88854 | .67557 | .98043 |
| r0_raw | 0.0 | 6 | wrong width | — | — | — | — |
| nop | 0.0 | 6 | empty | — | — | — | — |

The strong control uses the full oracle history profiles and likelihood tables. For each library order it optimizes a product distribution over whole history blocks and phase pairs by damped variational coordinate ascent. It mixes the two fits by their evidence lower bounds. It passed the circle panel and failed inversion, translocation relay, homolog cancellation, multiple chromosomes and mixed panels. The repeat strong_final gave identical scores. The decoupled control retains within-path dynamics but fixes other derivatives at baseline and integrates phase and order locally. The bypass uses the prior and output schema without reconstructing dosage. The starter returned no rows. Initial runs against a stale image after a driver edit were discarded. All listed controls ran with matching clean files.

## Verification and calibration

There are 2,000 independent calls per regime, 12,000 scored calls per seed set. A fresh process repeats the relay panel for byte equality. Each of the five losses must pass six separate regime limits plus a tighter pooled limit. The public contract gives all 35 numbers. The development study used the observed losses divided by .803 per panel and .816 pooled, rounded to four decimals. These thresholds were frozen before generating the separate validation seed mask in validation.seed. The held-out verifier differs only by that mask. No held-out loss was used to select a threshold.

Headroom is 100 times one minus loss divided by ceiling. Worst denotes the least headroom over the six panel-specific ratios on that axis.

| Axis | Pooled limit | Dev pooled % | Dev worst % | Fresh pooled % | Fresh worst % |
|---|---:|---:|---:|---:|---:|
| Bridge | .4174 | 18.39 | 19.69 | 18.46 | 17.58 |
| Linear | .2358 | 18.41 | 19.68 | 19.11 | 19.23 |
| Circle | .4711 | 18.40 | 19.69 | 17.14 | 15.80 |
| Phase pair | .1991 | 18.38 | 19.68 | 20.42 | 18.31 |
| Retained dosage | .1121 | 18.39 | 19.66 | 18.38 | 15.42 |

All binding ratios are within 15–24%. Every individual cell across both suites has at least 15.41% and less than 28% headroom. Three nonbinding held-out cells exceed 24% — cancellation dosage 27.01%, multiple-chromosome phase 25.53% and mixed phase 25.31%. The full logs and JSON results are under runs/. The final paired replays dev1/dev2 and fresh2/fresh3 each scored 8/8 and matched every reported loss between repeats.

The slowest complete verification took 41.027 seconds of 600 (14.62×). The slowest scored panel took 6.237 seconds rounded up of 65 (10.42×). The verifier enforces 2 GiB child address space and 64 MiB per output file. Manual Docker runs used the required two CPUs, four thread settings, no networking, automatic removal and cleanup traps. The Round 1 image tag was removed and no task containers remain.

## Correctness and handoff

The oracle physically splits and reverses oriented interval runs. It uses log likelihood tables over histories, phase pairs and shared library order with elimination and reverse marginalization. The grader independently counts covered bases by reflecting prefix offsets into the parent. Its panel generator rejects high-width layouts before drawing outcomes. This private generation bound keeps the exact reference tractable. It is not a submission rule or a guarantee that all possible graphs within the public dimension ranges have low width.

The Docker audit compared 62,770,236 profile entries across 600 random calls, including 3,167 translocated paths and 7,104 inverted interval traversals. The largest discrepancy was 1.78e−15. A separate direct likelihood enumeration using the oracle profiles on a tiny graph checked 1,792,000 joint assignments. Maximum marginal error was 7.72e−15. The only public smoke check builds and verifies shape and probability ranges. handoff.py scanned all task text and verified clean copies. All ten public SHA-256 entries verified.

From this directory, run python3 verify.py to check the recorded evidence and all numerical ceilings. To reproduce Docker runs, build ../../tasks/bme-223-naturecommun-cell-cycle-dependent/environment as bmebench-a-bme-223-naturecommun-cell-cycle-dependent:r1, then use ./replay.sh, ./audit.sh, ./run.sh oracle dev1, ./run.sh oracle dev2, ./run.sh oracle fresh2, ./run.sh oracle fresh3 and ./run.sh with each control directory name. Use ./run.sh strong_competent_baseline strong_final for the repeat. Remove only the stated tag afterwards.
