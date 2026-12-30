# Role A engineering report, Round 1

## What changed

One reconstruction task retains the two inherited hooks, split 8+6 tag layout, k-mer and local-alignment front end, gene-local mapped exon blocks and the exon-count/span representative reducer. PROVENANCE.md records the source revision and the two experimental aliquots. The sequencing simulator and the reporting schedule are synthetic. There are no patient sequences, clinical endpoints or claims of biological validation.

A short-read fragment table from the same library now includes unmatched molecules, missing keys and low-count UMI errors. Each of the 36 scored tissue panels contains 1,200 original molecules. Copies are shuffled across four reporting intervals. Suffix-sharing tags and one-base neighbors compete under changes in prefix loss. Different molecules may share junctions, endpoints and UMIs. The six stresses are progressive left clipping, high base error, sparse short coverage, concentrated expression, severe 5′ truncation and a nonmonotonic clipping schedule with high short-only load.

The parent sends just one batch at a time to the isolated worker. A complete local decision must come back before the next request. The parent retains serialized results and disallows past, future, duplicated or cross-gene read IDs. No labels or per-batch feedback reach the worker. For each gene and reported key the best of the local winners is the global representative under the same total ordering. A bad early key can cause an extra family, displace a representative, or permanently split a true family. Omission reduces opportunities for phantom calls but loses spatial, identity and membership credit. A single family can have good membership and a consistently wrong key.

The reference compiles a CPU C++17 library. It marginalizes quality-weighted alignments over split-tag and UMI boundaries, then uses tag likelihood overlap, splice agreement, local end density and approximate UMI distance to maintain a latent family partition. The filter rescores alternative keys using the fragment table, archived raw evidence and previous calls. Only newly arrived reads receive those calls. The search is approximate. An early linkage error can persist and candidate neighborhoods can miss the true sequence. No regime, seed or scoring module is used for inference.

## Controls

* The exact prior submission was recovered from the recorded command sequence, including the last density adjustment. r1/replay_check.py compares all three reconstructed sources and all archived numerical cases to the Docker replay. Source sizes also match the recorded final directory listing. The archived replay earned 1.0 on 24/24 checks. Its unmodified hooks accept Round 1 input and complete all six regimes.
* The competent baseline shares the C++ likelihood library. It incorporates fragment candidates, quality, splice and endpoint evidence, ranks reads within a batch and caches committed calls across batches. It scores each new read separately. A high-confidence wrong call can become support for subsequent observations.
* The static ablation keeps the full reference alignment, fragment library and within-batch consensus. It starts an empty family history each batch.
* The independent local-alignment decoder calls both orientations and reconciles with nearby fragment UMIs. It passes smoke but overrides the fixed detector dispatch, so the structural check rejects it. The no-op is the unchanged starter.

## Calibration and isolation

The development base is 4187110. Base 16318627 supplied additional calibration. The first holdout, 479400972, passed the initial 35 limits, but two lost-representative margins were 12.70% and 28.54%. It is included in calibration and preserved under r1/preflight/. No panels were dropped. r1/stable_caps.py computes limits from the three complete suites. The solver and observation model were unchanged. The executable and scoring manifest was written before drawing a new validation base of 360986420. Validation differs in that single integer only. Each regime adds 100 times its zero-based index and each panel adds its zero-based index. Only the development base ships in the task.

A fresh Docker container uses the specified ARM64 base, network disabled, two CPUs, 4 GiB and four thread caps set to two. The worker's address-space limit is 2688 MiB. Fixed copies supplant editable copies in staging. The structural probes include a missing gene between batches and replay on new streams. The public smoke is one read and allows abstention. Analytic checks cover equal-rank ties, higher exon count over longer span, split, merge, omission, malformed keys, reuse and out-of-interval calls. The audit compares public and fixed sources, parses the Harbor task and scans the shipped files for identifying text.

The release scan found 185,266 development and 185,017 validation long reads. Respectively 16,262 and 15,920 true keys were absent from the fragment tables. The tables contained 82,328 and 82,326 keys absent from the long reads. Repeated appearances of previously seen true keys in a later batch numbered 75,438 and 74,919, counting a key once per returning batch. These totals are recorded by regime in sim-scan.log.

The two Round 1 evaluations of the archived winner both failed all six regimes. Its aggregate losses varied slightly between processes, by at most 0.000024. The sources were retained without modifying its implementation. The reference solution has its own determinism check below. After drawing the validation seed I removed one duplicated sentence from CONTRACT.md and rebuilt the image. The before and after manifests differ only on that file. No thresholds, executable code or observations changed.

The archived solver and the static ablation each failed all 35 quantitative comparisons. The static comparison uses the release oracle with a fresh cache per batch. Its spatial loss increased from 0.05434 to 0.11234 and its phantom loss from 0.24984 to 0.53736. This measures the contribution of state under the same fragment table, alignment and decision rules.

The competent baseline met the pooled family limit at 0.10250. Its pooled identity loss was 0.18729, well above 0.11103. In all six regimes it failed at least one limit. Its comparatively good family score illustrates why the same reads need to be evaluated for both grouping and biological identity.

## Docker verification

| Run | Reward | Checks | Seconds | Regimes failed | Spatial | Identity | Family | Phantom | Lost rep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 1.0 | 19/19 | 140.737 | 0 | 0.054336 | 0.089576 | 0.094310 | 0.249838 | 0.108981 |
| dev2 | 1.0 | 19/19 | 107.264 | 0 | 0.054336 | 0.089576 | 0.094310 | 0.249838 | 0.108981 |
| unseen | 1.0 | 19/19 | 129.158 | 0 | 0.051916 | 0.086801 | 0.091095 | 0.243773 | 0.106505 |
| unseen2 | 1.0 | 19/19 | 106.391 | 0 | 0.051916 | 0.086801 | 0.091095 | 0.243773 | 0.106505 |
| r0_winner | 0.0 | 8/19 | 135.724 | 6 | 0.262537 | 0.421734 | 0.417600 | 1.298264 | 0.444792 |
| strong_competent_baseline | 0.0 | 9/19 | 132.685 | 6 | 0.082802 | 0.187294 | 0.102505 | 0.404977 | 0.196250 |
| decoupled_or_static | 0.0 | 8/19 | 122.652 | 6 | 0.112340 | 0.173342 | 0.185493 | 0.537361 | 0.189144 |
| standalone_bypass | 0.0 | 1/3 | 0.248 | init | — | — | — | — | — |
| nop | 0.0 | 9/19 | 37.783 | 6 | 1.000000 | 1.000000 | 1.000000 | 0.000000 | 1.000000 |

Unrounded case records matched within both pairs of runs. The slowest full verification took 140.737 seconds, giving 4.12× against the 580 s internal deadline and 4.26× against the 600 s outer limit. These timings include panel generation, transport, inference and grading. Solution installation and smoke are separate.

## Continuous limits and margins

Headroom is 100 × (1 − measured loss / ceiling). For each axis, the smallest regime headroom identifies the binding regime. The pooled comparison is separate. The tables show the measured losses followed by headroom percentages. All gates use unrounded values.

### dev

| Regime | Spatial | Identity | Family | Phantom | Lost rep |
|---|---:|---:|---:|---:|---:|
| wash | 0.040253 (20.23%) | 0.066720 (19.62%) | 0.068338 (17.95%) | 0.175556 (21.46%) | 0.084167 (20.72%) |
| burst | 0.066493 (17.26%) | 0.102805 (17.54%) | 0.110018 (18.91%) | 0.285278 (18.13%) | 0.121806 (18.43%) |
| dropout | 0.054866 (17.28%) | 0.097858 (18.85%) | 0.098176 (19.09%) | 0.282361 (18.20%) | 0.123194 (19.44%) |
| crowd | 0.052665 (16.41%) | 0.089230 (19.14%) | 0.095408 (18.46%) | 0.243056 (18.60%) | 0.105278 (21.48%) |
| short | 0.056169 (17.26%) | 0.095054 (17.29%) | 0.097896 (19.25%) | 0.273333 (17.27%) | 0.117917 (16.40%) |
| reload | 0.055572 (23.00%) | 0.085786 (23.60%) | 0.096022 (23.21%) | 0.239444 (22.75%) | 0.101528 (25.76%) |
| pooled | 0.054336 (18.43%) | 0.089576 (19.32%) | 0.094310 (19.57%) | 0.249838 (19.24%) | 0.108981 (20.03%) |
| Binding by regime | 16.41% | 17.29% | 17.95% | 17.27% | 16.40% |

### unseen

| Regime | Spatial | Identity | Family | Phantom | Lost rep |
|---|---:|---:|---:|---:|---:|
| wash | 0.039640 (21.44%) | 0.064425 (22.39%) | 0.066177 (20.55%) | 0.176667 (20.97%) | 0.082778 (22.03%) |
| burst | 0.060189 (25.10%) | 0.094325 (24.35%) | 0.101664 (25.07%) | 0.268889 (22.83%) | 0.116806 (21.78%) |
| dropout | 0.052850 (20.32%) | 0.096362 (20.09%) | 0.094664 (21.98%) | 0.271667 (21.30%) | 0.119583 (21.81%) |
| crowd | 0.051343 (18.50%) | 0.087919 (20.33%) | 0.089965 (23.11%) | 0.240972 (19.30%) | 0.105833 (21.06%) |
| short | 0.053427 (21.30%) | 0.090676 (21.10%) | 0.096796 (20.16%) | 0.264583 (19.92%) | 0.111667 (20.83%) |
| reload | 0.054046 (25.11%) | 0.087100 (22.43%) | 0.097307 (22.18%) | 0.239861 (22.62%) | 0.102361 (25.15%) |
| pooled | 0.051916 (22.06%) | 0.086801 (21.82%) | 0.091095 (22.31%) | 0.243773 (21.20%) | 0.106505 (21.85%) |
| Binding by regime | 18.50% | 20.09% | 20.16% | 19.30% | 20.83% |

## Reproduction

From the benchmark root, set `id=bme-239-naturecommun-a-spatial-long-read-a`, build with `docker build -t bmebench-a-$id:r1 tasks/$id/environment`, then change to `authoring/$id/r1`. Use fresh output directories.

```bash
./run.sh oracle check_dev
./run.sh oracle check_validation 0 "$PWD/validation/tests"
for name in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
do
    ./run.sh "$name" "check_$name"
done
python3 -B check.py
python3 -B replay_check.py
./scan.sh
docker rmi -f bmebench-a-$id:r1 || true
```

The evidence under r1/ contains logs and machine-readable case reports for every release run. The seed-specific verifier copy stays private. The result is a Role A verification. Independent review and a new frontier solver attempt remain unmeasured.
