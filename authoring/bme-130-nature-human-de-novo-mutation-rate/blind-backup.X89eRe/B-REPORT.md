# Round 0 independent verification

All 78 mandatory gates passed for both the native oracle and a separately implemented joint forward-backward solver. The largest absolute loss difference was 2.082e-17. All four wrong controls received zero. There is no previous round to replay.

## Independence and integration

I checked the nine public SHA-256 hashes against PUBLIC-HANDOFF.md and reviewed the contents for identifying information. No provenance leaks or ambiguous scoring rules surfaced. I moved the preexisting tests unopened into the private preexisting.SRQvPN directory. I wrote the generator, scoring, runner and independent probability model before opening the solution. The frozen hashes are in b-controls/freeze.sha256.

The image uses bmebench-base-compbio-gpu:arm64 with inherited root. The public contract and GPU count specify CPU. After freezing, I checked upstream revision e12aca6b49ee7208952467db4a2a9e2f79b98efb and the inheritance-vector and tandem-repeat helpers. The installed pipeline uses sibling subsets, complement and transition operations and a vectorized specialization of both diploid assignments.

The grader checks source integrity, stages three regular files in a fresh directory and runs panel.run under an unprivileged UID. The worker checks protected code objects, profiles operator calls, supplies read-only arrays and returns fixed-length float64 data. Truth stays in the parent. The grader checks shapes, bounds, normalization, interval feasibility, zero starts and exact depth sentinels before scoring. The worker has a 580 s guard within the 600 s verifier budget. It uses one numerical library thread. The grader samples the worker's Linux resident high-water mark every 50 ms against 3 GiB. This check can miss a spike immediately before exit. Call tracing verifies execution but cannot establish how much each intermediate influenced the answer.

## Workloads and scoring

NumPy default_rng uses [831071, regime index, replicate] in cohort.py order. Each regime contains six independent chromosomes. The 72 panels include 2–160 rows, 2–6 siblings, zero-switch intervals, depth 9 and 10, missing measurements, tied alleles, uninformative orientation and extreme assay outliers. The generator samples the specified model directly. No malformed panel is required of a candidate.

| Regime | Challenge |
|---|---|
| linked | Varying sibship size and minimum-length boundary |
| phase | Frequent shared marker reversals |
| desert | Nine consecutive missing marker rows per 23 |
| hotspots | Alternating low and high recombination probabilities |
| slippage | Shared primary offsets |
| dropout | Both observations can come from one allele |
| stutter | Broad primary error distribution |
| single | Sparse orthogonal confirmation |
| collision | Overlapping parental lengths and event aliases |
| orientation | Equal parental assignment priors |
| depth | Increased child and parent exclusions |
| asymmetric | Side-specific maps and alternating event parent priors |

Six ratios per regime plus six pooled ratios use summed counts before division. Rate errors are absolute within each chromosome and motif band. A tied nonzero maximum selects the first class, with 0.5 included. A zero call denominator fails. A hard failure invalidates the whole submission. An independent joint model guided workload calibration with fixed contract limits before solution access.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Exceptions | Verification seconds |
|---|---:|---:|---:|---:|---:|
| oracle | 1.0 | 78 | 0 | 0 | 11.862225 |
| nop | 0.0 | 0 | 78 | 0 | 1.262858 |

The 600 s timeout is 50.58 times the oracle verifier interval from the trial timestamps. Oracle worker peak was 75896 KiB. Job evidence is under synth/b-verify-jobs/bme-130-nature-human-de-novo-mutation-rate-oracle and the corresponding -nop directory.

## Controls

| Submission | Passed | Failed | Reward |
|---|---:|---:|---:|
| nop | 0 | 78 | 0.0 |
| standalone-bypass | 0 | 78 | 0.0 |
| static | 13 | 65 | 0.0 |
| strong | 54 | 24 | 0.0 |
| joint | 78 | 0 | 1.0 |

The untouched starter failed the extension check. The compilable standalone marker estimator replaced panel.py and failed integrity. The static control uses per-row marker states and the minimum primary assignment residual. The strong control smooths the full marker sibling states with shared flips and exact transition marginals. It integrates the resulting child marginals into a multilocus analysis with per-row shared orientation and offset, dropout, both assays, descendants and all event classes. It omits repeat feedback into the marker HMM and factorizes sibling inheritance for repeat inference. It passed all four event-related axes but missed inheritance and crossover in 11 regimes and pooled. The separate joint solver couples both sides and all siblings throughout smoothing.

To reproduce from the repository root run `bash authoring/bme-130-nature-human-de-novo-mutation-rate/b-controls/replay.sh` and remove the manual verification image afterward. The private negative.sh harness also tested deliberate exceptions, NaNs, bad masks and wrong shapes. All four produced valid 0/78 results and zero reward.

## Quantitative comparison

Margins use 100 × (ceiling − oracle) / ceiling. Display rounding does not affect scoring.

| Scope | Loss | Oracle | Strong | Ceiling | Margin |
|---|---|---:|---:|---:|---:|
| linked | Inheritance | 0.0014257384 | 0.0186136065 | 0.0064 | 77.72% |
| linked | Crossover | 0.0026776500 | 0.0199787698 | 0.00625 | 57.16% |
| linked | Event | 0.0899707779 | 0.0903660760 | 0.134 | 32.86% |
| linked | False discovery | 0.1253644315 | 0.1205882353 | 0.272 | 53.91% |
| linked | Miss | 0.3814432990 | 0.3835051546 | 0.735 | 48.10% |
| linked | Rate | 0.0037183416 | 0.0037205166 | 0.00685 | 45.72% |
| phase | Inheritance | 0.0012654823 | 0.0234228303 | 0.0064 | 80.23% |
| phase | Crossover | 0.0023318891 | 0.0213170626 | 0.00625 | 62.69% |
| phase | Event | 0.0703352084 | 0.0726790994 | 0.134 | 47.51% |
| phase | False discovery | 0.1020408163 | 0.1073529412 | 0.272 | 62.48% |
| phase | Miss | 0.2578313253 | 0.2686746988 | 0.735 | 64.92% |
| phase | Rate | 0.0054371981 | 0.0057009829 | 0.00685 | 20.62% |
| desert | Inheritance | 0.0023738722 | 0.0462428415 | 0.0064 | 62.91% |
| desert | Crossover | 0.0042571435 | 0.0271727821 | 0.00625 | 31.89% |
| desert | Event | 0.0856761935 | 0.0891283994 | 0.134 | 36.06% |
| desert | False discovery | 0.1126760563 | 0.1189189189 | 0.272 | 58.57% |
| desert | Miss | 0.3350923483 | 0.3548812665 | 0.735 | 54.41% |
| desert | Rate | 0.0039314555 | 0.0039653509 | 0.00685 | 42.61% |
| hotspots | Inheritance | 0.0006719303 | 0.0116355649 | 0.0064 | 89.50% |
| hotspots | Crossover | 0.0011749181 | 0.0154562358 | 0.00625 | 81.20% |
| hotspots | Event | 0.0714006674 | 0.0718722889 | 0.134 | 46.72% |
| hotspots | False discovery | 0.0849220104 | 0.0868055556 | 0.272 | 68.78% |
| hotspots | Miss | 0.2893674293 | 0.2920592194 | 0.735 | 60.63% |
| hotspots | Rate | 0.0039113334 | 0.0039399385 | 0.00685 | 42.90% |
| slippage | Inheritance | 0.0015557285 | 0.0191707096 | 0.0064 | 75.69% |
| slippage | Crossover | 0.0028173754 | 0.0212836591 | 0.00625 | 54.92% |
| slippage | Event | 0.0874775007 | 0.0896206683 | 0.134 | 34.72% |
| slippage | False discovery | 0.1211631664 | 0.1306451613 | 0.272 | 55.45% |
| slippage | Miss | 0.3200000000 | 0.3262500000 | 0.735 | 56.46% |
| slippage | Rate | 0.0044830497 | 0.0045720881 | 0.00685 | 34.55% |
| dropout | Inheritance | 0.0013739200 | 0.0126184229 | 0.0064 | 78.53% |
| dropout | Crossover | 0.0026855243 | 0.0161988622 | 0.00625 | 57.03% |
| dropout | Event | 0.0780030249 | 0.0782901915 | 0.134 | 41.79% |
| dropout | False discovery | 0.1229656420 | 0.1213768116 | 0.272 | 54.79% |
| dropout | Miss | 0.3254520167 | 0.3254520167 | 0.735 | 55.72% |
| dropout | Rate | 0.0043129888 | 0.0042197020 | 0.00685 | 37.04% |
| stutter | Inheritance | 0.0010272995 | 0.0122486979 | 0.0064 | 83.95% |
| stutter | Crossover | 0.0019915823 | 0.0146965548 | 0.00625 | 68.13% |
| stutter | Event | 0.0916494119 | 0.0926741673 | 0.134 | 31.60% |
| stutter | False discovery | 0.1240000000 | 0.1250000000 | 0.272 | 54.41% |
| stutter | Miss | 0.3715925395 | 0.3773314204 | 0.735 | 49.44% |
| stutter | Rate | 0.0052720904 | 0.0051756196 | 0.00685 | 23.04% |
| single | Inheritance | 0.0010288366 | 0.0109491343 | 0.0064 | 83.92% |
| single | Crossover | 0.0019946634 | 0.0132640190 | 0.00625 | 68.09% |
| single | Event | 0.1119573532 | 0.1131806472 | 0.134 | 16.45% |
| single | False discovery | 0.2009345794 | 0.2079439252 | 0.272 | 26.13% |
| single | Miss | 0.4910714286 | 0.4955357143 | 0.735 | 33.19% |
| single | Rate | 0.0043650786 | 0.0043529692 | 0.00685 | 36.28% |
| collision | Inheritance | 0.0019644143 | 0.0043718912 | 0.0064 | 69.31% |
| collision | Crossover | 0.0029767566 | 0.0056992481 | 0.00625 | 52.37% |
| collision | Event | 0.0679124969 | 0.0687487030 | 0.134 | 49.32% |
| collision | False discovery | 0.1111111111 | 0.1130952381 | 0.272 | 59.15% |
| collision | Miss | 0.3149847095 | 0.3165137615 | 0.735 | 57.14% |
| collision | Rate | 0.0040222844 | 0.0042119422 | 0.00685 | 41.28% |
| orientation | Inheritance | 0.0007787021 | 0.0105513139 | 0.0064 | 87.83% |
| orientation | Crossover | 0.0012657313 | 0.0133453220 | 0.00625 | 79.75% |
| orientation | Event | 0.0780051625 | 0.0784556956 | 0.134 | 41.79% |
| orientation | False discovery | 0.1147859922 | 0.1169590643 | 0.272 | 57.80% |
| orientation | Miss | 0.3377001456 | 0.3406113537 | 0.735 | 54.05% |
| orientation | Rate | 0.0047041037 | 0.0047683300 | 0.00685 | 31.33% |
| depth | Inheritance | 0.0007052865 | 0.0135451259 | 0.0064 | 88.98% |
| depth | Crossover | 0.0014146265 | 0.0156073659 | 0.00625 | 77.37% |
| depth | Event | 0.0642751222 | 0.0650833448 | 0.134 | 52.03% |
| depth | False discovery | 0.0679156909 | 0.0682352941 | 0.272 | 75.03% |
| depth | Miss | 0.2955752212 | 0.2991150442 | 0.735 | 59.79% |
| depth | Rate | 0.0046601531 | 0.0046555568 | 0.00685 | 31.97% |
| asymmetric | Inheritance | 0.0019170395 | 0.0156206295 | 0.0064 | 70.05% |
| asymmetric | Crossover | 0.0036849529 | 0.0196178257 | 0.00625 | 41.04% |
| asymmetric | Event | 0.0707371444 | 0.0718567546 | 0.134 | 47.21% |
| asymmetric | False discovery | 0.1189358372 | 0.1250000000 | 0.272 | 56.27% |
| asymmetric | Miss | 0.2782051282 | 0.2820512821 | 0.735 | 62.15% |
| asymmetric | Rate | 0.0031634016 | 0.0030717216 | 0.00685 | 53.82% |
| pooled | Inheritance | 0.0013383807 | 0.0165274766 | 0.00225 | 40.52% |
| pooled | Crossover | 0.0024329312 | 0.0168880966 | 0.00311 | 21.77% |
| pooled | Event | 0.0806028055 | 0.0818468013 | 0.102 | 20.98% |
| pooled | False discovery | 0.1159169550 | 0.1192921473 | 0.19 | 38.99% |
| pooled | Miss | 0.3300357569 | 0.3356376639 | 0.528 | 37.49% |
| pooled | Rate | 0.0043428065 | 0.0043751255 | 0.00546 | 20.46% |
