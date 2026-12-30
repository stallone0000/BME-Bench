# Independent verification of paired alignment export

**needs_a_repair**. Two classical policies earned 1.0 on all 21 mandatory checks. The strong baseline stopped at 93% joint mass or 18 hypotheses. A separate greedy selector imposed nine pairs and eight rows per input. Neither needed cross-pair feedback. The public ranges leave indel prevalence and ambiguity unspecified. The result depends on the workload distribution.

## Public review and independence

All 17 handoff hashes matched. I found no prohibited provenance or host metadata. The institutional MIT notice remains intact. The authorized ARM64 base inherits root. The public task explicitly uses the CPU and zero GPUs. The driver exercises upstream batched BWT seeding, suffix recovery, strand handling and insert priors. The scoring rules specify ties, normalization and equality of rows. I preserved the prior verifier and controls in previous-B.HpIso1 without reading them, froze the independent tests in b-controls/frozen.sha256, then inspected the solution and replay material.

## Native Harbor 0.28.0

| Agent | Trial | Reward | Pass / total | Exceptions | Verifier seconds |
|---|---|---:|---:|---:|---:|
| oracle | bme-133-bioinformati-fast-genomi__shrPEyF | 1.0 | 21/21 | 0 | 31.379590 |
| nop | bme-133-bioinformati-fast-genomi__8AWBCX7 | 0.0 | 1/21 | 0 | 11.051032 |

The 600 s timeout is 19.12 times oracle verification. Each continuous margin uses 100 × (1 − value / ceiling). The minimum exceeds 15%. Wide margins and low average work indicate insufficient pressure on this suite. Full precision is in the trial and control results.json files.

## Frozen suite

| Axis | Ceiling | Oracle | Margin | Strong | Greedy | Archived adaptive |
|---|---:|---:|---:|---:|---:|---:|
| pooled_J | 0.24 | 0.069656758810 | 70.976% | 0.082091620356 | 0.085949378760 | 0.066630503642 |
| pooled_M | 0.131 | 0.034968925121 | 73.306% | 0.051024216014 | 0.043243368060 | 0.032787482237 |
| pooled_A | 9.5 | 4.475868055556 | 52.886% | 3.651996527778 | 7.891232638889 | 7.467274305556 |
| pooled_U | 8.3 | 4.837760416667 | 41.714% | 4.443142361111 | 7.905381944444 | 7.102951388889 |
| worst_J | 0.299 | 0.122887573160 | 58.900% | 0.140250921509 | 0.147467361236 | 0.121998379222 |
| worst_M | 0.157 | 0.062067881301 | 60.466% | 0.087942070771 | 0.074100042616 | 0.060341277025 |
| worst_A | 10.85 | 5.128125000000 | 52.736% | 5.587500000000 | 8.420833333333 | 9.043750000000 |
| worst_U | 8.95 | 5.545833333333 | 38.035% | 6.084375000000 | 7.948958333333 | 8.881250000000 |

| Control | Pass | Fail | Reward | Failed aggregate bounds |
|---|---:|---:|---:|---|
| nop | 1 | 20 | 0.0 | unavailable |
| standalone-bypass | 0 | 21 | 0.0 | unavailable |
| naive | 17 | 4 | 0.0 | pooled_J, pooled_M, worst_J, worst_M |
| strong-competent-baseline | 21 | 0 | 1.0 | none |
| greedy | 21 | 0 | 1.0 | none |
| adaptive | 21 | 0 | 1.0 | none |
| budgeted | 21 | 0 | 1.0 | none |
| conservative | 21 | 0 | 1.0 | none |

The 21 checks comprise one build, 12 valid complete streams and eight numeric bounds. Invalid prerequisites fail dependent checks. The bypass compiled and ran separately but changed driver.cpp. The starter returned zero picks. The naive control uses a central gap and the first eligible locus. The classical controls use the previous independent B search with full state partitions, up to 24 best-first paths per state above a relative cutoff, deduplication and joint rescoring. Greedy adds half of the two newly covered marginals to joint gain. Adaptive replays the archived winning policy unchanged. Budgeted and conservative change its work target from 11.2 to 9.35 and 8.25. These variants share code and are sensitivity checks.

| Family | Oracle J | M | A | U | Strong J | M | A | U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 0.046219873 | 0.022723748 | 4.571875000 | 4.678125000 | 0.064951482 | 0.039720287 | 3.175000000 | 3.923958333 |
| converted | 0.061513909 | 0.031163386 | 4.460416667 | 4.753125000 | 0.074124297 | 0.045451842 | 3.347916667 | 4.105208333 |
| low_conversion | 0.059747580 | 0.029161095 | 4.239583333 | 4.665625000 | 0.072088303 | 0.045090814 | 2.909375000 | 3.750000000 |
| siblings | 0.071725390 | 0.036698028 | 3.823958333 | 4.953125000 | 0.076116804 | 0.050880669 | 4.142708333 | 5.427083333 |
| dropout | 0.122887573 | 0.062067881 | 5.111458333 | 5.545833333 | 0.140250922 | 0.087942071 | 4.226041667 | 5.087500000 |
| long_gap | 0.066090543 | 0.033224546 | 4.495833333 | 4.859375000 | 0.077106896 | 0.047811472 | 3.418750000 | 4.155208333 |
| insert_tail | 0.063021801 | 0.030566453 | 4.467708333 | 4.736458333 | 0.074473147 | 0.049011349 | 3.375000000 | 4.141666667 |
| strand | 0.054483172 | 0.027253244 | 4.231250000 | 4.726041667 | 0.069256426 | 0.042174038 | 3.023958333 | 3.840625000 |
| repeats | 0.074622486 | 0.037247528 | 5.128125000 | 5.008333333 | 0.089957656 | 0.052688180 | 4.236458333 | 4.828125000 |
| noisy | 0.060008175 | 0.030162668 | 4.433333333 | 4.825000000 | 0.073990190 | 0.045732512 | 3.269791667 | 4.035416667 |
| state_switch | 0.085546477 | 0.044162599 | 4.877083333 | 4.998958333 | 0.094387873 | 0.056953413 | 5.587500000 | 6.084375000 |
| long | 0.070014126 | 0.035195925 | 3.869791667 | 4.303125000 | 0.078395451 | 0.048833945 | 3.111458333 | 3.938541667 |

Each regime uses seed 804175 + 1537i, 20 panels of 48 pairs and 1/12 pooled weight. The maxima are independent by column. The panels vary conversion, strand, related fragments, repeat length, dropout, insert tails, quality and library mix. They exercise span 32–144, both signs of band-edge gaps, N calls, extreme opening probabilities and equal windows. Every pair had a hit in a separate upstream preflight. Malformed panels fall outside the contract.

The main-container verifier builds from checked sources and fixed prefixes, checks selected row strings before serialization and independently reconstructs hits. The scorer sums over successive matched positions separated by zero or one maximal gap run of up to 16 bases. It validates each step, endpoints, duplication, consumption and eligibility. It combines state-specific mate products before normalization and uses full partner partitions for marginals. A private exhaustive 46-path check agreed within 4e-16 relative error in both states and rejected seven malformed paths per state.

Each static candidate runs under an unprivileged UID inside a fresh verification directory with an empty filesystem apart from the executable, 1 GiB address space and 32 MiB output. The build has 150 s and execution with scoring shares 360 s. No custom syscall filter is installed. Fixed-source and output checks cannot prove arbitrary C++ obeys the no-I/O rule. Manual Docker runs used two CPUs, 3 GiB and no network. Peak measured manual memory was 232394752 bytes.

## Additional replay on the previous calibration suite

This separate diagnostic uses the preserved previous verifier with the current ceilings. Its regime checks also apply worst bounds. Joint reduces the marginal bonus from 0.35 to 0.035 at a target of 8.25. It uses a single adaptive pair price and no row price.

| Axis | Ceiling | Oracle | Margin | Conservative | Joint |
|---|---:|---:|---:|---:|---:|
| pooled_J | 0.24 | 0.187053056406 | 22.061% | 0.164001983985 | 0.151354152296 |
| pooled_M | 0.131 | 0.101954476630 | 22.172% | 0.026127605595 | 0.082489435599 |
| pooled_A | 9.5 | 7.508767361111 | 20.960% | 8.381163194444 | 8.325781250000 |
| pooled_U | 8.3 | 6.499913194444 | 21.688% | 8.434982638889 | 6.958159722222 |
| worst_J | 0.299 | 0.227996662932 | 23.747% | 0.228800918906 | 0.205605614346 |
| worst_M | 0.157 | 0.121439276559 | 22.650% | 0.051299933119 | 0.123691867993 |
| worst_A | 10.85 | 8.291666666667 | 23.579% | 8.437500000000 | 8.403125000000 |
| worst_U | 8.95 | 7.027083333333 | 21.485% | 9.330208333333 | 7.588541666667 |

| Control | Pass | Fail | Reward | Failed aggregate bounds |
|---|---:|---:|---:|---|
| previous-oracle | 21 | 0 | 1.0 | none |
| previous-conservative | 15 | 6 | 0.0 | pooled_U, worst_U |
| previous-joint | 21 | 0 | 1.0 | none |

## Repair and reproduction
 
On the archived suite, the joint control passes every check. Its largest cost relative to the oracle is pooled A at about 1.109 times the oracle. Keeping 15% oracle headroom requires each ceiling to be at least 1/0.85 or 1.17647 times the corresponding oracle cost. No choice of those eight ceilings alone can reject this control while retaining the required reserve on that suite. Change the workload, improve the oracle operating point or revise the public objective before recalibration.

The new generator gives only 6 of each 48 pairs deliberate gaps on both ends. The archived calibration concentrates gaps on short repeats much more often. Specify a reproducible range of burdens for paired ambiguous gaps and repeated windows in the public workload description. Validate both the concentrated and diffuse regimes against the simple controls before changing bounds. On the new suite the strong control spends less work than the oracle on average, so tightening work alone cannot separate them. Check held-out seeds, each worst column and the required 15% oracle reserve together.

From the benchmark root run the following commands. The Harbor script replaces the two named job directories.

```bash
id=bme-133-bioinformati-fast-genomic-read-ali
c=authoring/$id/b-controls
sha256sum -c "$c/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for k in nop standalone-bypass naive strong-competent-baseline greedy adaptive budgeted conservative
do
  bash "$c/run.sh" "$k"
done
for k in oracle conservative joint
do
  bash "$c/replay.sh" "$k"
done
docker rmi -f bmebench-b-$id:verify || true
bash "$c/harbor.sh"
```

