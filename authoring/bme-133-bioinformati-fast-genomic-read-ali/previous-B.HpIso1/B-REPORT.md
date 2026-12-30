# Role B independent verification

**needs_a_repair**. The oracle overspends paired work. A classical adaptive greedy control passes the same frozen suite.

## Review and method

All 17 public hashes matched. No prohibited provenance or machine identifiers were found. The institutional license remains intact. The authorized ARM64 image inherits root. The public instruction and zero GPU allocation establish CPU execution. The scoring and tie rules are clear. The public ranges do not specify the prevalence of ambiguous indels, so the measurements below apply to these independently generated workloads.

I archived the previous tests and B records without reading their contents. I froze the new verifier in b-controls/frozen.sha256 before reading the solution or prior controls. All hashes matched after execution. After freezing I reused the prior control search engine for replay and two new selection policies.

Harbor copies tests into the main container. The verifier compares fixed units and prefixes, rebuilds the static mapper with the public driver, checks selected rows before serialization and independently reruns upstream BWT seeding, sampled suffix lookup and insert scoring. It validates framing, membership, distinctness, endpoints, every band step, gap adjacency and consumption. A forward partition over successive match coordinates accounts for complete gap runs through length 16. The scorer mixes states after multiplying mate weights and uses full opposite partitions for row marginals. A private miniature enumeration of 46 legal paths agreed within 8e-16 relative error in both states. Seven malformed paths were rejected in each state. Malformed panels are outside the contract.

Each regime starts unprivileged in an empty working directory with 1 GiB address space and 32 MiB output. The build has 150 s and executions with scoring share 360 s. The runner initializes failure results, kills process groups and cleans temporary files. There is no network dependency or custom syscall filter. Source checks and output validation cannot prove arbitrary C++ obeys the I/O prohibition. Manual controls used Docker without networking, two CPUs and 3 GiB memory. Maximum recorded manual peak was 176496640 bytes. Native Harbor uses the public 4096 MiB setting with the same candidate limit.

## Hidden families

Seed 931840 + 1987i drives 20 panels of 48 pairs per stream. Preflight counted 25021 hits with no unsupported pair. Each stream contributes 1/12 pooled weight. Each column also has its own worst bound. The 21 mandatory checks cover build, 12 regimes and eight aggregate bounds. Missing prerequisites fail dependent checks. Comparisons allow 1e-10 after averaging.

The generator varies span from 32 to 144, conversion, insert tails to 5 sd, missing calls, low qualities, near duplicates up to 12 fragments, band-edge gaps, state-dependent openings, orientation, homopolymer length and changes across panels. One mate retains an internal seed. Repeated bases on both ends yield alternative gap shifts sharing rows.

| Regime | Oracle J | M | A | U | Adaptive A |
|---|---:|---:|---:|---:|---:|
| short | 0.015903295 | 0.005814013 | 14.337500000 | 9.105208333 | 11.308333333 |
| conversion | 0.016032717 | 0.003693757 | 17.910416667 | 10.485416667 | 11.280208333 |
| insert_tail | 0.018606952 | 0.005530363 | 13.410416667 | 8.351041667 | 10.968750000 |
| dropout | 0.023767107 | 0.008043376 | 16.984375000 | 10.190625000 | 11.176041667 |
| low_phred | 0.045208668 | 0.014087310 | 16.295833333 | 10.431250000 | 11.236458333 |
| paralogs | 0.032767604 | 0.012668310 | 14.338541667 | 10.504166667 | 11.270833333 |
| long_gap | 0.038272739 | 0.014530253 | 12.681250000 | 9.200000000 | 11.155208333 |
| state_shift | 0.055708881 | 0.019518999 | 16.894791667 | 10.698958333 | 11.284375000 |
| long_reads | 0.017444404 | 0.005002037 | 13.311458333 | 8.697916667 | 11.211458333 |
| strand | 0.013646443 | 0.004945710 | 10.745833333 | 8.086458333 | 10.708333333 |
| repeat | 0.028725538 | 0.009871684 | 17.476041667 | 9.741666667 | 11.116666667 |
| mixed | 0.025274906 | 0.008095714 | 15.436458333 | 9.308333333 | 11.297916667 |

## Results

Native Harbor 0.28.0 logged zero exceptions for both jobs. Oracle verification took 22.299324 s and nop took 7.827821 s. The 600 s timeout exceeds four times oracle time. Headroom equals 100 × (1 − cost / limit).

| Run | Pass | Fail | Reward |
|---|---:|---:|---:|
| oracle | 9 | 12 | 0.0 |
| nop | 1 | 20 | 0.0 |
| standalone-bypass | 0 | 21 | 0.0 |
| naive | 5 | 16 | 0.0 |
| strong-competent-baseline | 11 | 10 | 0.0 |
| refined | 8 | 13 | 0.0 |
| adaptive | 21 | 0 | 1.0 |

| Axis | Limit | Oracle | Headroom | Strong 93% | Archived 0.0024 | Adaptive |
|---|---:|---:|---:|---:|---:|---:|
| pooled_J | 0.17 | 0.02761327121614075 | 83.757% | 0.12905857578367827 | 0.017895931119248747 | 0.09338514393695517 |
| pooled_M | 0.0445 | 0.009316793966747713 | 79.063% | 0.06371283389761527 | 0.008571857360031127 | 0.01506573329191071 |
| pooled_A | 11.5 | 14.985243055555555 | -30.306% | 9.79609375 | 16.94175347222222 | 11.167881944444446 |
| pooled_U | 12.5 | 9.566753472222222 | 23.466% | 7.669270833333333 | 10.076909722222222 | 9.140190972222223 |
| worst_J | 0.186 | 0.05570888104440213 | 70.049% | 0.1873281903815202 | 0.040671248444329275 | 0.14350191504952003 |
| worst_M | 0.0535 | 0.0195189988565894 | 63.516% | 0.0977424896496067 | 0.018893253373072447 | 0.029159383334680336 |
| worst_A | 13.2 | 17.910416666666666 | -35.685% | 10.930208333333333 | 19.863541666666666 | 11.308333333333334 |
| worst_U | 14.8 | 10.698958333333334 | 27.710% | 8.432291666666666 | 11.40625 | 10.025 |

## Counterexamples and repair

Nop returned empty lists. The standalone mapper compiled and ran on smoke but changed driver.cpp. Naive used the first hit with centered gaps. The strong implementation evaluates both states, sums the banded partition and uses best-first traceback for up to 24 paths per state. It ranks complete hypotheses until 93% mass or 18 slots. It failed seven regimes and both worst J and worst M. The previous winner, replayed as refined, failed eleven regimes.

On conversion (i=1, seed 933827), the oracle emits 17194 picks for 960 pairs against a maximum of 12672. Its feedback raises the pair price by at most 12%, leaving many near-equal gap placements above the cutoff. Ten regimes exceed 13.2. The adaptive control uses the same search as the strong baseline. It greedily adds joint mass plus 0.35 times newly covered marginal mass and charges 0.019 × exp(debt/180) per pick. Debt accumulates issued picks minus 11.2 per pair, clipped to ±540. This uses only previous work and current probabilities. It passes every regime, establishing feasibility and failing the discrimination requirement.

Role A should test a wider feedback range against both concentrated gap-shift ambiguity and diffuse missing-call intervals. Include adaptive in calibration. Require pooled A ≤ 9.775 and worst A ≤ 11.22 for 15% headroom under the current limits, while also checking both losses and row work. Verify discrimination on fresh holdouts before release.

## Replay

From the benchmark root, the following commands replace the two named jobs and replay private controls. Raw results and trial records are in b-controls.

```bash
id=bme-133-bioinformati-fast-genomic-read-ali
c=authoring/$id/b-controls
manifest=$PWD/$c/frozen.sha256
(cd tasks/$id/tests && sha256sum -c "$manifest")
bash "$c/harbor.sh"
docker build -t "bmebench-b-$id:verify" "tasks/$id/environment"
for r in standalone-bypass naive strong-competent-baseline refined adaptive; do
  bash "$c/run.sh" "$r"
done
docker rmi -f "bmebench-b-$id:verify" || true
```
