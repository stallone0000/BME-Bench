# Role A discrimination repair

Role B's five-penalty frequency planner had passed 125/125. The former six quartets produced zero idle work under the reference. Both copies of the winning planner now fail on work and storage in every regime. All 60 numerical panels pass with either implementation of its kernels.

## Execution and workload

The fixed driver interns the submitted cuts, orders real jobs, converts the five-letter sequences on device, and dispatches four warps per block. The upstream layout, shared emission table, lane shuffles and reduction sit on the path to the binary results. The editable state propagates probability and weighted extension counts. The right sweep excludes initial vertical movement at the seam. The join combines internal endpoints, fresh starts and crossings. A separate CPU column sweep checks every valid state and total, and unsplit evaluation checks every complete pair. Fixed-source hashes and rebuilding exclude a separate executable. Native code checks do not establish security against arbitrary hostile submissions.

Twelve regimes each contain five panels. They cover minimal inputs, lane boundaries, ambiguous bases, high-confidence mismatches, indel bursts, asymmetric penalties, repeats, duplicates, long reads, GC bias, quality drift and maximum batch counts. Apart from one minimal panel, four families have 6, 7, 7 and 8 flank alleles. A cycle plus sampled recombinations gives variable reuse. Opposing changes in flank lengths, mutations, multiple cuts through conserved sequence and unequal integer length multiplicities couple sharing to skew and block occupancy. Actual reads include insertions and deletions. These synthetic panels measure computation, without clinical claims.

The reference builds directional tries and scores connected sets of feasible cuts, with bundle and individual improvements. It now tests simultaneous translation using mean distinct job lengths, then local translations, scoring actual sorted block waste with increased weight. No seed, planted sequence, regime ID or target split enters the oracle. Public changes clarify indexing and adjust the ceilings. The path measure and numerical tolerances remain unchanged. The contract specifies one-based path coordinates, zero-based arrays and warp time, excluded padding, seam ownership, start and endpoint rules, stable equal-length ordering and free plan ties. There is no external clock or inter-panel history.

## Offline ARM64 Docker runs

Each run uses a fresh GPU container with two CPUs and a 3 GiB cgroup. The 600 s verifier cap includes compilation and audit. Dev uses 285613 + 101k + j. The independent draw uses 64178291 + 101k + j with unchanged generator and limits. Repeated runs match every recorded case including floating-point errors. The public smoke passed separately.

|Run|Checks passed|Failed|Failed regimes|Reward|Seconds|Peak cgroup bytes|
|---|---:|---:|---:|---:|---:|---:|
|dev1|125|0|0|1.0|27.044|568852480|
|dev2|125|0|0|1.0|39.759|568582144|
|fresh1|125|0|0|1.0|38.136|568832000|
|fresh2|125|0|0|1.0|23.763|568856576|
|nop|26|99|12|0.0|36.862|549216256|
|standalone_bypass|26|99|12|0.0|21.736|549343232|
|decoupled_or_static|86|39|12|0.0|31.639|549400576|
|strong_competent_baseline|75|50|12|0.0|40.297|555184128|
|same_plan|75|50|12|0.0|48.663|555155456|
|multistart|113|12|11|0.0|53.315|558018560|
|independent_baseline|86|39|12|0.0|40.169|555450368|

Slowest oracle leaves 15.09× timeout coverage. The largest sampled engine device footprint was 176 MiB via nvidia-smi. Sampling is not a continuous peak counter. The fixed driver allocates at most 2,560 boundary records of 6,160 bytes each plus under 1 MiB of reads, fragments, indices, answers and edges. GB10 uses unified memory.

The standalone CPU program ran its own likelihood calculation on smoke. The verifier rebuilt the untouched starter, so it received the same checks as nop. Static uses correct device code and midpoint cuts. The strong control uses byte-identical competent.inc, state.inc, join.inc and install.py from b-controls/recheck. The same_plan control swaps in oracle kernels. Multistart tries grid, random and frequency seeds with star and pair moves. Independent_baseline is the earlier three-penalty planner.

|Control|L|R|B|S|W|Regime failures by axis L/R/B/S/W|
|---|---:|---:|---:|---:|---:|---|
|nop|0.490086472|0.491778594|0.976738624|0.001091828|0.001700878|12/12/12/0/0|
|standalone_bypass|0.490086472|0.491778594|0.976738624|0.001091828|0.001700878|12/12/12/0/0|
|decoupled_or_static|0.490086472|0.491778594|0.976738624|0.001091828|0.001700878|12/12/12/0/0|
|strong_competent_baseline|0.152312428|0.145361353|0.306319952|0.035976877|0.007589352|12/12/12/1/9|
|same_plan|0.152312428|0.145361353|0.306319952|0.035976877|0.007589352|12/12/12/1/9|
|multistart|0.087495969|0.087535844|0.175026307|0.032922968|0.009321360|0/0/0/0/11|
|independent_baseline|0.163921085|0.158587383|0.326536144|0.029746792|0.006250909|12/12/12/0/0|

## Headroom

Unused percent is 100 × (1 − value / ceiling). Each entry gives the measured ratio and unused percent. Pooled ceilings are 0.108, 0.108, 0.216, 0.0390 and 0.00680. Regime ceilings are 0.109, 0.109, 0.218, 0.0398 and 0.00695.

|Suite|Scope|L|R|B|S|W|
|---|---|---:|---:|---:|---:|---:|
|dev1|minimal|0.0875285 (19.70%)|0.0875855 (19.65%)|0.1753221 (19.58%)|0.0315945 (20.62%)|0.0054846 (21.08%)|
|dev1|lane_edges|0.0873592 (19.85%)|0.0875463 (19.68%)|0.1750000 (19.72%)|0.0307033 (22.86%)|0.0055012 (20.85%)|
|dev1|wildcard|0.0875652 (19.66%)|0.0875652 (19.66%)|0.1750000 (19.72%)|0.0320984 (19.35%)|0.0054987 (20.88%)|
|dev1|low_signal|0.0874814 (19.74%)|0.0874814 (19.74%)|0.1750000 (19.72%)|0.0314831 (20.90%)|0.0055202 (20.57%)|
|dev1|indel_bursts|0.0874498 (19.77%)|0.0874498 (19.77%)|0.1750000 (19.72%)|0.0324024 (18.59%)|0.0054945 (20.94%)|
|dev1|asymmetric|0.0875226 (19.70%)|0.0875226 (19.70%)|0.1750000 (19.72%)|0.0316252 (20.54%)|0.0054860 (21.06%)|
|dev1|periodic|0.0875283 (19.70%)|0.0875283 (19.70%)|0.1750000 (19.72%)|0.0316079 (20.58%)|0.0055241 (20.52%)|
|dev1|duplicates|0.0875481 (19.68%)|0.0875481 (19.68%)|0.1750000 (19.72%)|0.0315711 (20.68%)|0.0054805 (21.14%)|
|dev1|long_reads|0.0874395 (19.78%)|0.0877482 (19.50%)|0.1750000 (19.72%)|0.0312105 (21.58%)|0.0055078 (20.75%)|
|dev1|gc_shift|0.0875746 (19.66%)|0.0875746 (19.66%)|0.1750000 (19.72%)|0.0315131 (20.82%)|0.0054935 (20.96%)|
|dev1|drift|0.0873481 (19.86%)|0.0875739 (19.66%)|0.1750000 (19.72%)|0.0308888 (22.39%)|0.0055320 (20.40%)|
|dev1|max_panel|0.0875413 (19.69%)|0.0873850 (19.83%)|0.1750000 (19.72%)|0.0314518 (20.98%)|0.0054896 (21.01%)|
|dev1|pooled|0.0874828 (19.00%)|0.0875490 (18.94%)|0.1750263 (18.97%)|0.0314731 (19.30%)|0.0055021 (19.09%)|
|fresh1|minimal|0.0875175 (19.71%)|0.0875175 (19.71%)|0.1753221 (19.58%)|0.0317371 (20.26%)|0.0054846 (21.08%)|
|fresh1|lane_edges|0.0875545 (19.67%)|0.0875545 (19.67%)|0.1750000 (19.72%)|0.0312475 (21.49%)|0.0055012 (20.85%)|
|fresh1|wildcard|0.0875325 (19.69%)|0.0875325 (19.69%)|0.1750000 (19.72%)|0.0319178 (19.80%)|0.0054987 (20.88%)|
|fresh1|low_signal|0.0874853 (19.74%)|0.0874853 (19.74%)|0.1750000 (19.72%)|0.0311314 (21.78%)|0.0055202 (20.57%)|
|fresh1|indel_bursts|0.0873977 (19.82%)|0.0873977 (19.82%)|0.1750000 (19.72%)|0.0314021 (21.10%)|0.0054945 (20.94%)|
|fresh1|asymmetric|0.0875657 (19.66%)|0.0875657 (19.66%)|0.1750000 (19.72%)|0.0320165 (19.56%)|0.0054860 (21.06%)|
|fresh1|periodic|0.0874401 (19.78%)|0.0874742 (19.75%)|0.1750000 (19.72%)|0.0321336 (19.26%)|0.0055241 (20.52%)|
|fresh1|duplicates|0.0875939 (19.64%)|0.0875939 (19.64%)|0.1750000 (19.72%)|0.0310930 (21.88%)|0.0054805 (21.14%)|
|fresh1|long_reads|0.0875089 (19.72%)|0.0875089 (19.72%)|0.1750000 (19.72%)|0.0317641 (20.19%)|0.0055078 (20.75%)|
|fresh1|gc_shift|0.0874437 (19.78%)|0.0874437 (19.78%)|0.1750000 (19.72%)|0.0318428 (19.99%)|0.0054935 (20.96%)|
|fresh1|drift|0.0875663 (19.66%)|0.0875663 (19.66%)|0.1750000 (19.72%)|0.0320643 (19.44%)|0.0055320 (20.40%)|
|fresh1|max_panel|0.0875198 (19.71%)|0.0875198 (19.71%)|0.1750000 (19.72%)|0.0316230 (20.55%)|0.0054896 (21.01%)|
|fresh1|pooled|0.0875048 (18.98%)|0.0875061 (18.98%)|0.1750263 (18.97%)|0.0316661 (18.80%)|0.0055021 (19.09%)|

Numerical tolerances are correctness gates. Maximum consumed fractions follow. All plans were legal, all records complete and all numerical checks passed in both oracle suites.

|Suite|Left|Right|log10p|Mean|
|---|---:|---:|---:|---:|
|dev1|1.58018608e-07|1.51620766e-07|2.84217094e-07|1.84741111e-05|
|fresh1|1.57324497e-07|1.55244017e-07|2.84217094e-07|1.84741111e-05|

## Reproduction

From the benchmark root run

```bash
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
docker build -t bmebench-a-$id:dev tasks/$id/environment
bash authoring/$id/check.sh dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline same_plan multistart independent_baseline
docker rmi -f bmebench-a-$id:dev
```

The private round2 directory contains per-run JSON, timing logs, device samples and solution/test digests. PUBLIC-HANDOFF.md covers the 14 public files. PROVENANCE.md maps the pinned implementation to paper sections.

