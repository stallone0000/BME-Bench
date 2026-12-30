# Role A Hardening Report — Round 1 (`bme-136-ieeeacmtcbb-gpupairhmm-high-speed`)

## Round 0 Post-Mortem & Root-Cause Hardening

Round 0 was solved (`1.0`, 245/245 checks, 450 s) by `gpt-6.2-sol medium` on attempt 1. Post-mortem inspection of the winning trajectory (`a-controls/r0_winner/`) identified three structural weaknesses in Round 0:

1. **Single-tile unscaled arithmetic (`m ≤ 128`)**: Plain binary64 without exponent scaling never underflowed on `m ≤ 128`, and single-tile sweeps required no inter-tile seam synchronization.
2. **Stateless, isolated single-panel cuts**: Every panel was solved offline in isolation with no irreversible cross-epoch state, no cache capacity constraint, and no regime shifts, allowing a stateless multi-start trie local search to solve every panel independently.
3. **Slack canyons on `S` (34%) and `W` (64%)**: Loose ceilings on skew and warp idle work left large unbinding margins.

Round 1 eliminates all three weaknesses through two coupled, upstream-grounded real-BME-systems escalations while preserving full `gpuPairHMM` authenticity (`convert_DNA`, `LambdaArray`, `construct_PSSM_warp_coalesced(tileNr)`, `AlignmentThreadLayout`, `PairHMMKernelConfig`, warp shuffles, and `group_reduce_broadcast` on GB10):

1. **Multi-Tile Extended-Exponent Second-Order CUDA Engine (`pairhmm_kernels.cuh`)**:
   - Extends read lengths to `1 ≤ m ≤ 256` across `1–2` wavefront tiles (`128 = 32 × 4` bases/tile) with an explicit inter-tile device seam buffer (`Border* seam`), running `tileNr = 0 → 1` forward and `tileNr = 1 → 0` backward.
   - Upgrades `Weight` to extended-exponent second-order moments `{p, o, e, e2, exp}` tracking path weight, gap openings (`M→I`, `M→D`), gap extensions (`I→I`, `D→D`), and squared gap extensions across both tile seams and `combine` (`e2_cross = e2L·pR + 2·eL·eR + pL·e2R`), outputting `{log10p, mean_open, mean_ext, var_ext}` without underflow even when `Z < 10^-410` (`extreme_underflow` regime).
2. **Causal Multi-Epoch Active-Region Streaming & Bounded Persistent GPU Cache (`main.cu`, `utility_kernels.cuh`, `tuningconfigs.hpp`)**:
   - Each of the 12 hidden regimes runs 2 independent 7-epoch causal streams (`168` total epochs) against a fixed read pileup and a physically allocated unified persistent GPU boundary cache (`|Cache| ≤ K_cap = 36`, compacted on device by `copy_cache_boundaries`).
   - Strict causality: `main.cu` reads epoch `e`, invokes `StreamPlanner::plan_epoch(h)`, launches GPU miss kernels and `join`, updates the GPU cache, and writes binary epoch outputs before reading epoch `e+1`.
   - Real streaming dynamics across three rotated lifecycle templates per regime combine: inter-epoch allele multiplicity drift (which causes cache-oblivious planners like `r0_winner` to jump across conserved junction tracts and thrash the cache), transient degree-1 assembly chimeras and degree-2 minor bursts during brief family dormancy (which defeat LRU and naive `deg ≥ 2` admission-gated LRU), abrupt mid-stream family turnover after high-hit history (which defeats non-aging LFU), and 4-allele subclonal expansion into spare cache slots.
   - Enforces **6 competing tight Pareto axes** (`L`, `R`, `M`, `S`, `W`, `C`) under dual-lock pooled and per-regime ceilings, calibrated to **19.2%–21.6% pooled headroom** across all six axes and **15.4%–26.0% worst-regime headroom** across dev and two fresh unseen validation seeds (`91827361`, `55192047`).

## Offline ARM64 GPU Docker Verification

All 16 verification runs executed in fresh offline Docker containers (`bmebench-a-bme-136-ieeeacmtcbb-gpupairhmm-high-speed:r1`, `--rm --gpus all --network none --cpus 2 --memory 3g --memory-swap 3g`) on NVIDIA GB10 (`SM 12.1`). Repeated runs (`dev1 == dev2`, `fresh1 == fresh2`) match bit-for-bit across all 150 checks and tolerance fractions. Public `make smoke` passed separately for both starter and oracle.

| Run | Pass / Total | Numerical | Failed Regimes | Reward | Elapsed (s) | Engine (s) | Cgroup Peak (MiB) | Host VmHWM (KiB) | GPU (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev1` (seed `419283`) | 150 / 150 | 72 / 72 | 0 / 12 | **1.0** | 71.22 | 11.50 | 721.6 | 110,276 | 217 |
| `dev2` (seed `419283`) | 150 / 150 | 72 / 72 | 0 / 12 | **1.0** | 64.49 | 7.64 | 721.9 | 111,140 | 213 |
| `fresh1` (seed `91827361`) | 150 / 150 | 72 / 72 | 0 / 12 | **1.0** | 70.06 | 11.34 | 722.3 | 110,572 | 198 |
| `fresh2` (seed `91827361`) | 150 / 150 | 72 / 72 | 0 / 12 | **1.0** | 61.74 | 5.47 | 721.4 | 110,596 | 198 |
| `fresh3` (seed `55192047`) | 150 / 150 | 72 / 72 | 0 / 12 | **1.0** | 72.51 | 7.95 | 721.9 | 110,316 | 209 |
| `r0_winner` (exact R0 planner + LRU + R1 kernels) | 92 / 150 | 72 / 72 | 12 / 12 | **0.0** | 85.93 | 17.79 | 914.8 | 110,016 | 217 |
| `r0_winner_unscaled` (R0 unscaled double + R1 plan) | 144 / 150 | 66 / 72 | 1 / 12 | **0.0** | 67.07 | 4.48 | 721.4 | 110,196 | 192 |
| `r0_winner_gated_lru` (exact R0 planner + deg≥2 LRU) | 132 / 150 | 72 / 72 | 12 / 12 | **0.0** | 83.62 | 21.69 | 778.5 | 110,032 | 211 |
| `strong_competent_baseline` (cache-aware CD + gated LRU) | 92 / 150 | 72 / 72 | 12 / 12 | **0.0** | 82.83 | 20.67 | 940.5 | 131,436 | 214 |
| `strong_gated_lfu` (cache-aware CD + non-aging LFU) | 109 / 150 | 72 / 72 | 12 / 12 | **0.0** | 78.66 | 11.58 | 1018.0 | 133,072 | 193 |
| `oracle_gated_lru` (oracle cuts + deg≥2 LRU) | 137 / 150 | 72 / 72 | 12 / 12 | **0.0** | 70.60 | 8.07 | 763.7 | 110,476 | 198 |
| `oracle_gated_lfu` (oracle cuts + non-aging LFU) | 144 / 150 | 72 / 72 | 5 / 12 | **0.0** | 78.12 | 13.73 | 808.5 | 109,816 | 208 |
| `decoupled_or_static` (midpoint cuts + LRU + R1 kernels) | 98 / 150 | 72 / 72 | 12 / 12 | **0.0** | 78.05 | 7.14 | 1791.0 | 131,268 | 240 |
| `oracle_no_cache` (oracle cuts + empty cache) | 111 / 150 | 72 / 72 | 12 / 12 | **0.0** | 82.88 | 15.52 | 1087.9 | 114,240 | 219 |
| `standalone_bypass` (separate CPU binary) | 39 / 150 | 0 / 72 | 12 / 12 | **0.0** | 79.55 | 1.95 | 2022.7 | 132,180 | 265 |
| `nop` (untouched starter) | 39 / 150 | 0 / 72 | 12 / 12 | **0.0** | 82.25 | 6.72 | 2022.6 | 132,664 | 265 |

Slowest oracle verification (`72.51 s`) leaves **8.27×** timeout coverage under the 600 s verifier cap; slowest oracle engine runtime (`11.50 s`) leaves **10.43×** headroom under the 120 s engine cap; worst sampled combined host+GPU footprint (`332,484 KiB`) leaves **9.46×** headroom under the 3 GiB budget.

## Six-Axis Dual-Lock Headroom (Oracle Across 3 Independent Seeds)

Unused margin is `100 × (1 − value / ceiling)`. Every binding pooled ratio sits in **19.17%–21.56%** and every worst-regime ratio sits in **15.42%–26.04%** across dev and both unseen validation seeds.

| Axis | Pooled Cap | Regime Cap | `dev1` Pooled (Margin) | `fresh1` Pooled (Margin) | `fresh3` Pooled (Margin) | `dev1` Worst (Margin) | `fresh1` Worst (Margin) | `fresh3` Worst (Margin) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L` | `0.1040` | `0.1070` | `0.083256` (19.95%) | `0.083104` (20.09%) | `0.083478` (19.73%) | `0.086002` (19.62%) | `0.085106` (20.46%) | `0.085872` (19.75%) |
| `R` | `0.1040` | `0.1070` | `0.083285` (19.92%) | `0.083100` (20.10%) | `0.083481` (19.73%) | `0.086075` (19.56%) | `0.084948` (20.61%) | `0.085844` (19.77%) |
| `M` | `0.2220` | `0.2260` | `0.178098` (19.78%) | `0.178098` (19.78%) | `0.178098` (19.78%) | `0.180769` (20.01%) | `0.180769` (20.01%) | `0.180769` (20.01%) |
| `S` | `0.0480` | `0.0520` | `0.038100` (20.62%) | `0.038289` (20.23%) | `0.038221` (20.37%) | `0.042235` (18.78%) | `0.042141` (18.96%) | `0.039735` (23.59%) |
| `W` | `0.0260` | `0.0302` | `0.020395` (21.56%) | `0.021015` (19.17%) | `0.020752` (20.19%) | `0.022336` (26.04%) | `0.025543` (15.42%) | `0.024805` (17.86%) |
| `C` | `0.0615` | `0.0625` | `0.049261` (19.90%) | `0.049261` (19.90%) | `0.049261` (19.90%) | `0.050000` (20.00%) | `0.050000` (20.00%) | `0.050000` (20.00%) |

Numerical precision margins (maximum fraction of tolerance consumed across all 168 epochs, including `m = 256` discordant `Z < 10^-410` and `var_ext`):
- `dev1 / dev2`: boundary `3.28175e-07`, answer `9.24611e-04` (>99.90% unused tolerance).
- `fresh1 / fresh2`: boundary `2.94517e-07`, answer `9.86114e-04` (>99.90% unused tolerance).
- `fresh3`: boundary `2.99177e-07`, answer `9.31887e-04` (>99.90% unused tolerance).

## Non-Sabotaged Control Breakdown

| Control | Num Fails | Regime Fails (L/R/M/S/W/C) | Pooled Fails | Pooled L / R / M / S / W / C |
|---|---:|---|---|---|
| `r0_winner` | 0 / 72 | 12/12/12/0/5/12 | L, R, M, W, C | 0.1221 / 0.1219 / 0.2538 / 0.0426 / 0.0284 / 0.1907 |
| `r0_winner_unscaled` | 6 / 72 | 0/0/0/0/0/0 | — | 0.0833 / 0.0833 / 0.1781 / 0.0381 / 0.0204 / 0.0493 |
| `r0_winner_gated_lru` | 0 / 72 | 1/2/2/0/0/12 | C | 0.0986 / 0.0990 / 0.2084 / 0.0426 / 0.0174 / 0.1009 |
| `strong_competent_baseline` | 0 / 72 | 12/11/12/0/6/12 | L, R, M, W, C | 0.1365 / 0.1197 / 0.2642 / 0.0297 / 0.0314 / 0.1126 |
| `strong_gated_lfu` | 0 / 72 | 12/12/12/0/1/0 | L, R, M, W | 0.1537 / 0.1328 / 0.2941 / 0.0296 / 0.0265 / 0.0455 |
| `oracle_gated_lru` | 0 / 72 | 0/0/0/0/0/12 | C | 0.0914 / 0.0915 / 0.1946 / 0.0382 / 0.0191 / 0.0871 |
| `oracle_gated_lfu` | 0 / 72 | 0/5/0/0/0/0 | R | 0.0962 / 0.1058 / 0.2123 / 0.0385 / 0.0186 / 0.0379 |
| `decoupled_or_static` | 0 / 72 | 12/12/12/0/0/12 | L, R, M, C | 0.2998 / 0.2924 / 0.5982 / 0.0018 / 0.0145 / 0.2070 |
| `oracle_no_cache` | 0 / 72 | 12/12/12/0/0/0 | L, R, M | 0.1623 / 0.1623 / 0.3335 / 0.0386 / 0.0121 / 0.0000 |
| `standalone_bypass` | 72 / 72 | 12/12/12/0/0/0 | L, R, M | 0.3458 / 0.3406 / 0.6895 / 0.0018 / 0.0124 / 0.0000 |
| `nop` | 72 / 72 | 12/12/12/0/0/0 | L, R, M | 0.3458 / 0.3406 / 0.6895 / 0.0018 / 0.0124 / 0.0000 |

## Reproduction

From the benchmark root:

```bash
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
docker build -t bmebench-a-$id:r1 tasks/$id/environment
bash authoring/$id/r1-check.sh dev1 dev2 fresh1 fresh2 fresh3 r0_winner r0_winner_unscaled r0_winner_gated_lru strong_competent_baseline strong_gated_lfu oracle_gated_lru oracle_gated_lfu decoupled_or_static oracle_no_cache standalone_bypass nop
docker rmi -f bmebench-a-$id:r1 || true
```

All raw Docker verification logs and `results.json` files are archived in `authoring/bme-136-ieeeacmtcbb-gpupairhmm-high-speed/r1-verify/`. `PUBLIC-HANDOFF.md` records all 14 public SHA-256 digests and `PROVENANCE.md` maps the pinned upstream `gpuPairHMM` implementation.
