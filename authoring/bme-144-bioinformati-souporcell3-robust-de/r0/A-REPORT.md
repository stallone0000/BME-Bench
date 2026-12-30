# Role A verification record (Repair Pass)

## Scope and integration

This is a CPU-only, two-capture genotype demultiplexing benchmark starting at paired allele count matrices (`16–32` diploid donors, sparse expression, unequal donor loads, familial relatedness, locus-dependent allelic bias, ambient RNA, sequencing error, and readout bursting/asymmetric doublets). The public contract (`environment/CONTRACT.md`), starter files (`environment/`), `instruction.md`, `task.toml`, and Role B's frozen blind verifier (`tests/`) remain untouched and bit-for-bit identical to `PUBLIC-HANDOFF.md`.

Only `solution/cluster.py` was repaired to resolve both Role B defects cleanly and generally.

## Root-Cause Repair Summary (`solution/cluster.py`)

1. **`ORACLE_UNIVERSAL_DOUBLET_SINK_BLINDNESS` fixed**:
   - Replaced raw cosine-only `merge(x, groups, k)` (which merged related donors prematurely while keeping 100+ low-norm doublet micro-clusters alive) with **diploid-Bayes-factor-guarded agglomerative merging** directly from `10*k` Ward micro-clusters (`diploid_ev(i U j) - diploid_ev(i) - diploid_ev(j) > 0`), coalescing same-donor fragments while refusing to merge distinct relatives or absorb doublet micro-clusters.
   - Added explicit **universal doublet-sink detection** via excess diploid heterozygosity (`het_excess = post[1].mean() - (2*freq*(1-freq)).mean() > 0.13`, plus weak doublet-contaminated clusters with `ucount < min_ucnt` and `het_excess > 0.06`), paired with **unique singlet-vs-pair support** (`sgap = best_ll - max(second_ll, best_other_pair_ll)`). Universal doublet sinks and duplicate slots are never protected by split proposals and are always prioritized for replacement.
2. **`ORACLE_MULTI_FAMILY_SPLIT_LIMIT_AND_DUPLICATE_SPLITS` fixed**:
   - Replaced hardcoded `range(3)` split steps with a convergent repair loop (`max(12, k)` iterations, stopping immediately on convergence) with explicit duplicate-donor detection (`|dosage[u] - dosage[v]|.mean() < 0.08` or positive diploid merge Bayes factor).
   - Replaced single-eigenvector sign splits with multi-quantile PCA-seeded 2-component EM splits (`q in {0.75, 0.25, 0.50}`) validated by **unique singlet-vs-pair support on both halves** (`min_u >= 10`, `min_s >= 120`, `|dosage_L - dosage_R|.mean() >= 0.08`), eliminating duplicate/doublet-driven splits while cleanly separating multi-member nuclear families without discarding missing-relative singlets.
   - Added coherent-clique orphan recovery for scattered missing relatives, **exact Bayes singlet reliability weights** over all top-6 candidate pairs, convergent reliability-weighted diploid polish (`up to 6` iterations, early stop at `max |Δc| < 1e-4`), and **protective locking** of the `floor(K/2)` smallest/most-vulnerable donors during `engine.rs` high-temperature annealing.

## Executed Docker Verifications (Frozen Role B Suite & Unseen Stress Suites)

All runs executed inside Docker (`bmebench-a-bme-144-bioinformati-souporcell3-robust-de:dev`, `--rm --network none --memory=3g --memory-swap=3g --cpus=2`, CPU-only single-threaded `OMP_NUM_THREADS=1`). `smoke.py` passed (`Interface OK`). `FROZEN_1` and `FROZEN_2` produced bit-for-bit identical numeric metrics across all 12 experiments (`FROZEN_2X_DETERMINISM=EXACT_MATCH`). Two independent unseen-seed stress suites (`UNSEEN+10000` and `UNSEEN+20000`, 24 brand-new realizations across all 6 families, plus an additional `+30000` run prior to final polish convergence) all passed `22/22` (`reward = 1.0`).

| Run | Reward | Checks (P/T) | Seconds | Peak RSS / Cgroup |
|---|---:|---:|---:|---:|
| `FROZEN_1` (Role B `tests/`) | `1.0` | `22/22` | `58` | `645.6 MiB` (`514.4 MB` cgroup) |
| `FROZEN_2` (Role B `tests/`) | `1.0` | `22/22` | `59` | `514.4 MB` cgroup |
| `UNSEEN+10000` (12 fresh seeds) | `1.0` | `22/22` | `53` | `649.0 MiB` (`517.8 MB` cgroup) |
| `UNSEEN+20000` (12 fresh seeds) | `1.0` | `22/22` | `66` | `650.1 MiB` (`517.8 MB` cgroup) |
| `nop` | `0.0` | `5/22` | — | — |
| `standalone_bypass` | `0.0` | `5/22` | — | — |
| `decoupled_or_static` | `0.0` | `5/22` | — | — |
| `strong_competent_baseline` | `0.0` | `15/22` | — | — |

Runtime headroom is `9.3×–11.3×` below the 600s verifier timeout; peak memory is `4.7×` below the 3 GiB ceiling.

## Headroom Table (Frozen Role B Suite & Unseen Stress Suites)

Every single experiment across `FROZEN` (12/12), `UNSEEN+10000` (12/12), and `UNSEEN+20000` (12/12) achieved **`min_donor_recall = 1.0000`** and **`ARI = 1.0000`**, matching the clean-discovery exact-Bayes theoretical bound on all five readout axes.

| Axis | Limit | Frozen (`tests/`) | Margin | Unseen+10000 | Margin | Unseen+20000 | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled Dosage RMS | `<= 0.139` | `0.102954` | `+25.9%` | `0.101674` | `+26.9%` | `0.103665` | `+25.4%` |
| Worst Dosage RMS | `<= 0.147` | `0.120100` | `+18.3%` | `0.117300` | `+20.2%` | `0.123300` | `+16.1%` |
| Pooled Singlet NLL | `<= 0.161` | `0.120053` | `+25.4%` | `0.119149` | `+26.0%` | `0.122320` | `+24.0%` |
| Worst Singlet NLL | `<= 0.282` | `0.157100` | `+44.3%` | `0.165700` | `+41.2%` | `0.171500` | `+39.2%` |
| Pooled Doublet NLL | `<= 2.500` | `1.740757` | `+30.4%` | `1.687195` | `+32.5%` | `1.735841` | `+30.6%` |
| Worst Doublet NLL | `<= 3.550` | `2.080000` | `+41.4%` | `2.000100` | `+43.7%` | `2.168100` | `+38.9%` |
| Pooled Pair Error | `<= 0.550` | `0.407016` | `+26.0%` | `0.387829` | `+29.5%` | `0.408020` | `+25.8%` |
| Worst Pair Error | `<= 0.745` | `0.474900` | `+36.3%` | `0.468300` | `+37.1%` | `0.478800` | `+35.7%` |
| Pooled False Doublet RMS | `<= 0.217` | `0.179299` | `+17.4%` | `0.177171` | `+18.4%` | `0.180713` | `+16.7%` |
| Worst False Doublet RMS | `<= 0.303` | `0.208500` | `+31.2%` | `0.216100` | `+28.7%` | `0.218600` | `+27.9%` |
| Minimum Donor Recall | `>= 0.800` | `1.000000` | `+25.0%` | `1.000000` | `+25.0%` | `1.000000` | `+25.0%` |
| Minimum ARI | `>= 0.835` | `1.000000` | `+19.8%` | `1.000000` | `+19.8%` | `1.000000` | `+19.8%` |

### Frozen Role B Per-Experiment Results (`12/12 PASS`)

| Experiment | Min Recall | ARI | Dosage RMS | Singlet NLL | Doublet NLL | Pair Error | False Dub RMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F1_imbal_20` | `1.0000` | `1.0000` | `0.1045` | `0.0982` | `1.6142` | `0.3733` | `0.1621` |
| `F1_imbal_28` | `1.0000` | `1.0000` | `0.1092` | `0.1066` | `1.8350` | `0.4291` | `0.1682` |
| `F2_rel_zero_rate` | `1.0000` | `1.0000` | `0.0925` | `0.1066` | `1.6668` | `0.3850` | `0.1691` |
| `F2_rel_sibs` | `1.0000` | `1.0000` | `0.0968` | `0.1220` | `1.7862` | `0.4247` | `0.1812` |
| `F3_dub_asym_18` | `1.0000` | `1.0000` | `0.0862` | `0.1424` | `1.7160` | `0.4026` | `0.1997` |
| `F3_dub_asym_24` | `1.0000` | `1.0000` | `0.1075` | `0.1571` | `1.7810` | `0.4157` | `0.2085` |
| `F4_ct_sparse_16` | `1.0000` | `1.0000` | `0.0843` | `0.0807` | `1.2717` | `0.3058` | `0.1466` |
| `F4_ct_sparse_24` | `1.0000` | `1.0000` | `0.1054` | `0.1008` | `1.5922` | `0.3735` | `0.1694` |
| `F5_amb_burst_18` | `1.0000` | `1.0000` | `0.1035` | `0.1276` | `1.8622` | `0.4183` | `0.1867` |
| `F5_amb_burst_22` | `1.0000` | `1.0000` | `0.1071` | `0.1560` | `2.0800` | `0.4749` | `0.2026` |
| `F6_large_30` | `1.0000` | `1.0000` | `0.1201` | `0.1026` | `1.7127` | `0.4169` | `0.1638` |
| `F6_large_32` | `1.0000` | `1.0000` | `0.1184` | `0.1401` | `1.9711` | `0.4643` | `0.1938` |

## Wrong Controls (Frozen Role B Suite)

All 4 Role A controls failed `0.0` against the frozen verifier (in addition to Role B's 5/5 failed controls):

| Control | Reward | Failed Exps | Dosage RMS | Singlet NLL | Doublet NLL | Pair Error | False Dub RMS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nop` | `0.0` | `12/12` | `0.385397` | `5.607976` | `5.607976` | `0.994910` | `0.914543` |
| `standalone_bypass` | `0.0` | `12/12` | `0.385397` | `5.607976` | `5.607976` | `0.994910` | `0.914543` |
| `decoupled_or_static` | `0.0` | `12/12` | `0.182112` | `2.518092` | `9.016550` | `0.660425` | `0.230116` |
| `strong_competent_baseline` | `0.0` | `4/12` (`7/22` fail) | `0.136770` | `1.660954` | `2.910085` | `0.498168` | `0.280088` |

## Anonymity & Docker Hygiene

- `audit.py` verified zero provenance/anonymity leaks across the entire `tasks/bme-144-bioinformati-souporcell3-robust-de/` tree and confirmed all 10 `PUBLIC-HANDOFF.md` SHA-256 digests remain unchanged.
- Temporary dev Docker image `bmebench-a-bme-144-bioinformati-souporcell3-robust-de:dev` removed via `docker rmi -f`.
