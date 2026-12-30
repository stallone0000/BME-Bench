# Role B Blind Independent Verification Report — `bme-210-nature-an-icelandic-pangenome-refe` (Round 2)

## 1. Blind Independence & Pre-Check Audit
- **Blind Protocol**: Designed, calibrated, implemented, and froze `tasks/bme-210-nature-an-icelandic-pangenome-refe/tests/` strictly from public files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) and an independent exact-Bayes calibration reference (`b-controls/r2_calib/bayes_ref/`), without reading `solution/` or Role A's private authoring files.
- **Day-1 Anonymity & Zero Provenance Leaks**:
  - Verified all 21 public files match `PUBLIC-HANDOFF.md` SHA-256 hashes byte-for-byte, contain zero symlinks, and pass regex leak screening (zero publication/author/venue/DOI/GitHub/host/username/internal-path/mirror leaks).
  - Verified `tests/` (`test.sh`, `grade_driver.py`, `verifier_helper.cpp`) contains zero provenance leaks and no `tests/Dockerfile`.
- **Environment & Authenticity**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
  - Authentic C++17 biomedical systems task extending real upstream minimizer-sketching/sequence/alignment utilities (`sketch.cpp`, `sketch_cache.cpp`, `sequence_utils.cpp`, `alignment_utils.cpp`) integrated via fixed `driver.cpp` for paired-end indel/insert-span alignment, single-cell serial capture depletion, pulse carryover HMMs, and Mendelian trio inheritance in duplicated paralogous genomic regions.
- **Contract Consistency**: `CONTRACT.md` has zero ambiguities, contradictions, or undocumented tie-breaks. All six scoring metrics are strictly proper scoring rules uniquely minimized by the exact joint posterior, which automatically satisfies all probability sum, locked-link, and physical inventory invariants to floating-point precision (`~1e-15`).

## 2. Independent Hidden Verifier Design (`tests/`)
Frozen SHA-256 manifest:
- `tests/test.sh`: `84a648c14bd2b6450d7bad1cc1149987f7f4d1f8bbb5c744506a2a84459b65ac`
- `tests/grade_driver.py`: `3a4b6c6b5d6fd416263bded555a7802018a66fd10cd98e2827e1869c33807479`
- `tests/verifier_helper.cpp`: `2f8f1a7b354403cfb035262bd0c5f8cbdfe5057b393d8cfdc3830dfbb4b92580`

### Verification Families (10 Families, 60 Mandatory Checks)
1. **`integration_and_integrity` (5 checks)**: Regular-file and `<= 1 MiB` enforcement, byte-for-byte SHA-256 verification of all 10 fixed files under `src/`, exact byte-for-byte prefix preservation through `#include "kernel.hpp"\n` on both editable `.cpp` files, verification that both editable files changed from starter, clean staging into an isolated temp directory, fresh compilation with `g++ -O3 -DNDEBUG -std=c++17` in lexical `.cpp` order (`<= 120 s`), helper compilation (`<= 60 s`), and an anti-bypass sequence-sensitivity probe.
2. **`determinism_and_isolation` (4 checks)**: Repeated execution `[F_t]` vs `[F_t]`, sandwiched execution `[F_pre, F_t, F_suf]`, and preceded execution `[F_t, F_oth]`, checking output validity/invariants and per-entry `max |diff| <= 1e-12`.
3. **`unscored_stress_and_boundary` (2 checks across 10 adversarial edge-case families)**: Exact minimum (`N=3, m=99, plen=200 = 2m+2, gap=0`), extreme (`m=150, plen=302/900, gap=0.2, Q=5, capture=0.1/10`), multi-train (`2D+1` pulses with train-2-start `collision=1.0` locked-link verification), max fragments (`N=300, count=16`, member with 0 pulses), all-identical paths with rare `0.001` frequency, missing anchors (poly-A empty windows, heavily mutated reads, deep Gaussian span tail `mean=450, sd=5` on `plen=240`), max legal dimensions (`L=4, H=4` and `L=3, H=6`), contradictory 3-allele diploid high-Q reads, and single-mate-anchored pairs. Checks probability validity and locked links (`<= 1e-6`), with no inventory check per `CONTRACT.md`.
4. **`regime_0_paralog_capture_skew` (7 checks, 6,000 families)**: `L=2, H=3`, sparse shared PSVs separating paralogous loci, strong capture efficiency skew (`log-sd=1.0`), moderate indels (`gap=0.05–0.09`), mixed carryover and zero-collision trains.
5. **`regime_1_multihap_insert_span` (7 checks, 6,000 families)**: `L=2, H=4`, phased structural length variants (`len_step_loc=9, len_step_hap=6`) with tight insert-size `sd=12–18` so exact truncated-normal span and `1/(L-S+1)` start likelihood in `extend()` are binding.
6. **`regime_2_high_indel_3locus` (7 checks, 6,000 families)**: `L=3, H=3`, 3-locus segmental duplication with high instrument indel rate (`gap=0.14–0.20`), lower base qualities, and phased length shifts.
7. **`regime_3_homology_carryover_cascade` (7 checks, 6,000 families)**: `L=3, H=3`, extreme paralog homology, high carryover junction density (`coll_high_p=0.45`), and singleton pulse-`D` exhaustion.
8. **`regime_4_four_locus_deep_depletion` (7 checks, 6,000 families)**: `L=4, H=2`, 8-pulse deep single-cell trains (`D=8`) with inter-locus gene conversion and skewed capture efficiencies.
9. **`regime_5_five_hap_joint_stress` (7 checks, 6,000 families)**: `L=2, H=5`, 5-allele multi-allelic joint stress combining indels (`gap=0.11–0.17`), phased length shifts, high carryover, and skewed allele frequencies.
10. **`pooled_sla` (7 checks)**: Pooled concatenation across all 36,000 families on all 6 metrics plus global internal elapsed-time check (`<= 580 s`).

All mapper invocations run isolated under `ulimit -v 2764800` (2700 MiB), `ulimit -f 393216` (192 MiB), and `150 s` timeout, scheduled up to 2 concurrently on 2 CPU cores. Every scored family is checked individually for format, `[0, 1]` finiteness, `<= 1e-6` sum tolerance, `<= 1e-6` locked-link tolerance, and `<= 1e-6` physical inventory (`F_j - C_j <= 1e-6`, and `|F_j - C_j| <= 1e-6` when all `D` pulses qualify).

## 3. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `60 / 60` passed, `0` failed, `0` Harbor exceptions, verifier elapsed **`44.14 s`** (Harbor total job `58 s`; `verifier.timeout_sec = 600.0 s` is **13.6x** oracle verify time, well above `>= 4x`).
- **Harbor `nop`**: `reward = 0.0`, `3 / 60` passed, `57` failed, `0` Harbor exceptions, verifier elapsed `4.36 s` (Harbor total job `18 s`).

### Harbor `oracle` Exact Scores & Headroom Across All 42 Contractual SLAs
| Scope | Location (limit / hr) | Path (limit / hr) | Exhaustion (limit / hr) | Junction (limit / hr) | Transmission (limit / hr) | Dosage (limit / hr) | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regime 0 | `0.0794` (`0.1016`, **+21.8%**) | `0.1292` (`0.1671`, **+22.7%**) | `0.2037` (`0.2867`, **+28.9%**) | `0.1107` (`0.1469`, **+24.6%**) | `0.1540` (`0.2114`, **+27.1%**) | `0.2247` (`0.2923`, **+23.1%**) | `2.43 s` |
| Regime 1 | `0.0674` (`0.0939`, **+28.2%**) | `0.1147` (`0.1593`, **+28.0%**) | `0.1985` (`0.3042`, **+34.8%**) | `0.0958` (`0.1360`, **+29.6%**) | `0.1721` (`0.2232`, **+22.9%**) | `0.2547` (`0.3433`, **+25.8%**) | `4.03 s` |
| Regime 2 | `0.0924` (`0.1218`, **+24.2%**) | `0.1607` (`0.2091`, **+23.2%**) | `0.2669` (`0.4237`, **+37.0%**) | `0.1222` (`0.1873`, **+34.8%**) | `0.1910` (`0.2502`, **+23.7%**) | `0.2940` (`0.3662`, **+19.7%**) | `11.29 s` |
| Regime 3 | `0.1127` (`0.1495`, **+24.6%**) | `0.1958` (`0.2565`, **+23.7%**) | `0.3107` (`0.5018`, **+38.1%**) | `0.1630` (`0.2333`, **+30.1%**) | `0.2055` (`0.2653`, **+22.6%**) | `0.3324` (`0.4060`, **+18.1%**) | `13.70 s` |
| Regime 4 | `0.0867` (`0.1218`, **+28.9%**) | `0.1571` (`0.2030`, **+22.6%**) | `0.2657` (`0.3937`, **+32.5%**) | `0.1061` (`0.1847`, **+42.5%**) | `0.1551` (`0.2291`, **+32.3%**) | `0.2315` (`0.2970`, **+22.1%**) | `25.01 s` |
| Regime 5 | `0.1090` (`0.1383`, **+21.2%**) | `0.1831` (`0.2449`, **+25.2%**) | `0.2659` (`0.4597`, **+42.2%**) | `0.1627` (`0.2162`, **+24.8%**) | `0.2115` (`0.2663`, **+20.6%**) | `0.3373` (`0.4422`, **+23.7%**) | `4.59 s` |
| **Pooled** | `0.0913` (`0.1235`, **+26.0%**) | `0.1573` (`0.2105`, **+25.3%**) | `0.2519` (`0.3950`, **+36.2%**) | `0.1284` (`0.1899`, **+32.4%**) | `0.1803` (`0.2423`, **+25.6%**) | `0.2774` (`0.3570`, **+22.3%**) | **44.14 s** |

- **Minimum headroom across all 42 continuous SLAs**: **+18.12%** (Regime 3 Dosage). Every single metric exceeds the `>= 15%` fair oracle headroom bar.

## 4. Discrimination Controls Matrix (8 Independent Wrong Controls on Frozen `/tests/test.sh`)
All private control sources and outputs are kept under `authoring/bme-210-nature-an-icelandic-pangenome-refe/b-controls/r2_calib/` (outside `tasks/`).

| # | Control | Strategy / Flaw | Pass / Total | SLA Fails (/42) | Invariant / Other Fails | Reward |
|---|---|---|---:|---:|---:|---:|
| 1 | `nop` (Harbor native) | Untouched starter workspace | 3 / 60 | 42 (skipped) | 15 (unchanged starter) | **0.0** |
| 2 | `standalone_bypass` | Compilable prior/uniform stub ignoring sequence windows | 16 / 60 | 42 / 42 (Pooled Path `-762%`, Junc `-869%`, Loc `-391%`) | 2 (`anti_bypass`, stress prob) | **0.0** |
| 3 | `no_mendel` | Decoupled per-member exact serial capture (exact `extend` + depletion + carryover, no Mendelian coupling) | 39 / 60 | 14 / 42 (ALL Trans `-9%..-73%` & Dos `-17%..-42%`) | 7 (iso + 6/6 regimes child inventory) | **0.0** |
| 4 | `no_depletion` | Strong baseline: exact `extend` + Mendelian + 2-state carryover HMM, draws with replacement (no depletion) | 34 / 60 | 19 / 42 (Exh `-29%`, Path `-9%`, Loc `-10%`, Dos `-7%`, Pooled Exh `-8.8%`) | 7 (iso + 6/6 regimes inventory `~18k` viol/regime) | **0.0** |
| 5 | `no_carryover` | Strong baseline: exact `extend` + Mendelian + exact depletion, ignores carryover (`collision=0`) | 12 / 60 | 41 / 42 (Pooled Junc `-641%`, Path `-242%`, Loc `-67%`, Exh `-21%`, Dos `-18%`) | 7 (iso + 6/6 regimes inventory) | **0.0** |
| 6 | `no_indel_span` | Strong baseline: exact `resolve` (depletion + carryover + Mendelian), Phred ungapped diagonal `extend` | 37 / 60 | 23 / 42 (Pooled Path `-49.8%`, Junc `-45.5%`, Exh `-15.5%`; R2 Path `-106.6%`) | 0 (passes all structural checks!) | **0.0** |
| 7 | `competent_meanfield` | Strong competent heuristic: exact `extend` + Mendelian + 2-state carryover + sequential mean-field expected-depletion | 54 / 60 | 0 / 42 | 6 / 6 hidden regimes fail physical inventory (`7,990–15,006` viol/regime, `max_inv = 1.57`) | **0.0** |
| 8 | `r1_winner` | Archived Round 1 winning strategy (`a-controls/r1_winner`) | 15 / 60 | 37 / 42 (Pooled Loc `-29%`, Path `-31%`, Exh `-18%`, Junc `-98%`, Dos `-6%`) | 8 (iso + stress links `270` viol + 6/6 regimes link/inv `~15k–19k` viol) | **0.0** |

## 5. Verdict
- **Status**: `ready_for_c`
- All 60 hidden checks pass cleanly on Harbor `oracle` (`1.0`, `44.14 s`, min headroom `+18.12%`), Harbor `nop` fails cleanly (`0.0`), and all 8 independent wrong controls (including strong ablations, a competent sequential mean-field heuristic, and the archived Round 1 winning strategy) fail `0.0`.
