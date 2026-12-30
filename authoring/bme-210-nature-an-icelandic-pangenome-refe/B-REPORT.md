# BME-Bench v1.0 Role B Independent Verification Report

- **Task ID**: `bme-210-nature-an-icelandic-pangenome-refe`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only ARM64 C++17 build per `CONTRACT.md` and `task.toml`)
- **Status**: `ready_for_c`

---

## 1. Blind Pre-Check & Real-BME-Systems Audit

Before designing or running the verifier, only agent-visible artifacts (`instruction.md`, `task.toml`, `environment/**`, and `authoring/.../PUBLIC-HANDOFF.md`) were inspected. `solution/` and Role A private calibration/report files were never read prior to freezing `tests/`.

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs. All 20 agent-visible SHA-256 digests matched `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container & Build Hygiene**: `environment/Dockerfile` uses `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and `make smoke` passes cleanly.
- **Real-BME-Systems Authenticity**: Confirmed authentic computational biology / statistical genomics C++17 task embedded directly in the upstream minimizer-sketching mapper (`src/sketch.{hpp,cpp}`, `src/sketch_cache.{hpp,cpp}`, `src/sketch_value.hpp`, `src/sequence_utils.{hpp,cpp}`, `src/alignment_utils.{hpp,cpp}`, `src/driver.cpp`, `src/kernel.hpp`). Requires joint paired-end gapped/Phred/insert-size sequence likelihood inference (`panel::extend`) coupled with joint multi-locus diploid trio Mendelian posterior inference (`panel::resolve`).
- **Contract Consistency**: `environment/CONTRACT.md` is unambiguous, mathematically self-contained, and consistent with `src/driver.cpp` and `src/kernel.hpp`.

---

## 2. Independent Verifier Architecture (`tasks/.../tests/`)

Located strictly under `tasks/bme-210-nature-an-icelandic-pangenome-refe/tests/` (zero leftover files, zero binary archives):

1. `test.sh` (`chmod +x`): Entrypoint invoked by Harbor 0.28.0 inside the `main` container. Creates `/logs/verifier`, sets 2-thread CPU caps (`CUDA_VISIBLE_DEVICES=""`), invokes `verify.py`, cleans temporary files via `trap cleanup EXIT`, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`).
2. `verify.py`: End-to-end orchestrator implementing 16 verification families (18 mandatory cases):
   - **`source_integrity_and_anti_bypass`** (2 cases: `source_integrity`, `clean_room_build`): Verifies regular-file status (no symlinks), `<= 1 MiB` size limit, exact SHA-256 of all 10 fixed upstream files, exact byte-for-byte prefix through `#include "kernel.hpp"\n` on both editable files (`sequence_utils.cpp`, `alignment_utils.cpp`), non-trivial modification of both editable files, isolated clean-room staging of only the 12 original files, and fresh compilation with `g++ -O3 -DNDEBUG -std=c++17` on the 5 `.cpp` files in lexical order (120s timeout).
   - **`contract_determinism_and_isolation`** (2 cases: `determinism_repeat`, `family_isolation`): Confirms deterministic output across repeated invocations (`max_diff <= 1e-12`) and zero cross-family state leakage by comparing a family run standalone vs. embedded inside a 3-family batch (`max_diff <= 1e-12`).
   - **`boundary_and_stability_suite`** (1 case: `boundary_stability`): 8 extreme legal boundary families (`L=2,H=2,N=3,m=50,plen=200,gap=0.0,mean=140,sd=5,Q=5/41`; `L=4,H=4,N=300,m=150,plen=900,gap=0.20,mean=450,sd=80`; `L=3,H=6` 100%-identical paralog symmetry; minimal span `plen=2m+2`; universal `Q=5` anchor-dropout stress; upper-tail and lower-tail span truncation; tandem-repeat negative-diagonal and edge-truncated windows), run under `RLIMIT_AS=2700 MiB` and `RLIMIT_FSIZE=96 MiB`.
   - **`regime_00` .. `regime_11`** (12 independent process invocations × 450 families each = 5,400 families, 484,536 fragments, 88,026 minor-path observations): Each invocation runs in its own isolated subprocess (`RLIMIT_AS=2700 MiB`, `RLIMIT_FSIZE=96 MiB`, 150s per-invocation timeout, 2 concurrent workers on 2 CPU cores) and checks every single probability invariant (`std::strtod` subnormal-safe finite `[0,1]`, sum within `1e-6` per origin row and per locus copy block) plus all 5 `CONTRACT.md` accuracy limits:
     - `00` (`standard`): `paralog_gene_conversion` (`L=2, H=4`, gene conversion + conserved core)
     - `01` (`standard`): `phased_indel_tight_insert` (`L=2, H=5`, phased 10–20 bp structural indels + tight `sd=7..11`)
     - `02` (`extreme`): `deep_3locus_6hap_paralogy` (`L=3, H=6`, 18-path 3-locus paralogy + 3 rare alleles + noisy Q)
     - `03` (`standard`): `high_instrument_indel` (`L=3, H=4`, `gap=0.17..0.20`)
     - `04` (`standard`): `high_diversity_2x6_minor` (`L=2, H=6`, multi-minor allele sharing)
     - `05` (`extreme`): `four_locus_complex_4x4` (`L=4, H=4`, $256^4$ joint space segmental duplication + noisy Q)
     - `06` (`standard`): `low_quality_decay_dropouts` (`L=3, H=4`, 3'-end Q decay `Q=5..34` + anchor dropouts)
     - `07` (`extreme`): `low_skewed_trio_rescue` (`L=2, H=5`, low/skewed member coverage requiring Mendelian rescue)
     - `08` (`standard`): `gc_repeat_diagonal_shift` (`L=2, H=4`, 68% GC + tandem repeat motifs shifting minimizers)
     - `09` (`standard`): `long_paths_wide_insert` (`L=3, H=5`, paths 520–675 bp, `m=80..94`, `sd=45..66`)
     - `10` (`extreme`): `compound_adversarial` (`L=3, H=5`, `gap=0.17..0.20` + Q decay + phased indels + repeats)
     - `11` (`standard`): `four_locus_mosaic_4x3` (`L=4, H=3`, 4-locus mosaic duplication with rare allele `< 0.13`)
   - **`pooled_sla`** (1 case: `pooled_sla`): Concatenated pooled averages across all 5,400 families against `CONTRACT.md` pooled limits (`Location <= 0.326`, `Path <= 0.605`, `Minor <= 0.735`, `Transmission <= 0.148`, `Dosage <= 0.246`) and overall budget (`<= 580s`).
3. `gen_suite.cpp` & `grade_regime.cpp`: Zero-dependency deterministic C++17 generator (fixed `mt19937_64` seed `0x5EED20260701`, generates all 5,400 families + boundary/isolation suites in `~1.5s`) and strict subnormal-safe probability validator/scorer.

---

## 3. Discrimination Control Matrix (Frozen Verifier)

All control implementations live privately in `authoring/bme-210-nature-an-icelandic-pangenome-refe/b-controls/` (outside `tasks/`). Every wrong control was evaluated against the exact frozen `/tests/test.sh` inside clean ephemeral containers (`--cpus=2`):

| Candidate / Control | Description | Reward | Cases Passed | Pooled Loc (`<=0.326`) | Pooled Path (`<=0.605`) | Pooled Minor (`<=0.735`) | Pooled Trans (`<=0.148`) | Pooled Dos (`<=0.246`) | Failed Families / Reason |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Blind Reference** (`blind_ref`) | Independent Bayes-optimal gapped Phred+insert `extend` + Rao-Blackwellized PT-Gibbs `resolve` | **1.0** | **18/18** | 0.2080 (+36.2%) | 0.4629 (+23.5%) | 0.6119 (+16.8%) | 0.1244 (+16.0%) | 0.1908 (+22.4%) | None (all 18/18 pass, 111.4s) |
| **Control 1: `nop`** | Untouched starter workspace | **0.0** | **0/17** | — | — | — | — | — | Fails `source_integrity_and_anti_bypass` (editable files unchanged) |
| **Control 2a: `standalone_bypass`** | Alters fixed `driver.cpp` to bypass upstream anchoring | **0.0** | **0/17** | — | — | — | — | — | Fails `source_integrity_and_anti_bypass` (fixed SHA-256 mismatch) |
| **Control 2b: `window_bypass`** | Preserves fixed files, ignores `Candidate` windows (uniform scores + prior copies) | **0.0** | **5/18** | 0.6295 (-93.1%) | 2.5299 (-318.2%) | 2.5701 (-249.7%) | 0.7195 (-386.2%) | 1.4356 (-483.6%) | Fails 12/12 regimes + `pooled_sla` (all 5 axes) |
| **Control 3: `decoupled_static`** | Phred single-diagonal ungapped + prior-weighted counts (no trio/cross-locus inference) | **0.0** | **5/18** | 0.3038 (+6.8%) | 1.0700 (-76.9%) | 1.4108 (-91.9%) | 0.4526 (-205.8%) | 0.6619 (-169.1%) | Fails 12/12 regimes + `pooled_sla` (4 axes) |
| **Control 4: `strong_em_decoupled`** *(strong-competent baseline)* | **Full exact gapped Phred + insert-size Stage 1** + 20-iter soft-EM & exact decoupled single-locus diploid trio Stage 2 | **0.0** | **5/18** | 0.2375 (+27.2%) | 0.7455 (-23.2%) | 1.0809 (-47.1%) | 0.2839 (-91.8%) | 0.4471 (-81.8%) | Fails 12/12 regimes + `pooled_sla` (4 competing axes) |
| **Control 5: `strong_ungapped`** *(strong-competent baseline)* | Strong ungapped Phred window scan + exact insert-size Stage 1 + **full joint multi-locus Gibbs Stage 2** | **0.0** | **15/18** | 0.2492 (+23.6%) | 0.6035 (+0.2%) | 0.7724 (-5.1%) | 0.1393 (+5.9%) | 0.2227 (+9.5%) | Fails 3 distinct families (`regime_03`, `regime_11`, `pooled_sla`) |
| **Control 6: `strong_map_trio`** *(strong-competent baseline)* | **Full exact gapped Phred + insert-size Stage 1** + coordinate-ascent MAP joint multi-locus trio Stage 2 | **0.0** | **5/18** | 0.2613 (+19.9%) | 1.2331 (-103.8%) | 1.8646 (-153.7%) | 0.2667 (-80.2%) | 0.4049 (-64.6%) | Fails 12/12 regimes + `pooled_sla` (4 competing axes) |

All **7 independent wrong controls** (including 3 genuinely strong, bug-free classical baselines targeting Stage 1, Stage 2 coupling, and Stage 2 posterior marginalization independently) scored **`0.0`**, while the independent blind reference scored **`1.0` (`18/18`)** with `16.0%–23.5%` headroom on the binding continuous axes.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker`:

| Run | Reward | Exceptions | Cases Passed | Verifier Runtime | Harbor Job Runtime | Timeout Ratio (`600s / verify_sec`) |
|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **1.0** | 0 | **18/18** | **10.85 s** | 24 s | **55.3×** (`>= 4×` required) |
| **`nop`** | **0.0** | 0 | **0/17** | **0.001 s** | 13 s | — |

### Oracle Pooled & Per-Regime Headroom Summary

| Scope | Tier | Location | Path | Minor Path | Transmission | Dosage | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **Pooled (5,400 fam)** | pooled | **0.1979** (+39.3%) | **0.4026** (+33.5%) | **0.4869** (+33.8%) | **0.1069** (+27.8%) | **0.1639** (+33.4%) | PASS |
| `regime_00` | std | 0.1732 (+46.7%) | 0.3584 (+42.7%) | 0.4781 (+35.6%) | 0.1021 (+39.2%) | 0.1399 (+54.3%) | PASS |
| `regime_01` | std | 0.1378 (+57.6%) | 0.2598 (+58.5%) | 0.3246 (+56.2%) | 0.0784 (+53.4%) | 0.1227 (+59.9%) | PASS |
| `regime_02` | ext | 0.2305 (+44.5%) | 0.5009 (+38.3%) | 0.5697 (+43.6%) | 0.1018 (+58.5%) | 0.1738 (+56.6%) | PASS |
| `regime_03` | std | 0.2132 (+34.4%) | 0.4227 (+32.5%) | 0.5717 (+23.0%) | 0.1077 (+35.9%) | 0.1757 (+42.6%) | PASS |
| `regime_04` | std | 0.1443 (+55.6%) | 0.2854 (+54.4%) | 0.3187 (+57.0%) | 0.0815 (+51.5%) | 0.1298 (+57.6%) | PASS |
| `regime_05` | ext | 0.2582 (+37.8%) | 0.5386 (+33.7%) | 0.6714 (+33.5%) | 0.1443 (+41.1%) | 0.2217 (+44.6%) | PASS |
| `regime_06` | std | 0.1879 (+42.2%) | 0.3729 (+40.4%) | 0.4890 (+34.1%) | 0.1072 (+36.2%) | 0.1569 (+48.7%) | PASS |
| `regime_07` | ext | 0.1828 (+55.9%) | 0.4130 (+49.1%) | 0.5194 (+48.6%) | 0.1196 (+51.2%) | 0.1957 (+51.1%) | PASS |
| `regime_08` | std | 0.1568 (+51.8%) | 0.3070 (+51.0%) | 0.3576 (+51.8%) | 0.0818 (+51.3%) | 0.1284 (+58.0%) | PASS |
| `regime_09` | std | 0.1917 (+41.0%) | 0.3881 (+38.0%) | 0.4487 (+39.5%) | 0.0960 (+42.8%) | 0.1481 (+51.6%) | PASS |
| `regime_10` | ext | 0.2223 (+46.4%) | 0.4632 (+43.0%) | 0.5579 (+44.8%) | 0.1070 (+56.3%) | 0.1740 (+56.5%) | PASS |
| `regime_11` | std | 0.2063 (+36.5%) | 0.3783 (+39.6%) | 0.5364 (+27.7%) | 0.1158 (+31.1%) | 0.1508 (+50.7%) | PASS |

All temporary Docker images (`bmebench-b-bme-210-nature-an-icelandic-pangenome-refe:verify`) and orphaned containers have been removed. Ready for Role C.
