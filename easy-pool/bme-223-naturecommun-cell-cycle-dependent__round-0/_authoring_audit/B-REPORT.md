# Role B Blind Independent Grader & Verification Report

**Task ID:** `bme-223-naturecommun-cell-cycle-dependent`  
**Theme / Stack:** `T05_CSB` / `compbio-gpu`  
**Status:** `ready_for_c`

---

## 1. Blind Pre-Check & Authenticity Audit

1. **Strict Blind Independence:** All hidden verification code (`tests/test.sh`, `tests/verify_engine.cpp`, `tests/clean_main.cpp`, `tests/clean_path.hpp`), our independent exact Bayesian reference solver (`b-controls/ref_exact.cpp`), and all 7 adversarial wrong controls were designed, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`) prior to executing `harbor run -a oracle`.
2. **SHA-256 & Day-1 Anonymity Audit:**
   - All 10 files in `PUBLIC-HANDOFF.md` matched their SHA-256 hashes identically.
   - Zero provenance leaks (no paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, `/data/shared` paths, or mirror URLs) across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`.
   - `environment/Dockerfile` uses the authorized base image `bmebench-base-compbio-gpu:arm64`, keeps default root user, and pins thread environment variables to 2 CPUs.
3. **Real-BME-Systems Authenticity Check:**
   - Embedded directly on the real C++ derivative-genome interval-adjacency graph engine (`environment/path.hpp`: `breakpoint`, `adjacency`, `path`, `update_path_by_adj`, `set_path_type`, `Genome::get_derivative_genome`).
   - Models cell-cycle-dependent chromosomal instability (G1 derivative chromosomes, S-phase sister fusion of broken ends, dicentric bridge rupture site/direction, linear acentric inseparable segregation, G1 circle independent segregation, and paired daughter haplotype-phased & total copy-number dosage assays with chromosome-level phase flips).
   - `CONTRACT.md` was audited end-to-end and found mathematically unambiguous, self-consistent, and free of hidden traps or undocumented tie-breaks.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-223-naturecommun-cell-cycle-dependent/tests/`)

- **Harbor 0.28.0 Main-Container Architecture:** No separate `tests/Dockerfile`; Harbor mounts `tests/` at `/tests/` inside the main container after agent exit and executes `/tests/test.sh`.
- **Integrity, Isolation & Resource Guards (`tests/test.sh` + `tests/verify_engine.cpp`):**
  - Verifies `/workspace/genome.cpp`, `/workspace/main.cpp`, and `/workspace/path.hpp` are regular non-symlink files `<= 1 MiB` and that `main.cpp` and `path.hpp` are byte-identical (`cmp -s`) to clean copies (`clean_main.cpp`, `clean_path.hpp`).
  - Copies only those 3 files to a fresh temp build directory and compiles strictly with `g++ -O3 -std=c++17 main.cpp genome.cpp -o evaluate`.
  - Runs the candidate binary fresh per panel (12 separate invocations of 480 calls = **5,760 independent observed divisions**) inside an isolated empty working directory with `ulimit -v 2097152` (2 GiB address space), `ulimit -f 131072` (64 MiB), and per-panel timeout (45s), with `trap cleanup EXIT`.
  - Strictly validates every output line (exact row count `P+C`, exact row width, finite values in `[0, 1]`, `|sum - 1| <= 1e-7`, zero trailing tokens, exit code 0).
  - Re-runs Panel 2 (`p02_inverted_foldback_bridges`) a second time to assert strict byte-for-byte determinism (`F14_determinism_gate`).
  - Writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff all 14 hidden gates pass, else `0.0`), handling build/tamper/runtime/timeout failures cleanly without crashing.

### 14 Hidden Gates Across 12 Distinct Adversarial Clinical/Physical Regimes

| Gate / Family | Panel | Calls | Adversarial Physical / Algorithmic Focus |
|---|---|---:|---|
| `F1_core_reciprocal_instability` | `p01_baseline_multi_chr` | 480 | Multi-chr (`C=3..4`) coupled bridges, linear acentrics (0/1-tel), and G1 circles |
| `F2_inverted_foldback_orientation` | `p02_inverted_foldback_bridges` | 480 | Heavy decreasing (`hi->lo`) centromeric & distal intervals; scrambled `g.sites` input order |
| `F3_phase_bimodality_coupling` | `p03_phase_ambiguity_bimodal` | 480 | High `flip` (`0.42..0.50`), noisy `total` (`st=1.4..2.6`) + sharp `contrast` (`sc=0.3..0.5`) bimodalities |
| `F4_cross_chromosome_translocation` | `p04_translocation_phase_transfer` | 480 | `C=4..5` translocation relay chains transferring phase from low-flip anchor chr to high-flip relay chrs |
| `F5_interhomolog_window_cancellation` | `p05_interhomolog_coupling` | 480 | Inter-homolog (`hap 0 <-> hap 1`) paths + sharp-total / noisy-contrast anti-correlated `u+v` windows |
| `F6_overlapping_partial_and_gaps` | `p06_overlapping_partial_windows` | 480 | Dense nested/shifted overlapping windows, partial-interval overlaps, coverage gaps, skewed site weights |
| `F7_ecdna_circle_segregation` | `p07_ecdna_circle_stress` | 480 | 1-interval self-circles `(2i, 2i+1)` and multi-segment inter-homolog/inter-chr G1 circles (`1/4, 1/2, 1/4`) |
| `F8_fine_rupture_calibration` | `p08_fine_rupture_localization` | 480 | 3–4 closely spaced bridge sites with skewed weights `[0.1, 2.0]` testing calibrated posterior spread |
| `F9_extreme_heteroscedasticity` | `p09_heteroscedastic_extreme_noise` | 480 | `st, sc` spanning full `[0.05, 10.0]` range (100:1 ratios) testing log-sum-exp numerical stability |
| `F10_large_scale_250mb_scalability` | `p10_large_scale_genome` | 480 | `C=7..10`, up to `250,000,000` bp, `N~70..140`, `W~80..180`, global space `>2^50` with tractable component treewidth |
| `F11_boundary_and_single_chr` | `p11_boundary_single_chr_minimal` | 480 | `C=1..2`, boundary sites (`after=lo, hi-1, cent_end, cent_start-1`), 1-bp & full-chr windows, `flip in {0.1, 0.5}` |
| `F12_combined_chromothripsis_stress` | `p12_chromothripsis_combined_adversarial` | 480 | Simultaneous synthesis of inverted translocated bridges, inter-homolog paths, bimodal noise, and skewed sites |
| `F13_pooled_sla_gate` | All 12 pooled | 5,760 | Exact inclusive pooled SLA ceilings on all 5 metrics |
| `F14_determinism_gate` | `p02` repeated run | 480 | Byte-identical stdout across independent executions |

---

## 3. Discrimination Control Matrix (7 Wrong Controls + Independent Exact Reference)

All private control implementations reside under `authoring/bme-223-naturecommun-cell-cycle-dependent/b-controls/` (never inside `tasks/`). Every control was executed end-to-end through the frozen `/tests/test.sh` verifier on all 5,760 hidden calls.

| Candidate | Description | Reward | Gates Passed | Pooled Bridge (`<=0.279`) | Pooled LinAcent (`<=0.0355`) | Pooled G1Circle (`<=0.0765`) | Pooled Phase (`<=0.032`) | Pooled Dosage (`<=0.0343`) | Max-Panel Fails |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Harbor `oracle`** | Role A oracle via native Harbor 0.28.0 | **1.0** | **14/14** | **0.22648** | **0.02584** | **0.06137** | **0.01790** | **0.02652** | None |
| **`ref_exact`** | Role B blind independent Junction Tree | **1.0** | **14/14** | **0.22648** | **0.02584** | **0.06137** | **0.01790** | **0.02652** | None |
| Control 1: `ctrl_nop` | Untouched starter `genome.cpp` (empty `{}`) | **0.0** | 0/14 | ERR (EOF) | ERR (EOF) | ERR (EOF) | ERR (EOF) | ERR (EOF) | All 12 + pooled + det |
| Control 2: `ctrl_bypass` | Standalone bypass ignoring `g.paths` walk (prior-only) | **0.0** | 1/14 | 0.75305 | 0.50000 | 0.62665 | 0.44125 | 0.48729 | All 12 panels + pooled |
| Control 3: `ctrl_decoupled` | Uses `g.paths` but ignores phase flips & multi-path overlap | **0.0** | 1/14 | 0.65730 | 0.38854 | 0.50591 | 0.44125 | 0.36870 | All 12 panels + pooled |
| Control 4: `ctrl_strong_mfvi` | **Strong baseline:** full physical model, multi-start damped MFVI w/ exact quadratic ELBO | **0.0** | 6/14 | **0.28042** | **0.07602** | **0.10853** | **0.08961** | **0.07445** | 7 panels (`p02,p03,p04,p05,p09,p10,p12`) + pooled (all 5 axes!) |
| Control 5: `ctrl_strong_indep_chr` | **Strong baseline:** exact per-chr Junction Tree ignoring cross-chr translocations | **0.0** | 9/14 | 0.24506 | **0.04672** | 0.07095 | **0.05612** | **0.04389** | 4 panels (`p03,p04,p09,p12`) + pooled (3 axes!) |
| Control 6: `ctrl_strong_map` | **Strong baseline:** exact joint Junction Tree emitting hard MAP argmax | **0.0** | 5/14 | **0.33445** | 0.03373 | **0.08262** | 0.02473 | **0.03553** | 8 panels (`p01,p02,p04,p05,p06,p07,p10,p12`) + pooled (3 axes!) |
| Control 7: `ctrl_strong_lbp` | **Strong baseline:** Damped Sum-Product Loopy BP on exact factor graph | **0.0** | 12/14 | 0.23405 | **0.03646** | 0.06723 | 0.03004 | **0.03671** | `p04` (`la=0.0679, ph=0.0603, ds=0.0707`) + pooled (`la, ds`) |

Additionally verified submission tamper guard: modifying `/workspace/main.cpp` fails immediately with `modified_main_cpp`, `reward.txt = 0.0`, and clean `results.json`.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`) & Headroom Table

- **Harbor `oracle` job:** `synth/b-verify-jobs/bme-223-naturecommun-cell-cycle-dependent-oracle`
  - Reward: **`1.0`**, Exceptions: **`0`**
  - Verifier wall time: **`9.33 s`** (candidate execution across 5,760 calls: **`1.09 s`**; `verifier.timeout_sec = 600.0` is **`64.3×`** oracle verify time, well above `>= 4×`).
  - Independent blind exact solver (`ref_exact.cpp`) matches Role A's oracle to **8 significant digits** on all 5 pooled and all 5 max-panel metrics.
- **Harbor `nop` job:** `synth/b-verify-jobs/bme-223-naturecommun-cell-cycle-dependent-nop`
  - Reward: **`0.0`**, Exceptions: **`0`**, Verifier wall time: **`6.70 s`**.

| Metric | Pooled Oracle | Pooled Ceiling | Pooled Headroom | Max-Panel Oracle | Max-Panel Ceiling | Max-Panel Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Bridge site & direction | `0.226477` | `0.2790` | **18.8%** | `0.278079` (`p06`) | `0.3460` | **19.6%** |
| Linear acentric | `0.025842` | `0.0355` | **27.2%** | `0.032899` (`p09`) | `0.0508` | **35.2%** |
| G1 circle | `0.061372` | `0.0765` | **19.8%** | `0.088151` (`p10`) | `0.1120` | **21.3%** |
| Phase | `0.017900` | `0.0320` | **44.1%** | `0.038096` (`p05`) | `0.0535` | **28.8%** |
| Homolog dosage | `0.026524` | `0.0343` | **22.7%** | `0.036616` (`p04`) | `0.0490` | **25.3%** |

All 10 continuous ceilings pass with **>= 18.8% fair oracle headroom** (binding continuous axes sit in the **18.8%–22.7%** sweet spot), while all 7 wrong controls—including multi-start MFVI, per-chromosome exact JT, hard MAP, and Damped Loopy Belief Propagation—score **`0.0`**. Task is ready for Role C.
