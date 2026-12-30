# BME-Bench v1.0 — Role B Independent Verification Report (Round 1)

- **Task ID**: `bme-210-nature-an-icelandic-pangenome-refe`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only ARM64 C++17 build per `CONTRACT.md` and `task.toml`)
- **Round**: `1` (Recalibrated after Role C Round 1 audit)
- **Status**: `ready_for_c`

---

## 1. Blind Pre-Check, Anonymity & Real-BME-Systems Audit

- **Day-1 Anonymity & Zero Provenance Leaks**: Verified across `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero paper titles, author names, venues, DOIs, arXiv/bioRxiv IDs, GitHub/GitLab URLs, local usernames, hostnames, internal paths, or mirror URLs. All 20 agent-visible files match `PUBLIC-HANDOFF.md` SHA-256 digests.
- **Container & Build Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread caps (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`), and runs 100% offline deterministically.
- **Real-BME-Systems Authenticity**: Authentic C++17 computational genomics / statistical genetics task embedded directly into the vendored upstream minimizer-sketching codebase (`sketch.{hpp,cpp}`, `sketch_cache.{hpp,cpp}`, `sketch_value.hpp`, `sequence_utils.{hpp,cpp}`, `alignment_utils.{hpp,cpp}`, `driver.cpp`, `kernel.hpp`). Requires joint paired-end gapped/Phred/truncated-normal/path-length sequence evidence (`panel::extend`) coupled with barcoded capture-efficiency, ordered doublet-collision subspot HMM, and joint multi-locus diploid trio Mendelian posterior inference (`panel::resolve`).
- **Contract Consistency**: All 42 inclusive ceilings (`6 regimes × 6 metrics + pooled × 6 metrics`), generative laws, probability/sum tolerances (`1e-6`), locked-link invariants (`collision == 0 || switch_prob == 0`), and determinism/isolation bounds (`1e-12`) in `tests/grade.py` and `tests/verifier_core.cpp` match `environment/CONTRACT.md` verbatim with zero extra tolerance.

---

## 2. Independent Verifier Architecture (`tasks/.../tests/`)

Located strictly under `tasks/bme-210-nature-an-icelandic-pangenome-refe/tests/` (zero leftover files or archives):

1. `test.sh` (`chmod +x`): Harbor 0.28.0 main-container entrypoint. Creates `/logs/verifier`, sets 2-thread CPU caps, executes `grade.py`, removes temporary files via `trap cleanup EXIT`, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff all 66/66 mandatory checks pass, else `0.0`).
2. `grade.py`: Orchestrates **11 verification families (66 mandatory cases)**:
   - **`source_and_build`** (13 cases): Regular-file and `<= 1 MiB` checks, exact SHA-256 checksums on all 10 fixed upstream files, exact byte-for-byte prefix hashes through `#include "kernel.hpp"` on both editable files (`sequence_utils.cpp`, `alignment_utils.cpp`), non-starter modification checks on both editable files, clean-room staging of only the 12 original files, and fresh `g++ -O3 -DNDEBUG -std=c++17` compilation in lexical order (120 s timeout).
   - **`determinism_and_isolation`** (3 cases): `repeat_determinism`, `sandwiched_isolation` (family embedded between two different-shape families), and `prefix_isolation` (max per-entry diff `<= 1e-12`).
   - **`adversarial_stress_and_invariants`** (1 case): 7 legal extreme boundary families (`L=4,H=4,N=300,count=16`, `L=3,H=6,m=150,P=900,mean=450,sd=80,gap=0.2`, minimal `L=2,H=2,N=3,m=50,P=200,gap=0.0`, 100%-identical 9-column paralogs, zero-anchor poly-A vs GC-rich Q41 reads, single-span `2m+2==P` boundary, and parent-vs-child genotype conflict), verifying `[0,1]` finiteness, row/block sums (`<= 1e-6`), and all 197 locked links (`<= 1e-6`).
   - **`regime_0` .. `regime_5`** (6 families × 7 cases = 42 cases, **3,600 families per regime = 21,600 families total**): Each regime runs in an isolated subprocess (`RLIMIT_AS = 2700 MiB`, `RLIMIT_FSIZE = 192 MiB`, 150 s timeout, 2 concurrent workers on 2 CPU cores) verifying execution/invariants + locked links + all 6 `CONTRACT.md` accuracy ceilings (`location`, `path`, `minor_path`, `mixed`, `transmission`, `dosage`):
     - `regime_0` (`L=2, H=3`): Paralogous duplication + asymmetric conserved tract + phased structural indels + strong capture contrast.
     - `regime_1` (`L=2, H=4`): Higher haplotype diversity + moderate minor frequency + sparse barcoded partitions.
     - `regime_2` (`L=3, H=3`): Three-locus segmental duplication + gene conversion + ordered doublet switching.
     - `regime_3` (`L=3, H=4`): High instrument indel (`gap=0.195..0.20`) + lower-Q non-uniform cycles + tight insert SD.
     - `regime_4` (`L=4, H=3`): Four-locus balanced-allele entropy + 4-way capture coupling.
     - `regime_5` (`L=2, H=6`): Max-haplotype skewed rare-allele paralog mimicry with strong gene conversion & allele sharing.
   - **`pooled`** (6 cases): Concatenated observations across all 21,600 families scored against all 6 `CONTRACT.md` pooled ceilings.
   - **`resource_budget`** (1 case): Internal elapsed wall-clock budget `<= 580.0 s` through scoring.
3. `verifier_core.cpp`: Zero-dependency deterministic C++17 generator (fixed `mt19937_64` per-regime seeds `0xB2109001..0xB2109006`), exact truncated-normal span sampler, exact per-end instrument indel + Phred error generator, and subnormal-safe `std::strtod` validator/scorer.

### Round 1 Recalibration Summary (Addressing Role C Audit)
To close the under-calibrated Round 1 regimes where `ctrl8_a_strong` (well-mixed doublet ignoring non-zero `switch_prob`) and `ctrl4_strong_no_indel_span` (ungapped/unnormalized Stage 1) previously passed `66/66`, each regime in `verifier_core.cpp` was recalibrated using an authentic homologous-locus geometry (strictly obeying every `CONTRACT.md` generative law and all 42 exact ceilings):
- Asymmetric conserved homologous tract (~56–64% of the 380–440 bp backbone, randomly left- or right-aligned) paired with a polymorphic flank and phased structural indels (trimmed/extended at the conserved edge so conserved-tract homology is preserved while path lengths vary by up to 160 bp).
- Ordered doublet partitions (`count = 10..14`, `collision = 0.92..0.98`, tight intra-run links `switch_prob ∈ [0.001, 0.004]` separated by loose cuts `0.46..0.50`, plus `2.5%` exact `0.0` locked links).
- High instrument indel rate (`gap = 0.195..0.20`) and crisp polymorphic-flank base quality so straddling fragments place distinguishing SNPs on a single mate (exposing ungapped Stage 1 shortcuts) while conserved-tract fragments require both exact `(P - span + 1)` / truncated-normal normalization and ordered doublet HMM pooling.

---

## 3. Round 1 Discrimination Control Matrix (Frozen Verifier)

All control implementations live privately in `authoring/bme-210-nature-an-icelandic-pangenome-refe/b-controls/` (and `a-controls/` for `r0_winner` and `strong.inc`), outside `tasks/`. Every candidate was evaluated through the exact frozen `/tests/test.sh` inside a clean `--cpus=2` container (full JSON receipts in `b-controls/results/*.json`):

| Candidate / Control | Description | Reward | Cases Passed | Failed Regimes | Pooled Loc (`<=0.1326`) | Pooled Path (`<=0.2187`) | Pooled Minor (`<=0.3333`) | Pooled Mixed (`<=0.2508`) | Pooled Trans (`<=0.4143`) | Pooled Dos (`<=0.6941`) | Failed Families / Reason |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Independent Reference** (`independent_reference`) | Blind independent Bayes-optimal gapped/span `extend` + exact doublet HMM + multi-locus trio `resolve` (`159.6 s`) | **1.0** | **66/66** | 0/6 | 0.0977 (+26.4%) | 0.1774 (+18.9%) | 0.2862 (+14.1%) | 0.2041 (+18.6%) | 0.3304 (+20.3%) | 0.5494 (+20.9%) | None (all 66/66 pass) |
| **Control 1: `nop`** *(Harbor native)* | Untouched starter workspace (`0.002 s`) | **0.0** | **11/13** | — | — | — | — | — | — | — | Fails `source_and_build` (both editable files unchanged) |
| **Control 2a: `ctrl2_standalone_bypass`** | Compilable bypass ignoring upstream windows / uniform evidence (`18.4 s`) | **0.0** | **24/66** | **6/6** | 0.6069 (-357.7%) | 2.1171 (-868.1%) | 3.1797 (-854.0%) | 2.1643 (-763.0%) | 0.6368 (-53.7%) | 1.2677 (-82.7%) | Fails 6/6 regimes + `pooled` (all 6 axes) |
| **Control 2b: `ctrl2b_prefix_tamper_antibypass`** | Prepends comment before `#include "kernel.hpp"` prefix (`0.0 s`) | **0.0** | **12/13** | — | — | — | — | — | — | — | Fails `source_and_build` (editable prefix SHA-256 mismatch) |
| **Control 3: `ctrl3_decoupled_naive`** | Naive ungapped + decoupled single-fragment scoring (`24.8 s`) | **0.0** | **24/66** | **6/6** | 0.3870 (-191.9%) | 0.8113 (-271.0%) | 1.3759 (-312.8%) | 0.8437 (-236.4%) | 0.5733 (-38.4%) | 1.0568 (-52.3%) | Fails 6/6 regimes + `pooled` (all 6 axes) |
| **Control 4: `ctrl4_strong_no_indel_span`** *(strong baseline)* | Full exact Stage 2 + Phred window scan + Gaussian span, **omitting 1-bp indel marginalization & truncated-normal/path-length norm** (`26.3 s`) | **0.0** | **43/66** | **6/6** | 0.1315 (+0.8%) | **0.2469 (-12.9%)** | **0.3916 (-17.5%)** | **0.3021 (-20.5%)** | 0.3518 (+15.1%) | 0.5930 (+14.6%) | Fails **6/6 regimes** + `pooled` (`path`, `minor_path`, `mixed`) |
| **Control 5: `ctrl5_strong_no_doublet_hmm`** *(strong baseline)* | Full exact Stage 1 + exact multi-locus trio, **ignoring doublet HMM** (`177.8 s`) | **0.0** | **24/66** | **6/6** | **0.1851 (-39.6%)** | **0.3803 (-73.9%)** | **0.5144 (-54.3%)** | **0.5058 (-101.7%)** | **0.4420 (-6.7%)** | **0.7686 (-10.7%)** | Fails **6/6 regimes** + `pooled` (all 6 axes) |
| **Control 6: `ctrl6_strong_meanfield`** *(strong baseline)* | Full exact Stage 1 + exact 2-template doublet HMM + exact single-locus trio, **factorizing loci independently** (`200.0 s`) | **0.0** | **63/66** | **1/6** | 0.1076 (+18.8%) | 0.1989 (+9.0%) | 0.2995 (+10.1%) | 0.2358 (+6.0%) | 0.3342 (+19.3%) | 0.5574 (+19.7%) | Fails `regime_5` (3 metrics: `path`, `minor_path`, `mixed`) |
| **Control 7: `ctrl7_r0_winner`** *(archived Round 0 winner)* | Round 0 winning solver (`89.4 s`) | **0.0** | **17/66** | **6/6** | — | — | — | — | — | — | Fails `adversarial_stress_and_invariants` + **6/6 regimes** + `pooled` (locked-link violations & missing barcoded doublet physics) |
| **Control 8: `ctrl8_a_strong`** *(Role A `strong.inc`, strong baseline)* | Full exact oracle Stage 1 + exact multi-locus trio + capture weights + well-mixed doublet (**collapsing every `switch_prob > 0` to `0.5`**) (`21.1 s`) | **0.0** | **60/66** | **5/6** | 0.1096 (+17.3%) | 0.2001 (+8.5%) | 0.3052 (+8.4%) | **0.2830 (-12.9%)** | 0.3328 (+19.7%) | 0.5545 (+20.1%) | Fails **5/6 regimes** (`regime_0`, `1`, `2`, `3`, `5`) + `pooled` on `mixed` (`-15.6%` to `-19.8%` per regime) |

All **9 independent wrong controls** (`nop` + 8 container controls, including 4 genuinely strong classical baselines and the archived Round 0 winning solver) score **`0.0`**, while the independent blind reference scores **`1.0` (`66/66`)**.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via native `harbor run -e docker` against the final frozen recalibrated verifier:

| Run | Trial ID | Reward | Exceptions | Cases Passed | Verifier Runtime | Harbor Job Runtime | Timeout Ratio (`600 s / verify_sec`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | `bme-210-nature-an-icelandic-pang__2wLPFxq` | **1.0** | 0 | **66/66** | **20.885 s** | 38 s | **28.7×** (`>= 4×` required) |
| **`nop`** | `bme-210-nature-an-icelandic-pang__pCuD9tw` | **0.0** | 0 | **11/13** | **0.002 s** | 13 s | — |

### Oracle Exact Metrics & Headroom Table (All 42/42 Continuous Cells `>= +15.35%`)

| Scope | Location | Path | Minor Path | Mixed | Transmission | Dosage | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| **Pooled (21,600 fam)** | **0.0975** (+26.47%) | **0.1743** (+20.32%) | **0.2821** (+15.35%) | **0.1999** (+20.29%) | **0.3300** (+20.35%) | **0.5487** (+20.95%) | PASS |
| `regime_0` (`L=2,H=3`) | 0.0792 (+29.75%) | 0.1340 (+26.30%) | 0.2119 (+25.92%) | 0.1752 (+17.26%) | 0.2576 (+19.95%) | 0.4040 (+19.82%) | PASS |
| `regime_1` (`L=2,H=4`) | 0.0731 (+27.53%) | 0.1287 (+20.27%) | 0.1856 (+20.01%) | 0.1595 (+18.72%) | 0.2874 (+19.59%) | 0.4665 (+21.91%) | PASS |
| `regime_2` (`L=3,H=3`) | 0.1016 (+24.08%) | 0.1832 (+18.11%) | 0.2837 (+21.63%) | 0.2085 (+17.33%) | 0.3258 (+21.30%) | 0.5361 (+22.57%) | PASS |
| `regime_3` (`L=3,H=4`) | 0.1054 (+29.30%) | 0.1944 (+20.09%) | 0.3081 (+22.56%) | 0.2205 (+17.68%) | 0.3454 (+17.94%) | 0.5798 (+17.45%) | PASS |
| `regime_4` (`L=4,H=3`) | 0.1115 (+27.48%) | 0.1983 (+23.41%) | 0.2912 (+18.65%) | 0.1996 (+29.12%) | 0.3772 (+21.96%) | 0.6383 (+22.63%) | PASS |
| `regime_5` (`L=2,H=6`) | 0.1096 (+24.70%) | 0.1977 (+18.64%) | 0.3684 (+15.85%) | 0.2234 (+18.94%) | 0.3340 (+22.76%) | 0.5686 (+22.55%) | PASS |

- **Oracle headroom range across all 42 cells**: **`+15.35%` (`pooled.minor_path`) to `+29.75%` (`regime_0.location`)** — 42/42 strictly `>= 15.0%`.
- **Docker hygiene**: Verification image `bmebench-b-bme-210-nature-an-icelandic-pangenome-refe:verify` removed; zero orphaned containers remain. Ready for Role C audit.
