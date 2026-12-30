# Role B Blind Independent Grader & Verification Report

- **Task ID**: `bme-207-bioinformati-megapx-fast-and-space`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Status**: `ready_for_c`

---

## 1. Strict Blind Pre-Check & Authenticity Audit

All 11 public files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/Makefile`, `environment/smoke.sh`, `environment/CONTRACT.md`, `environment/src/{engine.hpp,main.cpp,mutate.cpp,hibf_util.cpp,scores}`) were audited prior to any inspection of `solution/`:

- **Day-1 Anonymity & Zero Provenance Leaks**: Zero matches for paper title, authors, venue, DOI, arXiv, GitHub/GitLab URLs, upstream project name, local usernames, hostnames, internal paths, or mirror URLs across all public files. All 11 SHA-256 digests matched `PUBLIC-HANDOFF.md`. `tests/NOTICE` (MIT notice) was retained untouched.
- **Container & Harbor Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64` and preserves default `root` user for Harbor Codex compatibility.
- **Real-BME-Systems Authenticity**: Verified authentic C++20 bioinformatics indexing/screening engine preserving the upstream `AminoAcidsProcessing`, `qMerizeSequence`, `Mutate`, and `HIBF::buildSingleIBF` kernel and 20x20 substitution matrix (`src/scores`), solving lossless multi-label interleaved Bloom filter (HIBF) physical layout optimization under six coupled systems/algorithmic SLAs.
- **Contract Clarity**: `CONTRACT.md` specifies unambiguous base-20 5-mer encoding, exact BLOSUM substitution neighborhood expansion (`L in {4, 5}`), integer confirmation rule (`100*C[q,b] >= D*y`), exact lossless biclique cover invariant, binary little-endian framing, and exact decimal SLA caps.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

The hidden verifier runs inside the main container via `/tests/test.sh` (no separate `tests/Dockerfile`, offline-only, `trap cleanup EXIT`, always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).

### Verifier Components
- `tests/canonical/{main.cpp,engine.hpp,scores,sha256sums.txt}`: Immutable canonical copies of fixed system files; workspace fixed files are SHA-256 verified and the candidate's `src/mutate.cpp` and `src/hibf_util.cpp` (`<= 1 MiB` regular files) are compiled freshly in an isolated read-only temp directory using `g++ -O3 -std=c++20 -Isrc src/main.cpp -o screen` (`100 s` timeout, `2304 MiB` `RLIMIT_AS`).
- `tests/auditor.cpp`: Independent C++20 reference expander and full binary stream auditor. Independently expands every protein collection into a 512-bit flat bitset across all `3,200,000` 5-mer keys, verifies exact lossless cover (`|{j : b in T[j], x in K[j]}| == 1[x in S[b]]`) across all `B * 3,200,000` pairs with zero sampling, checks `storage_bits <= 800,000,000`, rebuilds every panel's SplitMix64 `Filter`, verifies every cell `R[q,b] + 256*A[q,b]`, all `Q` row sums, all `B` column sums, exact EOF, and computes exact integer numerators/denominators for rational `fractions.Fraction` SLA checks.
- `tests/unit_antibypass.cpp`: Compiles the candidate against an ABI-identical instrumented `engine.hpp` to verify directly that (1) `Mutate::mutateSingleSequenceHashes` returns exact distinct expanded keys, (2) `HIBF::partition` is query-independent and deterministic, and (3) `HIBF::multiIndexing` genuinely executes through `HIBF::buildSingleIBF` for every panel in the layout.
- `tests/workloads.py`: Deterministic fixed-seed generator producing 8 hidden test families (28 total checks):
  1. **`clade_hierarchy`** (`R1a_clade_L4` `B=256, L=4`; `R1b_clade_L5` `B=384, L=5`): Cohesive modular protein families with binary sister-clade bifurcation and composite domain transfers, shuffled bin order.
  2. **`ragged_length_skew`** (`R2a_skew_L4` `B=256, L=4`; `R2b_skew_L5` `B=320, L=5`): Heavy-tailed family & member lengths, terminal truncation, and short `<5`-aa noise fragments separated by `*`.
  3. **`mosaic_cross_clade`** (`R3a_mosaic_L4` `B=320, L=4`; `R3b_mosaic_L5` `B=256, L=5`): Modular primary families combined with horizontal mobile domain cassettes shared across different families.
  4. **`non_aligned_drift`** (`R4a_drift_L4` `B=224, L=4`; `R4b_drift_L5` `B=300, L=5`): Non-multiple-of-64 bin counts, uneven family sizes (`8..11`), elevated substitution and `I`/`L` drift.
  5. **`adversarial_query_snr`** (`R5a_advq_L4` `B=384, L=4, Q=1900`; `R5b_advq_L5` `B=256, L=5, Q=1700`): High-volume decoy/background and chimeric `I`/`L`-swapped peptide queries with duplicate query records.
  6. **`large_scale_metaproteome`** (`R6a_scale_L4` `B=448, L=4, Q=1800`; `R6b_scale_L5` `B=512, L=5, Q=2100`): Upper-envelope scale combining skewed prevalence, horizontal modules, and short noise fragments.
  7. **`exact_semantics_boundary`** (6 cases: `E1` minimal `B=1` / `AAAAA` (`0`) / `YYYYY` (`3199999`) / `I`-vs-`L` distinction; `E2` exact integer `100*C >= D*y` boundary across `D in [75, 100]` and lengths up to 32; `E3` repeated/overlapping query windows & duplicate queries; `E4` exact BLOSUM62 `L=5` loss boundary with high-self/low-self residues; `E5` `*`-separator & `<5`-aa short-protein exclusion; `E6` multi-bin tie-free calls).
  8. **`integrity_antibypass_determinism`** (4 checks: submission/canonical SHA-256 integrity, clean C++20 compile, unit + `buildSingleIBF` anti-bypass, and unprivileged `nobody` double-run byte-identical determinism under `2304 MiB` `RLIMIT_AS` and `384 MiB` `RLIMIT_FSIZE`).
  - Plus **`aggregate_12batch_sla`** (6 checks): exact rational `Fraction` checks of all 6 12-batch arithmetic means against `CONTRACT.md` limits.

---

## 3. Independent Wrong-Control Discrimination Matrix

Five independent wrong controls (stored privately in `authoring/.../b-controls/`) were executed against the frozen hidden verifier inside `bmebench-b-bme-207-bioinformati-megapx-fast-and-space:verify` (`--rm --cpus=2`, `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`):

| Control | Description | Reward | Pass / Total | Time (s) | Mean Storage (<=2.89) | Mean Writes (<=0.705) | Mean Reads (<=3.80) | Mean False (<=0.210) | Mean Peak (<=3.95) | Mean Fanout (<=4.73) | Failure Summary |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 3 / 23 | 10.5 | n/a | n/a | n/a | n/a | n/a | n/a | Fails `Mutate` unit test & all 18 exact cover audits |
| `ctrl2_standalone_bypass` | Exact expansion + manual inline filter skipping `buildSingleIBF` | **0.0** | 12 / 28 | 30.4 | 8.1758 (FAIL) | 2.0000 (FAIL) | 2.0349 | 0.0503 | 8.4788 (FAIL) | 1.0000 | Caught by `unit_and_buildSingleIBF_antibypass` (`calls=0`) + fails 3 SLA axes |
| `ctrl3_decoupled_static` | Exact 1-lane-per-bin flat IBF (`h=3`, size-sorted) | **0.0** | 13 / 28 | 26.1 | 7.6411 (FAIL) | 3.0000 (FAIL) | 3.0524 | 0.0358 | 9.8919 (FAIL) | 1.0000 | Passes all 10 integrity/edge checks; fails 12/12 scored batches on storage, writes, peak |
| `ctrl4_strong_competent` | MinHash 64-perm clustering + flat exact cluster intersection + size-sorted `h=3` IBF | **0.0** | 13 / 28 | 31.9 | 6.4658 (FAIL) | 2.2163 (FAIL) | 3.6060 | 0.0471 | 8.3757 (FAIL) | 1.9708 | Passes all 10 integrity/edge checks; fails 12/12 scored batches on storage, writes, peak |
| `ctrl5_super_strong_exact_support` | Sampled reciprocal containment + exact support grouping + fanout-weighted sorting + joint `(h, rows)` search + 6-point threshold sweep (no subset-DP retiling) | **0.0** | 13 / 28 | 30.7 | **3.0179 (FAIL)** | **0.7162 (FAIL)** | 2.9303 | **0.2109 (FAIL)** | 3.2965 | **4.9414 (FAIL)** | Passes all 10 integrity/edge checks; fails 11/12 scored batches across all 6 regimes + fails **4 competing mean axes** simultaneously |

All 5 wrong controls scored `0.0`.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via official native `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, `28/28` checks passed, `0` Harbor exceptions, verifier elapsed **`22.509 s`** (total Harbor job `41 s`, giving **`26.7×`** safety margin against `verifier.timeout_sec = 600.0`).
- **`nop`**: `reward = 0.0`, `3/23` checks passed, `0` Harbor exceptions, verifier elapsed **`11.266 s`** (total Harbor job `27 s`).

### Oracle Per-Batch & Aggregate SLA Headroom Table

| Batch | Regime | B | L | Storage | Writes | Reads | False Disp. | Peak Panel | Fanout | Panels | Lanes | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1a_clade_L4` | `clade_hierarchy` | 256 | 4 | 2.3807 | 0.5980 | 2.7500 | 0.1700 | 3.2499 | 3.2578 | 6 | 344 | 0.55 |
| `R1b_clade_L5` | `clade_hierarchy` | 384 | 5 | 2.2597 | 0.5742 | 2.6667 | 0.1785 | 3.2500 | 3.2161 | 9 | 516 | 1.19 |
| `R2a_skew_L4` | `ragged_length_skew` | 256 | 4 | 2.2453 | 0.6126 | 2.7500 | 0.1806 | 3.2500 | 3.0469 | 6 | 338 | 0.55 |
| `R2b_skew_L5` | `ragged_length_skew` | 320 | 5 | 2.2529 | 0.5698 | 2.6000 | 0.1824 | 3.2500 | 3.1187 | 7 | 420 | 0.59 |
| `R3a_mosaic_L4` | `mosaic_cross_clade` | 320 | 4 | 2.2875 | 0.6154 | 2.8000 | 0.1685 | 3.2499 | 3.3406 | 7 | 439 | 0.64 |
| `R3b_mosaic_L5` | `mosaic_cross_clade` | 256 | 5 | 2.3056 | 0.5760 | 2.5000 | 0.1949 | 3.2500 | 3.1016 | 6 | 342 | 0.74 |
| `R4a_drift_L4` | `non_aligned_drift` | 224 | 4 | 2.4290 | 0.6764 | 2.8571 | 0.1756 | 3.2500 | 3.0134 | 5 | 298 | 0.49 |
| `R4b_drift_L5` | `non_aligned_drift` | 300 | 5 | 2.4707 | 0.6494 | 2.7733 | 0.1681 | 3.2500 | 3.1267 | 7 | 401 | 0.92 |
| `R5a_advq_L4` | `adversarial_query_snr` | 384 | 4 | 2.2390 | 0.5862 | 2.5000 | 0.1780 | 3.2500 | 3.1250 | 8 | 508 | 0.42 |
| `R5b_advq_L5` | `adversarial_query_snr` | 256 | 5 | 2.2378 | 0.6001 | 2.7500 | 0.1786 | 3.2500 | 3.0820 | 6 | 339 | 0.55 |
| `R6a_scale_L4` | `large_scale_metaproteome` | 448 | 4 | 2.2199 | 0.5809 | 2.7143 | 0.1782 | 3.2499 | 3.3192 | 10 | 617 | 0.65 |
| `R6b_scale_L5` | `large_scale_metaproteome` | 512 | 5 | 2.2327 | 0.5800 | 2.7500 | 0.1747 | 3.2500 | 3.4023 | 12 | 717 | 1.57 |

| Lock | Metric | Oracle Value | Contract Limit | Headroom | Status |
|---|---|---:|---:|---:|---|
| Mean (12) | Storage | 2.296752 | 2.890 | +20.53% | PASS |
| Mean (12) | Build writes | 0.601583 | 0.705 | +14.67% | PASS |
| Mean (12) | Read traffic | 2.700952 | 3.800 | +28.92% | PASS |
| Mean (12) | False dispatches | 0.177338 | 0.210 | +15.55% | PASS |
| Mean (12) | Peak panel | 3.249966 | 3.950 | +17.72% | PASS |
| Mean (12) | Update fanout | 3.179200 | 4.730 | +32.79% | PASS |
| Single Max | Storage | 2.470743 | 3.075 | +19.65% | PASS |
| Single Max | Build writes | 0.676411 | 0.785 | +13.83% | PASS |
| Single Max | Read traffic | 2.857143 | 3.900 | +26.74% | PASS |
| Single Max | False dispatches | 0.194931 | 0.217 | +10.17% | PASS |
| Single Max | Peak panel | 3.249997 | 4.000 | +18.75% | PASS |
| Single Max | Update fanout | 3.402344 | 4.940 | +31.13% | PASS |

---

## 5. Hygiene Verification
- Manual verification image `bmebench-b-bme-207-bioinformati-megapx-fast-and-space:verify` removed (`docker rmi -f`); zero orphaned containers remain.
- Zero control files or scratch files inside `tasks/bme-207-bioinformati-megapx-fast-and-space/`.
- Zero provenance or local infrastructure leaks inside `tests/` (MIT `tests/NOTICE` preserved).
