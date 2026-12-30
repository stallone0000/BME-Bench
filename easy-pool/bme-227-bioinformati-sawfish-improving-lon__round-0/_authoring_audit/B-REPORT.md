# Role B Independent Verifier & Discrimination Report

- **Task ID**: `bme-227-bioinformati-sawfish-improving-lon` (`T05_CSB`, CPU-only ARM64)
- **Role B Status**: `ready_for_c`
- **Blind Independence**: `tests/test.sh` and `tests/verify.py` were designed, calibrated, and frozen strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`, without reading `solution/` or Role A's private authoring logs.

---

## 1. Pre-Check & Authenticity Audit

1. **Day-1 Anonymity & Provenance Scan**:
   - Scanned `instruction.md`, `task.toml`, `environment/**`, and `tests/**` for paper title/authors/venue/DOI/arXiv/GitHub URLs, local usernames, hostnames, internal shared paths, and mirror URLs: **0 leaks**.
   - Verified SHA-256 digests of all 16 public files match `PUBLIC-HANDOFF.md`; no symlinks or binary artifacts in task tree.
2. **Container & Base Image**:
   - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, and uses `gpus = 0`, `cpus = 2`, `memory_mb = 4096`.
3. **Real-BME-Systems Authenticity**:
   - Bundles the genuine upstream C++ `spoa` partial-order alignment sequence graph engine (`spoa/graph.hpp`, `spoa/alignment_engine.hpp`, `src/graph.cpp`, `src/alignment_engine.cpp`, `src/sisd_alignment_engine.cpp`).
   - `main.cpp` constructs a `spoa::Graph` per site using Needleman-Wunsch POA alignment (`AlignmentEngine::Create(AlignmentType::kNW, 1, -3, -2)`) and calls `graph.Evidence(errors)` on the populated graph before `Graph::Resolve(freq, reads)`. Sequences are accessible solely via the `spoa::Graph` object.
   - `CONTRACT.md` specifies a self-contained, unambiguous probabilistic measurement law and nuclear-family diploid SV genotyping / local haplotype phasing objective with zero contradictions.

---

## 2. Independent Hidden Verifier Architecture (`tests/test.sh`, `tests/verify.py`)

Harbor 0.28.0 main-container execution (`trap cleanup EXIT`, offline, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, no custom Landlock/seccomp).

Total mandatory hidden checks: **59 cases across 16 families** (`reward.txt = 1.0` iff `59/59` pass, else `0.0`):

1. **`integrity_and_build` (3 cases)** — Anti-bypass & upstream codebase verification:
   - Exact byte-for-byte SHA-256 verification of all 8 immutable shipped files (`build.sh`, `family.hpp`, `main.cpp`, `spoa/graph.hpp`, `spoa/alignment_engine.hpp`, `src/alignment_engine.cpp`, `src/sisd_alignment_engine.hpp`, `src/sisd_alignment_engine.cpp`).
   - Exact byte-for-byte SHA-256 verification of the first 17,626 bytes of `src/graph.cpp` (up to and including `// BEGIN EXTENSION\n`).
   - Deletes any pre-existing `/workspace/caller`, rebuilds fresh via `sh ./build.sh` (80 s timeout), and copies only the freshly compiled executable into an isolated empty temporary directory before execution.
2. **`boundary_and_determinism` (2 cases)**:
   - 24 adversarial boundary blocks covering contract extremes (`n=3` and `n=16`, `m=1` and `m=240`, uncovered sites with zero reads, template lengths `4..128` bp, `split in {0.0, 1.0}`, `alias in {0.0, 0.5}`, `gap=0.0`, `substitution=0.0`, positive/negative/zero `anchor` clipping) validating every hard format and probability invariant.
   - Deterministic replay check: executes `./caller` twice on the 24-block boundary suite and requires byte-for-byte identical stdout.
3. **`execution_and_format` (2 cases)**:
   - Single fresh `./caller` invocation on **9,600 hidden blocks** (12 disjoint regimes × 800 blocks, deterministically shuffled across regimes so block order leaks zero group identity) under exact contract limits: `470 s` timeout, `RLIMIT_AS = 1,400 MiB`, `RLIMIT_FSIZE = 96 MiB`.
   - Strict binary64 validation of all 9,600 output lines: exact token count `6 + 12n + 2n(n-1)`, valid length-`n` binary strings, `u, v in {0, 1}`, finite probabilities in `[0, 1]`, and genotype triples summing to `1.0` within `1e-6`.
4. **`regime_01`..`regime_12` + `pooled_sla` (52 cases = 13 × 4 metrics)**:
   - **Regime 1 (`multisite_hifi_linkage`)**: Balanced HiFi multi-site molecules (`k=1,2,3` including skip `{t-2,t}`) on close SNPs and 1-bp indels.
   - **Regime 2 (`homopolymer_repeat_indel`)**: 1-bp indels inside homopolymer/tandem-repeat runs with high indel noise (`gap=0.25..0.55`), stressing exact indel marginalization and multiplicity over alignment-score heuristics.
   - **Regime 3 (`span2_bridged_noisy`)**: Ultra-long bridged span-2 molecules (`45% k=3`, `35%` skip `{t-2,t}`, `split<=0.03`) under elevated site noise, punishing order-1 HMMs and 2-step solvers.
   - **Regime 4 (`chimeric_split_molecules`)**: High heterogeneous chimera rate (`split=0.18..0.54`).
   - **Regime 5 (`low_coverage_dropout`)**: Sparse/low-depth nuclear family (`depth=2.8..4.2` obs/ind-site).
   - **Regime 6 (`asymmetric_soft_clipped`)**: Heavy left/right soft-clipping (`75%` nonzero `anchor`) on breakpoint-asymmetric templates.
   - **Regime 7 (`paralogous_high_alias`)**: Segmental-duplication paralog confusion (`alias=0.08..0.19`).
   - **Regime 8 (`large_block_skewed_sv`)**: Long blocks (`n=9..15`), skewed allele frequencies (`0.08..0.92`), mixed multi-bp SVs and close indels.
   - **Regime 9 (`short_fragment_mendelian_phase`)**: Short-fragment dominated (`61% k=1`, high `split`), where phasing relies heavily on Mendelian transmission through both children.
   - **Regime 10 (`high_substitution_short_templates`)**: Elevated substitution noise (`0.105..0.21`) and gap noise (`0.15..0.38`) on short `5..14` bp templates.
   - **Regime 11 (`parent_sparse_child_imputation`)**: Asymmetric pedigree depth (`87.5%` child reads, `12.5%` parent reads) testing parental haplotype imputation from offspring.
   - **Regime 12 (`heterogeneous_mixed_pathology`)**: Wide-range heterogeneous blocks (`n=3..14`, templates up to `96` bp, mixed clipping/alias/sub/gap/split).

---

## 3. Discrimination Controls Matrix (Frozen Verifier)

All controls were stored privately under `b-controls/` and executed inside `bmebench-b-bme-227-bioinformati-sawfish-improving-lon:verify` (`--rm --cpus=2`, thread-capped) against the exact frozen `/tests/test.sh`:

| Control | Description | Reward | Pass / Total | Failing Families | Pooled GErr | Pooled GBrier | Pooled Path | Pooled Cis |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Control 1: `nop`** | Untouched starter workspace | **0.0** | 7 / 59 | 13 / 16 | 0.7112 (-318.4%) | 0.6608 (-182.4%) | 0.4970 (-336.0%) | 0.2500 (-123.2%) |
| **Control 2: `standalone_bypass`** | Modified `main.cpp` bypassing integrity/graph path | **0.0** | 1 / 59 | 16 / 16 | Blocked at SHA-256 integrity check | — | — | — |
| **Control 3: `decoupled_static`** | Per-individual genotyping + greedy pairwise phasing, edit-distance evidence | **0.0** | 7 / 59 | 13 / 16 | 0.3275 (-92.6%) | 0.3004 (-28.4%) | 0.2124 (-86.3%) | 0.2071 (-84.9%) |
| **Control 4a: `strong_2step`** | Strong competent baseline: exact site-wise 16-state Mendelian genotyping + read/Mendelian phasing + Viterbi single-indel evidence | **0.0** | 29 / 59 | 13 / 16 | 0.1742 (-2.5%) | 0.2337 (+0.1%) | 0.1156 (-1.4%) | 0.1437 (-28.3%) |
| **Control 4b: `strong_order1_hmm`** | Strong competent baseline: exact order-1 16-state family HMM (decomposing span-2 reads) + Viterbi single-indel evidence | **0.0** | 44 / 59 | 6 / 16 | 0.1643 (+3.4%) | 0.2225 (+4.9%) | 0.1081 (+5.2%) | 0.1209 (-8.0%) |
| **Independent Bayes Reference** | Role B exact generative channel + exact order-2 256-state family HMM + MBR decoding (verified to `5.3e-13` vs brute-force enumeration) | **1.0** | 59 / 59 | 0 / 16 | 0.1315 (+22.6%) | 0.1809 (+22.7%) | 0.0836 (+26.7%) | 0.0829 (+26.0%) |

Note: `strong_order1_hmm` fails **6 families** (`regime_01`, `regime_02`, `regime_03`, `regime_04`, `regime_08`, `pooled_sla`) and all 4 loss axes (`GErr`, `GBrier`, `Path`, `Cis`); `strong_2step` fails **all 13 scored families** (`regime_01..12`, `pooled_sla`).

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` and `nop`)

Executed cleanly after removing stale files so `tests/` contains only `test.sh` and `verify.py`:

| Harbor Run | Reward | Exceptions | Pass / Total | Verifier Wall Time | Caller Time | Output Size |
|---|---:|---:|---:|---:|---:|---:|
| **`oracle`** | **1.0** | 0 | **59 / 59** | **18.02 s** (timeout 600 s -> **33.3×** margin) | 7.18 s (limit 470 s) | 18.38 MiB (limit 96 MiB) |
| **`nop`** | **0.0** | 0 | **7 / 59** | **12.86 s** | 3.33 s | 7.93 MiB |

### Harbor `oracle` Per-Group & Pooled Headroom Table

| Group | GErr (limit) | GErr Headroom | GBrier (limit) | GBrier Headroom | Path (limit) | Path Headroom | Cis (limit) | Cis Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pooled** | 0.13028 (0.1700) | **+23.37%** | 0.18108 (0.2340) | **+22.62%** | 0.08333 (0.1140) | **+26.91%** | 0.08334 (0.1120) | **+25.59%** |
| **1** | 0.10681 (0.1328) | +19.57% | 0.15098 (0.1883) | +19.82% | 0.06452 (0.0848) | +23.92% | 0.05205 (0.0729) | +28.60% |
| **2** | 0.11270 (0.1421) | +20.69% | 0.15879 (0.1984) | +19.97% | 0.06885 (0.0933) | +26.21% | 0.06008 (0.0816) | +26.37% |
| **3** | 0.11965 (0.1527) | +21.64% | 0.17298 (0.2119) | +18.36% | 0.07264 (0.0984) | +26.18% | 0.06388 (0.0789) | +19.03% |
| **4** | 0.10392 (0.1368) | +24.04% | 0.14545 (0.1919) | +24.21% | 0.07267 (0.0933) | +22.11% | 0.08319 (0.1015) | **+18.04%** |
| **5** | 0.17425 (0.2383) | +26.88% | 0.23889 (0.3218) | +25.76% | 0.11258 (0.1615) | +30.29% | 0.12331 (0.1621) | +23.93% |
| **6** | 0.09488 (0.1160) | +18.21% | 0.13229 (0.1634) | +19.04% | 0.05649 (0.0771) | +26.74% | 0.04368 (0.0721) | +39.42% |
| **7** | 0.19272 (0.2420) | +20.36% | 0.26335 (0.3273) | +19.54% | 0.12575 (0.1673) | +24.84% | 0.13730 (0.1697) | +19.09% |
| **8** | 0.10505 (0.1481) | +29.07% | 0.14933 (0.2054) | +27.30% | 0.06816 (0.0988) | +31.01% | 0.06773 (0.0931) | +27.25% |
| **9** | 0.07998 (0.1191) | +32.85% | 0.11401 (0.1704) | +33.09% | 0.05578 (0.0764) | +26.99% | 0.06521 (0.0947) | +31.14% |
| **10** | 0.17828 (0.2271) | +21.50% | 0.24544 (0.3048) | +19.47% | 0.11421 (0.1548) | +26.22% | 0.11911 (0.1481) | +19.58% |
| **11** | 0.15528 (0.2116) | +26.62% | 0.21080 (0.2893) | +27.13% | 0.09863 (0.1420) | +30.54% | 0.08407 (0.1356) | +38.00% |
| **12** | 0.14468 (0.1892) | +23.53% | 0.19643 (0.2606) | +24.62% | 0.09227 (0.1281) | +27.97% | 0.09875 (0.1342) | +26.42% |

- **Minimum oracle headroom across all 52 continuous SLAs**: **+18.04%** (Group 4 `Cis`), with Pooled binding headroom at **+22.62% / +23.37%**, squarely inside the `15%–24%` sweet spot.
- **Docker hygiene**: temporary `bmebench-b-bme-227-bioinformati-sawfish-improving-lon:verify` image removed, zero orphaned containers.
