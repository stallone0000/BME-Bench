# Role C · Round 2 Independent Engineering, Real-Systems & Anonymity Audit (`bme-207-bioinformati-megapx-fast-and-space`)

- **Task ID**: `bme-207-bioinformati-megapx-fast-and-space`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`, CPU-only `gpus = 0`)
- **Audit Round**: Round 2
- **Verdict**: **`ready_for_luna`**
- **Score**: **`97 / 100`**
- **Defects**: `0`

---

## 1. Paper & Official Upstream Repo Grounding (Iron Law Verification)

| Requirement | Verified Evidence | Status |
|---|---|---|
| Publication year in `(2025, 2026)` | `seed_spec.json`: `pub_year = 2026` (*Bioinformatics*, `btag134`, DOI `10.1093/bioinformatics/btag134`; bioRxiv preprint Apr 19, 2025) | **PASS** |
| Valid `paper.pdf` on disk | `authoring/.../paper.pdf` -> valid 13-page PDF (`PDF 1.5`, 1,082,160 bytes, verified via `file -L` and `pdfinfo`) | **PASS** |
| Full-text `paper.txt` (`>= 14,000` chars) | `authoring/.../paper.txt` -> `79,890` bytes | **PASS** |
| Official `upstream-repo/` & exact `head_sha` | `git rev-parse HEAD` = `dcb1846411ff13291f264df4d6c7f0dcc7c90784` (matches `seed_spec.json`), remote `https://github.com/rki-mf2/megapx` | **PASS** |
| `PROVENANCE.md` Paper -> Repo mapping | Maps pp. 2–9, Eqs. 1–6, Figs. 1–2 directly to `src/hibf/hibf_util.cpp`, `src/mutate/sequence.hpp`, `src/mutate/mutate.cpp`, `src/megax_util/minimiser_hashes.hpp`, and `data/matrix/blosum62` (all files verified present on disk) | **PASS** |
| Critical-path upstream source integration | `environment/src/scores` is byte-for-byte identical to upstream `data/matrix/blosum62`; `environment/src/engine.hpp` preserves upstream `AminoAcidsProcessing`, `qMerizeSequence`, `Mutate` (`loadMatrix`, `processMatrix`, `calculateQmerScore`, `scoring`), `Filter`, `HIBF::buildSingleIBF`, `HIBF::partition`, and `HIBF::multiIndexing`. Both standalone bypass controls (`ctrl2_b_bypass` and oracle-cost `ctrl2_a_bypass`) score `0.0` via `buildSingleIBF` instrumentation + collision injection. | **PASS** |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/**`): Case-insensitive grep for paper title, author surnames (`Lutfi`, `Holstein`, `Andreotti`, `Muth`), venue (`Bioinformatics`), tool/repo names (`megapx`, `rki-mf2`), DOIs/IDs (`btag134`, `648734`, `10.*`), URLs (`github`, `gitlab`, `arxiv`, `biorxiv`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **zero matches** (`CLEAN_AGENT_VISIBLE`).
- **Task directory** (`tasks/bme-207-bioinformati-megapx-fast-and-space/**`, excluding hidden `tests/NOTICE` which preserves the upstream MIT license outside the public image): **zero matches** (`CLEAN_ALL_TASK_DIR`). No task-root `README.md`.
- **`task.toml`**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 720.0`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Domain & Computation**: Authentic C++20 computational proteomics de novo peptide-to-proteome screening engine using BLOSUM62 5-mer neighborhood expansion, 64-lane interleaved Bloom filter (`HIBF::buildSingleIBF`) multi-indexing, exact binary-search assignment confirmation (`100*C[q,b] >= D*y`), multi-epoch dual-feed cohort revisions with overlapping accessions and withdrawals, and 3-channel (`p mod 3`) immutable panel striping with 3-epoch retirement quarantine. Not a synthetic JSONL puzzle or generic black-box ML wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, retains default `root` user, and copies only `src/`, `CONTRACT.md`, `Makefile`, and `smoke.sh`.
  - Runs 100% offline deterministically within `RLIMIT_AS = 2304 MiB` (`<= 3 GiB`) and `100 s` wall timeout per build/run.
  - `tests/canonical/{engine.hpp,main.cpp,scores}` SHA-256 hashes match `environment/src/` byte-for-byte; `tests/engine_instrumented.hpp` differs from `environment/src/engine.hpp` solely in the `VerifierHooks` instrumentation around `buildSingleIBF`.

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Gate

- **Non-shortcuttable & Leak-free**: `CONTRACT.md` defines the exact interface, stream handshake, reference semantics, layout/channel accounting, and exact decimal limits without leaking closed-form partitioning/packing recipes. Not self-fuzzable or self-certifiable.
- **100% Fair Contract Alignment**: Every tested rule—fixed-file integrity, `1 MiB` source cap, `2304 MiB` AS limit, `384 MiB` stdout limit, `800,000,000`-bit storage cap, exact reference cover, duplicate-image ban, `p mod 3` channel continuity, `U`/`V`/`G`/`H` equations, `F` pre-dedup false dispatch counting, exact integer threshold `100*C[q,b] >= D*y`, and all 6 pooled/regime decimal limits—is explicitly specified in `instruction.md` and `environment/CONTRACT.md`. Runtime does not enter any cost formula (zero host-load flakiness).
- **Oracle Integrity**: `solution/solve.sh` only copies `/solution/{mutate,hibf_util}.cpp` into `src/` and runs `make`. Neither file reads `/tests/`, accesses external state, or cheats.
- **Control Discrimination (Verified on Frozen `tests/` Receipts in `b-controls/logs/r2/frozen/`)**:
  - `ctrl1_nop`: `reward = 0.0` (`5/61`)
  - `ctrl2_b_bypass` (standalone bypass): `reward = 0.0` (`31/61`)
  - `ctrl2_a_bypass` (oracle-cost filter bypass): `reward = 0.0` (`59/61`, caught by `direct_member_antibypass`)
  - `ctrl3_b_decoupled` (static 1-lane/bin): `reward = 0.0` (`33/61`)
  - `ctrl4_strong_baseline` (competent heuristic with ownership reconciliation, support factoring, and greedy channel-balanced panel placement): `reward = 0.0` (`51/61` — fails `transfer` across all 6 regimes and mean `0.6689 > 0.540`, plus `quarantine_peak` mean `1.6523 > 1.555` and 3 regimes)
  - `ctrl5_r1_winner` (Round 1 winning `gpt-6.2-sol medium` strategy): `reward = 0.0` (`47/61` — fails `quarantine_peak` `4.2218 > 1.555` and `transfer` `1.5182 > 0.540` across all 6 regimes)
  - `ctrl6_r0_winner` (Round 0 winning strategy): `reward = 0.0` (`47/61` — fails `quarantine_peak` `10.2603 > 1.555` and `transfer` `3.4543 > 0.540` across all 6 regimes)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps `19:55:26` and `19:55:57`, strictly after all task/verifier edits at `19:15`–`19:44`):

| Run | Trial Dir | `reward.txt` | `exception_info` | Checks Passed | Verifier Elapsed | Timeout Margin |
|---|---|---:|---|---:|---:|---:|
| **Harbor Oracle** | `bme-207-bioinformati-megapx-fast-and-space-oracle/bme-207-bioinformati-megapx-fast__ovtMxj3` | **`1.0`** | `null` | **61 / 61** (all 11 families) | `27.334 s` | `26.3×` (`720 s`) |
| **Harbor NOP** | `bme-207-bioinformati-megapx-fast-and-space-nop/bme-207-bioinformati-megapx-fast__kfjsKrz` | **`0.0`** | `null` | **5 / 61** (`56` failed) | `8.978 s` | — |

### Oracle Headroom Verification (from Harbor Oracle `verifier/results.json`)

All 6 axes exceed the `>= 15%` fair oracle headroom requirement on both the 6-regime mean and the worst single regime:

| Axis | 6-Regime Mean | Mean Limit | Mean Headroom | Worst Regime Headroom |
|---|---:|---:|---:|---:|
| `active_storage` | `3.800554` | `4.560` | **+16.65%** | **+18.02%** (`regime_4`) |
| `build_writes` | `0.930508` | `1.170` | **+20.47%** | **+17.97%** (`regime_4`) |
| `read_traffic` | `15.153063` | `20.050` | **+24.42%** | **+24.43%** (`regime_1`) |
| `false_dispatches` | `0.233574` | `0.295` | **+20.82%** | **+17.20%** (`regime_2`) |
| `quarantine_peak` | `1.258798` | `1.555` | **+19.05%** | **+15.73%** (`regime_3`) |
| `transfer` | `0.434408` | `0.540` | **+19.55%** | **+19.72%** (`regime_3`) |

---

## 6. Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)

1. **Channel Striping, Continuity & 3-Epoch Quarantine (`tests/stream_auditor.cpp` L641–685, `tests/grade.py` L77–106)**: Confirmed exact match to `CONTRACT.md` — panel `p` is assigned channel `d = p % 3`; panel image identity checks both SHA-256 and exact raw `uint32_t` vector equality from `n` through the last key; duplicate panel images within an epoch are rejected across all channels; `U[d,e]` is 0 at `e=0`; `G[d,e] = U[d,e] + U[d,e-1] + U[d,e-2]`; `quarantine_peak` takes `max_{e=0..4}` and `transfer` averages `e=1..4` using exact `fractions.Fraction` against exact inclusive decimals matching the `CONTRACT.md` table.
2. **Pre-Dedup False Dispatches & Exact Integer Threshold (`tests/stream_auditor.cpp` L741–776)**: Confirmed `F` adds `t[j]` for every firing lane `j` whose `K[j]` omits query word `x` before per-bin position deduplication, while `R[q,b]` counts each position at most once per bin via `seen_pos[b] != pos_mark`, and `A[q,b] = (100ULL * C[b] >= uint64_t(D) * y)` with zero floating-point rounding.
3. **Direct Anti-Bypass & Collision Injection (`tests/direct_test.cpp` L329–518)**: Confirmed `direct_test.cpp` verifies 1:1 `buildSingleIBF` invocation on externally constructed layouts and injects collision bits for non-member `WWWWW` into two lanes of panel 0 sharing bin 4, proving `R` reflects injected filter collisions (deduplicated per position) while `A` remains exact (`C=3/5 < 80% => A=0` despite `R=5`).
4. **Workload Contract Compliance (`tests/workloads.py` & Oracle `E_epochs`)**: Verified `validate_and_write_stream` enforces all contract bounds (`B<=512`, `T<=5`, `L in {4,5}`, cohort immutability, collection sizes, query grammar) and actual scored regimes stay well within contract ceilings (`max_E = 3.76M <= 35M`, `sum_E = 18.70M <= 88M`).

---

## 7. Final Decision

All hard-reject gates pass cleanly with zero defects, strong multi-axis control separation (including Round 0 and Round 1 winners and a strong competent heuristic baseline), verified Harbor 0.28.0 receipts (`oracle = 1.0`, `nop = 0.0`), and `15.73%–24.43%` fair oracle headroom across every axis. Approved as **`ready_for_luna`** (`score = 97`).
