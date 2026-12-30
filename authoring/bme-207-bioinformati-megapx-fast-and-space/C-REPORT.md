# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-207-bioinformati-megapx-fast-and-space`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only: `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **95 / 100**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Upstream Repo Grounding

| Requirement | Verified Evidence | Status |
|---|---|---|
| Publication Year `in (2025, 2026)` | `seed_spec.json`: `pub_year = 2026` (*Bioinformatics* `btag134`, DOI `10.1093/bioinformatics/btag134`); linked bioRxiv preprint posted April 19, 2025 (DOI `10.1101/2025.04.14.648734`). | PASS |
| Full-Text `paper.txt` (`>= 14,000` chars) & Valid `paper.pdf` | `authoring/.../paper.txt`: **79,890 chars** (`>= 14,000`). `authoring/.../paper.pdf`: valid PDF 1.5, **13 pages**, 1,082,160 bytes (`pdfinfo` verified). | PASS |
| `PROVENANCE.md` Section/Eq -> Repo Mapping | Maps 6 concrete paper sections/equations/figures (pp. 2–9, Eqs. 1–6, Figs. 1–2, BLOSUM62 extension p. 4) to exact upstream repo paths and line ranges (`src/hibf/hibf_util.cpp`, `src/mutate/sequence.hpp`, `src/mutate/mutate.cpp`, `data/matrix/blosum62`, `src/megax_util/minimiser_hashes.hpp`). | PASS |
| Pinned `upstream-repo/` & `head_sha` | `git -C upstream-repo rev-parse HEAD` returns `dcb1846411ff13291f264df4d6c7f0dcc7c90784`, matching `seed_spec.json` and `PROVENANCE.md`. | PASS |
| Substantive Upstream Source Integration on Critical Path | `environment/src/scores` is byte-identical to `upstream-repo/data/matrix/blosum62`. `environment/src/engine.hpp` directly integrates upstream `AminoAcidsProcessing` (`INDEX_TO_AMINO_ACID`, `CHAR_TO_INT`, `mapCharToIndex`), `qMerizeSequence`, `PairHash`, `MatrixSearchResults`, `Mutate` (`loadMatrix`, `processMatrix`, `scoreGetter`, `calculateQmerScore`, `scoring`), and `HIBF::buildSingleIBF` (with portable 64-lane SplitMix64 `Filter`). `tests/unit_antibypass.cpp` enforces `buildSingleIBF` execution on the critical path (`ctrl2_standalone_bypass = 0.0`). | PASS |

---

## 2. Day-1 Anonymity & Hygiene Audit

- **Agent-visible files scanned**: `instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/Makefile`, `environment/smoke.sh`, `environment/CONTRACT.md`, `environment/src/{engine.hpp,main.cpp,mutate.cpp,hibf_util.cpp,scores}`, plus `solution/{solve.sh,mutate.cpp,hibf_util.cpp}`. No task-root `README.md` exists.
- **Provenance & infrastructure leak grep**: Checked for paper title, `megapx`, authors (`lutfi`, `holstein`, `andreotti`, `muth`), venue (`bioinformatics`), `rki-mf2`, DOIs (`10.1093`, `10.1101`, `btag134`, `648734`), `biorxiv`, `arxiv`, `github.com`, `gitlab.com`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), `labdata`, `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Result**: **0 matches** across all agent-visible files and `solution/`. Only match in `tasks/.../` is `tests/NOTICE` (standard MIT copyright attribution inside non-agent-visible `tests/`).
- **`task.toml` hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and **no `[verifier.environment]`**.
- **Canonical hash hygiene**: `sha256sum -c ../../tests/canonical/sha256sums.txt` inside `environment/src/` passed `OK` for `main.cpp`, `engine.hpp`, and `scores`.
- **Docker hygiene**: No leftover `bme-207` containers or stray verification images.

---

## 3. Real-BME-Systems Authenticity & Container Gate

- **Authentic computational proteomics / bioinformatics engineering**: Implements error-tolerant BLOSUM62 5-mer substitution neighborhood expansion, lossless multi-label interleaved Bloom filter (HIBF) physical layout optimization (biclique cover partitioning + panel packing/sizing), 64-lane SplitMix64 approximate screening, and exact integer confirmation accounting for metaproteomics peptide assignment. Not a JSONL puzzle or generic ML wrapper.
- **Container & resource compliance**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, preserves default `root` user, and copies only local workspace files with zero network access.
  - CPU-only (`gpus = 0`), no `docker-compose.yaml` required.
  - Strict `2304 MiB` (`2.25 GiB <= 3 GiB`) `RLIMIT_AS` enforced per candidate process; Role A measured `291.89 MiB` container peak (`<< 3 GiB`).
  - 100% offline and deterministic (byte-identical double-run under unprivileged `nobody` verified by `unprivileged_determinism`).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Anti-shortcut**: Lossless biclique cover + multi-panel HIBF layout optimization under 6 simultaneously competing resource limits (`storage`, `build_writes`, `read_traffic`, `false_dispatches`, `peak_panel`, `update_fanout`) is a genuine NP-hard systems optimization problem, neither self-fuzzable nor KKT-self-certifiable. `CONTRACT.md` defines exact semantics, framing, and rational caps without leaking any algorithmic recipe.
- **`solution/solve.sh` integrity**: Copies `/solution/{mutate,hibf_util}.cpp` to `/workspace/src/` and runs `make`. Does not read `/tests/`, tamper with canonical files, or cheat.
- **Baseline discrimination (`b-controls/logs/*` verified against `B-REPORT.md`)**:
  - `ctrl1_nop`: `0.0` (`3/23` passed; fails `Mutate` unit test and all 18 cover audits).
  - `ctrl2_standalone_bypass`: `0.0` (`12/28` passed; caught directly by `unit_and_buildSingleIBF_antibypass` with `calls=0` and fails 3 SLA axes).
  - `ctrl3_decoupled_static`: `0.0` (`13/28` passed; fails 12/12 scored batches on storage, writes, peak).
  - `ctrl4_strong_competent` (MinHash 64-perm clustering + flat exact intersection + size-sorted `h=3`): `0.0` (`13/28` passed; fails 12/12 scored batches across all 6 hidden regimes).
  - `ctrl5_super_strong_exact_support` (sampled reciprocal containment + exact support grouping + fanout-weighted sorting + joint `(h, rows)` search + 6-point threshold sweep, without subset-DP retiling): `0.0` (`13/28` passed; fails 11/12 scored batches across all 6 hidden regimes and **4 mean SLA axes simultaneously**: storage `3.0179 > 2.89`, writes `0.7162 > 0.705`, false `0.2109 > 0.210`, fanout `4.9414 > 4.73`).
- **Oracle headroom assessment**:
  - Across the 6 primary 12-batch mean SLAs on Role B's independent hidden suite, the un-tuned oracle achieves **+21.7% average headroom** (`+20.53%` storage, `+14.67%` build writes, `+28.92%` read traffic, `+15.55%` false dispatches, `+17.72%` peak panel, `+32.79%` update fanout) and `+10.17%` to `+31.13%` across the worst-of-12 single-batch maxima. Because all 6 metrics are 100% deterministic functions of the layout and fixed queries (zero host-load timing or stochastic variance), this headroom is robust and fair.
  - Non-blocking minor observation: `solution/mutate.cpp` uses a `static` cache keyed only by `Key`, which is valid per `CONTRACT.md` (one batch / one `L` per process) and passed `unit_antibypass.cpp` cleanly because unit cases had disjoint 5-mers across `L=4` and `L=5`.

---

## 5. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

Three critical hidden verifier assertions were audited directly against `environment/CONTRACT.md`:

1. **BLOSUM62 5-mer expansion & base-20 encoding** (`tests/auditor.cpp:74-108, 223-247`; `tests/unit_antibypass.cpp:12-62`):
   - `AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"` (digits `0..19`, first residue MSB), `*` splits proteins, segments `<5` residues excluded, inclusive score cutoff `score(u, v) >= score(u, u) - L` (`L in {4, 5}`). Verified `src/scores` is symmetric and strictly diagonally dominant (`mat[a][a] > mat[a][b]` for all `a != b`), so per-position non-negative loss pruning in `auditor.cpp` is mathematically exact. Matches `CONTRACT.md` 100%.
2. **Exact integer confirmation `100 * C[q,b] >= D * y` & binary framing** (`tests/auditor.cpp:447-513`):
   - `y = seq.size() - 4`, `A_qb = (100ULL * C_row[b] >= (uint64_t)q_D[q] * y) ? 1u : 0u`, cell value `R_row[b] + 256u * A_qb` (`q` outermost, `b` innermost), followed by `Q` row sums and `B` column sums as little-endian `uint32_t`, checking exact EOF. Edge test `E2_threshold_integer_exact` explicitly exercises integer boundary `600 >= 595` (`D=85, y=7`) vs `600 < 602` (`D=86, y=7`). Matches `CONTRACT.md` 100%.
3. **Exact lossless biclique cover & exact rational SLA limits** (`tests/auditor.cpp:365-445`; `tests/grade.py:34-52, 118-129`):
   - Bitset cover audit checks all `B * 3,200,000` `(bin, key)` pairs with zero sampling (`duplicate`, `spurious`, and `missing` all rejected), `storage_bits <= 800,000,000`, and `F_total` sums `lane.t_cnt` per `(query position, firing lane)` where `key not in lane.words` (preserving position/query multiplicity). All 12 `Fraction` limits in `grade.py` match `CONTRACT.md` verbatim.

---

## 6. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

| Run | Artifact Directory | `reward.txt` | `exception_info` | `reward_valid` | `results.json` Summary | Elapsed |
|---|---|---:|---|---|---|---:|
| `oracle` | `synth/b-verify-jobs/bme-207-bioinformati-megapx-fast-and-space-oracle/bme-207-bioinformati-megapx-fast__ufZXCwJ` | **`1.0`** | `null` | `true` | **28 / 28 passed** (all 8 families + 6 aggregate mean SLAs) | 22.509 s |
| `nop` | `synth/b-verify-jobs/bme-207-bioinformati-megapx-fast-and-space-nop/bme-207-bioinformati-megapx-fast__LCGxhNF` | **`0.0`** | `null` | `true` | **3 / 23 passed** (fails `unit_and_buildSingleIBF_antibypass`, all 6 edge cases, all 12 scored batches) | 11.266 s |

- Both trials share identical `task_checksum = b59df9bcba3cc95deca3b4d1d100ed94452f8b9fa142fd5da92ff10e89f5293e`, executed strictly after the latest task file modification (`tests/workloads.py` at `17:15:24.114+08`, oracle started `17:15:24.834+08`).

---

## Verdict

All mandatory authenticity, paper/repo grounding, anonymity, fairness, ground-truth soundness, baseline discrimination, and native Harbor 0.28.0 receipt checks pass with zero defects. **Approved as `ready_for_luna` (score 95/100).**
