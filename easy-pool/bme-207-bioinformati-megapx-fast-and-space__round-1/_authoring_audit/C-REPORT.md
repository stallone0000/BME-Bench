# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 1 — Post-Repair)

- **Task ID**: `bme-207-bioinformati-megapx-fast-and-space`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU-only: `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: `0` (both Round-1 pre-repair fairness/contract-compliance defects in `tests/` are verified resolved, with fresh post-repair native Harbor 0.28.0 `oracle=1.0` and `nop=0.0` receipts)

---

## 0. Verification of Prior Role C Repair Items

Both blocking defects flagged in the prior Round-1 Role C audit (`score 76/100`) were independently verified fixed in `tasks/bme-207-bioinformati-megapx-fast-and-space/tests/`:

1. **`tests/workloads.py` (`E8_cross64_consecutive_refresh`, lines 525 & 538 + validators lines 20–33, 185–204, 480–498)**:
   - Invalid non-alphabet tokens `"A*BC*DEFG"` (`'B'`) and `"XY*ZW"` (`'X'`, `'Z'`) were replaced with contract-valid `<5`-aa-only tokens `"A*CD*EFGH"` and `"AC*DF"` strictly over `ACDEFGHIKLMNPQRSTVWY`.
   - `validate_token()` and `validate_query()` assertions now run in both `write_batch()` and `epoch()` across all 3 source banks, merged collections, and queries for all 10 edge streams and all 6 scored streams.
2. **`tests/unit_antibypass.cpp` (`valid_cases`, lines 163–178)**:
   - All 14 direct `Mutate::mutateSingleSequenceHashes` unit tests are now strictly restricted to `CONTRACT.md`'s domain `L in {4, 5}`, alternating `L=4` and `L=5` on identical sequences (`"AAAAA*WW*YYYYY"` at `4 -> 5 -> 4`, plus `"IIIII*LLLLL"`, `"ACDE*FGHI*KLMN*P"`, `"MPEPTIDEK*MPEPTIDEK"`, and `"WCHPY*ASVIL"` at both `4` and `5`) to enforce `L`-aware caching without trapping contract-compliant solvers outside `{4, 5}`.
3. **Fresh post-repair Harbor 0.28.0 receipts**: Both `oracle` (`1.0`, `28/28`) and `nop` (`0.0`, `2/20`) were re-executed after the final edits to `tests/` (`18:43:31 +0800`), producing matching `task_checksum = bcedea1ca1149fea425d6a06835585205c98905e42560718f4641c4e0f4a9c72`.

---

## 1. Strict Full-Text 2025–2026 Paper & Upstream Repo Grounding

| Requirement | Verified Evidence | Status |
|---|---|---|
| Publication Year `in (2025, 2026)` | `seed_spec.json`: `pub_year = 2026` (*Bioinformatics* `btag134`, DOI `10.1093/bioinformatics/btag134`); linked April 19, 2025 bioRxiv preprint (DOI `10.1101/2025.04.14.648734`). | PASS |
| Full-Text `paper.txt` (`>= 14,000` chars) & Valid `paper.pdf` | `authoring/.../paper.txt`: **79,890 chars** (`>= 14,000`). `authoring/.../paper.pdf`: valid PDF 1.5, **13 pages**, 1,082,160 bytes (`pdfinfo` verified). | PASS |
| `PROVENANCE.md` Section/Eq -> Repo Mapping | Maps 6 concrete paper sections/equations/figures (pp. 2–9, Eqs. 1–6, Figs. 1–2, BLOSUM62 extension p. 4) to exact upstream repo paths and line ranges (`src/hibf/hibf_util.cpp`, `src/mutate/sequence.hpp`, `src/mutate/mutate.cpp`, `data/matrix/blosum62`, `src/megax_util/minimiser_hashes.hpp`). | PASS |
| Pinned `upstream-repo/` & `head_sha` | `git -c safe.directory='*' rev-parse HEAD` returns `dcb1846411ff13291f264df4d6c7f0dcc7c90784`, matching `seed_spec.json` and `PROVENANCE.md` cleanly. | PASS |
| Substantive Upstream Source Integration on Critical Path | `environment/src/scores` is byte-identical (`cmp -s`) to `upstream-repo/data/matrix/blosum62`. `environment/src/engine.hpp` directly integrates upstream `AminoAcidsProcessing`, `qMerizeSequence`, `PairHash`, `MatrixSearchResults`, `Mutate` (`loadMatrix`, `processMatrix`, `scoreGetter`, `calculateQmerScore`, `scoring`), and `HIBF::buildSingleIBF` (portable 64-lane SplitMix64 `Filter`). Role B's `ctrl2_standalone_bypass` failed with `0.0` (caught by `unit_and_buildSingleIBF_antibypass` filter-perturbation injection). | PASS |

---

## 2. Day-1 Anonymity & Hygiene Audit

- **Agent-visible & solution files scanned**: `instruction.md`, `task.toml`, `environment/{Dockerfile,Makefile,smoke.sh,CONTRACT.md}`, `environment/src/{engine.hpp,main.cpp,mutate.cpp,hibf_util.cpp,scores}`, and `solution/{solve.sh,mutate.cpp,hibf_util.cpp}`. No task-root `README.md` exists.
- **Provenance & infrastructure leak scan**:
  - Deep case-insensitive regex grep for paper title, `megapx`, `mega-px`, `megax`, authors (`lutfi`, `holstein`, `andreotti`, `muth`), venue (`bioinformatics`), `rki-mf2`, `seqan`, DOIs (`btag134`, `648734`, `10.1093`, `10.1101`), `biorxiv`, `arxiv`, `github`, `gitlab`, `https?://`, `blosum`, `copyright`, `license`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), `labdata`, `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`) returned **0 matches** across all agent-visible files and `solution/`.
  - Infrastructure/local-path grep across the entire `tasks/bme-207-bioinformati-megapx-fast-and-space/` tree (including `tests/`) returned **0 matches**.
  - Only attribution file inside `tasks/` is `tests/NOTICE` (MIT license notice, outside the agent-visible public image).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 720.0`, and **no `[verifier.environment]`**.
- **Canonical hash & file parity**: `sha256sum -c tests/canonical/sha256sums.txt` inside `environment/src/` passed `OK` and `cmp -s` confirmed byte identity for `main.cpp`, `engine.hpp`, and `scores`.
- **Docker hygiene**: No stray `bme-207` containers or images.

---

## 3. Real-BME-Systems Authenticity & Container Gate

- **Authentic computational proteomics / bioinformatics engineering**: Genuine C++20 live-publication peptide screening engine implementing BLOSUM62 error-tolerant 5-mer expansion, multi-source accession refresh/withdrawal, lossless biclique-cover HIBF partitioning, 64-lane SplitMix64 approximate screening, exact integer confirmation, and two-epoch immutable panel quarantine retention across 5 simultaneously competing systems cost axes. Not an offline JSONL puzzle and not a generic ML wrapper.
- **Container & resource compliance**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, and copies only local workspace files with zero network calls.
  - CPU-only (`gpus = 0`), 100% offline deterministic, enforces `RLIMIT_AS = 2304 MiB` (`2.25 GiB <= 3 GiB`) and `RLIMIT_FSIZE = 0` under unprivileged `nobody`.
  - `solution/solve.sh` only copies `/solution/{mutate,hibf_util}.cpp` to `/workspace/src/` and runs `make`; zero `/tests/` access or cheating.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Anti-shortcut**: Multi-source live-publication lossless biclique cover + HIBF layout sizing under 5 simultaneously competing axes (`storage`, `build_writes`, `read_traffic`, `false_dispatches`, `quarantine_peak`) is neither self-fuzzable nor KKT-self-certifiable; `CONTRACT.md` leaks no algorithm recipes.
- **Fairness & oracle headroom (verified directly from Oracle `results.json`)**:
  - Active storage: `3.446820 / 4.29` (**19.65%** pooled headroom; regime max `3.538875 / 4.38`, **19.20%**).
  - Build writes: `0.903939 / 1.12` (**19.29%** pooled headroom; regime max `0.928075 / 1.15`, **19.30%**).
  - Read traffic: `11.743191 / 14.0` (**16.12%** pooled headroom; regime max `12.350000 / 14.3`, **13.64%**).
  - False dispatches: `0.203012 / 0.248` (**18.14%** pooled headroom; regime max `0.218149 / 0.253`, **13.77%**).
  - Quarantine peak: `1.654566 / 2.03` (**18.49%** pooled headroom; regime max `1.713976 / 2.08`, **17.60%**).
  - All 5 pooled continuous SLAs have `>= 15%` deterministic headroom (`16.12%–19.65%`), zero host-load microbenchmarks (runtime excluded from cost formulas), and `7.76x` verifier timeout margin (`92.738 s` vs `720.0 s`).
- **Wrong-control & Round-0 winner discrimination (verified directly from `authoring/.../b-controls-r1/logs/*/results.json`)**:
  - `ctrl1_nop`: `2/20` passed -> **`0.0`**.
  - `ctrl2_standalone_bypass`: `19/28` passed (fails `unit_and_buildSingleIBF_antibypass` filter-perturbation + `build_writes` & `false_dispatches` 6/6) -> **`0.0`**.
  - `ctrl3_decoupled_static`: `20/28` passed (fails `build_writes` `2.000 > 1.15` & `quarantine_peak` `8.022 > 2.08` across 6/6 regimes) -> **`0.0`**.
  - `ctrl4_r0_winner` (Round-0 winning strategy): `21/28` passed (fails `quarantine_peak` `6.206 > 2.08` across 6/6 regimes) -> **`0.0`**.
  - `ctrl5_strong_competent`: `20/28` passed (fails `read_traffic` `16.706 > 14.3`, `false_dispatches` `1.315 > 0.253` across 6/6 regimes, and `quarantine_peak` max) -> **`0.0`**.
  - `ctrl6_super_strong`: `18/28` passed (fails 4 of 5 competing axes across 6/6 regimes) -> **`0.0`**.

---

## 5. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **Exact quarantine retention & panel image identity** (`tests/grade.py:34-35, 134-186`): Verified `MEAN_LIMITS` (`4.29, 1.12, 14.0, 0.248, 2.03`) and `SINGLE_LIMITS` (`4.38, 1.15, 14.3, 0.253, 2.08`) use exact `Fraction` arithmetic matching `CONTRACT.md`. `panel_img` hashes exact contiguous binary panel certificates, rejects duplicates within an epoch, enforces `U[-1]=U[0]=0`, `quarantine = U[e] + U[e-1]` with non-cancellable retirement, and reduces via `max(quarantine / E)` across all 5 epochs. Matches `CONTRACT.md` 100%.
2. **Exact lossless cover, false dispatches & confirmation** (`tests/auditor.cpp:395-560`): Verified full `3,200,000 × B` bitset exact cover check (rejecting duplicate, spurious, or missing `(bin, key)` pairs), `storage_bits <= 800,000,000`, `F_total` summing `lane.t_cnt` per observed window position for every firing lane lacking `key` prior to evidence deduplication, `R >= C`, and exact integer call `100ULL * C_row[b] >= (uint64_t)q_D[q] * y`. Matches `CONTRACT.md` 100%.
3. **Input alphabet, contract envelope & direct-call domain** (`tests/workloads.py:20-33, 185-204, 480-498, 525, 538`; `tests/unit_antibypass.cpp:163-178`): Verified strict `ACDEFGHIKLMNPQRSTVWY` alphabet validation on every generated token and query across all 10 edge streams and 6 scored streams, and strict `L in {4, 5}` domain in all 14 direct `Mutate` unit cases with `4 <-> 5` alternation on identical sequences. Matches `CONTRACT.md` 100%.

---

## 6. Verified Native Harbor 0.28.0 Receipts (Post-Repair)

| Run | Artifact Directory | `reward.txt` | `exception_info` | `results.json` Summary | Elapsed |
|---|---|---:|---|---|---:|
| `oracle` | `synth/b-verify-jobs/bme-207-bioinformati-megapx-fast-and-space-oracle/bme-207-bioinformati-megapx-fast__Vf6JkSe` | **`1.0`** | `null` | **28 / 28 passed** (all 9 families) | 92.738 s |
| `nop` | `synth/b-verify-jobs/bme-207-bioinformati-megapx-fast-and-space-nop/bme-207-bioinformati-megapx-fast__TSNBGAB` | **`0.0`** | `null` | **2 / 20 passed** | 11.460 s |

- Both runs share identical `task_checksum = bcedea1ca1149fea425d6a06835585205c98905e42560718f4641c4e0f4a9c72` and completed (`18:45:41` / `18:46:13 +0800`) strictly after the final task modification (`18:43:31 +0800`).

---

## Verdict

**`ready_for_luna` (score 96/100, 0 defects)**. All authenticity, paper/repo grounding, anonymity, contract fairness, baseline/Round-0-winner discrimination, ground-truth spot-check, and native Harbor 0.28.0 receipt gates pass cleanly.
