# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

**Task ID:** `bme-223-naturecommun-cell-cycle-dependent`  
**Theme / Stack:** `T05_CSB` / `compbio-gpu`  
**Verdict:** **`ready_for_luna`**  
**Audit Score:** **`96 / 100`**  
**Real Defects Found:** **`0`**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

| Check | Evidence Verified on Disk | Status |
|---|---|---|
| Publication year in `{2025, 2026}` | `seed_spec.json` (`pub_year: 2025`, *Nature Communications* 16, 3033, DOI `10.1038/s41467-025-58245-z`) | PASS |
| `paper.pdf` exists & valid PDF | `authoring/.../paper.pdf` -> valid PDF v1.5, 5.6 MiB (`5,826,777` bytes), 25 pages, title *"Cell-cycle dependent DNA repair and replication unifies patterns of chromosome instability"* | PASS |
| `paper.txt` exists & `>= 14,000` chars | `authoring/.../paper.txt` -> `90,521` bytes | PASS |
| `PROVENANCE.md` section-to-code mapping | Maps §2 Figs. 1–4 & 6 and §4 pp. 13–17 (Eqs. 1–5) directly to `src/breakpoint.hpp`, `src/adjacency.hpp`, `src/path.hpp`, `src/genome.hpp`, `src/cell.hpp`, `src/clone.hpp`, `src/sim_sv.cpp`, `data/hg38_size.tsv`, and `script/abc/abc_smc_*.jl` | PASS |
| `upstream-repo/` exists & exact `head_sha` | `git rev-parse HEAD` == `abf15184551167449d3770e5d84dd2122c090fbc` (exact match to `seed_spec.json` and `PROVENANCE.md`) | PASS |
| Substantive upstream code on critical path | `environment/path.hpp` directly integrates and adapts `breakpoint`, `adjacency`, `get_adjacency_ID`, `path`, `update_path_by_adj`, `set_path_type`, and `Genome::get_derivative_genome` from `upstream-repo/src/{breakpoint,adjacency,path,genome}.hpp`; used directly by `main.cpp` and `genome.cpp`. Standalone prior-only bypass (`ctrl_bypass`) fails with `0.0` (1/14 gates). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Regex scan across `tasks/bme-223-naturecommun-cell-cycle-dependent/`** (covering `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**`):
  - **0 matches** for paper title, authors (`Bingxin`, `Winnall`, `Barnes`), venue (`Nature Communications`), DOI/preprint IDs (`10.1038`, `10.1101`, `s41467`, `574048`, `bioRxiv`, `arXiv`), or repository/external URLs (`ucl-cssb`, `cin_sv`, `github.com`, `gitlab.com`, `http://`, `https://`).
  - **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`environment/LICENSE`**: Preserves MIT terms with anonymized copyright attribution pointer (`Copyright notice accompanies this source in the distribution attribution file.`).
- **`task.toml`**: Confirmed `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Clean-copy integrity**: `cmp -s` confirmed `environment/main.cpp == tests/clean_main.cpp` and `environment/path.hpp == tests/clean_path.hpp` byte-for-byte.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene Gate (PASS)

- **Authentic Systems Biology & Statistical Inference Engine**: Grounded in a genuine cell-cycle-dependent chromosome instability model: G1 derivative genome decomposition via oriented interval-adjacency graph walks, S-phase sister fusion of free broken ends, dicentric bridge rupture site & direction localization, inseparable linear acentric segregation, independent G1 ecDNA circle segregation (`1/4, 1/2, 1/4`), and chromosome-level haplotype phase flips under paired-daughter total & contrast dosage assays. Neither a toy JSONL puzzle nor a black-box `model.fit()` wrapper.
- **Dockerfile & Resource Constraints**:
  - `environment/Dockerfile` uses authorized base image `FROM bmebench-base-compbio-gpu:arm64`, preserves default `root` user, and pins `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
  - 100% offline, CPU-only (`gpus = 0`), deterministic (`F14_determinism_gate` verifies byte-identical stdout across repeated runs), and strictly bounded (`ulimit -v 2097152` = 2 GiB address space, `ulimit -f 131072` = 64 MiB, well under the `<= 3 GiB` RAM+VRAM ceiling).
- **Oracle Integrity (`solution/solve.sh`, `model.inc`, `marginal.inc`)**: Pure C++17 bucket-elimination exact inference over the pairwise/quadratic assay log-likelihood built from `g.paths`, `g.bp`, `g.intervals`, `g.sites`, and `g.windows`. Zero reads of `/tests/`, zero shortcuts, zero nondeterminism.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Non-Trivial / Non-Self-Fuzzable**: Solving across translocated multi-chromosome components with bimodal phase ambiguity and inter-homolog window cancellation requires exact joint marginalization (e.g., variable elimination / junction tree) coupled to the exact oriented graph traversal. `CONTRACT.md` specifies the physical generative model, assay equations, bounds, and scoring rules cleanly without leaking an algorithm recipe.
- **Strong Baseline Discrimination (Verified in `authoring/.../b-controls/results/*.json`)**:
  - `ctrl_nop` (untouched starter): **0.0** (0/14 gates)
  - `ctrl_bypass` (prior-only ignoring `g.paths` walk): **0.0** (1/14 gates; fails all 12 panels + pooled)
  - `ctrl_decoupled` (uses `g.paths`, ignores phase flips & multi-path overlap): **0.0** (1/14 gates)
  - `ctrl_strong_mfvi` (multi-start damped MFVI with exact quadratic ELBO): **0.0** (6/14 gates; fails 7 panels + pooled on all 5 metrics)
  - `ctrl_strong_indep_chr` (exact per-chromosome Junction Tree ignoring cross-chr translocations): **0.0** (9/14 gates; fails 4 panels + pooled on 3 metrics)
  - `ctrl_strong_map` (exact joint Junction Tree emitting hard MAP): **0.0** (5/14 gates; fails 8 panels + pooled on 3 metrics)
  - `ctrl_strong_lbp` (Damped Sum-Product Loopy BP on exact factor graph): **0.0** (12/14 gates; fails `p04_translocation_phase_transfer` + pooled on `linear_acentric` & `homolog_dosage`)
  - `ref_exact` (Role B's blind independent Junction Tree): **1.0** (14/14 gates; matches Role A's oracle to 8 significant digits on all 5 pooled and max-panel metrics).
- **Fair Headroom & Non-Flakiness**: All 10 continuous metrics have `>= 18.8%` oracle headroom (`18.8%–44.1%` pooled; `19.6%–35.2%` max-panel). No speed score; 45s per-panel timeout vs `0.03–0.25s` oracle runtime (`1.09s` total across 5,760 calls; `9.33s` total verifier wall time vs `600s` timeout).

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts (PASS)

| Job | Path | `reward.txt` | `exception_info` | `task_checksum` | Gate Summary |
|---|---|---:|---|---|---|
| **Oracle** | `synth/b-verify-jobs/bme-223-naturecommun-cell-cycle-dependent-oracle/bme-223-naturecommun-cell-cycle__3ctQeey` | `1.0` | `null` (`reward_valid: true`) | `4bf2ef8a...bb9b68b9` | `14/14` pass (`5,760` calls, `1.09s` candidate, `9.33s` verifier) |
| **Nop** | `synth/b-verify-jobs/bme-223-naturecommun-cell-cycle-dependent-nop/bme-223-naturecommun-cell-cycle__yNX2W43` | `0.0` | `null` (`reward_valid: true`) | `4bf2ef8a...bb9b68b9` | `0/14` pass (`eof_at_call_0_row_0` across all 12 panels) |

- All files under `tasks/bme-223-naturecommun-cell-cycle-dependent/` have modification timestamps (`<= 2026-12-30 19:03:45 +08`) strictly preceding both Harbor runs (`19:07:30` and `19:07:58 +08`), confirming zero post-verification drift.

---

## 6. Direct Ground-Truth Spot-Checks (`tests/verify_engine.cpp` vs `environment/CONTRACT.md`)

1. **Inverted Bridge Distal Cut & Centromere Placement**:
   - `CONTRACT.md`: Decreasing interval distal portion includes `after` and extends to `lo` (`[lo, after]`); increasing starts at `after+1` and extends to `hi` (`[after+1, hi]`); candidate bridge sites are strictly distal to the centromere.
   - `tests/verify_engine.cpp` (lines 626–637, 899–903): For centromeric step `t == t_cent`, increasing sets `alo = max(alo, ch.last)` (so `[after+1, hi]` lies strictly past `ch.last`) and decreasing sets `ahi = min(ahi, ch.first - 1)` (so `[lo, after]` lies strictly before `ch.first`); distal overlap uses `[st.after + 1, itv.hi]` when `iv_inc[iv]` (`u < v`) and `[itv.lo, st.after]` otherwise. Exact match to `CONTRACT.md` and `solution/model.inc`.
2. **Assay Likelihood, Homolog Dosage MSE & Inclusive Ceilings**:
   - `CONTRACT.md`: `total ~ N(u+v, st^2)`, `contrast ~ N(s*(u-v), sc^2)` (`s = +1` normal, `-1` flipped); Brier loss unnormalized by row length, averaged per group per call; homolog dosage MSE over all `2W` `(u, v)` values before assay phase; inclusive ceilings `{0.279, 0.0355, 0.0765, 0.032, 0.0343}` pooled and `{0.346, 0.0508, 0.112, 0.0535, 0.049}` per-panel.
   - `tests/verify_engine.cpp` (lines 31–32, 991–1000, 1138–1168, 1281–1294): Exact algebraic match on every equation, averaging hierarchy, probability validation (`[0, 1]`, `|sum - 1| <= 1e-7`, no trailing tokens), and inclusive ceiling comparison (`>` fails, `<=` passes).
3. **Domain Bounds & Path-Walk Consistency**:
   - `tests/verify_engine.cpp` enforces `C in [1, 10]`, `length <= 250,000,000`, `N in [2, 200]`, `J <= N`, `1..4` sites per bridge (`K <= 80`, deduplicated), `W in [1, 200]`, `weight in [0.1, 2.0]`, `flip in [0.1, 0.5]`, `st, sc in [0.05, 10.0]`, all three path classes present in every scored call, and constructs derivative paths through `clean_path.hpp`'s `get_derivative_genome(joins)` (guaranteeing every bridge starts at its telomeric node with `p.type == PTEL` and `p.n_centromere == 1`).

---

## 7. Score Breakdown (`96 / 100`)

- **Paper + Upstream Repo Grounding & Substantive Integration:** 25 / 25
- **Anonymity & Cleanliness:** 20 / 20
- **Real-BME-Systems Authenticity & Container Hygiene:** 20 / 20
- **Verifier Soundness, Fairness & Strong-Baseline Discrimination:** 21 / 25 (minor observation only, non-defect: `p04` alone breaks Loopy BP, though 3 other strong baselines fail 4–8 panels each and pooled SLAs fail across multiple axes)
- **Harbor Receipts & Determinism:** 10 / 10

**Final Decision:** Approve **`ready_for_luna`** immediately.
