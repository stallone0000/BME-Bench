# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-223-naturecommun-cell-cycle-dependent` (Round 1)

**Verdict**: **`ready_for_luna`** | **Score**: **`96 / 100`** | **Defects**: **`0`**

---

## 1. Strict 2025–2026 Full-Text Paper + Official Upstream Repo Grounding

- **Paper metadata (`seed_spec.json`)**: `pub_year = 2025`, *Nature Communications* (`10.1038/s41467-025-58245-z`), theme `T05_CSB`, stack `compbio-gpu`.
- **Full-text artifacts on disk**:
  - `authoring/bme-223-naturecommun-cell-cycle-dependent/paper.txt`: **90,521 bytes** (`>= 14,000` chars required).
  - `authoring/bme-223-naturecommun-cell-cycle-dependent/paper.pdf`: valid **25-page PDF** (5,826,777 bytes, verified via `pdfinfo`).
- **Official upstream repo (`upstream-repo/`)**:
  - Exists at `https://github.com/ucl-cssb/cin_sv` with exact verified `HEAD = abf15184551167449d3770e5d84dd2122c090fbc`.
  - `PROVENANCE.md` maps concrete paper sections, figures, and equations (§2 Figs. 1–4 & 6; §4 Eqs. (1)–(5), pp. 13–17) to upstream source files and symbols (`src/breakpoint.hpp`, `src/adjacency.hpp::get_adjacency_ID`, `src/path.hpp::update_path_by_adj`, `src/genome.hpp::{set_path_type, get_derivative_genome, duplicate_path_fusion, get_cn_bin}`, `src/cell.hpp::{sphase_g2, mitosis, distribute_path_random, segregate_polycentric}`), all verified present in `upstream-repo/src/`.
- **Critical-path source integration**:
  - `environment/path.hpp` embeds the authentic trimmed C++ derivative-chromosome interval/junction graph engine (`breakpoint`, `adjacency`, `get_adjacency_ID`, `path`, `update_path_by_adj`, `set_path_type`, `get_derivative_genome`).
  - `environment/main.cpp` keeps raw `joins` local to `main()` and invokes `g.get_derivative_genome(joins)` before passing `const Genome& g` to `infer(g)`. `tests/test.sh` enforces byte-identical `main.cpp` and `path.hpp` against `tests/clean_main.cpp` and `tests/clean_path.hpp`, blocking bypasses (`ctrl2_bypass = 0.0`, `0/45`).

---

## 2. Day-1 Anonymity, Provenance & Infrastructure Hygiene Check

- **Agent-visible leak scan** (`instruction.md`, `task.toml`, `environment/**`):
  - **Zero** paper title, author names (`Bingxin`, `Lu`, `Winnall`, `Cross`, `Barnes`), venue (`Nature Communications`), DOI (`10.1038`, `s41467`), preprint/arXiv/bioRxiv ID (`2024.01.03`, `574048`), or repository URLs (`github.com`, `gitlab.com`, `ucl-cssb`, `cin_sv`).
  - `environment/LICENSE` retains the MIT license text with anonymized attribution pointing to the restricted attribution file outside the task directory.
- **Full task directory infra/privacy scan** (`tasks/bme-223-naturecommun-cell-cycle-dependent/**`):
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Zero** symlinks or archive files; all 10 SHA-256 digests in `PUBLIC-HANDOFF.md` verified `OK`.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `category = "T05_CSB"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.
- **Docker cleanliness**: No orphaned `bme-223` containers or temporary verification images remain on the host.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic domain computation**: C++17 computational systems biology / cancer genomics derivative-chromosome lineage reconstruction across 3 mitotic divisions — modeling breakage-fusion-bridge (BFB) sister-chromatid fusion with recursive inverted fold-backs (`R = U V -> U` or `R + reverse(V)`), 64-bit cumulative physical arm lengths, differential acentric segregation (`u = 2` fused linear acentrics with 10 histories vs `u = 1` G1 ecDNA circles with 35 histories), exact base-pair window overlap dosage integration, paired early copy-number + phased allelic contrast assay, and two late single-cell/subclone log-depth + 1-copy-background allelic contrast libraries with latent phase switching `(e, l)` and a global sample-order permutation `H`.
- **Container & resource compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, and runs 100% offline deterministically within `RLIMIT_AS = 2 GiB` (`<= 3 GiB`) and `RLIMIT_FSIZE = 64 MiB`.
- **Zero-cheat oracle**: `solution/solve.sh` only concatenates `/solution/model.inc` and `/solution/marginal.inc` into `/workspace/genome.cpp`; it never accesses `/tests/` or external state.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Non-triviality & anti-shortcut**: Not a tiny exact-output puzzle or convex KKT problem; requires exact coupled probabilistic inference over nonlinear multi-way factors (overlapping homolog windows, cross-chromosome translocations, phase pairs `(e, l)`, and global late-library swap `H`) scored by strictly proper Brier losses and implied retained-dosage MSE across 12,000 hidden calls (6 panels × 2,000 calls). `CONTRACT.md` specifies the complete generative model, observation equations, indexing, and 35 ceilings without leaking any closed-form inference algorithm recipe.
- **Fairness & headroom**: Every tested convention, invariant, metric formula, and threshold is explicitly derivable from `instruction.md` + `environment/CONTRACT.md`. Across all 35 ceiling cells on the native Harbor oracle run, minimum headroom is **`16.69%`** (`inversions_circle`: `0.447951` vs `0.5377`) and all 28 Brier cells sit in `16.69%–24.67%` (`>= 15%` everywhere). No host-load microbenchmarks; slowest panel took `2.28 s` vs `65 s` limit (`19.66 s` total verifier vs `600 s` = `30.5×` margin).
- **Verified Role B discrimination controls (`b-controls/r1_results/`)**:
  - `ctrl1_nop` (starter `genome.cpp`): **`0.0`** (`2/45`, fails 8/9 families).
  - `ctrl2_bypass` (driver tampering): **`0.0`** (`0/45`, rejected at `integrity_and_build`).
  - `ctrl3_decoupled` (tandem duplication instead of fold-back inversion, fixed `H=0`, decoupled): **`0.0`** (`10/45`, fails all 7 scored families and all 35 ceiling cells).
  - `ctrl4_strong_mfvi` (inspected source: bug-free 3-division physics, 64-bit fold-backs, exact likelihoods, exact ELBO-weighted global `H` mixture + 25-iter damped MFVI): **`0.0`** (`26/45`, fails **all 7 scored families**, 19/35 ceiling cells).
  - `ctrl5_r0_1div` (inspected source: archived Round-0 winning 1-division exact inference strategy lifted via Markov prior to cycles 2–3 and `l|e`): **`0.0`** (`10/45`, fails all 7 scored families and all 35 ceiling cells).

---

## 5. Verified Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check

- **Timestamp consistency**: Latest file modification in `tasks/bme-223-naturecommun-cell-cycle-dependent/` is `2026-12-30 19:49:54 +0800`; both Harbor trials ran cleanly afterward (`19:54:40` and `19:55:18 +0800`).
- **Harbor `oracle`** (`synth/b-verify-jobs/bme-223-naturecommun-cell-cycle-dependent-oracle/bme-223-naturecommun-cell-cycle__pnK4zpM`):
  - `verifier/reward.txt` = **`1.0`**, `result.json` `exception_info: null`, `verifier_result.rewards.reward = 1.0`.
  - `verifier/results.json`: **`45 / 45` passed** across all 9 families (`integrity_and_build` 2/2, `boundary_and_stability` 1/1 [10 adversarial calls], `inversions` 6/6, `translocation_relay` 7/7 [byte-identical repeat verified], `homolog_cancellation` 6/6, `circles` 6/6, `multiple_chromosomes` 6/6, `mixed` 6/6, `pooled` 5/5).
- **Harbor `nop`** (`synth/b-verify-jobs/bme-223-naturecommun-cell-cycle-dependent-nop/bme-223-naturecommun-cell-cycle__n4c4wvE`):
  - `verifier/reward.txt` = **`0.0`**, `result.json` `exception_info: null`, `verifier_result.rewards.reward = 0.0`.
  - `verifier/results.json`: **`2 / 45` passed** (`integrity_and_build` 2/2; fails `boundary_and_stability` and all 7 scored families with clean `unexpected EOF` format rejection).
- **Direct Ground-Truth Spot-Checks (`tests/grader.cpp` vs `environment/CONTRACT.md` & `solution/model.inc`)**:
  1. **Proximal boundary (`b = 0`) & reversed centromeric traversal**: `grader.cpp` computes `st.after - ch.last` (increasing) and `(ch.first - 1) - st.after` (decreasing), matching `CONTRACT.md` ("through base `after` for increasing traversal, or through base `after+1` for decreasing traversal") and `solution/model.inc` (`l - x` vs `x - l + 1`) identically.
  2. **Recursive fold-back inversion & 64-bit arm length**: `apply_fold` in `grader.cpp` splits `R = U V` (`|U| = b`), returns `U` for bit `0` and `R + reverse(V)` (reversing segment order and `dir`) for bit `1`, and uses `int64_t` throughout (`L * q_t / 100`), matching `CONTRACT.md` and `solution/model.inc::split`; boundary call 4 explicitly exercises `L_3 = 2.738e9 > 2^31 - 1`.
  3. **Nonlinear late assay & `H` permutation**: `grader.cpp` assigns `B_2 = 2 d(1,h) - d(2,h)` to slot `H` and `A_3 = d(3,h)` to slot `1-H` with means `ln((1+a+b)/3)` and `(-1)^l (a-b)/(1+a+b)` and shared late phase `l`; `solution/model.inc` computes `log1p((u+v)/3)` and `(u-v)/(3+u+v)` on baseline-shifted `(u,v)` with `(t-1)^h` slot indexing — algebraically identical.
  4. **Retained dosage MSE & `smoke.txt` schema**: `grader.cpp` computes implied expected dosage by summing `base_d` plus probability-weighted path contributions across all `6W` `(window, cycle, homolog)` entries; `smoke.txt` path decomposition yields `[8, 10, 8, 10, 35, 4]`, matching `smoke.py` exactly.

---

## 6. Final Decision

Approved as **`ready_for_luna`** with score **`96 / 100`** and **0 defects**.
