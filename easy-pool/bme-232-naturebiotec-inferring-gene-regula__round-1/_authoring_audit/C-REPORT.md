# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-232-naturebiotec-inferring-gene-regula` (Round 1)

- **Task ID**: `bme-232-naturebiotec-inferring-gene-regula`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`)
- **Audit Decision**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Real Defects**: **`0`**

---

## 1. Strict 2025–2026 Paper & Official Repository Verification — PASS

| Requirement | Verified Evidence | Status |
|---|---|---|
| Publication year in `{2025, 2026}` | `seed_spec.json`: `pub_year = 2025` (Nature Biotechnology, 2025 issue; DOI `10.1038/s41587-024-02182-7`, online 12 April 2024; local Research Square preprint `10.21203/rs.3.rs-3236310/v1` explicitly points to the same Version of Record). | PASS |
| `paper.txt` exists (`>= 14,000` chars) | Exists via valid symlink to prefetched file: **91,482 bytes / 3,892 lines**. | PASS |
| `paper.pdf` exists (valid PDF) | Exists via valid symlink: `PDF document, version 1.7, 24 page(s)` (19 MB, verified via `file -L`). | PASS |
| `PROVENANCE.md` mapping | Explicitly maps paper sections/lines (Fig. 1, Results 490–546, Methods 2354–2751, PBMC pseudo-bulks 2885–2902) to upstream repo files (`LINGER_tr.py` `Net` 23–42, `EWC` 45–52, `graph` 86–97; `LL_net.py` `cosine_similarity_0` 46–48, `get_TF_RE` 105–130, `cis_shap`/`trans_shap` 622–684; `pseudo_bulk.py`), and transparently documents the Round 1 inverse-problem benchmark extensions. | PASS |
| `upstream-repo/` & exact `head_sha` | `git -c safe.directory='*' -C upstream-repo rev-parse HEAD` = `17dd9c17d0f18dd613f96549fdaee8b8fcd07a9b`, matching `seed_spec.json` and `PROVENANCE.md` verbatim. | PASS |
| Substantive critical-path upstream integration | Line-by-line inspection confirmed `environment/transfer.py` directly integrates `Net`, `EWC`, and normalized motif Laplacian `graph` from `LINGER_tr.py`, and `environment/edges.py` directly integrates `cosine_similarity_0` and `network` from `LL_net.py`. Both immutable prefixes are SHA-256 verified (`prefix_transfer.py`, `prefix_edges.py`), runtime fidelity is checked (`supplied_functions_fidelity`), and `control_2_standalone_bypass` fails **`0.0`** (`10/44`, 7 failed families). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS

- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/transfer.py`, `environment/edges.py`, `environment/smoke.py`, `environment/LICENSE`):
  - Full case-insensitive regex audit confirmed **zero** leaks of paper title, authors (`Qiuyue Yuan`, `Zhana Duren`), venue (`Nature Biotechnology`), DOI (`10.1038`, `10.21203`), preprint IDs (`rs-3236310`, arXiv/bioRxiv), or GitHub/GitLab/web URLs.
  - `environment/LICENSE` is a verbatim byte-for-byte copy of `upstream-repo/code/lingergrn-1.106/LICENSE`, retaining the required MIT copyright notice with project-only holder (`Copyright (c) [2023] [LINGER]`) and zero author/paper/venue/DOI/URL info.
- **Entire task directory (`tasks/bme-232-naturebiotec-inferring-gene-regula/`)**:
  - **Zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml`**:
  - Confirmed `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no** `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS

- **Authentic Systems/Computational Biology Computation**: Models causal two-context single-target multiome gene regulatory network (GRN) transfer over the upstream 64–16–1 ReLU MLP atlas with diagonal Fisher EWC retention, bipartite TF–RE motif normalized graph Laplacian prior, two-stage serial assay carryover (`H`, `O`), 12-state registration/polarity Markov HMM, conditional Gaussian accessibility with independent dropout, burst-damaged correlated trivariate expression noise, cosine TF–RE binding extraction, and exact uniform-order marginal (Shapley) feature attribution across 5 coupled biological readouts (Transfer, Binding, TF Edges, RE Edges, Unseen Expression). Not an offline JSONL puzzle or generic `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets deterministic thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and executes 100% offline deterministically on CPU (`gpus = 0`; no GPU compose override required).
  - Measured Harbor `oracle` peak RSS: **`522.71 MiB`** (`<= 3072 MiB` / 3 GiB budget); verifier runtime: **`42.40 s`** (`14.15×` headroom under `600 s`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit — PASS

- **Anti-Shortcut & Anti-Leak**:
  - `CONTRACT.md` specifies the complete forward generative process, prior, carryover equations, HMM transitions, Shapley axiom, and scoring table without leaking closed-form algorithmic solutions (pruned joint-context 12-state forward HMM filtering, fixed-neuron ReLU factoring, quadratic form reduction of `penalty`, `1/64` 3D Gaussian burst determinant factor, Bayes posterior mean vs MAP decision rule, or `2^d` Shapley transform matrix).
  - Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem.
- **Oracle Cleanliness**:
  - `solution/solve.sh` only splices `solution/fit.py` and `solution/explain.py` below `# EDIT BELOW` in `/workspace/transfer.py` and `/workspace/edges.py`. Zero `/tests/` reads, zero file I/O, zero hardcoding.
- **Fairness & Oracle Headroom**:
  - Every hard invariant, domain boundary, permutation mapping, carryover rule, ignore rule, stabilizer, and regime/pooled SLA ceiling in `tests/verify_worker.py` matches `instruction.md` + `environment/CONTRACT.md` verbatim.
  - Minimum oracle headroom across all 25 continuous SLA axes is **`+16.01%`** (`regime_3_re`: `0.417444` vs `0.497`), and all 5 pooled axes have **`+16.04%` to `+22.48%`** headroom (`>= 15%` everywhere). Zero host-load microbenchmarks.
- **Verified Wrong-Control Discrimination (`authoring/.../b-controls-r1/results/*.json`)**:
  - `control_1_nop`: **`0.0`** (`6/44`, 8 failed families)
  - `control_2_standalone_bypass`: **`0.0`** (`10/44`, 7 failed families)
  - Decoupled ablations: `control_3a_no_carryover` (`19/44`), `control_3b_no_burst` (`19/44`), `control_3c_diag_cov` (`23/44`), `control_3e_no_motif` (`31/44`), `control_3f_no_hmm` (`43/44`) — all **`0.0`**.
  - **Strong competent baseline 1 (`control_4a_strong_decoupled_plugin`)**: full 12-state HMM + posterior mean + carryover/burst/cov/dropout/motif with decoupled $(z_0, z_1)$ plugin -> **`0.0`** (`23/44`, fails 21/25 SLA cells across all 5 quantitative families `F4`–`F8`).
  - **Strong competent baseline 2 (`control_4b_strong_exact_map`)**: exact joint $(z_0, z_1, \pi, S)$ HMM + exact Shapley with discrete MAP commitment -> **`0.0`** (`41/44`, fails `F4` Regime 1 TF and `F6` Regime 3 TF & RE).
  - **Round 0 winning submission (`control_5_r0_winner`)**: archived Round 0 winner -> **`0.0`** (`18/44`, fails `F3` contract ignore rule and all 25/25 SLA cells across `F4`–`F8`).
  - Blind `independent_bayes_ref`: **`1.0`** (`44/44`), matching Harbor `oracle` to 4 decimal places across all 25 SLA axes.

*(Minor non-blocking note: `b-controls-r1/results/control_3d_naive_dropout.json` exists in private artifacts and scored `44/44` without appearing in `B-REPORT.md`'s summary table; this does not weaken the discrimination gate because 5 other structural ablations, 2 strong competent baselines, and the Round 0 winner all decisively fail `0.0`.)*

---

## 5. Native Harbor 0.28.0 Receipts Verification — PASS

Inspected actual Harbor 0.28.0 output artifacts in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Freshness & Checksum Consistency**: Latest task file mtime (`tests/verify_worker.py` at `2026-12-30T13:32:14Z`) strictly precedes both Harbor trials (`oracle` started `13:41:13Z`, `nop` started `13:42:18Z`), and both runs report identical `task_checksum = ab84fa1d202ade797a19af4d2991c1455a7583d27586a1b454325922682a647d`.
- **Oracle Trial** (`bme-232-naturebiotec-inferring-gene-regula-oracle/bme-232-naturebiotec-inferring-g__RjvRu7J`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`44/44` pass** across all 8 hidden families (`F1`–`F8`, 4 regimes × 896 streams × 6 releases = 21,504 scored commitments + 1,536 live Shapley audits), `elapsed_sec = 42.40 s`, `peak_rss_mib = 522.71 MiB`.
  - Pooled SLA metrics verified directly from `verifier/results.json`:
    - Transfer: `0.360754` vs `0.454` (`+20.54%`)
    - Binding: `0.383710` vs `0.495` (`+22.48%`)
    - TF: `0.336741` vs `0.434` (`+22.41%`)
    - RE: `0.360705` vs `0.453` (`+20.37%`)
    - Expression: `0.339203` vs `0.404` (`+16.04%`)
- **NOP Trial** (`bme-232-naturebiotec-inferring-gene-regula-nop/bme-232-naturebiotec-inferring-g__jPDLZeD`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: **`6/44` pass (`38/44` fail cleanly)** across all 8 families, `elapsed_sec = 0.03 s`, `peak_rss_mib = 502.52 MiB`.

---

## 6. Ground-Truth Spot-Check (`tests/verify_worker.py` vs `environment/CONTRACT.md`)

1. **Frozen Prefix SHA-256 Hashes**: Independently recomputed SHA-256 of `environment/transfer.py` (`76b5b205...`) and `environment/edges.py` (`c3a7ed70...`) up to `# EDIT BELOW` — exact match with `EXPECTED_PREFIX_SHA256` in `verify_worker.py`.
2. **Registration Permutation, Polarity HMM, and Two-Stage Carryover**: Verified `PERMS = ((0,1,2), (0,2,1), (1,0,2), (1,2,0), (2,0,1), (2,1,0))` maps RNA slot `i` to recorded RE slot `perm[i]` (`re_recorded[g, perm[i]] = obs_re_paired[g, i]`), matching `CONTRACT.md` ("(120) pairs RNA slot 0 to RE slot 1"); verified `bridge`/`move` transition and polarity reset-on-change / `keep[g]`-on-stay rules; verified serial update order `H <- a H + (1-a) source`, `O <- b O + (1-b) H` and matched-profile linear mixture `(1-O) f_z0(X) + O f_z1(X) + S shift[g]`.
3. **Exact Shapley Attribution & Scoring Table**: Verified `ref_exact_shapley_params` reducing to nonzero features is mathematically identical (by Shapley null-player invariance) to the full `d!`-permutation definition in `CONTRACT.md`, and confirmed stabilizers `(1.0, 0.05, 0.16, 0.16, 0.5)`, `(epoch + 1)` weighting, `2.0 * mean(|A|)` fifth row in TF/RE readouts, and all 25 regime/pooled limits match `CONTRACT.md` verbatim.
