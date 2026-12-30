# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-232-naturebiotec-inferring-gene-regula`)

- **Task ID**: `bme-232-naturebiotec-inferring-gene-regula`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **`97 / 100`**
- **Real Defects**: **`0`**

---

## 1. Strict 2025–2026 Paper & Official Repository Verification — PASS

| Requirement | Verified Evidence | Status |
|---|---|---|
| Publication year in `{2025, 2026}` | `seed_spec.json`: `pub_year = 2025` (Nature Biotechnology, 2025 issue; DOI `10.1038/s41587-024-02182-7`, online 12 April 2024; local Research Square preprint `10.21203/rs.3.rs-3236310/v1` explicitly records the Nature Biotechnology Version of Record and DOI). | PASS |
| `paper.txt` exists (`>= 14,000` chars) | Exists via valid symlink to prefetched file: **91,482 bytes / 3,892 lines**. Spot-checked cited Methods lines (`2354–2375`) and confirmed exact alignment with `PROVENANCE.md`. | PASS |
| `paper.pdf` exists (valid PDF) | Exists via valid symlink: `PDF document, version 1.7, 24 page(s)` verified via `file -L` and `pdfinfo`. | PASS |
| `PROVENANCE.md` mapping | Maps concrete paper sections/lines (Fig. 1, Results 490–546, Methods 2354–2751, PBMC pseudo-bulks 2885–2902) directly to upstream repo files and line ranges (`LINGER_tr.py` `Net` 23–42, `EWC` 45–52, `graph` 86–97; `LL_net.py` `cosine_similarity_0` 46–48, `get_TF_RE` 105–130, `cis_shap`/`trans_shap` 622–684; `pseudo_bulk.py`), and transparently distinguishes benchmark inverse-problem additions. | PASS |
| `upstream-repo/` & exact `head_sha` | `git rev-parse HEAD` = `17dd9c17d0f18dd613f96549fdaee8b8fcd07a9b`, matching `seed_spec.json` and `PROVENANCE.md` verbatim. | PASS |
| Substantive critical-path upstream integration | Direct line-by-line comparison confirmed `environment/transfer.py` vendors `Net`, `EWC`, and normalized motif Laplacian `graph` from `LINGER_tr.py`, and `environment/edges.py` vendors `cosine_similarity_0` and `network` from `LL_net.py`. Both immutable prefixes are SHA-256 verified and runtime-checked against monkey-patching (`upstream_integrity`). Role B proved `standalone_bypass = 0.0` (`4/96`, 16 failed families). | PASS |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS

- **Agent-visible files** (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/transfer.py`, `environment/edges.py`, `environment/smoke.py`, `environment/LICENSE`):
  - Automated regex scan confirmed **zero** leaks of paper title, authors (`Qiuyue Yuan`, `Zhana Duren`), venue (`Nature Biotechnology`), DOI (`10.1038`, `10.21203`), preprint IDs (`rs-3236310`, arXiv/bioRxiv), or URLs (`http://`, `https://`, GitHub/GitLab).
  - `environment/LICENSE` is a byte-for-byte verbatim copy of `upstream-repo/code/lingergrn-1.106/LICENSE` (verified via `diff -u`), preserving the legally required MIT copyright notice with project-only holder (`Copyright (c) [2023] [LINGER]`) and zero author/paper/venue/DOI/URL info.
- **Entire task directory (`tasks/bme-232-naturebiotec-inferring-gene-regula/`)**:
  - **Zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml`**:
  - `author_name = "BME-Bench"`, `category = "T05_CSB"`, `difficulty = "hard"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no** `[verifier.environment]` section.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — PASS

- **Authentic Systems/Computational Biology Computation**: Models per-target-gene single-cell multiome GRN transfer across a 64–16–1 ReLU MLP atlas with Fisher diagonal EWC retention, bipartite TF–RE motif normalized Laplacian coupling, Markov-correlated triplet barcode registration ambiguity (6 permutation states), burst-damaged correlated trivariate Gaussian expression assays, cosine-similarity TF–RE binding extraction, and exact uniform-order marginal (Shapley) feature attribution across 5 coupled biological readouts (Transfer, Binding, TF Edges, RE Edges, Unseen Expression). Not a toy JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1` and thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline deterministically on CPU (`gpus = 0`; no GPU compose override required).
  - Peak RSS measured in Harbor oracle run: **`534.1 MiB`** (`<= 3072 MiB` / `3 GiB` budget). Verifier wall time: **`7.771 s`** (`77.2×` headroom under `600 s`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit — PASS

- **Non-Triviality & Anti-Leak**:
  - `CONTRACT.md` specifies the forward generative model, prior, observation law, allocation axiom, and scoring formula without leaking any closed-form algorithmic recipe (candidate enumeration + fixed-neuron ReLU factoring, quadratic form simplification of `penalty`, `1/64` 3D Gaussian burst determinant factor, forward HMM filtering, Bayes posterior mean vs MAP, or exact `2^d` Shapley transform matrix).
  - Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem.
- **Oracle Cleanliness**: `solution/solve.sh` only replaces text below `# EDIT BELOW` in `transfer.py` and `edges.py` using `solution/fit.py` and `solution/explain.py`. Zero `/tests/` reads, zero I/O, zero hardcoding.
- **Discrimination Controls (verified in `authoring/.../b-controls/results/*.json`)**:
  - `control_1_nop`: `0.0` (`5/96`, 15 failed families)
  - `control_2_standalone_bypass`: `0.0` (`4/96`, 16 failed families)
  - 5 decoupled ablations (`no_hmm`, `indep_hmm`, `no_burst`, `no_motif`, `no_cov`): all `0.0` (1–13 failed families)
  - **Strong competent baseline 1 (`control_4a_strong_exact_map`)**: exact discrete posterior MAP with full HMM, burst mixture, motif/EWC prior, covariance, and exact Shapley -> **`0.0`** (`86/96`, fails 5 families including pooled Binding `0.5257`, TF `0.4897`, RE `0.5701`)
  - **Strong competent baseline 2 (`control_4b_strong_soft_em`)**: soft FB-HMM EM + L-BFGS-B + exact Q/burst/alloc -> **`0.0`** (`66/96`, fails 12 families including all 5 pooled axes)
  - Role B blind `independent_bayes_ref`: **`1.0`** (`96/96`), matching Harbor oracle pooled losses to 4+ decimal places.

---

## 5. Native Harbor 0.28.0 Receipts Verification — PASS

Verified actual Harbor 0.28.0 artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Timestamps**: Latest task file modification (`tests/verify_worker.py`) was `2026-12-30 19:57:07 +0800`; Harbor oracle finished at `19:57:41 +0800` and Harbor nop finished at `19:57:59 +0800` — confirming both runs executed on the exact final task files.
- **Oracle trial** (`bme-232-naturebiotec-inferring-gene-regula-oracle/bme-232-naturebiotec-inferring-g__hvvcVcH`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `96/96` checks passed across all 17 families (`1,536` hidden genes + prefix/upstream + 8 standalone alloc + 6 boundary/determinism + 5 pooled + RSS), `elapsed_sec = 7.771s`, `peak_rss_mib = 534.1 MiB`.
  - Pooled losses & headroom:
    - Transfer: `0.300700` vs `0.480` (`+37.4%`)
    - Binding: `0.356617` vs `0.498` (`+28.4%`)
    - TF: `0.322278` vs `0.427` (`+24.5%`)
    - RE: `0.357732` vs `0.438` (`+18.3%`)
    - Expression: `0.240198` vs `0.389` (`+38.3%`)
  - **Minimum oracle headroom across all 65 continuous SLAs**: **`+18.33%`** (`pooled_re`), strictly `>= 15%` everywhere.
- **NOP trial** (`bme-232-naturebiotec-inferring-gene-regula-nop/bme-232-naturebiotec-inferring-g__rRU5ZyK`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `5/96` passed (only prefix/upstream/RSS), `91/96` failed cleanly without crash.

---

## 6. Ground-Truth Spot-Check (`tests/verify_worker.py` vs `environment/CONTRACT.md`)

1. **Prefix SHA-256 & Upstream Quadratic Penalty Form**: Recomputed SHA-256 digests of `transfer.py` (`76b2ef89...`) and `edges.py` (`b4bb9844...`) up to `# EDIT BELOW\n` — exact match with `EXPECTED_PREFIX_SHA256`. Verified `penalty_quad_matrix(case)` matches `EWC + smooth * trace(diff @ L @ diff.T)` in `transfer.py` including `eps = 1e-12` zero-degree stabilization.
2. **Triplet Registration Permutation Convention**: Verified `CONTRACT.md` image-list mapping (`(120)` pairs RNA slot 0 with recorded RE slot 1) matches `verify_worker.py` (`re_rec[g, perm[a]] = re_true[g, a]`) and `solution/fit.py` (`err[:, np.arange(3), permutations, :]`) identically.
3. **Exact Uniform-Order Marginal Allocation & Readout Caps**: Verified `exact_allocation` Shapley weights `s!(d-s-1)!/d!`, stabilizer vector `a = (1.0, 0.05, 0.06, 0.06, 0.5)`, `2.0 * mean(|A|)` fifth row in TF/RE readouts, weighted regime ratio `sum(E/(B+a)) / sum(B/(B+a))`, high-ambiguity regime set `{3, 6, 7}`, and all pooled/individual cap values match `CONTRACT.md` verbatim.

*(Minor non-blocking observation: in `allocation_adversarial_exactness`, the standalone efficiency-axiom tolerance is `2e-5` while the theoretical worst-case triangle bound for `d=11` at `2e-6` per entry is `2.2e-5`; any valid double-precision exact allocation achieves `~1e-15`, so this poses zero fairness risk.)*
