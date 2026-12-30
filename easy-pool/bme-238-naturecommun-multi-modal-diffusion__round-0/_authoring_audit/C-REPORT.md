# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-238-naturecommun-multi-modal-diffusion`

**Verdict**: `ready_for_luna`  
**Score**: **96 / 100**  
**Defects**: `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding (PASS)
- **Metadata (`seed_spec.json`)**: `pub_year = 2026` (*Nature Communications* 17, 5196, DOI `10.1038/s41467-026-71744-x`; bioRxiv preprint March 2025), official repository `https://github.com/eperluo/scdiffusion-x`, `head_sha = d60d928b635ab7a52ace030a641efd02137c193f`.
- **Full-Text Assets on Disk**:
  - `authoring/bme-238-naturecommun-multi-modal-diffusion/paper.pdf`: Valid PDF 1.7 (`%PDF-1.7` header, `%%EOF` trailer present, 53 pages, 7,860,464 bytes).
  - `authoring/bme-238-naturecommun-multi-modal-diffusion/paper.txt`: Present, **93,087 chars** (`>= 14,000` chars required).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete table mapping Paper §§2.1–2.5, 4.1–4.7, Figs 1a–d, 4–5, S17–18 to exact upstream repository files (`multimodal_gaussian_diffusion.py`, `multimodal_unet.py`, `encoder_model.py`, `multimodal_translation.py`, `regulatory_multi_diff.ipynb`). All 5 referenced files verified present in `upstream-repo/` at exact `HEAD = d60d928b635ab7a52ace030a641efd02137c193f`.
- **Substantive Source Integration**: Spot-checked `CrossAttentionBlock_cell` (`multimodal_unet.py:927–975`) and `Decoder.decode` (`encoder_model.py:293–324`) directly against `environment/backbone.py` — genuine extracted upstream code. Critical execution-path integration is enforced by `tests/grade.py` (`backbone.py` SHA-256 `badf85bb1d0389fc21c2b3e4b9354fb86b7d61e4635a38ba458ee3be00ee258e`, `Profile(GaussianDiffusion)` / `Cell(CrossAttentionBlock_cell)` inheritance, `Profile.path` fidelity, and live weight/sign-flip probe), with Role B's `ctrl2_standalone_bypass` verified at `reward = 0.0`.

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- **Agent-Visible Files** (`instruction.md`, `task.toml`, `environment/**`; no task-root `README.md`): Regex audit confirmed **0 leaks** of paper title, author names, venue, DOI, bioRxiv/arXiv ID, or GitHub/GitLab URLs.
- **Entire Task Directory** (`tasks/bme-238-naturecommun-multi-modal-diffusion/**`): Regex audit confirmed **0 leaks** of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`). Upstream MIT license is properly preserved in `tests/LICENSE` (outside agent workspace).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Authentic Computational & Systems Biology Problem**: Grounded in multimodal single-cell RNA + ATAC dual-cross-attention diffusion trajectories (`t in [0, 999]`), overdispersed Negative Binomial RNA counts, binary chromatin accessibility peaks, coupled sparse bipartite support compression (`192` shared edges, `min_deg >= 4`), exact own-input diagonal Jacobians (`DR`, `DA`), and held-out Poisson/Bernoulli decoder assay likelihood fidelity (Hellinger + Brier error). Not an offline JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Container & Determinism**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64` (`Arch=arm64`, default `root` user), executes 100% offline deterministically on CPU, and stays well within memory budget (`1623.2 MiB < 3072 MiB`).

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)
- **Anti-Shortcut**: Jointly selecting one shared sparse bipartite support coupling 48 directional moment-matching problems across `T=5` noise steps is neither self-fuzzable nor trivially KKT self-certifiable. `CONTRACT.md` defines only the interfaces, invariants, and scoring metrics with zero algorithm recipe leakage.
- **Oracle Cleanliness**: Inspected `solution/solve.sh`, `solution/fit.py`, and `solution/prune.py` — clean mathematical implementation (partition-function-cleared NNLS + greedy coupled edge pruning); zero references to `/tests/` or verifier internals.
- **Fairness & Oracle Headroom**: Every requirement, tolerance, coordinate/transpose convention, head distribution, and ceiling in `tests/` matches `instruction.md` + `environment/CONTRACT.md` exactly. All 10 continuous SLAs provide **18.38%–25.87%** oracle headroom (`>= 15%`), and verifier runtime (`41.6 s`) has a `14.4x` margin under `600.0 s` with zero host-load microbenchmarks.
- **Baseline Discrimination (Verified on Disk)**: Audited `authoring/.../b-controls/results/*/results.json` and `ctrl4_strong_competent/diffusion.py`:
  - `ctrl1_nop`: `reward = 0.0` (`6/24` passed, 6 families failed)
  - `ctrl2_standalone_bypass`: `reward = 0.0` (`2/3` passed, halted in `integrity_and_antibypass`)
  - `ctrl3_decoupled_topk`: `reward = 0.0` (`13/24`, 4 families failed; pooled RNA resp `0.61028`)
  - `ctrl4_strong_competent` (2D-SVD stratified support + exact nonlinear IRLS/L-BFGS-B simplex refit): `reward = 0.0` (`14/24`, 3 families failed; pooled RNA resp `0.04156` vs `0.00408`, RNA sens `0.15111` vs `0.00865`, assay `0.00922` vs `0.00086`)
  - `ctrl5_strong_mean_only`: `reward = 0.0` (`12/24`, 4 families failed; pooled RNA sens `1.42940`)
  - `ctrl6_strong_uncoupled_carath`: `reward = 0.0` (`14/24`, 3 families failed; pooled RNA resp `0.14754`)

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)
Verified Role B's actual Harbor 0.28.0 job artifacts without redundant re-run; all task file mtimes (`<= 21:36:04`) strictly precede the Harbor runs (`21:37:19–21:38:40`):
- **Oracle** (`synth/b-verify-jobs/bme-238-naturecommun-multi-modal-diffusion-oracle/bme-238-naturecommun-multi-modal__PBcVhVg/`):
  - `verifier/reward.txt` = `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `24/24` cases passed across all 7 families and 12 cohorts (`576/576` cells valid/exact), `elapsed_sec = 41.6`, `est_total_peak_rss_mib = 1623.2`, `max_sparse_diff = 2.442e-15`, `finite_difference_jacobian_check = 2.178e-10`.
- **Nop** (`synth/b-verify-jobs/bme-238-naturecommun-multi-modal-diffusion-nop/bme-238-naturecommun-multi-modal__Z7QHeCB/`):
  - `verifier/reward.txt` = `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `6/24` passed (`18` failed across 6 families), `elapsed_sec = 2.75`.

## 6. Ground-Truth Spot-Checks Against `CONTRACT.md` (3/3 Exact Match)
1. **Own-Input Diagonal Jacobian & `W[1]` Transpose Convention (`tests/cohorts.py:293–324, 393`)**: For bias-free 1D-to-64 projections in `backbone.CrossAttentionBlock_cell`, `L[t,i,j] = cR * rna[t,i] * atac[t,j]` and `R[t,i] = rna[t,i] + sR * E_{P_sp}[atac]`, yielding `∂R[t,i]/∂rna[t,i] = 1 + (sR * cR) * Var_{P_sp}(atac)` (and symmetrically `DA` with `W[1].T` and column-sum `1.0` on `W[1]`). Independently cross-checked by central finite differences (`finite_diff_diag`, `eps = 1e-6`, error `2.178e-10 <= 1e-7`). Exact match to `CONTRACT.md`.
2. **Held-Out Tied Diagnostic Heads & Assay Error (`tests/cohorts.py:206–215, 456–487`)**: `er (144x24)` and `ea (288x24)` column-normalized then scaled by `0.7 * sqrt(width / 24)`, biases `N(0, 0.4)` and `N(-2, 0.5)`, decoded via frozen `Decoder.decode`, RNA sum checked within `1e-7` of `s`, peak probabilities in `[0, 1]`, and per-cell assay error `sqrt(mean_t(0.5 * sum_genes((sqrt(p) - sqrt(p*))^2) + mean_peaks((h - h*)^2)))`. Exact match to `CONTRACT.md`.
3. **Cohort Regimes & Scoring Ceilings (`tests/cohorts.py:22–28, 52–177`)**: All 12 cohorts stay strictly within `|cR|, |cA| in [0.15, 0.45]`, `sR, sA in {-0.8, +0.8}`, decreasing steps in `[0, 999]`, and all 10 pooled/worst ceilings match `CONTRACT.md` to every digit.

---

## Final Decision
All hard gates, authenticity checks, anonymity scans, Harbor 0.28.0 receipts, baseline discrimination proofs, and ground-truth spot-checks pass with **0 defects** and **96/100**. Approved as `ready_for_luna`.
