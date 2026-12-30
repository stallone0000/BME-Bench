# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-195-naturemethod-tissue-reconstruction`

**Verdict**: `ready_for_luna`  
**Score**: `96 / 100`  
**Defects**: `0`

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **`seed_spec.json`**: Confirmed `pub_year = 2026` (`Nature Methods`, DOI `10.1038/s41592-026-03332-2`), `repo_url = https://github.com/mlbio-epfl/luna`, `head_sha = 64f10eb55a4cdc862c0535051a1fe042ab2ceadc`, `subdomain = T05_CSB`, `stack = compbio-gpu`.
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-195-naturemethod-tissue-reconstruction/paper.txt`: `129,176` bytes (`>= 14,000` chars).
  - `authoring/bme-195-naturemethod-tissue-reconstruction/paper.pdf`: valid PDF v1.7 (`22` pages, verified via `file -L`).
- **`PROVENANCE.md` Mapping**: Explicitly maps paper sections, figures, equations, and `paper.txt` line ranges (Overview Fig. 1, Eq. 1–9, Loss Eq. 10–12, Corruption Eq. 13–15, Denoising Eq. 16–17, Spatial Precision / Slide-tags Fig. 5) to concrete upstream repo files (`models/model.py`, `models/self_attention.py`, `utils/diffusion_model/diffusion/diffusion_utils.py`, `utils/diffusion_model/diffusion/noise_model.py`, `utils/diffusion_model/sample/sample.py`, `utils/data/load.py`).
- **Upstream Repo & Critical-Path Code Integration**:
  - `upstream-repo/` exists with exact `git rev-parse HEAD == 64f10eb55a4cdc862c0535051a1fe042ab2ceadc`.
  - `extract.py` AST-slices `remove_mean_with_mask`, `cosine_beta_schedule_discrete`, `NoiseModel`, `sample_zs_from_zt`, and `iterate_sampling` directly into `environment/models/sampling.py`.
  - `environment/models/self_attention.py` and `environment/models/model.py` preserve upstream `SelfAttention` (`transform_positions_for_attention`, `transform_node_features`) and `Model.forward` signatures on the critical execution path.
  - `tests/verify_suite.py` verifies byte-for-byte SHA-256 of `models/__init__.py`, `models/engine.py`, `models/sampling.py` (all 5 starter digests verified against `environment/models/*`) and enforces runtime execution of `SelfAttention` (`c2_standalone_bypass == 0.0`, failing `F02_anti_bypass_architecture`).

---

## 2. Day-1 Anonymity & Hygiene Audit (PASS)

- **Agent-Visible Leak Scan (`instruction.md`, `task.toml`, `environment/**`, `solution/**`)**:
  - Case-insensitive grep across `tasks/bme-195-naturemethod-tissue-reconstruction/` for paper title, authors, venue, DOI, repo name (`luna`, `mlbio-epfl`), arXiv/bioRxiv/GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), `labdata`, `/data/shared`, and mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **ZERO** leaks in agent-visible files.
  - The sole match in the entire task directory is `tests/LICENSE` line 3 (`Copyright (c) 2025 Tingyang YU`), which is the required upstream MIT copyright notice kept strictly outside the agent workspace (`tests/` is mounted only during verification).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity & Runtime Gate (PASS)

- **Authentic Biomedical Engineering Computation**: Genuine spatial-transcriptomics & proximity-capture tissue reconstruction inverse problem executed inside the upstream discrete-time reverse coordinate diffusion sampler (`models/sampling.py` + `models/engine.py`). Solving the task requires joint multivariate Gaussian likelihood inference (anisotropic warped two-scale spatial kernel + cell-class `kind` & processing `lane` random-effect confounders + heteroscedastic per-nucleus noise) coupled with dual-scale (`broad` + `narrow`) Poisson proximity-capture assimilation (accounting for per-nucleus `efficiency` and `ambient` background) across 8 sequential denoising calls ($t=8 \to 1$) under strict causal evidence boundaries. Not an offline JSONL puzzle or generic black-box `model.fit()` wrapper.
- **Docker & Offline Determinism**:
  - `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline deterministically on CPU (`gpus = 0`, no GPU compose needed).
  - Oracle peak RSS is `581.18 MiB` (`<= 3072 MiB` budget) and verifier runtime is `58.82 s` (`10.2x` margin inside `600 s` timeout).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)

- **Non-Triviality & No Recipe Leak**: `environment/CONTRACT.md` specifies exact forward observation laws, coordinate conventions, interface, causal boundaries, and scoring formulas without leaking the reference solver's quadrature + joint Cholesky/`dpotri` L-BFGS-B + annealing trust-region algorithm.
- **Solution Integrity**: `solution/solve.sh` only updates `models/self_attention.py` and `models/model.py` from `solution/encoder` and `solution/readout`; does not inspect `/tests/` or tamper with fixed harness files.
- **Wrong-Control Discrimination (Verified directly from `b-controls/out_*/results.json`)**:
  - `c1_nop`: `reward = 0.0` (`14/81`, fails `F01`, `F04`, `12/12` regimes, `POOLED_SLA`).
  - `c2_standalone_bypass`: `reward = 0.0` (`15/81`, fails `F02_anti_bypass_architecture`, `12/12` regimes, `POOLED_SLA`).
  - `c3_decoupled_naive`: `reward = 0.0` (`16/81`, passes `F01–F06`, fails `12/12` regimes, `POOLED_SLA`).
  - `c4_strong_competent_baseline`: Genuinely competent solver (mixed-model ridge deconfounding + spectral MDS + Procrustes + anchor-only GP MLE + exact Poisson capture MLE + Procrustes/quadratic tether) — passes all structural/invariance checks `F01–F06` (`row_order_permutation_equivariance = 2.52e-8`), yet fails `reward = 0.0` (`39/81`) across **all 12/12 hidden regimes** and **all 5/5 pooled SLAs** (`mol 0.1928 > 0.032`, `brd 0.0147 > 0.011`, `loc 0.0962 > 0.0142`, `cnt 0.1380 > 0.137`, `len 0.0113 > 0.0108`).
- **Oracle Headroom**: Every pooled metric has `19.97%–26.13%` headroom (`molecular 20.10%`, `broad 19.97%`, `localization 26.13%`, `contact 23.40%`, `local_len 22.41%`), and the tightest individual regime metric (`R06_annulus_lumen_broad`) has `21.95%` headroom — all cleanly `>= 15%`.

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS, No Redundant Re-Run)

- **Oracle (`bme-195-naturemethod-tissue-reco__sHiDPU6`)**:
  - `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null`, `reward_valid: true`, `task_checksum: f9de4b5aa4054b6a1f43ae544eb98375b3df35a39edd2a10787d76d5840d8c2e`.
  - `verifier/results.json`: `81/81` passed across all 19 families (`F01–F06`, `R01–R12`, `POOLED_SLA`), `elapsed_sec = 58.82`, `peak_rss_mib = 581.18`.
- **Nop (`bme-195-naturemethod-tissue-reco__KvJMTja`)**:
  - `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null`, `reward_valid: true`, matching `task_checksum`.
  - `verifier/results.json`: `14/81` passed (`67` failed).
- **Post-Run Integrity**: All task file mtimes are `<= 16:06:32 +0800`, strictly prior to the Harbor oracle (`16:09:22`) and nop (`16:10:50`) runs.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **Scoring Formulas (`verify_suite.py:score_section`, `top8_neighbors`)**: Verified exact match against `CONTRACT.md` for all 5 metrics (`P_8 = trace[0]`, `P_5 = trace[3]`, `Q^2` ordered pairs including diagonal for broad geometry, stable `mergesort` tie-breaking by smaller query index with diagonal set to `+inf` for 8-NN contact loss, and directed `8Q` pairs for local length) and all 10 pooled/regime float64 ceilings.
2. **Forward Observation Laws (`hidden_regimes.py:generate_section`, `sample_capture`)**: Verified exact match against `CONTRACT.md` for the warped two-scale Gaussian covariance + `kind`/`lane` indicators + diagonal `noise^2`, and symmetric upper-triangle Poisson sampling with `ambient + rate * eff_i * eff_j * exp(-d^2 / (2 * radius^2))` and zero diagonal.
3. **Permutation Equivariance & Schedule Attenuation (`verify_suite.py:F05`)**: Verified analytically that the cosine reverse schedule multiplies initial `z_8` noise by `0.000108` by `s=0` (`0.061` by `t=5`), consistent with `CONTRACT.md` stating `positions` is internal state rather than a coordinate observation; both oracle (`1.29e-7`) and `c4` (`2.52e-8`) pass the `8e-3` tolerance with >5 orders of magnitude margin.

---

## Non-Blocking Notes

- `models/engine.py:15` triggers a benign PyTorch `UserWarning` when wrapping read-only NumPy arrays; does not affect correctness or determinism.
- `solution/encoder` uses a `[-0.72, 0.72]` quadrature grid, which is narrower than `[-1, 1]^2` for extreme edge coordinates (`edge_coords` probe is interface-only), though all 12 hidden regimes and boundary checks pass cleanly with `>= 20%` headroom.
