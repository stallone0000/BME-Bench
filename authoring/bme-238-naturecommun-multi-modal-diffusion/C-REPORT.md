# BME-Bench Role C Independent Audit Report (Round 2)

- **Task ID**: `bme-238-naturecommun-multi-modal-diffusion`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU execution: `gpus = 0`, `cpus = 2`, `memory_mb = 4096`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

- **Seed metadata (`seed_spec.json`)**: `pub_year = 2026`, Nature Communications (`10.1038/s41467-026-71744-x`; bioRxiv preprint `10.1101/2025.02.27.640020`, March 2025), repo `https://github.com/eperluo/scdiffusion-x`, `head_sha = d60d928b635ab7a52ace030a641efd02137c193f`.
- **Full-text paper assets**:
  - `authoring/bme-238-naturecommun-multi-modal-diffusion/paper.txt`: **94,968 bytes** (well above the 14,000-char minimum).
  - `authoring/bme-238-naturecommun-multi-modal-diffusion/paper.pdf`: valid **53-page PDF** verified with `pdfinfo`.
- **Upstream repository & provenance mapping**:
  - `upstream-repo/` resolves to the prefetched git checkout at exact `HEAD = d60d928b635ab7a52ace030a641efd02137c193f`.
  - `PROVENANCE.md` accurately maps paper sections/figures (§§2.1–2.5, 4.1–4.7, Figs 1a–d, 4–5, S17–18) and Round 1 / Round 2 extensions to verified upstream files (`multimodal_gaussian_diffusion.py`, `multimodal_unet.py`, `encoder_model.py`, `multimodal_translation.py`, `regulatory_multi_diff.ipynb`).
  - Direct source inspection confirmed `environment/backbone.py` embeds the upstream `GaussianDiffusion.q_sample`, `_extract_into_tensor`, `CrossAttentionBlock_cell._forward`, and `Decoder.decode` implementations on the critical execution path. Integrity is enforced via SHA-256 (`badf85bb1d0389fc21c2b3e4b9354fb86b7d61e4635a38ba458ee3be00ee258e`), strict subclassing (`Profile(GaussianDiffusion)`, `Cell(CrossAttentionBlock_cell)`), inherited operator equivalence (`<= 1e-13`), and `ctrl2_standalone_bypass == 0.0`.
  - Upstream MIT license is preserved outside the agent workspace in `tests/LICENSE`.

---

## 2. Day-1 Anonymity & Hygiene Audit

- **Public digest verification**: All 8 public files (`instruction.md`, `task.toml`, `environment/{CONTRACT.md,Dockerfile,backbone.py,cell.py,diffusion.py,smoke.py}`) match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim.
- **Provenance leak scan**: Recursive case-insensitive grep across `instruction.md`, `task.toml`, and `environment/` returned **zero** paper titles, author names, venues, DOIs, bioRxiv/arXiv IDs, GitHub/GitLab URLs, or `scdiffusion` references.
- **Local/host/mirror leak scan**: Recursive grep across the entire `tasks/bme-238-naturecommun-multi-modal-diffusion/` tree returned **zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - *Minor housekeeping note (non-blocking)*: An untracked `environment/__pycache__/backbone.cpython-312.pyc` exists on disk from local testing; `strings` confirmed zero local paths/usernames inside it, and `environment/Dockerfile` only runs `COPY *.py CONTRACT.md ./`, so it is never packaged into the container.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity Audit

- **Authentic computational systems biology problem**: Grounded directly in paired single-cell scRNA-seq + scATAC-seq latent diffusion (`GaussianDiffusion`, `CrossAttentionBlock_cell`, `Decoder`), requiring joint solution of two genuine numerical/statistical BME subproblems:
  1. **Pre-path blind technical calibration (`Profile.calibrate`)**: Unknown changepoint (`cp in [32, 80]`) in 128 paired technical controls, heavy gross impulse contamination (`12.5–15.5%` history / `4.5–7.5%` monitor, SD `0.43`), hidden-rank orthogonal shared (`2–4`) vs assay-private (`1–2` per assay) subspace separation (`5–7` total modes), and asymmetric-noise replicate fusion (`sd in [0.016, 0.029]`) committed irrevocably before biological trajectories are constructed.
  2. **Coupled bidirectional sparse cross-attention planning & exact sensitivity execution (`Profile.plan` + `Cell.sparse`)**: Constructing a single shared positive support of cardinality `N * degree = 192` (`min_inc >= 4`) used across both attention directions, all 5 noise levels, and all 3 closed-loop conditional feedback lanes (`J`, `F_R`, `F_A` with `1.15 * tanh` carry), preserving states, exact local diagonal Jacobians (`DR`, `DA`), late conditional contrasts (`t=3,4`), and decoded scRNA-seq (Hellinger) + scATAC-seq (Brier) assay profiles.
- **Container & runtime discipline**: `environment/Dockerfile` uses authorized `bmebench-base-compbio-gpu:arm64`, keeps default root user, caps threads (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), executes 100% offline deterministically on CPU, and stays well below `<= 3 GiB` (`1625.76 MiB < 2048 MiB` combined peak RSS across parent + 2× max worker).

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit

- **No shortcut / no recipe leak**: `CONTRACT.md` defines the exact generative measurement model, service boundary, probe tolerances, metric formulas, and ceilings without leaking any closed-form calibration or graph-planning recipe. Neither subproblem is a self-fuzzable puzzle or convex KKT certificate.
- **Oracle solution audit (`solution/`)**: Inspected `solve.sh`, `calibration.py`, `diffusion.py`, `cell.py`, `paths.py`, `planner.cpp`, and `replay.cpp`. Clean C++/Eigen + Python implementation; zero references to `/tests/`, `/logs/verifier/`, or verifier internals.
- **Verified Role B 8-control discrimination matrix (`b-controls/r2_controls/logs_final/`)**: Directly read `results.json` and `reward.txt` for all 8 controls and confirmed every wrong control fails with **`reward = 0.0`**:
  - `ctrl1_nop`: `0.0` (`8/37`)
  - `ctrl2_standalone_bypass`: `0.0` (`4/25`)
  - `ctrl3_decoupled_naive`: `0.0` (`21/39`, pooled shared `0.0967`, response `1.0247`)
  - `ctrl4_strong_competent`: `0.0` (`21/39`, pooled shared `0.0480`, response `0.7686`)
  - `ctrl5_r1_winner_no_cal`: `0.0` (`20/39`, pooled shared `0.1186`, response `1.0031`)
  - `ctrl6_r1_oracle_no_cal` (Round 1 winning strategy): `0.0` (`21/39`, pooled shared `0.1186`, response `0.1892`)
  - `ctrl7_oracle_plan_ctrl4_cal` (half-oracle ablation): `0.0` (`23/39`, pooled shared `0.0480`, response `0.0429`)
  - `ctrl8_oracle_cal_ctrl4_plan` (half-oracle ablation): `0.0` (`25/39`, pooled shared `0.0041`, response `0.7683`)
  Both calibration and sparse replay planning independently gate `1.0` across 6 hidden regimes.

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks

### Verified Harbor 0.28.0 Receipts
Timestamps verified: latest task file edit (`tests/workloads.py`) was `2026-12-30 23:00:30 +0800`, preceding both Harbor runs (`oracle`: `23:00:58–23:02:29`; `nop`: `23:02:34–23:02:50`).
- **Harbor `oracle`** (`synth/b-verify-jobs/bme-238-naturecommun-multi-modal-diffusion-oracle/bme-238-naturecommun-multi-modal__2frPYsv`):
  - `verifier/reward.txt` = **`1.0`**, `result.json` `exception_info = null`, `verifier_result = {'rewards': {'reward': 1.0}}`.
  - `verifier/results.json`: **`39/39` passed** across all 10 families (`integrity_and_boundary` 5/5, `planning_and_execution_probes` 14/14, `resource_and_discipline` 2/2, `R1`–`R6` 6/6, `fidelity_ceilings` 12/12).
  - Runtime: **`70.695s`** (`8.5x` under `600s` timeout); combined peak RSS: **`1625.76 MiB < 2048.0 MiB`**; `max_sparse_exec_err = 3.55e-15`.
  - Fair oracle headroom on all 12 continuous SLAs (all `>= 15.9%`):
    - `shared_drift`: pooled `0.004064 / 0.00486` (**+16.4%**), worst `0.005254 / 0.00655` (**+19.8%**)
    - `private_drift`: pooled `0.004163 / 0.00542` (**+23.2%**), worst `0.005571 / 0.00740` (**+24.7%**)
    - `response`: pooled `0.010012 / 0.01260` (**+20.5%**), worst `0.011080 / 0.01460` (**+24.1%**)
    - `sensitivity`: pooled `0.028545 / 0.03760` (**+24.1%**), worst `0.031450 / 0.04250` (**+26.0%**)
    - `conditional_contrast`: pooled `0.013546 / 0.01645` (**+17.7%**), worst `0.015553 / 0.01850` (**+15.9%**)
    - `assay_error`: pooled `0.002493 / 0.00338` (**+26.2%**), worst `0.002714 / 0.00395` (**+31.3%**)
- **Harbor `nop`** (`synth/b-verify-jobs/bme-238-naturecommun-multi-modal-diffusion-nop/bme-238-naturecommun-multi-modal__UbZBQwR`):
  - `verifier/reward.txt` = **`0.0`**, `result.json` `exception_info = null`, `verifier_result = {'rewards': {'reward': 0.0}}`, `8/37` passed (`29` failed), `1.49s`.

### Ground-Truth Mathematical Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Sparse Attention & Local Diagonal Jacobian (`tests/reference.py:ref_sparse_step`)**: Verified algebraically that reweighting dense softmax `att_r` by `W[0]` (and `att_a` by `W[1].T` since `W` is stored in `(RNA row, ATAC col)` order) cancels the dense partition function and yields exact own-input local diagonals `DR = 1 + gR * cR * (E_wr[a^2] - E_wr[a]^2)` and `DA = 1 + gA * cA * (E_wa[r^2] - E_wa[r]^2)`, independently cross-checked via central finite differences (`h = 1e-6`, `<= 1e-7`).
2. **Conditional Contrast & Assay Error (`tests/reference.py:compute_cell_fidelity`)**: Verified lane indexing (`0=J`, `1=F_R`, `2=F_A`) matches `e[R, F_A, t] - e[R, J, t]` and `e[A, F_R, t] - e[A, J, t]` at `t=3,4` divided by `0.8`, and verified diagnostic heads (`144` genes / `288` peaks, column norms `0.7 * sqrt(out/24)`, biases `N(0, 0.4)` / `N(-2, 0.5)`) and Hellinger + Brier formula match `CONTRACT.md` verbatim.
3. **Calibration Measurement Model (`tests/workloads.py`)**: Verified all 12 panels across 6 regimes adhere strictly to `CONTRACT.md`: `5–7` total modes (`k_s in [2,4]`, `k_pr, k_pa in [1,2]`), shared RNA energy fraction `0.35–0.65`, Haar-orthogonal assay directions, changepoints in `[32, 80]`, amplitude SD `0.52`, history noise `0.006`, monitor SD in `[0.016, 0.029]`, gross outlier SD `0.43`, monitor outlier rate `0.045–0.075` (+`0.08` for history), and `|cR|, |cA| in [0.15, 0.45]`.

---

## Final Verdict

All authenticity, soundness, anonymity, fairness, control-discrimination, and native Harbor 0.28.0 receipt gates pass with **0 defects** and **96/100**. Approved as **`ready_for_luna`**.
