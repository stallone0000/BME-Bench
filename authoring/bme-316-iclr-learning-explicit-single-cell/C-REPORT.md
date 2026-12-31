# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-316-iclr-learning-explicit-single-cell`

- **Task ID**: `bme-316-iclr-learning-explicit-single-cell`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (CPU offline execution on `bmebench-base-compbio-gpu:arm64`, `gpus = 0`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100** (0 defects)

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding Verification

| Check | Status | Evidence |
|---|---|---|
| `seed_spec.json` metadata | PASS | `pub_year = 2026` (ICLR 2026), title *"Learning Explicit Single-Cell Dynamics Using ODE Representations"*, `repo_url = https://github.com/czi-ai/cell-mnn`, `head_sha = ce2273e5fe6230035158c6a5bef09c8de5c0d20e`. |
| `paper.pdf` validity | PASS | Valid PDF 1.7 (`9.4 MiB`, `27 pages`, unencrypted; `pdfinfo` confirms exact title/authors from arXiv `2510.02903v2`). |
| `paper.txt` full text | PASS | `83,990` bytes (`>= 14,000` threshold), full conference paper text verified on disk (`ICLR 2026`, §2.1, §4.1–4.4, Laplace MMD, W1/EMD, TRRUST). |
| `upstream-repo/` pinned HEAD | PASS | Exact `HEAD = ce2273e5fe6230035158c6a5bef09c8de5c0d20e`, remote `https://github.com/czi-ai/cell-mnn`. All 9 upstream files cited in `PROVENANCE.md` exist. |
| `PROVENANCE.md` mapping | PASS | Explicitly maps Paper §2, §2.1 (Eq. 1, local ODE operator, matrix exponential, gene interaction weights), §4.1–4.4, and Appendices B–H to `lib/model.py`, `lib/metrics/mmd.py`, `lib/metrics/emd.py`, `lib/interpretability.py`, `lib/data/*`, `train_mnn.py`, and `validate_on_trrust.py`. |
| Substantive critical-path integration | PASS | `environment/lib/model.py` directly vendors `Dynamics.decode_trajectory` (from `upstream-repo/lib/model.py`) and `Dynamics.contributions` (from `upstream-repo/lib/interpretability.py:predict_gene_interaction`); `environment/lib/mmd.py` directly vendors `MMDLoss` (from `upstream-repo/lib/metrics/mmd.py`). `tests/verifier.py` enforces SHA-256 digests on these files and executes them in the parent scoring process. Role B's `ctrl2_standalone_bypass` scored `0.0` (4/6, aborted at `F00`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Full-tree scan on `tasks/bme-316-iclr-learning-explicit-single-cell/`**:
  - **Zero** occurrences of paper title, author names (`Bassewitz`, `Pervez`, `Fumero`, `Robinson`, `Karaletsos`, `Locatello`), venue (`ICLR`), DOI, arXiv/bioRxiv ID (`2510.02903`), GitHub/GitLab/HTTP/HTTPS URLs, `cell-mnn`, or `TRRUST`.
  - **Zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
  - **Zero** symlinks or compressed archives in `tasks/bme-316-iclr-learning-explicit-single-cell/`.
  - Note: `environment/LICENSE` preserves the upstream MIT organizational copyright notice (`Copyright (c) 2024 czi-ai`) required by the MIT license for the vendored source files; this is standard license compliance and leaks no paper title, author, venue, DOI, or URL.
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"` (PASS).
  - No `[verifier.environment]` block (PASS).

---

## 3. Real-BME-Systems Authenticity & Infrastructure Audit

- **Authentic Systems Biology Inverse Problem**: Reconstructs continuous-time single-cell differentiation ODE generators $A(s) \in \mathbb{R}^{5\times 5}$ ($\mathrm{d}z/\mathrm{d}t = A(s) z$, exact conserved PC0 row, $\|A(s)\|_F \le 2$) from destructive, unpaired multi-visit microculture snapshots (`(192, 5, 32, 5)`) across maturity $s \in [-1, 1]$ with visit-local plate offsets, heavy-tailed individual cell outliers, whole-aliquot displacements (including at entry $t=0$), maturity-correlated entry states, irregular visit times, rotational/non-contractive dynamics, boundary extrapolation, and sharp commitment transitions.
- **Container & Runtime Hygiene**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-compbio-gpu:arm64` (present locally as image `64f9c68ca8c8`), preserves default `root` user, sets `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`.
  - `task.toml` sets `gpus = 0`, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 600.0`; no `docker-compose.yaml` required for CPU execution.
  - Runs 100% offline and deterministically within `1046.9 MiB` combined parent+worker `VmHWM` (`<= 3072 MiB`) and `51.94 s` total runtime (`11.55×` headroom below `600 s`).
- **Oracle Integrity (`solution/solve.sh`)**: Modifies only the editable section below `# Editable encoder below` in `/workspace/lib/model.py`, never touches `/tests/` or hidden state, and implements a clean alternating Gauss-Newton / IRLS inverse-ODE solver.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **Non-shortcuttable & Non-leaking Contract**: `CONTRACT.md` specifies the physical observation model, invariants, metric formulas, and acceptance limits cleanly without leaking the oracle's basis (`tanh((s-c)/h)` + quadratic drift) or optimization recipe.
- **Fair Oracle Headroom (`>= 15%` on every axis)**:
  - `early_transport`: pooled `0.021261 / 0.025400` (**+16.3%**), worst regime `0.022447 / 0.029050` (**+22.7%**, `R04_boundary_extrapolation`).
  - `late_discrepancy`: pooled `0.002494 / 0.003130` (**+20.3%**), worst regime `0.002896 / 0.003540` (**+18.2%**, `R09_noncontractive_rotational`).
  - `transition_velocity`: pooled `0.013717 / 0.017550` (**+21.8%**), worst regime `0.016649 / 0.021700` (**+23.3%**, `R12_compound_stress`).
  - `excess_contribution`: pooled `0.001009 / 0.001215` (**+16.9%**), worst regime `0.001078 / 0.001405` (**+23.3%**, `R04_boundary_extrapolation`).
  - `missing_contribution`: pooled `0.000946 / 0.001170` (**+19.1%**), worst regime `0.001058 / 0.001350` (**+21.7%**, `R04_boundary_extrapolation`).
- **Strong Wrong-Control Discrimination (6/6 failed at `0.0`)**:
  - Verified actual result artifacts in `authoring/.../b-controls/out_*`:
    - `nop`: `0.0` (21/34 pass; 13 SLA failures).
    - `ctrl2_standalone_bypass`: `0.0` (4/6 pass; aborted at `F00` inheritance check).
    - `ctrl3_decoupled_static`: `0.0` (21/34 pass; fails all 12 regimes & all 5 pooled metrics).
    - `ctrl4_strong_competent_poly` (Huber M-estimator + latent `u_n` EIV + joint plates + aliquot Tukey IRLS + exact `matrix_exp` + Chebyshev deg-3 basis): `0.0` (21/34 pass, `358.7 s`, fails all 12 regimes & all 5 pooled metrics by 139%–365%).
    - `ctrl5_strong_competent_tanh_no_eiv` (Huber means + joint plates + exact `tanh` transition + exact `matrix_exp`, no EIV/aliquot IRLS): `0.0` (21/34 pass, `182.5 s`, fails all 12 regimes & all 5 pooled metrics by 186%–524%).
    - `ctrl6_strong_competent_rbf_eiv` (Huber M-estimator + latent `u_n` EIV + joint plates + aliquot Tukey IRLS + exact `matrix_exp` + 6-node RBF + linear drift): `0.0` (21/34 pass, `287.5 s`, fails all 12 regimes & all 5 pooled metrics by 47%–144%).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

- **SHA-256 Digest Consistency**: All 6 expected digests in `tests/verifier.py` (`CONTRACT.md`, `LICENSE`, `smoke.py`, `lib/__init__.py`, `lib/mmd.py`, and `lib/model.py` header prefix) independently recomputed and verified 6/6 exact match against `tasks/.../environment/`.
- **Timestamp Consistency**: Both Harbor `results.json` files (`oracle` mtime `1798717361.0`, `nop` mtime `1798717410.0`) strictly postdate the latest file modification in `tasks/bme-316-iclr-learning-explicit-single-cell/` (`tests/verifier.py`, mtime `1798717283.2`).
- **Oracle Receipt** (`synth/b-verify-jobs/bme-316-iclr-learning-explicit-single-cell-oracle/bme-316-iclr-learning-explicit-s__eDZSVqw`):
  - `verifier/reward.txt == 1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward == 1.0`
  - `verifier/results.json`: `counts = {total: 34, pass: 34, fail: 0}`, all 15 families (`F00`, `F01`, `R01`–`R12`, `F14`) passed (`388` hidden panel evaluations), `elapsed_sec = 51.938`, `parent_vmhwm_mib = 552.09`, `worker_vmhwm_mib = 494.80`.
- **Nop Receipt** (`synth/b-verify-jobs/bme-316-iclr-learning-explicit-single-cell-nop/bme-316-iclr-learning-explicit-s__spWt7a9`):
  - `verifier/reward.txt == 0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward == 0.0`
  - `verifier/results.json`: `counts = {total: 34, pass: 21, fail: 13}`.

---

## 6. Ground-Truth Spot-Checks (`tests/verifier.py` vs `environment/CONTRACT.md`)

1. **Signed Off-Diagonal Excess & Missing Contributions (Metrics 4–5)**:
   - `CONTRACT.md` defines `C[i,j] = (W A W^T)[i,j] (W z(0))[j]` for orthonormal `14×5` `W`, all ordered off-diagonal pairs (`i != j`), `b in {-1, +1}`, `d = max(b C_pred, 0) - max(b C_true, 0)`, reporting `sqrt(mean(max(d, 0)^2))` and `sqrt(mean(max(-d, 0)^2))`.
   - `environment/lib/model.py:Dynamics.contributions` computes `torch.einsum('vp, bpq, wq -> bvw', W, A, W) * (x_sample.squeeze(1) @ W.t()).unsqueeze(1)` (exact match).
   - `tests/verifier.py:score_panel` applies `mask = ~np.eye(14, dtype=bool)`, concatenates `d_pos` and `d_neg` over all `Q*K` cells, and takes `sqrt(mean(max(d_all, 0)^2))` and `sqrt(mean(max(-d_all, 0)^2))` (exact match).
2. **Late Discrepancy Biased Laplace $\mathrm{MMD}^2$ (Metric 2)**:
   - `CONTRACT.md` specifies day `1.76`, `L(U, V)` as mean over all $K^2$ ordered pairs (including diagonal) of $\exp(-\max(\sum_i |u_i - v_i|/5, 10^{-8}))$, averaged over queries as `L(P,P) + L(R,R) - 2 L(P,R)` without square root.
   - `tests/verifier.py:score_panel` calls verified `MMDLoss(sigma=1.0, eps=1e-8)(p_late, r_late)` directly on `(Q, K, 5)` decoded states at `t = 1.76`, matching `CONTRACT.md` and `upstream-repo/lib/metrics/mmd.py` identically.
3. **Transition Velocity Tie-Breaking & Trajectory Law (Metric 3 & `F01` Invariants)**:
   - `CONTRACT.md` specifies day `1.18`, selecting the 4 queries closest in `|query - s_c|` with ties broken by smaller query index, RMS of velocity difference `(A_pred z_pred(1.18) - A_true z_true(1.18))` over those 4 queries, 20 cells, and 5 PCs.
   - `tests/verifier.py:score_panel` uses `sorted(range(Q), key=lambda q: (float(dists_sc[q]), q))[:4]` and slices `traj_p[order, :, 1, :, 1]` (`dz/dt` from `Dynamics.decode_trajectory`), exact match.
   - All 4 `F01` edge/invariant checks (determinism `<= 1e-10`, single-plate/boundary/duplicate queries `<= 1e-9`, reversed query order `<= 1e-9`, permuted well order `<= 0.08` mean Frobenius diff) are directly implied by `CONTRACT.md` with fair numerical tolerances.

---

## 7. Final Decision

Zero defects identified. All authenticity, paper/repo provenance, anonymity, fairness, baseline discrimination, and Harbor 0.28.0 receipt checks pass cleanly. Approved as **`ready_for_luna`** (`score = 96`).
