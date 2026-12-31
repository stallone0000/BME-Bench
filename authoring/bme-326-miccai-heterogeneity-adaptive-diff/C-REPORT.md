# Role C Independent Engineering, Real-Systems & Anonymity Audit (`bme-326-miccai-heterogeneity-adaptive-diff`)

**Verdict**: `ready_for_luna`  
**Score**: `97 / 100`  
**Defects**: `0`

---

## 1. Strict 2025–2026 Paper & Official Repo Verification (PASS)
- **Paper Metadata & Artifacts**:
  - `seed_spec.json` specifies `pub_year = 2026`, `venue = "MICCAI"`, *Heterogeneity-Adaptive Diffusion Schrödinger Bridge for PET-Guided Whole-Body MRI Translation* (`arXiv:2607.07401v1`, 8 July 2026).
  - `authoring/bme-326-miccai-heterogeneity-adaptive-diff/paper.txt` exists (`25,317` bytes `>= 14,000` chars) and contains the verified full text of the paper.
  - `authoring/bme-326-miccai-heterogeneity-adaptive-diff/paper.pdf` exists and is a valid 10-page PDF (`27,418,629` bytes, PDF 1.7, matching title/authors via `pdfinfo`).
- **Official Upstream Repository**:
  - `authoring/bme-326-miccai-heterogeneity-adaptive-diff/upstream-repo/` exists with remote `https://github.com/xyw-medical-research/hadsb` and exact pinned `HEAD` SHA `9c56e20d0789729d6e91a956ab15426ce4a85e72` (verified via `git rev-parse HEAD`).
  - `PROVENANCE.md` maps Paper §§2.1–2.4 & §3 (Eqs. 1–8) to concrete pinned upstream files (`hadsb/diffusion.py`, `hadsb/runner_medical.py`, `hadsb/semantic_embedding.py`, `hadsb/network_medical_crossattn.py`, `guided_diffusion/cross_attention.py`, `dataset/medical.py`). Direct inspection of `hadsb/diffusion.py` and `hadsb/runner_medical.py` confirms all cited classes/methods exist verbatim.
- **Substantive Execution-Path Integration**:
  - `environment/diffusion.py` directly integrates the upstream `PETNoiseModulator` (Conv2d/GroupNorm/SiLU spatial encoder, `body_part_embed`, `organ_proj`, `semantic_mlp`, FiLM `semantic_scale`/`semantic_shift`, bounded Sigmoid output head), `compute_gaussian_product_coef`, and `Diffusion` (`std_fwd`, `std_bwd`, `mu_x0`, `mu_x1`, `std_sb`, `get_std_fwd`, `q_sample` with `noise_scale`).
  - `environment/runner.py` integrates upstream `make_beta_schedule` and `MedicalRunner` (`compute_pred_x0` and symmetric 200-step beta schedule).
  - `environment/interface.py` couples `MedicalRunner`, `modulation`, `Diffusion.correct_source`, `MedicalRunner.predict`, and `MedicalRunner.compute_pred_x0` on the critical path; Role B's `standalone_bypass` control fails (`0.0`, 5/26).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- Full case-insensitive regex scan across `tasks/bme-326-miccai-heterogeneity-adaptive-diff/` for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), and paper/repo provenance (`arxiv`, `biorxiv`, `github.com`, `gitlab.com`, `doi.org`, `miccai`, `hadsb`, author names, `2607.07401`, `xyw-medical`, `schrodinger`): **0 matches**.
- Manual inspection of `instruction.md`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/LICENSE`, `environment/*.py`, and `task.toml`:
  - `environment/LICENSE` and the copyright header of `environment/diffusion.py` properly retain the required 2023 NVIDIA I2SB base license notice without leaking the 2026 MICCAI paper or repo.
  - `task.toml` sets `author_name = "BME-Bench"`, `version = "1.0"`, `difficulty = "hard"`, `category = "T02_BIIP_TECH"`, has NO `[verifier.environment]`, and cleanly specifies `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
  - No task-root `README.md`, stray files, or private artifacts exist in `tasks/bme-326-miccai-heterogeneity-adaptive-diff/`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Authentic Biomedical Inverse Problem**: Coupled two-stage PET/MR reconstruction grounded in the upstream heterogeneity-adaptive diffusion bridge:
  1. Stage 1 (`Diffusion.correct_source`): Smooth multiplicative MR receive-coil bias estimation and Rician magnitude denoising on a `0.72 px` PSF-blurred whole-body phantom.
  2. Stage 2 (`MedicalRunner.predict`): Inverse recovery of the standardized bridge residual `R` (mapped to T2 endpoint `Y` via `MedicalRunner.compute_pred_x0`) from the PET-modulated `q_sample` intermediate state, jointly resolving partial-volume interfaces and distinguishing focal lesions from avid physiologic hotspots under unknown PET blur (`1–3 px`), in-plane PET misregistration (up to `2 px`), and Poisson counting noise.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-imaging-gpu:arm64`, keeps default root user, sets 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), sets `NVIDIA_VISIBLE_DEVICES=void`, and executes 100% offline deterministically on CPU.
  - Peak RSS verified at `701.18 MiB` (`<= 3072 MiB` / `3 GiB` limit).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)
- **Non-Leakage & Clean Oracle**:
  - `CONTRACT.md` specifies acquisition physics, tensor conventions, edit boundaries, invariants, and exact scoring formulas/limits without leaking any closed-form inversion algorithm.
  - `solution/solve.sh` injects clean, self-contained NumPy/SciPy/PyTorch logic strictly into `Diffusion.correct_source` and `MedicalRunner.predict`, with zero `/tests/` reads or hardcoded lookups.
- **Oracle Headroom (`>= 15%` required on all continuous metrics)**:
  - Aggregate means: `source` `+25.42%`, `t2` `+20.29%`, `interface` `+18.54%`, `lesion` `+18.35%`, `physio` `+26.70%` (min `+18.35%`).
  - Worst-case individual protocols: `source` `+18.81%`, `t2` `+22.50%`, `interface` `+17.64%`, `lesion` `+32.33%`, `physio` `+18.06%` (min `+17.64%`).
- **Wrong-Control Discrimination (Verified via `b-controls/` receipts and `apply_control.py`)**:
  - `nop`: `0.0` (`2/26`).
  - `standalone_bypass`: `0.0` (`5/26`; fails all 4 AST/anti-bypass checks and all 12 protocols).
  - `decoupled_naive_pet`: `0.0` (`9/26`; fails all 12 protocols and all 5 mean gates).
  - `strong_competent_baseline` (verified genuinely competent in `b-controls/apply_control.py`: Cauchy-weighted quadratic log receive field + Rician debiasing + 5×5 bilateral filter + variance-weighted T1/`xt`/PET-outlier Bayesian posterior + 4-step Potts smoothing + MR PSF + Wiener fusion): `0.0` (`10/26`), passing AST, invariants, and physiologic hotspot specificity (`0.0204 <= 0.0377`), while failing **all 6 clinical protocol families (12/12 protocols)** and 4/5 mean SLAs (`source=0.5297`, `t2=0.001567`, `interface=0.002870`, `lesion=0.1094`).

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS — No Redundant Re-Run Needed)
Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps strictly newer than all `tasks/` files):
- **Oracle** (`bme-326-miccai-heterogeneity-adaptive-diff-oracle`):
  - `verifier/reward.txt`: `1.0`
  - Trial `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `26/26` pass across all 9 families (`0` fail), `elapsed_sec = 16.456 s` (`36.5x` timeout headroom vs `600 s`), `peak_rss_mib = 701.18 MiB`.
- **Nop** (`bme-326-miccai-heterogeneity-adaptive-diff-nop`):
  - `verifier/reward.txt`: `0.0`
  - Trial `result.json`: `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `2/26` pass (`24` fail), `elapsed_sec = 18.481 s`, `peak_rss_mib = 699.77 MiB`.

---

## 6. Ground-Truth Spot-Check (`tests/verify_bme326.py` vs `environment/CONTRACT.md`)
1. **Acquisition Operators**: `gaussian_kernel_1d` uses `floor(4*sigma + 0.5)` unit-sum weights; `blur_mr` uses `mode="constant", cval=0.0` without renormalization; `blur_reflect` uses half-sample reflection (`mode="reflect"`); `translate_bilinear_zero` shifts positive `(dy, dx)` toward increasing indices with zero padding outside bounds; `x1 = sqrt((gain*S + nr)^2 + ni^2) * body`; `q_sample` receives `T`, measured `x1`, frozen `modulation(pet, region, organs)`, and `ot_ode=False`. **100% parity with `CONTRACT.md`.**
2. **Metric Formulas & Thresholds**: `score_protocol` promotes `S`, `T`, `clean`, `endpoint`, and `sigma` to `torch.float64` before subtraction/reduction; `interface` selects rightward and downward in-body neighbor pairs with `|T_j - T_i| >= 0.055` and concatenates before averaging; all 5 mean limits and 5 individual limits match `CONTRACT.md` verbatim with inclusive `<=` comparisons. **100% parity with `CONTRACT.md`.**
3. **AST Integrity, Stage-Coupling Anti-Bypass & Boundary Stress**: `tests/starter_ref.json` is byte-identical to `environment/{diffusion,runner,interface}.py`; AST checks lock `interface.py` and everything outside the two target method bodies; pipeline trace asserts exact call sequence `["correct_source", "predict", "compute_pred_x0"]` and confirms `predict` reacts to perturbations of Stage 1's `clean` (`delta > 1e-4`); `boundary_stress_cases` stays strictly inside contracted ranges (`step in {70, 105}`, `sigma in {0.015, 0.032}`, `organs = 0`, `x1 > 1.0`) and checks invariants only. **100% fair and sound.**
