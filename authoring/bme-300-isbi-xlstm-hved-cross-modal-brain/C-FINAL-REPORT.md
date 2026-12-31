# Role C Final Gate Adjudication Report — `bme-300-isbi-xlstm-hved-cross-modal-brain`

- **Task ID**: `bme-300-isbi-xlstm-hved-cross-modal-brain`
- **Theme / Stack**: `T03_MIC` / `imaging-gpu` (`gpus = 0`, `gpu_required = false`)
- **Final Status**: **`finalized`**
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`** (`gate_mode = sol62_medium_x1`, `round = 0`)
- **Score**: **`96 / 100`**
- **Verified UTC**: `2026-12-31T12:12:54Z`

---

## 1. Harbor 0.28.0 `gpt-6.2-sol medium` Trial Adjudication (`0/1` Valid Failure)
Inspected `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-300-isbi-xlstm-hved--r0-a1-1798718265/bme-300-isbi-xlstm-hved-cross-mo__RjEEM6D`:
- **Execution Integrity**: Clean Harbor 0.28.0 Docker execution with `exception_info: null`, `reward_valid: true`, `rate_limited: false`, zero proxy/container/harness errors.
- **Genuine Engineering Effort**: The solver ran 70 turns / 48 command executions (`1,646,892` input tokens, `22,658` output tokens, `8,588` reasoning tokens, `829.21 s` elapsed), read `CONTRACT.md` and the frozen operators, implemented custom Python (`recovery.py`) plus compiled C++ (`recovery_solver.cpp` → `recovery_solver.so`) inference extensions in `fusion.py` and `branches.py`, validated locally across all 15 contrast masks, and passed **`40/48`** hidden checks:
  - `integrity_and_antibypass`: `7/7` PASS
  - `interface_determinism_and_resources`: `6/6` PASS (`574.2 MiB` peak RSS `<= 3072 MiB`, `171.14 s` main / `188.35 s` total `<= 540 s / 560 s`, bitwise identical forward/reverse and fresh-process runs, clean stdout)
  - `single_contrast_flair_stress`: `2/2` PASS
  - `multi_contrast_subsets_stress`: `21/22` PASS (`t1c_t1` had `1/12` exam with `bg_fp_wt = 0.02028 > 0.02`)
  - `single_contrast_t2_stress`: `1/2` PASS (all 5 ceilings passed; `1/80` exam had `bg_fp_wt = 0.02091 > 0.02`)
  - `single_contrast_t1c_stress`: `0/2` FAIL (`13/192` exams exceeded `bg_fp_wt <= 0.02`, max `0.02864`; `wt_loss = 0.095146 > 0.0827`)
  - `single_contrast_t1_stress`: `0/2` FAIL (`15/160` exams exceeded `bg_fp_wt <= 0.02`, max `0.02569`; `tc_loss = 0.327611 > 0.27`, `et_loss = 0.534194 > 0.411`, `comp_rmse = 0.068058 > 0.057`, `grad_rmse = 0.031992 > 0.0301`)
  - `pooled_quantitative_slas`: `3/5` PASS (`tc_loss = 0.077868`, `comp_rmse = 0.026496`, `grad_rmse = 0.013484` passed; `wt_loss = 0.023427 > 0.01935` and `et_loss = 0.115919 > 0.1144` failed)
- **Fairness Confirmation**: No task bug or hidden trap. Every failed criterion (including the per-exam `bg_fp_wt <= 0.02` invariant and exact loss ceilings) is explicitly stated in `CONTRACT.md`. Role B's verified native Harbor `oracle` passes `48/48` (`reward = 1.0`) with `0/596` hard failures (`max_bg_fp_wt <= 0.00811`, >59% headroom) and `+21.8%` to `+28.5%` headroom across all 10 continuous SLAs (`nop = 0.0`, `11/48`). The solver itself noted in its final message that single-contrast enhancement remained its weakest case. Failure is purely due to genuine 3D MRI inverse-problem difficulty under single-contrast ambiguity, coupled quadratic receive bias, wrapped `y`-ghosting, spatially varying Rician noise, and isotropic partial-volume PSF blur.

---

## 2. Final Provenance, Upstream AST & Day-1 Anonymity Gate (PASS)
- **2025 Full-Text Paper & Official Repo**:
  - `paper.txt`: exists, `19,070` chars (`19,417` bytes `>= 14,000` chars).
  - `paper.pdf`: exists, `594,589` bytes, valid `%PDF-1.7`.
  - `upstream-repo/`: exists, verified Git `HEAD = c1e1542b31842ef6a8934837d9b7c12dc580bae1`.
  - `PROVENANCE.md`: exists (`4,467` bytes), documents exact 2025 IEEE ISBI venue and Paper Sections ↔ Upstream Repo Files mapping plus sanitized extraction crosswalk.
  - Re-ran `python3 verify-source.py`: confirmed identical executable ASTs for all 3 critical-path operators (`ProductOfExperts.forward` ↔ `GaussianBank.forward`, `parallel_stabilized_simple` ↔ `retrieve`, `DuSEAttention.forward` ↔ `PairedGate.forward`).
- **Day-1 Anonymity & Zero Provenance Leak Scan**:
  - Scanned all 17 files under `tasks/bme-300-isbi-xlstm-hved-cross-modal-brain/` for paper title, all 11 author names, venue (`ISBI`), DOI/arXiv/GitHub URLs, upstream class/module identifiers, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), and domestic mirrors: **0 provenance leaks, 0 anonymity leaks**.

---

## 3. Verdict
Task `bme-300-isbi-xlstm-hved-cross-modal-brain` passes all Role C final adjudication gates and is **finalized** as `sol62-medium-unsolved-0of1` (score `96/100`).
