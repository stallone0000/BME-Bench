# Role C Final Gate Adjudication Report — `bme-190-npjdigitalme-predict-gbm-a-multice`

- **Task ID**: `bme-190-npjdigitalme-predict-gbm-a-multice`
- **Subdomain / Stack**: `T10_TDST` / `physics-robotics` (CPU-only, `gpus = 0`)
- **Final Status**: **`finalized`**
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`** (`gate_mode = sol62_medium_x1`, Round 2)
- **Audit Score**: **96 / 100**
- **Verified UTC**: `2026-12-30T10:51:26Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate Adjudication (`gpt-6.2-sol medium`)

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-190-npjdigitalme-pre-r2-a1-1798626884/bme-190-npjdigitalme-predict-gbm__mzrZm9V`
- **Task Checksum**: `1653f1c9680126d924c98ce2e84d1a4828563b44f658e3935d53b477147e59e8` (matches verified Harbor oracle/nop baseline).
- **Execution Validity**: **PASS (100% valid execution)**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `reward: 0.0`, `rate_limited: false`.
  - Agent genuinely ran 69 turns / 56 command executions (`865.47 s` elapsed, `7,623` reasoning output tokens), compiled a custom C++17 interpolation/readout helper (`preprocessing/_interpolation.so`), implemented both required modules (`evaluation/evaluate.py` and `preprocessing/norm_ss_coregistration.py`), and verified locally against `smoke.py` and custom synthetic tests.
  - Verifier completed cleanly in `201.02 s` (`<= 585 s` budget) with `276.74 MiB` peak RSS (`<= 3072 MiB` budget) and zero Harbor/Docker/proxy errors.
- **Root-Cause Failure Analysis (`36/45` checks passed, `9/45` failed — genuine biomedical/algorithmic difficulty, zero task/grader bugs)**:
  - **Passed**: `F1_integrity_and_contract` (all file hashes, module-global hooks, read-only & no-subprocess checks), `F2_direct_evaluator_unit` (all 4 unit tests), `F6_regime_compound` (`40/40` safeguards, `+60.5%` to `+70.4%` headroom on all 5 ceilings), and all 5 pooled accuracy ceilings + resource budget in `F7`.
  - **Failed `F5_regime_resection` (4/6 checks failed)**: 2/40 resection subjects diverged into bad local minima (`joint_err = 10.7682` and `13.3398 > 1.0`), pushing regime averages past ceiling on `displacement` (`0.2290 mm` vs `0.142 mm`, `-61.3%`), `target_displacement` (`0.2539 mm` vs `0.157 mm`, `-61.7%`), and `two_way_transport` (`0.04165` vs `0.02635`, `-58.1%`).
  - **Failed `F3_regime_motion` (2/6 checks failed)**: 2/40 large-motion subjects hit safeguard outliers (`joint_err = 3.1548` and `8.8257 > 1.0`), pushing `displacement` mean to `0.1576 mm` vs `0.139 mm` (`-13.4%`) due to fixed-step damped Gauss-Newton lacking coarse-to-fine continuation and line search.
  - **Failed `F4_regime_distortion` (1/6 checks failed)**: All 5 regime averages passed, but 3/40 subjects violated the per-patient joint error bound (`joint_err = 1.1762`, `2.5682`, `2.3074 > 1.0`) under severe susceptibility phase distortion.
  - **Failed `F8_determinism_and_causal_invariance` (2/8 checks failed)**: Replay determinism failed on `Motion` (`max_df = 3.81e-4 mm`, `max_dg = 3.74e-4 mm`) and `Compound` (`max_df = 3.81e-4 mm`, `max_dg = 3.77e-4 mm`, vs `<= 1e-6 mm` contract limit; `Distortion` and `Resection` replayed at `0.0`). Root cause is the solver's multi-threaded `float32` BLAS `ssyrk`/`sgemv` accumulation (`threadpool_limits(limits=2)`) combined with hard-thresholded artifact/reliability gating (`|residual| < 0.10`, `_detect_artifacts`).

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity

| Check | Status | Verified Evidence |
|---|---|---|
| Full-text 2025–2026 `paper.txt` (`>= 14,000` chars) | **PASS** | `80,306` chars (`80,647` bytes) |
| Full-text `paper.pdf` | **PASS** | Valid 17-page PDF (`4,936,078` bytes), *npj Digital Medicine* (2026) / arXiv:2509.13360v2 |
| Official `upstream-repo/` | **PASS** | `https://github.com/brainlesion/predictgbm` @ `e845f0f70563339743600a264725391673761d39` |
| `PROVENANCE.md` mapping | **PASS** | `6,173` bytes; exact 2026 venue/DOI + Paper §2/§4/Figs/Equations ↔ upstream `predict_gbm/` file & line mappings |
| Zero provenance & anonymity leaks in `tasks/` | **PASS** | Full regex scan across `tasks/bme-190-npjdigitalme-predict-gbm-a-multice/`: **0** paper/author/venue/DOI/repo/user/host/mirror leaks (only standard Apache 2.0 URLs in `environment/LICENCE`) |
| Harbor 0.28.0 Oracle & Nop receipts | **PASS** | `harbor_oracle_reward = 1.0` (`45/45`, `69.50 s`, `138.6 MiB`), `harbor_nop_reward = 0.0` (`11/45`) |

---

## 3. Verdict

Task `bme-190-npjdigitalme-predict-gbm-a-multice` passes all Role C Final Gate criteria and is **finalized** as **`sol62-medium-unsolved-0of1`** (score **96/100**).
