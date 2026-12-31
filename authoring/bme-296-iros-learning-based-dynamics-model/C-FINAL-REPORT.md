# Role C Final Gate Adjudication Report — `bme-296-iros-learning-based-dynamics-model`

- **Task ID**: `bme-296-iros-learning-based-dynamics-model`
- **Subdomain / Stack**: `T09_BRB` / `physics-robotics` (CPU-only, `gpu_required: false`)
- **Final Decision**: **`finalized`** (`sol62-medium-unsolved-0of1`, round `0`, score **`94/100`**)

## 1. Native Harbor 0.28.0 Difficulty Gate Audit (`gpt-6.2-sol medium`, Round 0)
- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-296-iros-learning-ba-r0-a1-1798714244/bme-296-iros-learning-based-dyna__26kn7qf`
- **Execution Validity**: **100% valid execution** (`reward = 0.0`, `reward_valid = true`, `exception_info = null`, `rate_limited = false`, `63` turns, `44` command executions, `7,483` reasoning tokens, `714.15 s` total trial wall time, `133.394 s` verifier runtime, `1463.98 MiB` peak RSS, `1` CPU thread). Zero Docker, Harbor, or proxy infrastructure errors.
- **Verifier Breakdown (`73/99` passed, `26/99` failed)**:
  - **Passed (`73/99`)**: All `19/19` workspace integrity & anti-bypass checks, all `4/4` pooled control checks (`ctrl_p_pooled = 1.189 <= 1.74 mm`, `ctrl_a_pooled = 0.142 <= 0.326 deg`, `ctrl_du_pooled = 0.136 <= 0.342 mm/s`), all `5/5` mechanical envelope & clinical safety bounds (`|u| <= 7.758`, trio sum `8.88e-16`, `|l| <= 3.249 mm`, clearance `<= 10.279 mm`, `|du| <= 1.574 mm/s`), all `36/36` per-regime control checks across `R01–R12`, all `4/4` adversarial contract/non-contiguous/causality/stateless/small-B probes, and all `3/3` resource/runtime checks.
  - **Failed (`26/99`)**: Exclusively open-loop prediction accuracy — `pred_p_pooled = 1.3274 mm` (limit `0.580 mm`), `pred_a_pooled = 0.1420 deg` (limit `0.076 deg`), and both `pred_p` / `pred_a` across all 12 regimes (ranging from `0.902 mm / 0.100 deg` on `R01_nominal_bench` to `2.364 mm / 0.232 deg` on `R09_heavy_payload_shifts`).
- **Root-Cause Adjudication (Genuine Complexity, Zero Task/Grader Bug)**:
  - Inspecting `agent/codex.txt` confirms the solver read `CONTRACT.md` and `models/*.py`, implemented a real per-assembly system identification model in `models/dynamics.py` and a real Gauss-Newton / Levenberg-Marquardt preview MPC controller with braking-room projection in `models/policy.py`, and passed `smoke.py`.
  - Its prediction failure stemmed from genuine nonlinear system-identification mistakes: (i) building a heavily over-parameterized (~400+ feature) regression basis in raw 9-tendon coordinates without projecting out the 3-tendon common-mode nullspace via `routing().T`, causing collinearity and variance inflation over `1,120` noisy calibration samples; (ii) applying arbitrary multi-width binomial + fixed causal IIR smoothing filters (`[1.485, -0.60]`) that smeared fast inertial and load-shift transients (`R09` degraded to `2.364 mm`); and (iii) imposing strong hardcoded nominal priors. Even on its own synthetic plant test, the solver observed prediction error exceeding pooled limits (`0.626 mm / 0.098 deg`) and stopped without fixing the model.
  - By contrast, the independent 30-line oracle `solution/transmission.py` uses a compact 74-feature differential-subspace (`routing().T / 1.5`) load-modulated ridge model + Cholesky-whitened L-BFGS differentiable preview planner (`solution/planner.py`) with zero leakage of the blind Role B simulator (`tests/bench_sim.py`).

## 2. Native Harbor 0.28.0 Oracle & Nop Verification
- **Harbor `oracle`** (`bme-pf-bme-296-iros-learning-based-dy-ora-r0`): `reward = 1.0`, `99/99` passed, `0` exceptions, `reward_valid = true`, `117.281 s` verify time (`< 570 s` watchdog / `600 s` timeout), `1378.98 MiB` peak RSS (`< 3072 MiB`). Fair oracle headroom of `18.2%–40.1%` across all pooled and max-regime continuous SLAs (`pred_p_pooled = 0.417 mm`, `pred_a_pooled = 0.0555 deg`, `ctrl_p_pooled = 1.182 mm`, `ctrl_a_pooled = 0.2455 deg`, `ctrl_du_pooled = 0.2166 mm/s`).
- **Harbor `nop`** (`bme-pf-bme-296-iros-learning-based-dy-nop-r0`): `reward = 0.0`, `0` exceptions, `reward_valid = true`.
- **Discrimination Controls**: All `5/5` wrong controls (`nop`, `standalone_bypass`, `decoupled_static`, Role B `strong_competent_baseline`, Role A `strong_competent_baseline`) fail `0.0`.

## 3. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity
- **`paper.txt`**: Verified (`43,419` chars `>= 14,000`, `891` lines) — full text of *"Learning-Based Dynamics Modeling and Robust Control for Tendon-Driven Continuum Robots"* (arXiv:2604.25691v2, 23 Jun 2026; IEEE/RSJ IROS 2026, DOI `10.1109/iros61738.2026.11777255`).
- **`paper.pdf`**: Verified (`4.6 MB`, PDF v1.7, 8 pages).
- **`upstream-repo/`**: Verified official `https://github.com/ziqingzou/continuumcontrol` at commit `36b5d4b38d5d9c5cb42306939da6098c527b0f60`.
- **`PROVENANCE.md`**: Verified exact 2026 IROS venue/DOI, arXiv PDF, official repo commit, and Paper Sections/Equations (III.A–V.C, Figs 1–7, Eqs 1–11, Tables I–II) ↔ Upstream Repo Files mapping.
- **Zero Leaks in `tasks/bme-296-iros-learning-based-dynamics-model/`**: Deep regex scan across all 17 task files returned `0` provenance leaks (paper title, authors, venue, DOI, URLs, repo names) and `0` anonymity/infrastructure leaks (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, domestic mirrors).
