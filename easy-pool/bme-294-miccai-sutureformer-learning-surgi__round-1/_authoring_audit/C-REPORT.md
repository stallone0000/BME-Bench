# Role C Independent Engineering, Real-Systems & Anonymity Audit Report (Round 1)

- **Task ID**: `bme-294-miccai-sutureformer-learning-surgi`
- **Theme / Stack**: `T09_BRB` / `physics-robotics` (`bmebench-base-physics-robotics:arm64`)
- **Verdict**: `ready_for_luna`
- **Audit Score**: `96 / 100`
- **Real-Systems Verified**: `true`
- **Anonymity Clean**: `true`
- **Defects**: `0`

---

## 1. Full-Text 2025–2026 Paper & Official Repo Verification (PASS)

| Check | Verified Evidence | Status |
|---|---|---|
| Publication year | `seed_spec.json` (`pub_year = 2026`, MICCAI 2026, arXiv:2603.26720) | PASS |
| `paper.pdf` | Valid PDF 1.7, 11 pages, 2,465,321 bytes (`pdfinfo` confirms exact title *SutureFormer: Learning Surgical Trajectories via Goal-conditioned Offline RL in Pixel Space* and all 11 authors) | PASS |
| `paper.txt` | 28,157 bytes (`>= 14,000` chars requirement met) | PASS |
| `PROVENANCE.md` | Maps concrete paper sections/equations/tables (§2, §2.1, §2.2 Eqs 1–2 & Fig 1, §2.3 Eqs 3–5, §2.4, §§3–4 Table 1) to `sutureformer/` modules and transparently documents the Round 1 compliant-fixture extension | PASS |
| `upstream-repo/` | Present at exact verified HEAD `21dece4dbcb2fe8ab90f097b21e75f38185bd25e` (`https://github.com/haroldhuanrongliu/miccai2026_sutureformer`) | PASS |
| Substantive code integration | `environment/collate.py` (75 L), `environment/guidance.py` (47 L), and `environment/direction_map.py` (41 L) are byte-for-byte matches to `upstream-repo/sutureformer/{datasets/collate.py,datasets/guidance.py,utils/direction_map.py}`. `environment/guidance_extrapolation.py` and `environment/evaluator.py` (`Evaluator._rollout_batch`) directly adapt the upstream masked rollout, guidance, 9-direction softmax integration, and anisotropic pixel projection on the critical execution path. `standalone_bypass` fails (`reward = 0.0`, 26/57 checks, fails `policy_goal_sensitivity` and 30/30 accuracy checks). | PASS |

---

## 2. Day-1 Anonymity & Environment Hygiene Check (PASS)

- **Provenance & identifier scan**: Recursive case-insensitive grep across all of `tasks/bme-294-miccai-sutureformer-learning-surgi/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) for paper title/acronyms (`sutureformer`), venue (`miccai`), arXiv ID (`2603.26720`), all 11 author names, repo owner/URLs (`haroldhuanrongliu`, `github.com`, `gitlab.com`, `arxiv`, `biorxiv`, `doi.org`, DOI patterns), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group/paths (`labdata`, `/data/shared`), mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), and task ID (`bme-294`) returned **0 leaks** (the sole pattern hit is the required `author_name = "BME-Bench"` line in `task.toml`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T09_BRB"`, `verifier.timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and **no `[verifier.environment]`** block.
- **Immutable workspace hashes**: All 7 immutable files (`CONTRACT.md`, `collate.py`, `direction_map.py`, `evaluator.py`, `guidance.py`, `smoke.py`, `stream.py`) and 2 editable starters (`guidance_extrapolation.py`, `model.py`) match the exact SHA-256 digests enforced in `tests/verify.py`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Authentic biomedical robotics computation**: The task genuinely requires coupled multi-modal endoscopic needle-drive state estimation and trajectory control integrated directly into the upstream pixel-space surgical navigation rollout engine:
  1. Subpixel tissue texture registration (`drift`) to decouple camera/mucosa translation from needle kinematics.
  2. Weak-perspective curved metallic shank segmentation, conic initialization, and iterative transverse intensity-profile + diametric cap-edge refinement under blur, glare, noise, edge black-padding, and transient tool occlusion.
  3. Robust 3-bridge indentation pulse demodulation (cancelling per-stroke offset, linear drift, and impulsive spikes) coupled with regularized nonlinear/interaction fixture response modeling for both angular progress and contact center compliance across 4 hidden mechanical regimes.
  4. Calibrated 9-direction softmax-weighted navigation policy respecting step-length (`<= 13 px`) and acceleration (`<= 8 px/frame²`) operating limits and directional Brier calibration.
- **Container & resource discipline**: `environment/Dockerfile` uses `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, runs 100% offline deterministically on CPU, and stays at `852.0 MiB` combined peak `VmHWM` (`27.7%` of the `3072 MiB` budget).
- **Oracle integrity**: `solution/solve.sh` only copies `solution/{model,guidance_extrapolation}.py` into `/workspace/`; neither file accesses `/tests/` or cheats.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **No recipe leakage / no trivial shortcut**: `environment/CONTRACT.md` specifies the physical camera/jig/bridge model, tensor shapes, operating limits, and exact metric definitions without leaking closed-form estimation recipes (such as Huber clipping thresholds, quadratic ridge design, or Gauss-Newton profile refinement).
- **100% fairness**: Every tested check (all 57 assertions across 8 families), unit/coordinate convention, rounding rule (`ties-to-even`), spline boundary condition (`natural` through observed pins only), metric formula, and all 30 inclusive ceilings are explicitly stated in `instruction.md` + `environment/CONTRACT.md`. Zero host-load microbenchmarks.
- **Oracle headroom**: All 30 continuous metrics (pooled + 4 hidden regimes × 6 metrics) achieve **`>= 20.64%` headroom** (min `20.64%` on `late_drag_brier`, max `44.85%` on `early_yield_landing`), comfortably exceeding the `>= 15%` threshold.
- **Control discrimination (Round 1)**: Verified directly in `b-controls/r1-results/*/results.json` and `b-controls/r1-controls/`:
  - `nop` (Harbor): `reward = 0.0` (23/57; fails edits, sensitivities, and 30/30 accuracy checks across 4/4 regimes).
  - `standalone_bypass`: `reward = 0.0` (26/57; fails `policy_goal_sensitivity` and 30/30 accuracy checks across 4/4 regimes).
  - `decoupled_static`: `reward = 0.0` (27/57; fails 30/30 accuracy checks across 4/4 regimes; pooled ADE `2.5483`).
  - `strong_competent_baseline` (retains full oracle vision, conic refinement, robust pulse demodulation, smoothing, and calibrated controller, dropping only quadratic bridge interactions to linear ridge regression): `reward = 0.0` (27/57; fails 30/30 accuracy checks across 4/4 regimes; pooled ADE `2.2497`, Landing `5.8006`, Brier `0.2527`).
  - `r0_winner` (archived Round-0 winning strategy): `reward = 0.0` (27/57; fails 30/30 accuracy checks across 4/4 regimes; pooled ADE `3.2117`, Landing `7.1065`, Brier `0.3001`).

---

## 5. Native Harbor 0.28.0 Receipts Verification (PASS)

Inspected Role B's native Harbor 0.28.0 job artifacts directly (all task file mtimes `<= 19:51:34`, strictly preceding both Harbor runs; matching `task_checksum = f4970694d9c0e0da227b3f63fc709e2dd8ef1761cecc9b56114b90c37252619b`):

- **Oracle (`bme-294-miccai-sutureformer-learning-surgi-oracle`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `57/57` checks passed across all 8 families (`3,072` hidden movies processed in `135.379 s`, total `143.997 s` vs `600 s` timeout, combined `VmHWM = 852.0 MiB`, max replay error `0.000122 px`, max step `9.995 px`, max accel `4.119 px/frame²`).
- **Nop (`bme-294-miccai-sutureformer-learning-surgi-nop`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `23/57` passed (`34` failed across edits, both sensitivity probes, and all 30 pooled/per-regime metrics; `elapsed_sec = 45.747 s`).

---

## 6. Ground-Truth Spot-Checks (`tests/` vs `environment/CONTRACT.md`)

1. **Longitudinal error (`e_i`), Advance cost, and Landing cost** (`tests/verify.py` L163–198): Confirmed `p_all`/`q_all` prepend `p0`/`q0` so `v_1 = p_1 - p_0` and `w_1 = q_1 - q_0`; `kf_idx = arange(s-1, H, s)` selects exact future keyframes `i = s, 2s, ..., H` excluding the cut; `e_kf = sum((p_kf - q_kf) * w_kf) / max(||w_kf||, 1e-6)` uses the incoming single-frame pixel vector; `advance = fd + max(0, max_i e_i)` and `landing = fde + 2 * max(0, -e_H)` match `CONTRACT.md` verbatim.
2. **Float32 replay & Direction Brier score** (`tests/verify.py` L135–160, L200–216): Confirmed `replay_trace_f32` matches `evaluator.py` + `direction_map.py` in float32; Brier converts `w` to float32, divides by `(1263, 901)`, assigns index `8` (idle) for norm `< 1e-6`, else `argmax` cosine similarity over the 8 moving directions (smallest index wins ties), and averages the 9-element sum of squared probability differences over `H`.
3. **Sensitivity probes, simulator physics, and ceilings** (`tests/verify.py` L317–360, `tests/sim.py`): Confirmed `demos` rotation by `0.40 * t / (M - 1)` rad toward increasing angle, matched-state `(+0.025, -0.025)` clipped first-goal perturbation checked pre-clipping, weak-perspective singular values `(1, r)` with `r in [0.45, 1.0]`, natural cubic spline through `np.rint` observed keyframes only, symmetric `0-6 / 7-13 / 14-20` bridge pulse structure, and exact 4-decimal parity across all 30 pooled and per-regime ceilings.

---

## 7. Final Decision

Zero real defects found. All authenticity, paper/repo grounding, anonymity, fairness, Harbor receipt, and discrimination gates pass cleanly. Approved as **`ready_for_luna`** (`score = 96`).
