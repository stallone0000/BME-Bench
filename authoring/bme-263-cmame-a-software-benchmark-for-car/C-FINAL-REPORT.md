# Role C Final Gate Adjudication Report — `bme-263-cmame-a-software-benchmark-for-car`

- **Task ID**: `bme-263-cmame-a-software-benchmark-for-car`
- **Theme / Stack**: `T06_CPS` / `physics-robotics` (CPU-only, `gpu_required: false`, `linux/arm64`)
- **Final Status**: **`finalized`**
- **Difficulty Label**: **`sol62-medium-unsolved-0of1`** (`gate_mode: sol62_medium_x1`, `round: 0`)
- **Quality Score**: **96 / 100**
- **Verified UTC**: `2026-12-31T06:48:54Z`

---

## 1. Native Harbor 0.28.0 `gpt-6.2-sol medium` Trial Adjudication (VALID FAILURE — 0/1)

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-263-cmame-a-software-r0-a1-1798699104/bme-263-cmame-a-software-benchma__JUmAPND`
- **Execution Integrity**: Clean Harbor 0.28.0 + Docker execution (`exception_info: null`, `reward_valid: true`, `rate_limited: false`, elapsed `555.55s`, verifier `195.15s`, max batch `29.05s / 90s`, peak RSS `0.096 GiB / 3 GiB`). The agent completed 44 turns and 26 shell commands (`689,433` input tokens, `12,555` output tokens, `3,035` reasoning tokens), verified constitutive stress against finite differences (`~1e-9 kPa`), built synthetic validation suites, and passed `smoke.py`.
- **Verifier Outcome**: **`12/15` passed, `reward = 0.0`**.
  - **Passed (`12/15`)**: `F07_contract_constitutive_invariants` (`2/2`, `max_constitutive_err_kpa = 3.13e-13`, `determinism_max_dp = 0.0`, `determinism_max_dy = 0.0`), plus **10 of 12** hidden identification regimes (`R00`–`R04`, `R06`–`R10`), confirming zero ambiguity, hidden traps, or specification defects in `instruction.md` / `CONTRACT.md`.
  - **Failed (`3/15`)**:
    - `R05_heavy_gross_outliers` (`F03_slips_and_gross_errors`): failed all 6 metrics (`angle_deg = 0.555 > 0.304`, `log_passive = 0.0351 > 0.02638`, `contractility_kpa = 3.357 > 1.133`, `shift_ms = 0.633 > 0.227`, `viscosity_pas = 21.83 > 9.78`, `transfer_rmse_kpa = 0.557 > 0.174`).
    - `R11_compound_adversarial_stress` (`F06_coupled_kinematics_compound`): failed `contractility_kpa = 1.404 > 1.133` and `transfer_rmse_kpa = 0.226 > 0.174`.
    - `pooled_12_regime_limits` (`F08_pooled_sla_gate`): failed 3 of 6 pooled SLAs (`contractility_kpa = 0.9605 > 0.900` [`-6.72%`], `shift_ms = 0.1723 > 0.157` [`-9.75%`], `transfer_rmse_kpa = 0.1585 > 0.144` [`-10.09%`]).
- **Root Cause Analysis**: Genuine biomedical systems / robust statistical estimation complexity. The solver implemented a banded-Cholesky tridiagonal GLS estimator on adjacent differences using greedy discrete slip/glitch classification (`_contamination`, up to 36 thresholded iterations) and piecewise-linear spline drift calibration. Under `R05` (7.0% transient gross outliers with 2-frame bursts up to 24 kPa) and `R11` (compound 4.5% outliers + 3–5 slips + 12% scattered loss + systolic outages + bursty drift), discrete greedy classification breaks down, inflating residual errors across the batch. By contrast, the clean non-cheating oracle (`solution/inverse.inc`, gap-normalized differences with smooth redescending M-estimation `(1 + (u/3.15)^6)^-1`, trimmed sliding-window volatility estimation, and ply-shift swap global escape) passes **15/15** (`R05` transfer RMSE `0.1117 <= 0.174`, `R11` transfer RMSE `0.1229 <= 0.174`, pooled headroom `+20.58%` to `+47.76%`, `27.63s` total).

---

## 2. Absolute Final Gate — Paper, Official Repo, Harbor Receipts & Anonymity Check (PASS)

| Gate Check | Status | Verified Evidence |
|---|---|---|
| `paper.txt` (`>= 14,000` chars) | PASS | `authoring/.../paper.txt` exists: **79,135 bytes** (1,752 lines), full text of 2025 CMAME paper. |
| `paper.pdf` | PASS | `authoring/.../paper.pdf` exists: **7.4 MB**, 24 pages. |
| `upstream-repo/` | PASS | `authoring/.../upstream-repo/` exists; `git rev-parse HEAD` == `9342988bf46eda750d15b7801605ed500f85a7f9` (Ambit). |
| `PROVENANCE.md` | PASS | Documents exact 2025 venue (*CMAME* 435, 2025, 117485; DOI `10.1016/j.cma.2024.117485`) and explicit table mapping Paper §§2.1–2.3, 3.2–3.5, 4.1, 6.1 (Eqs 1–8, 12–17, 21; Tables 1–5) ↔ exact Ambit source files & line ranges. |
| Anonymity scan (`tasks/.../`) | PASS | **0 hits** across all files in `tasks/bme-263-cmame-a-software-benchmark-for-car/` for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs. |
| Provenance leak scan (`tasks/.../`) | PASS | **0 hits** across all agent-visible files (`instruction.md`, `task.toml`, `environment/*`) for paper title, authors, venue, DOI, URLs, or upstream solver name (`ambit`). Upstream MIT notice is properly confined to private `tests/NOTICE`. |
| Harbor Oracle / Nop receipts | PASS | Oracle (`QSW3Gvt`): `reward = 1.0` (`15/15`, `27.63s`, `+20.58%` min pooled headroom). Nop (`V2hGbri`): `reward = 0.0` (`1/15`, `6.54s`). All task source files unmodified since prior to oracle/nop verification. |

---

## 3. Final Decision

Task `bme-263-cmame-a-software-benchmark-for-car` is **finalized** as **`sol62-medium-unsolved-0of1`** (`score = 96`, `real_systems_verified = true`, `anonymity_clean = true`, `gpu_required = false`).
