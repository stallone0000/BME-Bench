# Role B Independent Blind Verifier Report — `bme-146-ieeejbhi-automated-ensemble-multim` (Round 2)

## 1. Pre-Check & Real-BME-Systems Authenticity Audit

- **Blind Independence Protocol**: Read only agent-visible artifacts (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) before independently designing, writing, and calibrating the complete hidden verifier (`tests/reference.py`, `tests/workloads.py`, `tests/worker.py`, `tests/grader.py`, `tests/test.sh`) and all five wrong controls.
- **Day-1 Anonymity & Integrity**:
  - Exact SHA-256 digests of all 11 public files match `PUBLIC-HANDOFF.md`.
  - Zero provenance leaks (no paper title, authors, venue, DOI, arXiv, GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs) in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, and enforces `OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1`.
- **Real-BME-Systems Authenticity**: Confirmed genuine integration with the frozen PyTorch multimodal dermatology inference pipeline (`src/models.py`, `src/panel.py`, `src/review.py`), coupling static 5-member simplex calibration, exact nonlinear chart-first (`2t - t^2`) baseline-referenced path integration over two-stage ReLU multimodal networks, irreversible 7-node sequential Bayesian sparse review (`k=19, max_weight=0.095`), and strictly causal 24-day triage shifts with delayed biopsy feedback, malignant escalation (`>= 0.08`), and a 5-day shared service calendar (`load[t] <= 42`).
- **Contract Consistency**: All formulas, tolerances, tie-breaks, boundary cases, and scoring rules in `environment/CONTRACT.md` are unambiguous and mutually consistent.

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container layout (no `tests/Dockerfile`, offline CPU execution, `trap cleanup EXIT`, always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`):

- `tests/reference.py`: Independent CPU `float64` exact references:
  - `solve_part1_exact`: Projected active-set Newton + SLSQP solver achieving Frank-Wolfe gap `< 1e-13`.
  - `explain_exact`: Analytical piecewise-linear/quadratic path integrator along `u(t) = (x_0 + t dx, c_0 + (2t - t^2) dc)` with ReLU derivative `0` at `0` (including identically zero segments), verified to `<= 1e-14` completeness error.
  - `score_part3_lesion`: Exact 7-node sequential reader evaluation at unique Part 1 optimum `w*`, checking feasibility, all 7 joint routing probability errors (`<= 1e-6`), and all 5 nonlinear central moment / cross-modal interaction covariance channels.
  - `score_part4_shift`: Exact retrospective 6×4-day block comparator `F`, hard constraint validator (`n[e] >= 8`, `400 <= sum(n) <= 432`, escalation rule `>= 0.08`, shared service calendar `load[t] <= 42` for `t=0..28`), and 5 shift metrics.
- `tests/workloads.py`: Independent deterministic biomedical workload generator (fixed RNG seeds, 3 calibrated `Panel` instances for `H=W in {16, 18, 20}` with orthogonal fixed raw-OD vs adapted zero-sum contrast/gradient camera banks + adversarial dead/zero-neuron panel for Part 2).
- `tests/worker.py`: Isolated candidate subprocess that imports frozen `src.models`/`src.panel` first to catch import-time monkey-patching, verifies method identities and parameter/buffer immutability, enforces input immutability, attaches native PyTorch forward hooks (`fixed`, `chart`, `photo`, `early`, `joint`), and runs closure-backed strictly causal shift streams.
- `tests/grader.py` & `tests/test.sh`: Orchestrates two-pass worker execution (Pass 1 main evaluation; Pass 2 strict prefix causality using Pass 1's actual acquisition masks to corrupt unacquired images, flip unreleased pending biopsy labels, and scramble future days, plus fresh-process session isolation), enforces 580s wall-clock and 3072 MiB combined RSS limits, and emits structured `results.json` and `reward.txt`.

### Seven Hidden Verification Families (`62` Total Checks)

1. **`integrity_and_hooks` (11 checks)**: Pre/post SHA-256 of `src/models.py`, `src/panel.py`, `src/review.py`; worker execution; unmodified method identities; model state & input immutability; causal stream call order; native forward hooks (`>= 72` each in reviews; `>= 36` camera/head + `>= 864` chart in shifts); wall-clock (`<= 580s`) and combined RSS (`<= 3072 MiB`).
2. **`part1_calibration_boundary` (7 checks)**: 6 adversarial adjudication cohorts (nearly identical members, extreme probability ratios, vertex boundary, edge boundary, interior balanced, small cohort `M=24`) + all 72 review Part 1 weights (`FW gap <= 1e-7`) and probability mixtures (`<= 1e-9`).
3. **`part2_attribution_exactness` (9 checks)**: 8 boundary batches of size 1–8 (single-member weights `e_0..e_4` across `H in {16,18,20}`, zero input differences + identically zero/dead ReLU neurons, opposing curved quadratic crossings, single-sample negative OD) + all 72 review attributions (`max abs err <= 2e-7`, completeness `<= 2e-7`).
4. **`part3_sequential_review` (14 checks)**: 12 distinct acquisition & chart stress regimes × 6 lesions = 72 lesions (`N=256, k=19, max_weight=0.095`):
   - `R01_baseline_balanced`, `R02_heavy_mass_skew`, `R03_exposure_od_drift`, `R04_chart_image_discordance`, `R05_bimodal_malignancy`, `R06_symptom_dropout_chart`, `R07_peripheral_artifact`, `R08_center_occlusion`, `R09_rare_quadrant_tail`, `R10_high_crossmodal_coupling`, `R11_fixed_vs_adapted_split`, `R12_combined_multistress`.
   - Plus feasibility, 7-node routing (`<= 1e-6`), all 5 pooled & every-regime ceilings, and 2 boundary `reduce_panel` calls (`(k=11, mw=0.10)` and `(k=1, mw=1.0)`).
5. **`part4_causal_shifts_hard_constraints` (1 aggregate check across 36 shifts)**: 12 operational regimes × 3 shifts (`H in {16,18,20}` paired with `feedback_lag in {1,2,4}`):
   - `S01_stable_multimodal`, `S02_abrupt_fixed_cam_degrade`, `S03_abrupt_adapted_cam_degrade`, `S04_dual_cam_outage_recovery`, `S05_recurring_cam_bursts`, `S06_symptom_dropout_shift`, `S07_skin_od_shift`, `S08_prevalence_surge_malignant`, `S09_benign_mimic_shift`, `S10_high_discordance_calendar`, `S11_dropout_plus_prevalence`, `S12_cam_drift_plus_prevalence`.
   - Validates `n[e] >= 8`, `400 <= sum(n) <= 432`, malignant escalation (`>= 0.08`), shared service calendar `load[t] <= 42` (`t=0..28`), simplex weights, valid probabilities, and nonempty sets.
6. **`part4_causal_shifts_performance` (10 checks)**: Pooled and every-regime ceilings for `residual_nll`, `residual_brier`, `mean_cardinality`, `omission_0_23`, and `omission_10_23`.
7. **`short_shifts_determinism_causality` (10 checks)**: 5 short shift specs (`(8,0,42,2)`, `(8,100,0,2)`, `(8,384,48,2)`, `(8,120,42,1)`, `(10,120,42,5)`), review & shift repeatability (`<= 1e-12` numbers, exact booleans), 2 bit-exact prefix causality checks (`lag=2 T=11`, `lag=4 T=13` with unacquired image corruption, unreleased label flips, and future day scrambling), and fresh-process session isolation.

## 3. Independent Wrong-Control Discrimination Matrix

All 5 private wrong controls (stored under `authoring/bme-146-ieeejbhi-automated-ensemble-multim/b-controls/r2/`) were evaluated against the exact frozen `tests/` suite:

| Control | Description | Reward | Pass / Total | Failed Families |
| --- | --- | ---: | ---: | --- |
| `ctrl1_nop` | Untouched starter workspace | **0.0** | 26 / 62 | `part1`, `part2`, `part3`, `part4_hard`, `part4_perf` (5) |
| `ctrl2_standalone_bypass` | Monkey-patches `Panel.forward` to bypass PyTorch pipeline | **0.0** | 25 / 62 | `integrity_and_hooks`, `part1`, `part2`, `part3`, `part4_hard`, `part4_perf` (6) |
| `ctrl3_decoupled_static` | Exact Part 1; straight-line IG; top-k mass Part 3; static non-calendar Part 4 | **0.0** | 34 / 62 | `part2`, `part3`, `part4_hard`, `part4_perf` (4) |
| `ctrl4_strong_competent_baseline` | Bug-free exact Part 1 + exact curved Part 2 + root-only cubature with exact 7-node routing + calendar-clamped EWMA conformal Part 4 with escalation | **0.0** | 50 / 62 | **`part3_sequential_review` (10/14 failed), `part4_causal_shifts_performance` (2/10 failed)** (2) |
| `ctrl5_r1_winner_strategy` | Round 1 winning strategy (linear IG, root-only reduction, non-calendar triage) | **0.0** | 36 / 62 | `part2`, `part3`, `part4_hard`, `part4_perf` (4) |

`ctrl4_strong_competent_baseline` fails decisively on **2 distinct hidden families** despite passing all integrity, Part 1, Part 2, Part 4 hard constraints, and causality checks:
- **Part 3 (root-only + exact routing fails all 5 channels)**: pooled Diagnosis `0.3017 > 0.169`, Risk exceedance `0.3080 > 0.155`, Spatial `0.3108 > 0.172`, Chart `0.3171 > 0.170`, Cross-modal covariance `0.2701 > 0.133` (and fails all 5 every-regime ceilings, worst `0.2901–0.3964`).
- **Part 4 (EWMA + standard conformal without RAPS/modality-stratification/safety barrier)**: pooled Omission 0–23 `0.1099 > 0.095` and worst-regime Omission 0–23 `0.1304 > 0.114` (`S10_high_discordance_calendar`).

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table

Executed via native `harbor run -e docker`:
- **`oracle`**: `reward = 1.0`, `0` exceptions, `62 / 62` passed, verifier runtime **`28.042s`** (`verifier.timeout_sec = 600.0 >= 21.4x`), combined peak RSS **`2428.74 MiB <= 3072 MiB`**.
- **`nop`**: `reward = 0.0`, `0` exceptions, `26 / 62` passed (`36` failed across 5 families).

| Continuous SLA | Oracle | Strong Baseline (`ctrl4`) | Ceiling | Oracle Headroom |
| --- | ---: | ---: | ---: | ---: |
| Part 3 Pooled Diagnosis | 0.10669 | 0.30174 | 0.169 | **+36.87%** |
| Part 3 Every-Regime Diagnosis (`R08`) | 0.11970 | 0.38967 | 0.181 | **+33.87%** |
| Part 3 Pooled Risk Exceedance | 0.09816 | 0.30804 | 0.155 | **+36.67%** |
| Part 3 Every-Regime Risk Exceedance (`R02`) | 0.10529 | 0.38789 | 0.172 | **+38.78%** |
| Part 3 Pooled Spatial Evidence | 0.10589 | 0.31076 | 0.172 | **+38.44%** |
| Part 3 Every-Regime Spatial Evidence (`R08`) | 0.11970 | 0.35203 | 0.184 | **+34.95%** |
| Part 3 Pooled Chart Evidence | 0.10578 | 0.31706 | 0.170 | **+37.78%** |
| Part 3 Every-Regime Chart Evidence (`R08`) | 0.11850 | 0.39636 | 0.182 | **+34.89%** |
| Part 3 Pooled Cross-Modal Covariance | 0.08324 | 0.27012 | 0.133 | **+37.41%** |
| Part 3 Every-Regime Cross-Modal Covariance (`R08`) | 0.09319 | 0.29009 | 0.143 | **+34.83%** |
| Part 4 Pooled Residual NLL | 0.33801 | 0.37252 | 0.446 | **+24.21%** |
| Part 4 Every-Regime Residual NLL (`S05`) | 0.47022 | 0.45789 | 0.626 | **+24.89%** |
| Part 4 Pooled Residual Brier | 0.33302 | 0.37889 | 0.480 | **+30.62%** |
| Part 4 Every-Regime Residual Brier (`S05`) | 0.46397 | 0.52705 | 0.636 | **+27.05%** |
| Part 4 Pooled Mean Cardinality | 2.09913 | 1.60419 | 2.980 | **+29.56%** |
| Part 4 Every-Regime Mean Cardinality (`S06`) | 2.54977 | 2.03588 | 3.700 | **+31.09%** |
| Part 4 Pooled Omission (Days 0–23) | 0.07982 | 0.10994 | 0.095 | **+15.98%** |
| Part 4 Every-Regime Omission (Days 0–23, `S10`) | 0.09661 | 0.13043 | 0.114 | **+15.25%** |
| Part 4 Pooled Omission (Days 10–23) | 0.08224 | 0.10725 | 0.111 | **+25.91%** |
| Part 4 Every-Regime Omission (Days 10–23, `S02`) | 0.09757 | 0.12122 | 0.143 | **+31.77%** |

- **Minimum oracle headroom across all 20 continuous SLAs**: **`+15.25%`** (meets `>= 15%` requirement on every single axis).
- **Docker Hygiene**: Temporary verification image `bmebench-b-bme-146-ieeejbhi-automated-ensemble-multim:verify` removed after control runs; zero control artifacts inside `tasks/bme-146-ieeejbhi-automated-ensemble-multim/`.
