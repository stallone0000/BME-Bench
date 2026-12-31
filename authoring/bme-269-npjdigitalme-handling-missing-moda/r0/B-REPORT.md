# Role B Independent Verification Report — `bme-269-npjdigitalme-handling-missing-moda`

## 1. Pre-Check: Blind Independence, Anonymity & Real-BME-Systems Authenticity

- **Blind Design Protocol**: All hidden verification code under `tasks/bme-269-npjdigitalme-handling-missing-moda/tests/` (`regimes.py`, `verify.py`, `test.sh`) was designed and built strictly from the agent-visible specification (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/backbone.py`, `environment/survival.py`, `environment/smoke.py`, `environment/Dockerfile`, `environment/NOTICE`, and `PUBLIC-HANDOFF.md`). `solution/` was inspected only after running the frozen verifier against our controls and native Harbor 0.28.0 `oracle` (which surfaced one out-of-contract assumption in our initial draft—multiplicative cross-channel mixing `A != I`, never stated in `CONTRACT.md`—which we aligned strictly back to the contract's four stated mechanisms: channel biases, correlated specimen shifts, moderate measurement noise, and large individual reading errors).
- **Day-1 Anonymity & Zero Provenance Leaks**: Verified exact SHA-256 match of all 8 public files against `PUBLIC-HANDOFF.md`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs appear in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Docker & Base Image Compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, retains default root user for Harbor Codex compatibility, and pins `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Authentic multi-modal thoracic oncology survival transfer task wired directly through the frozen upstream `MultimodalSurvivalLearner` (`CategoricalFeatureTokenizer`, masked `MultiHeadAttention`, missing-modality branch zeroing, depth-2 soft tree `Interaction`, and risk readout) and upstream `CoxLoss` (Breslow partial log-likelihood with risk-set matrix `get_R_matrix`).

---

## 2. Independent Verifier Architecture (`tests/`)

Harbor 0.28.0 copies `tests/` into `/tests/` inside the `main` container after the agent exits and executes `/tests/test.sh` offline (`allow_internet = false`).

- `tests/test.sh`: Creates `/logs/verifier`, sets 2-thread CPU caps, cleans temporary files via `trap cleanup EXIT`, runs `/tests/verify.py` under a `560s` timeout guard, and guarantees valid `/logs/verifier/results.json` and `/logs/verifier/reward.txt` (`1.0` iff 100% of mandatory checks pass, else `0.0`) on crash or timeout.
- `tests/regimes.py`: Deterministic, seed-fixed generator for 12 distinct adversarial clinical/physical regimes × 3 independent center draws (= 36 draws), plus exact `CONTRACT.md` Cox partial-likelihood / Breslow reference solver and all 5 audit metrics (`Transfer`, `Early`, `Late`, `Order`, `Withdrawal`).
- `tests/verify.py`: Evaluates `/workspace/survival.py` and `/workspace/backbone.py` freshly on read-only C-contiguous `float64` inputs across **7 mandatory verification families (30 checks)**:

| # | Family | Checks | What It Verifies |
|---|---|---:|---|
| 1 | `integrity_and_anti_bypass` | 4 | Exact SHA-256 of `/workspace/backbone.py` (`479925e0...ce59`), clean imports, upstream `CoxLoss` (`torch.nn.Module`, `neg_par_log_likelihood`, `forward`) intact vs analytical reference, frozen `MultimodalSurvivalLearner.scores` unpatched |
| 2 | `interface_contract_and_safety` | 2 | Read-only C-contiguous `float64` inputs, exact `float64` return dtype/shape, exact NaN mask match (including fully absent & partially missing rows), `[-12, 12]` bounds, `b in [0.25, 2.0]`, `0 < h[0] <= h[1] <= h[2] <= 20` |
| 3 | `adversarial_calibration_boundaries` | 4 | Contract-legal boundary regimes: lower bound `b=0.25` (weak/inverted signal), upper bound `b=2.0` (steep hazard), early-only deaths (`h[0]==h[1]==h[2]`), and uncentered shifted scores (`+2.2`) with heavy 6-month Breslow ties |
| 4 | `determinism_and_statelessness` | 1 | Bit-exact repeat (`<= 1e-12`) of `restore` (3 streams) and `calibrate` after an intervening shifted center draw |
| 5 | `hidden_12_regimes_max_regime_slas` | 12 | Every-regime SLA caps across all 12 hidden regimes (3 independent draws/regime; RMS for `Order`) |
| 6 | `hidden_12_regimes_pooled_slas` | 5 | Equal-weighted pooled 12-regime SLA caps across all 5 error axes (`Transfer`, `Early`, `Late`, `Order`, `Withdrawal`) |
| 7 | `resource_and_memory_budget` | 2 | Peak RSS `<= 3072 MiB` (`3 GiB`) and runtime cleanly within verifier budget |

### 12 Hidden Clinical/Physical Regimes (`tests/regimes.py`)

All 3 streams arrive on different reliability scales (clinical `0.80×`, CT `1.00×`, biopsy slide `1.22×` noise; `0.75×/1.00×/1.25×` outlier rate):

1. `R01_baseline_multistream`: Balanced multi-stream biases, rank-2 correlated specimen shifts, moderate noise, sparse outliers, informative missingness.
2. `R02_panel_heavy_outliers`: Heavy extraction errors (`11%`, `±5.4`) in the paired QC panel vs milder patient errors (`3.5%`).
3. `R03_patient_heavy_outliers`: Clean panel (`1.5%`) vs heavy patient extraction errors (`7.2%–7.8%`, `±4.8`).
4. `R04_strong_specimen_shifts`: Rank-3 correlated specimen shifts amplified in patients (`0.55` vs `0.42` in panel).
5. `R05_case_mix_mean_shift`: Opposite historical (`+0.80`) and evaluation (`-0.60`) case-mix shifts relative to QC panel.
6. `R06_case_mix_cov_bimodal`: Within-batch bimodal subpopulation mixture + shifted biological covariance.
7. `R07_bursty_complete_profile_errors`: Mostly complete profiles (`2%` coord missing) with `16%` bursty 2–3 channel extraction failures (`±5.0`).
8. `R08_informative_stream_absence`: Severe risk-driven whole-stream absence (`42%` CT, `48%` slide absent preferentially in high-risk patients).
9. `R09_partial_coord_dropout`: Heavy within-stream partial coordinate missingness (`22%`) correlated with severity.
10. `R10_within_and_between_acq_shift`: Within-batch two-scanner acquisition mixture + stronger evaluation batch shifts and outlier rate.
11. `R11_steep_hazard_heavy_censor`: Steep true log-hazard slope (`B=1.35`) with heavy right-censoring and early/mid ties.
12. `R12_shallow_hazard_combined`: Shallow slope (`B=0.55`), late-weighted mortality, bimodal case mix, and combined artifacts.

---

## 3. Discrimination Control Matrix (6 Wrong Controls + Alternative Solver + Native Harbor Baselines)

All private control implementations are kept strictly under `authoring/bme-269-npjdigitalme-handling-missing-moda/b-controls/` (never inside `tasks/`).

| Candidate | Description | Passed | Reward | Time (s) | Pooled Transfer (≤0.0830) | Pooled Early (≤0.01945) | Pooled Late (≤0.02245) | Pooled Order (≤0.1830) | Pooled Withdrawal (≤0.03630) | Max-Regime Transfer (≤0.0930) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle`** | Task `solution/solve.sh` (native Harbor 0.28.0) | **30/30** | **1.0** | **57.9** | **0.06628** | **0.01308** | **0.01578** | **0.12620** | **0.02723** | **0.07180** |
| **Harbor `nop`** | Untouched starter workspace (native Harbor 0.28.0) | 6/30 | **0.0** | 3.0 | `inf` | `inf` | `inf` | `inf` | `inf` | `inf` |
| Control 1 (`nop` manual) | Untouched starter workspace | 6/30 | **0.0** | 4.6 | `inf` | `inf` | `inf` | `inf` | `inf` | `inf` |
| Control 2 (`standalone_bypass`) | Drops `torch.nn.Module`/`CoxLoss`, clips `x`, fixed `(b,h)` | 8/30 | **0.0** | 57.9 | 0.83918 | 0.14896 | 0.21014 | 0.40239 | 0.34081 | 0.95384 |
| Control 3 (`naive_decoupled`) | Per-channel mean/std scaling + fixed `b=1`, uncensored hazard | 9/30 | **0.0** | 61.7 | 0.46384 | 0.13931 | 0.15429 | 0.38331 | 0.24562 | 0.53739 |
| Control 4A (`strong_invreg`) | **Strong classical**: exact Cox/Breslow + Huber/Ridge inverse regression + MAD clip | 13/30 | **0.0** | 96.9 | 0.29781 | 0.08292 | 0.10176 | 0.31992 | 0.15886 | 0.38957 |
| Control 4B (`strong_diag_em`) | **Ultra-strong**: exact Cox/Breslow + forward Huber + Cohort EM + Cauchy-Schwarz MV outlier detector, **diagonal `Sigma_e` only** | 14/30 | **0.0** | 104.8 | 0.11701 | 0.02458 | 0.02897 | 0.17371 | 0.05019 | 0.17704 |
| Control 4C (`strong_panel_corr_wiener`) | **Strong classical**: exact Cox/Breslow + additive offset + full correlated panel Wiener + univariate MAD clip | 13/30 | **0.0** | 86.8 | 0.29975 | 0.07687 | 0.09506 | 0.30899 | 0.14774 | 0.41384 |

- **All 6 wrong controls score `0.0`**, including three genuinely strong, bug-free classical/EM baselines (4A, 4B, 4C) that implement exact Cox/Breslow calibration and fail across 12/12 hidden regimes and 4–5 pooled SLA axes because they omit at least one essential coupled mechanism (correlated specimen-shift covariance, multivariate outlier rejection, or shift-robust cohort inference).

---

## 4. Native Harbor 0.28.0 Oracle Headroom & Runtime Verification

- **Oracle job**: `synth/b-verify-jobs/bme-269-npjdigitalme-handling-missing-moda-oracle` -> `reward = 1.0`, `0` exceptions, verifier runtime `57.94s` (`timeout_sec = 600.0`, **`10.4×` margin** `>= 4×`), peak RSS `591.18 MiB` (`<= 3072 MiB`).
- **Nop job**: `synth/b-verify-jobs/bme-269-npjdigitalme-handling-missing-moda-nop` -> `reward = 0.0`, `0` exceptions, verifier runtime `2.99s`.

| Axis | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Max-Regime | Regime Limit | Max-Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| **Transfer** | 0.06628 | ≤ 0.08300 | **+20.1%** | 0.07180 (`R09`) | ≤ 0.09300 | **+22.8%** |
| **Early** | 0.01308 | ≤ 0.01945 | **+32.7%** | 0.01666 (`R09`) | ≤ 0.02700 | **+38.3%** |
| **Late** | 0.01578 | ≤ 0.02245 | **+29.7%** | 0.02130 (`R09`) | ≤ 0.02845 | **+25.1%** |
| **Order** | 0.12620 | ≤ 0.18300 | **+31.0%** | 0.14521 (`R09`) | ≤ 0.21500 | **+32.5%** |
| **Withdrawal** | 0.02723 | ≤ 0.03630 | **+25.0%** | 0.03444 (`R11`) | ≤ 0.04780 | **+27.9%** |

All binding continuous SLA axes satisfy `>= 15%` fair oracle headroom (`+20.1%` to `+38.3%`), with the primary binding Transfer axis sitting cleanly in the `15%–24%` sweet spot (`+20.1%` pooled, `+22.8%` max-regime). Temporary verification Docker image `bmebench-b-bme-269-npjdigitalme-handling-missing-moda:verify` was removed and zero orphaned containers remain.

**Verdict**: **`ready_for_c`**.
