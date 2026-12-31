# Role B Blind Independent Verification Report — `bme-269-npjdigitalme-handling-missing-moda`

**Verdict:** `needs_a_repair` (Role A's `solution/solve.sh` oracle fails the blind `CONTRACT.md`-compliant verifier with `0.0` [19/37 checks], whereas an independent blind reference solver written strictly from `CONTRACT.md` passes `1.0` [37/37 checks] on the exact same frozen verifier, and all 5 wrong controls — including a strong competent baseline and the archived Round 1 winning strategy — score `0.0`.)

---

## 1. Blind Pre-Check (Anonymity, Integrity & Real-BME-Systems Authenticity)

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were inspected strictly prior to touching `solution/` or `a-controls/`:
- **SHA-256 Digest Verification:** All 8 public files match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks:** Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, or `environment/**`. `NOTICE` carries compliant non-identifying CC BY-NC 4.0 attribution.
- **Docker & Runtime Hygiene:** `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, and sets `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity:** Genuine multimodal thoracic oncology survival service (`MultimodalSurvivalLearner` with `CategoricalFeatureTokenizer`, masked `MultiHeadAttention`, missing-modality branch zeroing, and `CoxLoss` Breslow partial likelihood) coupled with multi-version site migration, batch normalization jumps, shared cross-stream technical factors, sparse/burst extraction faults, focal findings overlapping fault amplitudes, and severity/version-dependent attrition.
- **Contract Clarity:** `CONTRACT.md` is unambiguous and mathematically well-posed, with no hidden traps.

---

## 2. Independent Hidden Verifier Design (`tasks/bme-269-npjdigitalme-handling-missing-moda/tests/`)

Built 100% blindly from `CONTRACT.md` (Harbor 0.28.0 main-container architecture, no `tests/Dockerfile`, offline CPU-only):
- `tests/generator.py`: Deterministic generator for 4 stress regimes × 8 independent centers (32 centers total, fixed seeds `41000..74700`), faithfully implementing all four processing stages in `CONTRACT.md`:
  - Standardized 3×16 central biology (`2` common + `2` stream-specific dominant factors + small coordinate-specific variation `sigma_id = 0.112–0.130`), with cohort and per-batch referral shifts in mean, covariance, and severity.
  - Genuine focal deviations (at most 1 per stream per record, signed `±[1.45, 3.50]`, overlapping fault amplitudes, occurring independently in unremarkable profiles, subsequently masked coordinates, and alongside faults).
  - Two unobserved processing software versions shared across all 3 streams, with batch- and severity-dependent prevalence (`>= 18%` each in panel, historical, and evaluation cohorts), distinct positive-diagonal well-conditioned affine maps `A[v, m]` (`diag in [0.92, 1.28]`, off-diagonal std `0.185`, `svals in [0.58, 1.95]`), distinct offsets `c[v, m]`, two shared cross-stream technical factors `L[v, m] t_i`, and moderate reading noise `sigma_eps = 0.030–0.034`.
  - Sparse (`1.5%–4.2%`) and burst (`1.0%–4.5%`, 3–5 coords/burst) signed extraction faults `±[1.45, 3.95]` with distinct panel vs patient rates.
  - Independent per-batch positive gains and offsets across 20 export batches (`40` panel / `128` patient rows per batch, randomly permuted within each batch; Normalization jumps up to `exp(±0.72) ≈ [0.49, 2.05]` and offsets `±1.70`).
  - Severity- and version-dependent whole-stream and coordinate missingness enforcing `>= 8` clinical coordinates and `0` or `>= 4` imaging coordinates.
  - Exact Breslow Cox reference math (`exact_cox_nll`, `exact_calibrate` with smaller-minimizer tie-breaking) and survival outcome generation guaranteeing deaths by month 12 and in the 64-row loss-check subset.
- `tests/worker.py`: Isolated candidate subprocess over dedicated OS pipes (immune to candidate stdout noise), enforcing read-only C-contiguous float64 inputs, SHA-256 input immutability checks, support for both `restore_joint` and 3× single-stream `restore` fallback, exact NaN-mask and `[-12, 12]` validation, `CoxLoss` `nn.Module` + 64-row checks, and `VmHWM` peak RSS reporting.
- `tests/verify.py`: Grader process verifying `backbone.py` byte-identical SHA-256, running `MultimodalSurvivalLearner` isolated from the candidate, evaluating **8 hidden verification families (37 checks total)**:
  1. `integrity_and_interface` (5 checks: `backbone.py` SHA-256, `survival.py` presence, worker import/entrypoint, `CoxLoss` 64-row `forward` & `neg_par_log_likelihood` to `1e-10`, all-32 restoration schema/mask/bounds/immutability).
  2. `calibration_validity` (2 checks: all-32 `(b, h)` agreement to `1e-5` and bounds `[0.25, 2]` / `(0, 20]`, all-32 evaluation survival curves finite, in `[0, 1]`, nonincreasing).
  3. `determinism_statelessness` (2 checks: repeating center 0 after all 32 centers matches restoration and calibration to `1e-12` absolute tolerance with identical mask).
  4. `regime_Referral` (5 checks vs `CONTRACT.md` Referral caps).
  5. `regime_Normalization` (5 checks vs `CONTRACT.md` Normalization caps).
  6. `regime_Contamination` (5 checks vs `CONTRACT.md` Contamination caps).
  7. `regime_Attrition` (5 checks vs `CONTRACT.md` Attrition caps).
  8. `pooled_and_resources` (8 checks: 5 Pooled caps + worker clean shutdown `<= 10s` + summed peak RSS `<= 3072 MiB` + total wall time `<= 550s`).
- `tests/test.sh`: `chmod +x` wrapper with `trap cleanup EXIT`, 560s subprocess timeout guard, and guaranteed `/logs/verifier/results.json` and `/logs/verifier/reward.txt` output.

---

## 3. Discrimination Matrix (5 Wrong Controls + Harbor Oracle/NOP + Independent Blind Reference)

All private wrong-control scripts reside under `authoring/bme-269-npjdigitalme-handling-missing-moda/b-controls/`.

| Candidate | Mode | Reward | Checks Passed | Wall (s) | Peak RSS (MiB) | Failure Summary |
|---|---|---:|---:|---:|---:|---|
| **Blind Independent Ref Solver** (pure `CONTRACT.md`) | `joint` | **1.0** | **37/37** | 396.1 | 1142.3 | **PASS** — proves verifier is fair & solvable with ~19%–36% headroom on 24/25 caps (+8.0% min) |
| **Harbor `oracle` (`solution/solve.sh`)** | `joint` | **0.0** | **19/37** | 79.7 | 1313.5 | **FAIL** — fails 18/25 SLA caps across all 5 rows (`Preserve`, `Focal`, `Survival`, `Withdrawal`) |
| **Harbor `nop` (untouched starter)** | `joint` | **0.0** | **4/37** | 1.8 | 1090.8 | **FAIL** — `NotImplementedError` on `restore_joint` |
| Control 1: `nop` (direct Docker) | `joint` | **0.0** | **4/37** | 1.8 | 1090.8 | **FAIL** — `NotImplementedError` |
| Control 2: `standalone_bypass` (batch z-score, ignores panel) | `joint` | **0.0** | **12/37** | 29.3 | 1138.2 | **FAIL** — fails all 25/25 SLA caps (by 268%–2091%) |
| Control 3: `decoupled_single_stream` (`restore` fallback only) | `single` | **0.0** | **12/37** | 47.2 | 1139.4 | **FAIL** — fails all 25/25 SLA caps (by 489%–762%); verifies single-stream fallback works |
| Control 4: `strong_competent_baseline` (2-ver + `L_tech` EM + Huber MAP, no focal col test) | `joint` | **0.0** | **28/37** | 103.7 | 1142.8 | **FAIL** — passes `Preserve` & `Repair`, fails 9/25 caps across 3 axes (`Focal`, `Survival`, `Withdrawal`) and 5 families |
| Control 5: `r1_winner` (archived Round 1 winning strategy) | `joint` | **0.0** | **12/37** | 503.3 | 1188.2 | **FAIL** — fails all 25/25 SLA caps (by 75%–1292%) |

Harbor 0.28.0 double-baseline execution confirmed **0 Harbor exceptions** (`oracle` job total runtime `1m 53s`, verifier `79.69s`, `nop` job total runtime `19s`).

---

## 4. Exact Numeric Table (25 SLA Metrics: Blind Ref vs Role A Oracle vs Strong Baseline vs R1 Winner vs Ceilings)

Values exceeding the `CONTRACT.md` ceiling are marked with **`!`** (headroom `(1 - val/cap) * 100%` shown in parentheses for Blind Ref and Role A Oracle).

### Preserve (lower is better)
| Row | CONTRACT Cap | Blind Independent Ref | Role A Oracle (`solve.sh`) | Strong Baseline (Ctrl 4) | R1 Winner (Ctrl 5) |
|---|---:|---:|---:|---:|---:|
| Pooled | `0.06150` | `0.04671` (+24.1%) | `0.07938` (-29.1%) **!** | `0.05144` (+16.4%) | `0.23565` (-283.2%) **!** |
| Referral | `0.06000` | `0.04571` (+23.8%) | `0.07269` (-21.1%) **!** | `0.04886` (+18.6%) | `0.19696` (-228.3%) **!** |
| Normalization | `0.05900` | `0.04102` (+30.5%) | `0.07015` (-18.9%) **!** | `0.04629` (+21.6%) | `0.31648` (-436.4%) **!** |
| Contamination | `0.06450` | `0.05054` (+21.7%) | `0.09077` (-40.7%) **!** | `0.05612` (+13.0%) | `0.22255` (-245.0%) **!** |
| Attrition | `0.06600` | `0.04956` (+24.9%) | `0.08391` (-27.1%) **!** | `0.05451` (+17.4%) | `0.20662` (-213.1%) **!** |

### Repair (lower is better)
| Row | CONTRACT Cap | Blind Independent Ref | Role A Oracle (`solve.sh`) | Strong Baseline (Ctrl 4) | R1 Winner (Ctrl 5) |
|---|---:|---:|---:|---:|---:|
| Pooled | `0.16450` | `0.12472` (+24.2%) | `0.13777` (+16.2%) | `0.12186` (+25.9%) | `0.35087` (-113.3%) **!** |
| Referral | `0.15450` | `0.11598` (+24.9%) | `0.12153` (+21.3%) | `0.11421` (+26.1%) | `0.29818` (-93.0%) **!** |
| Normalization | `0.14400` | `0.11066` (+23.2%) | `0.11771` (+18.3%) | `0.10968` (+23.8%) | `0.43407` (-201.4%) **!** |
| Contamination | `0.19400` | `0.13760` (+29.1%) | `0.15954` (+17.8%) | `0.13297` (+31.5%) | `0.34027` (-75.4%) **!** |
| Attrition | `0.17700` | `0.13464` (+23.9%) | `0.15229` (+14.0%) | `0.13057` (+26.2%) | `0.33096` (-87.0%) **!** |

### Focal (lower is better)
| Row | CONTRACT Cap | Blind Independent Ref | Role A Oracle (`solve.sh`) | Strong Baseline (Ctrl 4) | R1 Winner (Ctrl 5) |
|---|---:|---:|---:|---:|---:|
| Pooled | `0.17450` | `0.14099` (+19.2%) | `0.35194` (-101.7%) **!** | `2.10085` (-1103.9%) **!** | `2.13976` (-1126.2%) **!** |
| Referral | `0.15600` | `0.12526` (+19.7%) | `0.20437` (-31.0%) **!** | `2.11579` (-1256.3%) **!** | `2.17079` (-1291.5%) **!** |
| Normalization | `0.15500` | `0.09923` (+36.0%) | `0.22485` (-45.1%) **!** | `2.08054` (-1242.3%) **!** | `2.11789` (-1266.4%) **!** |
| Contamination | `0.19300` | `0.17752` (+8.0%) | `0.53992` (-179.8%) **!** | `2.06710` (-971.0%) **!** | `2.11280` (-994.7%) **!** |
| Attrition | `0.21000` | `0.16196` (+22.9%) | `0.43862` (-108.9%) **!** | `2.13997` (-919.0%) **!** | `2.15756` (-927.4%) **!** |

### Survival (lower is better)
| Row | CONTRACT Cap | Blind Independent Ref | Role A Oracle (`solve.sh`) | Strong Baseline (Ctrl 4) | R1 Winner (Ctrl 5) |
|---|---:|---:|---:|---:|---:|
| Pooled | `0.01350` | `0.00961` (+28.8%) | `0.01518` (-12.4%) **!** | `0.01302` (+3.6%) | `0.05466` (-304.9%) **!** |
| Referral | `0.01192` | `0.00786` (+34.0%) | `0.01139` (+4.5%) | `0.01064` (+10.8%) | `0.03553` (-198.1%) **!** |
| Normalization | `0.01278` | `0.00819` (+35.9%) | `0.01282` (-0.3%) **!** | `0.01192` (+6.8%) | `0.08178` (-539.9%) **!** |
| Contamination | `0.01580` | `0.01119` (+29.2%) | `0.01885` (-19.3%) **!** | `0.01467` (+7.1%) | `0.05081` (-221.6%) **!** |
| Attrition | `0.01460` | `0.01120` (+23.3%) | `0.01766` (-20.9%) **!** | `0.01485` (-1.7%) **!** | `0.05051` (-246.0%) **!** |

### Withdrawal (lower is better)
| Row | CONTRACT Cap | Blind Independent Ref | Role A Oracle (`solve.sh`) | Strong Baseline (Ctrl 4) | R1 Winner (Ctrl 5) |
|---|---:|---:|---:|---:|---:|
| Pooled | `0.02825` | `0.02152` (+23.8%) | `0.03251` (-15.1%) **!** | `0.02929` (-3.7%) **!** | `0.11222` (-297.2%) **!** |
| Referral | `0.02645` | `0.01941` (+26.6%) | `0.02650` (-0.2%) **!** | `0.02584` (+2.3%) | `0.08393` (-217.3%) **!** |
| Normalization | `0.02610` | `0.01732` (+33.7%) | `0.02602` (+0.3%) | `0.02483` (+4.9%) | `0.14535` (-456.9%) **!** |
| Contamination | `0.03200` | `0.02531` (+20.9%) | `0.04101` (-28.2%) **!** | `0.03393` (-6.0%) **!** | `0.11163` (-248.8%) **!** |
| Attrition | `0.02980` | `0.02404` (+19.3%) | `0.03650` (-22.5%) **!** | `0.03256` (-9.2%) **!** | `0.10796` (-262.3%) **!** |

---

## 5. Exact Root-Cause Defects in `solution/solve.sh` (Actionable Single-Pass Repair Guide for Role A)

Post-freeze inspection of `tasks/bme-269-npjdigitalme-handling-missing-moda/solution/solve.sh` identified four concrete overfitting/brittleness defects that violate generality under `CONTRACT.md` (which states *"Exact coefficients, realized effects, frequencies and random draws are hidden"*):

1. **`ORACLE_BROKEN_VERSION_AND_TECH_SEPARATION` (`characterize()`, `solve.sh` lines 93–138):**
   - `route` is initialized solely from the top eigenvector of `dif = (local - c - average(delta)[batch]).clip(-1.5, 1.5)` before accounting for batch gains or shared technical factors `L_tech`, and frozen at `it < 8`. When `||L_tech||` is comparable to `||c_0 - c_1||`, the initial split aligns with a technical factor rather than software version.
   - Line 117 selects technical-factor rank via `u = vec[:, eig > max(.15, 5*np.median(eig))]` instead of **rank 2** (explicitly specified in `CONTRACT.md`: *"Two shared technical factors per profile"*). On our independent generator, early version mixing caused `characterize()` to absorb **6–12 spurious eigenvectors** (`lat_ranks=[8,7]` Referral, `[6,8]` Normalization, `[10,12]` Contamination, `[8,9]` Attrition), leaving partial version collapse (`|M0-M1|_F = 4.73–6.71` vs true `~9.6`, `panel_med_abs_resid = 0.0465–0.1403` vs true `~0.030`).
   - **Repair:** Initialize version clustering using scale-standardized batch residuals plus slope-interaction features (`[R, R * central]`) with multi-restart EM (selecting highest robust panel log-likelihood), fix the shared technical factor subspace to rank **2** (`CONTRACT.md`), estimate `t_i` via weighted least squares/IRLS (not unweighted projection on contaminated residuals), and maintain exact affine gauge consistency (`o <- o - g * beta`, `c <- gm * c + beta`, `A <- gm * A`, `L <- gm * L`) when normalizing `(gain, zero)`.

2. **`ORACLE_HARDCODED_NOISE_AND_SHRINKAGE` (`decode()` & `pursuit()`, `solve.sh` lines 207–208, 224, 248):**
   - Hardcodes total residual variance `.011` (`gram = basis.T @ masked + .011 * np.eye(...)`, `factors = (features.T @ r) / .011`) and idiosyncratic shrinkage weight `.29` (`out[i] = ... + .29 * (mat.T @ r)`), implicitly assuming fixed `sigma_id^2 / (sigma_id^2 + sigma_eps^2) == 0.29` and `sigma_total^2 == 0.011`.
   - Under contract-compliant `sigma_id ~ 0.11–0.13` and `sigma_eps ~ 0.030–0.034`, the true shrinkage ratio is `~0.93`, so hardcoded `.29` discards ~70% of genuine coordinate-specific variation — causing `solve.sh` to score `Preserve = 0.070–0.091` (worse than Control 4's `0.046–0.056`!).
   - **Repair:** Estimate per-channel observation variance `var_eps[v, m, d]` from the paired panel residuals (after subtracting the 2 technical factors) and estimate the full clean biological covariance `Sigma_z` (including idiosyncratic variance `sigma_id^2`) directly from the data, computing exact posterior MAP/MMSE weights rather than hardcoded `.011` / `.29`.

3. **`ORACLE_HARDCODED_FOCAL_AMPLITUDE_CAP` (`pursuit()`, `solve.sh` lines 173–180):**
   - Hardcodes `penalty = .38 + .26*max(1.15-amp, 0.)**2 + .32*max(amp-2.9, 0.)**2` (and `.176 + .15*max(1.45-amp, 0.)**2` for faults). Nothing in `CONTRACT.md` caps focal magnitudes at `2.9`; penalizing `amp > 2.9` rejects genuine large focal findings in `[2.9, 3.5]`, causing `Focal = 0.204–0.540` (`-31%` to `-180%`).
   - **Repair:** Score fault (`e_k`) vs focal (`A[:, j]`) hypotheses using marginal log-likelihood / BIC scaled by the data-estimated covariance `S_base = A_o Sigma_z A_o^T + L_o L_o^T + diag(var_eps)`, with no unstated `amp <= 2.9` upper penalty.

4. **`ORACLE_NO_COHORT_BATCH_PRIOR_ADAPTATION` (`tissue()`, `characterize()`, `restore_joint()`, `solve.sh` lines 77–84, 127, 258–269):**
   - `tissue(c)` fits a zero-mean biological subspace solely on the QC panel without estimating patient cohort/batch mean shifts (`mu_b`), cohort covariances (`Sigma_hist`, `Sigma_eval`), or batch/severity version priors (`pi_b`), and `characterize()` clips `gain` tightly to `[0.48, 2.1]`.
   - **Repair:** Perform a patient-prior adaptation pass (per-batch robust median `mu_b`, cohort covariance `Sigma_hist`/`Sigma_eval`, batch version prior `pi_b`) and widen safe gain bounds (e.g. `[0.15, 6.0]`).

---

## 6. Reproducible Counterexample

Re-running native Harbor `oracle` against the frozen verifier in `tasks/bme-269-npjdigitalme-handling-missing-moda/tests/` reproduces all 4 defects deterministically (`wall_sec = 79.69s`, `reward.txt = 0.0`, `19/37` checks passed):
```bash
source /data/shared/envs/harbor-bench/bin/activate
env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  harbor run -e docker -p /data/shared/benchmarks/bme-bench/tasks/bme-269-npjdigitalme-handling-missing-moda \
  -a oracle --jobs-dir /data/shared/benchmarks/bme-bench/synth/b-verify-jobs --job-name bme-269-npjdigitalme-handling-missing-moda-oracle
```
Once Role A repairs `solution/solve.sh` to estimate parameters from the data rather than hardcoding private generator constants, re-running this exact Harbor command will verify `oracle = 1.0` with `>= 15%` headroom and `< 150s` runtime (4× under the 600s verifier timeout).
