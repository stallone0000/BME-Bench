# Role B Independent Blind Verification Report — `bme-270-ieeetbme-pulse-a-dl-assisted-physi`

## Verdict: `needs_a_repair`

Role A's public contract (`CONTRACT.md`), starter environment (`environment/`), anonymity/provenance hygiene, and biomedical systems authenticity all **PASS** pre-check. However, Role A's reference solution (`solution/condition.py` + `solution/restore.inc`) **FAILS (`reward = 0.0`, `127/139`)** on our completely blind, 100%-`CONTRACT.md`-compliant hidden verifier — whereas an independent blind physics-coupled solver built strictly from `CONTRACT.md` **PASSES (`reward = 1.0`, `139/139`, `39.4 s`, `625.3 MiB` RSS)** and all 5 wrong controls (including a genuinely strong classical baseline) **FAIL (`0.0`)**.

---

## 0. Pre-Check Summary (Strict Blind Audit)
- **Day-1 Anonymity & Zero Provenance Leaks**: PASS. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, or `environment/**`.
- **Docker Base & User Hygiene**: PASS. `environment/Dockerfile` uses `FROM bmebench-base-physics-robotics:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: PASS. Uses real 490-node epicardial sock recordings (`beat00..16.npy`, `points.npy`), real `(192, 490)` BEM torso-tank transfer operators (`op00..31.npy`), and the authentic fixed physics-guided inverse pipeline (`DFBlock -> Denoiser -> DFBlock`) in `engine.py`.
- **Contract Clarity**: PASS. `CONTRACT.md` specifies unambiguous interfaces, array shapes/conventions, validity bounds, exact definitions for all 5 losses, and all 10 unrounded pooled/worst-regime acceptance ceilings.

---

## 1. Independent Blind Hidden Verifier Architecture (`tests/`)
Built strictly from `CONTRACT.md` prior to inspecting `solution/`:
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), `trap cleanup EXIT`, bounded threads (`=2`), crash/timeout resilient, always writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/fixtures.py`: Deterministic generator producing **12 distinct clinical/physical adversarial regimes × 10 records = 120 hidden records** (seeds `731000 + 100*r + k`), cycling across all 17 experimental beats (`T in [125, 159]`) and all 4 BEM operator pairs (`op{g}0` / `op{g}1`), strictly preserving `CONTRACT.md` invariants (`reference` zero on `[:25]` and `[-25:]`; `X` and `Y` exact zero on `[:6]` and `[-6:]`, spatially mean-referenced; `max(|X|) <= 80 mV`):
  1. `R01_global_shift_scale`: Beat-wide time shift (`±10 ms`) + amplitude scaling (`0.74–1.30`) + moderate regional/morph/conductor mismatch + drift/noise/spikes.
  2. `R02_conduction_stretch`: Beat-wide conduction stretch/compression (`0.85–1.15`) + AR(1) colored noise (`rho=0.60`).
  3. `R03_regional_timing`: Strong smooth regional advances/delays (`5.8 ms`) + regional amplitude gradient (`±18%`).
  4. `R04_focal_slowing`: Localized focal conduction slowing (`+7.2 ms`, `sigma=15–22 mm`) + focal attenuation (`-26%`).
  5. `R05_within_beat_warp`: Non-linear within-beat temporal warp (`±2.3 ms`) + stretch + regional timing.
  6. `R06_waveform_morph`: Waveform shape/morphology deviations (`morph=0.115`, smooth spatio-temporal + derivative perturbations).
  7. `R07_static_conductor`: Elevated static volume-conductor mismatch (`w in [0.40, 0.62]` between `op{g}0` and `op{g}1`).
  8. `R08_timevar_conductor`: Time-varying volume conductor during the beat (`w(t)` sweeping `0.10 -> 0.62`).
  9. `R09_heavy_drift_cm`: Heavy per-lead drift (`0.95*rms` DC/linear + quadratic wander) + strong time-varying common-mode (`1.6*rms`; `CONTRACT.md`: *"Measured y need not have zero mean"*).
  10. `R10_spikes_bursts`: Heavy intermittent electrode artifacts (50 impulsive spikes across all samples including quiet ends + 12 multi-sample bursts).
  11. `R11_bad_leads_noise`: 6 unflagged bad leads (intermittent 15–35 ms dropouts, mid-beat step discontinuities, loose high-noise leads) + elevated colored noise (`0.060`).
  12. `R12_coupled_stress`: Simultaneous multi-mechanism combination of regional + focal slowing + within-beat warp + morphology + time-varying volume conductor + nonlinear drift + common-mode + spikes/bursts + bad leads.
- `tests/verifier.py`: Runs **139 mandatory checks across 15 families**:
  - `integrity` (4 checks): SHA-256 byte-exact `engine.py`, byte-exact prefix through `# Extension boundary` + AST redefinition checks on `model_utils.py` and `models.py`, and runtime anti-bypass instrumentation verifying `condition` (1×), `DFBlock` (3×), `normalize_by_axis` (1×), `denormalize` (1×), `Denoiser.forward` (1×), `Denoiser.restore` (1×), threads `<= 2`, and zero stray stdout.
  - `invariants` (5 checks): `zero_span_edge_t125` (`y=0`, `span=0`, `T=125`), `zero_span_edge_t159` (`y=0`, `span=0`, `T=159`), `determinism_order_independence` (same-process `[0,1,2]` vs `[2,0,1]` + fresh-process repeat `<= 1e-10`), `interface_side_channel_isolation` (standalone `Denoiser.forward` vs paired vs interleaved `condition(other)` `<= 1e-10`), and `resource_memory_and_runtime_budget` (`<= 3072 MiB` RSS, `<= 550 s`).
  - `R01..R12` (120 checks): Persistent single-worker execution through `/workspace/engine.py` checking all phantom validity bounds (`float64`, finite, `(490, T)`, `max(|P|) <= 100 mV`, `max(|P.mean(0)|) <= 1e-8 mV`) on all 120 records.
  - `contract_sla` (10 checks): All 10 unrounded inclusive `<=` comparisons from `CONTRACT.md`.

---

## 2. Wrong-Control Discrimination Matrix & Blind Feasibility Proof

All controls stored privately in `authoring/bme-270-ieeetbme-pulse-a-dl-assisted-physi/b-controls/` (never under `tasks/`).

| Candidate | Pass / Total | Reward | Runtime (s) | Peak RSS (MiB) | Pooled (T / S / Sl / Act / Fwd) | Worst Regime (T / S / Sl / Act / Fwd) | Failure Summary |
|---|---:|---:|---:|---:|---|---|---|
| `CONTRACT.md` Ceilings | 139/139 | 1.0 | `<= 550` | `<= 3072` | `0.197 / 0.188 / 0.479 / 0.978 / 0.0263` | `0.2395 / 0.231 / 0.554 / 1.253 / 0.0359` | All 139 checks mandatory |
| **Control 1: `nop`** | 9 / 139 | **0.0** | 21.5 | 551.8 | `inf` (120 validity fails) | `inf` | Unconditioned noise/drift violates `\|P\| <= 100 mV` + all 10 SLAs |
| **Control 2: `standalone_bypass`** | 127 / 139 | **0.0** | 6.7 | 533.5 | `0.4020 / 0.3448 / 0.9997 / 3.130 / 0.2447` | `0.4627 / 0.4003 / 1.1005 / 3.807 / 0.2827` | Caught by `engine_py_intact`, `runtime_pipeline_antibypass`, + 10 SLAs |
| **Control 3: `decoupled_static`** | 129 / 139 | **0.0** | 24.5 | 556.5 | `0.3521 / 0.3238 / 1.0012 / 3.060 / 0.0341` | `0.4062 / 0.3718 / 1.0926 / 3.739 / 0.0374` | Fails all 10/10 SLA checks |
| **Control 4: `strong_competent_baseline`** | 135 / 139 | **0.0** | 36.8 | 601.2 | `0.1664 / 0.1544 / 0.5549 / 1.125 / 0.0186` | `0.2051 / 0.1903 / 0.6863 / 1.470 / 0.0236` | Fails **4/10 SLAs**: pooled & worst `slope` (`-15.8% / -23.9%`) AND pooled & worst `activation` (`-15.1% / -17.3%`) across 9 regimes |
| **Control 5: `side_channel_cheat`** | 8 / 139 | **0.0** | 14.9 | 550.4 | `inf` | `inf` | Caught by `interface_side_channel_isolation` + validity/SLAs |
| **Blind Physics-Coupled Feasibility Solver** | **139 / 139** | **1.0** | **39.4** | **625.3** | `0.1340 / 0.1216 / 0.4056 / 0.719 / 0.0166` | `0.1589 / 0.1442 / 0.4801 / 0.918 / 0.0225` | **PASSES ALL 139/139** (`+13.3%` to `+37.6%` headroom across all 10 SLAs) |
| **Native Harbor `oracle` (Role A `solution/`)** | **127 / 139** | **0.0** | 33.4 | 598.2 | `0.2703 / 0.2775 / 0.6212 / 1.763 / 0.0766` | `0.4429 / 0.4522 / 0.8408 / 3.270 / 0.1548` | **FAILS 12 checks**: `zero_span_edge_t125`, `zero_span_edge_t159`, + **all 10/10 SLAs** |
| **Native Harbor `nop`** | **9 / 139** | **0.0** | 18.6 | 551.4 | `inf` | `inf` | 0 Harbor exceptions, clean `0.0` |

---

## 3. Exact Defects Found in Role A's `solution/` (Actionable One-Pass Repair Guide)

### Defect 1 — Explicit `CONTRACT.md` Zero-Span Crash (`solution/restore.inc`)
- **Contract**: *"If span is zero, u is zero and every finite return maps to low."*
- **Bug**: `solution/restore.inc` lines 1–4 return `(estimate - low) / span` without guarding `span == 0.0`.
- **Reproducible counterexample**: `y = np.zeros((192, 125))` (or `(192, 159)`) -> `DFBlock` produces `heart_hat = 0`, `span = 0.0`, `low = 0.0` -> `(estimate - low) / 0.0` yields `NaN`/`Inf` -> `engine.py` raises `ValueError: expected finite float64 array`.
- **Fix**: Guard `if span == 0.0: return np.zeros_like(u)` (or finite array when `span <= 0.0`).

### Defect 2 — Failure Under Non-Zero Spatial Mean / Common-Mode & Quiet-End Outliers (`solution/condition.py`)
- **Contract**: *"X and reference are spatially mean-referenced at every sample, as is Y in its own lead space. A already incorporates both reference projections. Measured y need not have zero mean."*
- **Bug**: `solution/condition.py` never subtracts or absorbs the per-sample spatial mean (common-mode interference) of `y` before computing `v - pred` and clipping `np.clip(v - pred, -threshold * scale, threshold * scale)`. Because `H = U diag(...) U^T` satisfies `H @ 1 = 0`, `pred` is strictly zero-mean while `v` retains the entire time-varying common-mode voltage, inflating `noise = median(|diff(v)|)` and causing asymmetric one-sided clipping across all 192 leads!
- **Impact (reproducible)**: On `R01[0]` (`common_mode = 0.25*rms`), `||condition(y) - Y|| / ||Y||` is **`0.0730`**; merely mean-centering `y` drops it to **`0.0166`** (4.4× reduction). Across all 12 regimes, pooled `forward` drops from **`0.0766`** (FAIL `-191.3%`) to **`0.0164`** (PASS `+37.6%`), and `R09_heavy_drift_cm` drops from `T=0.4429 / Fwd=0.1548` to `T=0.1690 / Fwd=0.0183`!
- **Secondary bug in `condition.py`**: Uses `y[:, :6].mean(1)` and `y[:, -6:].mean(1)` instead of a robust median (`np.median`), so any impulsive spike during the quiet ends `[0..5]` or `[T-6..T-1]` biases the entire lead's baseline ramp. Also lacks per-lead outlier/bad-lead downweighting (step/dropout/high-noise channels).
- **Fix**: Use robust median quiet-end baseline removal + explicit spatial mean/common-mode removal (or include the constant vector `1 / sqrt(M)` inside the robust IRLS projection so common-mode is absorbed cleanly without distorting skewed precordial spatial distributions!), plus per-lead robust weighting and mode-dependent temporal smoothing.

### Defect 3 — Under-Generalizing Registration Without Coarse Search or Morphology Residual (`solution/restore.inc`)
Even when spatial mean / common-mode is pre-removed (`y0 = y - y.mean(0)`), Role A's `solution/restore.inc` still **FAILS** on `R01..R12` (`pooled activation = 1.0314 > 0.978`, `worst activation = 1.4269 > 1.253`, `worst slope = 0.6070 > 0.554`, `worst spatial = 0.2322 > 0.231` on `R06` at `morph=0.135`; and marginal/failing activation & slope across `R01, R02, R05, R06, R07`) because:
1. L-BFGS starts at `z = 0` (`dt = 0`, `stretch = 1.0`, `amp = 1.0`) with **no global coarse shift/stretch/amplitude search**, trapping shifts `|dt| >= 7 ms` (`R01`) and large stretches (`R02`) in local minima.
2. `register()` fits **54 timing + 64 amplitude** modes with uniform L2 penalty (`0.013 * z @ z`) and **zero morphology residual update** (`dX`), causing high-frequency timing overfitting on waveform-shape deviations (`R06`) and static volume-conductor mismatch (`R07`).
3. `y = A @ (u * span + low)` ignores `DFBlock(A, 2e-6)`'s exact singular-value filter `f(s) = (s / (s^2 + 2e-6)) * (1 + 2e-6 / (s^2 + 2e-6))`.
- **Fix**: Recover `y_rec` by inverting `DFBlock`'s exact filter on well-conditioned singular modes, perform a fast coarse global `(dt, stretch, alpha)` initialization, regularize the smooth spatial timing/amplitude basis proportionally to inverse spatial eigenvalues, and add a spatio-temporally regularized residual `dP` solving `(A^T A + λ_I I + λ_L L^T L) dP = A^T (y_rec - A X_warp)` followed by gentle temporal smoothing and exact quiet-end zeroing.

---

## 4. Per-Regime Comparison Table (Harbor Oracle vs Strong Baseline vs Blind Feasibility Solver)

| Regime | Harbor Oracle (T / S / Sl / Act / Fwd) | Control 4 Strong Baseline (T / S / Sl / Act / Fwd) | Blind Feasibility Solver (T / S / Sl / Act / Fwd) |
|---|---|---|---|
| `R01_global_shift_scale` | `0.2279 / 0.2259 / 0.5445 / 1.307 / 0.0678` | `0.1569 / 0.1412 / 0.5160 / 0.965 / 0.0160` | `0.1198 / 0.1106 / 0.3503 / 0.581 / 0.0136` |
| `R02_conduction_stretch` | `0.2303 / 0.2297 / 0.5651 / 1.581 / 0.0625` | `0.1462 / 0.1312 / 0.4915 / 0.970 / 0.0167` | `0.1231 / 0.1149 / 0.3819 / 0.734 / 0.0153` |
| `R03_regional_timing` | `0.2337 / 0.2430 / 0.5602 / 1.493 / 0.0734` | `0.2051 / 0.1903 / 0.6863 / 1.470 / 0.0189` | `0.1137 / 0.1051 / 0.3717 / 0.649 / 0.0148` |
| `R04_focal_slowing` | `0.2166 / 0.2324 / 0.5422 / 1.382 / 0.0600` | `0.1866 / 0.1805 / 0.5890 / 1.325 / 0.0170` | `0.1321 / 0.1150 / 0.3935 / 0.759 / 0.0138` |
| `R05_within_beat_warp` | `0.2248 / 0.2307 / 0.5706 / 1.457 / 0.0649` | `0.1640 / 0.1677 / 0.5886 / 1.262 / 0.0154` | `0.1427 / 0.1442 / 0.4713 / 0.918 / 0.0140` |
| `R06_waveform_morph` | `0.2714 / 0.2768 / 0.6388 / 1.666 / 0.0668` | `0.1636 / 0.1442 / 0.5210 / 1.049 / 0.0165` | `0.1580 / 0.1367 / 0.4580 / 0.859 / 0.0156` |
| `R07_static_conductor` | `0.2774 / 0.2858 / 0.6417 / 1.865 / 0.0664` | `0.1556 / 0.1338 / 0.5036 / 0.964 / 0.0210` | `0.1589 / 0.1411 / 0.4414 / 0.779 / 0.0187` |
| `R08_timevar_conductor` | `0.2427 / 0.2373 / 0.5448 / 1.267 / 0.0630` | `0.1822 / 0.1621 / 0.5432 / 1.142 / 0.0197` | `0.1406 / 0.1206 / 0.3319 / 0.557 / 0.0169` |
| `R09_heavy_drift_cm` | `0.4429 / 0.4522 / 0.8408 / 3.270 / 0.1548` | `0.1514 / 0.1475 / 0.4963 / 1.033 / 0.0185` | `0.1225 / 0.1110 / 0.3467 / 0.586 / 0.0175` |
| `R10_spikes_bursts` | `0.2401 / 0.2562 / 0.6034 / 1.542 / 0.0596` | `0.1535 / 0.1566 / 0.5718 / 1.111 / 0.0208` | `0.1300 / 0.1177 / 0.4545 / 0.724 / 0.0192` |
| `R11_bad_leads_noise` | `0.2489 / 0.2454 / 0.6033 / 1.429 / 0.0616` | `0.1696 / 0.1481 / 0.5475 / 1.091 / 0.0193` | `0.1227 / 0.1098 / 0.3856 / 0.643 / 0.0174` |
| `R12_coupled_stress` | `0.3869 / 0.4152 / 0.7985 / 2.895 / 0.1186` | `0.1624 / 0.1499 / 0.6036 / 1.123 / 0.0236` | `0.1441 / 0.1325 / 0.4801 / 0.833 / 0.0225` |
| **Pooled / Ceiling** | `0.2703 / 0.2775 / 0.6212 / 1.763 / 0.0766` | `0.1664 / 0.1544 / 0.5549 / 1.125 / 0.0186` | `0.1340 / 0.1216 / 0.4056 / 0.719 / 0.0166` |
| **Worst / Ceiling** | `0.4429 / 0.4522 / 0.8408 / 3.270 / 0.1548` | `0.2051 / 0.1903 / 0.6863 / 1.470 / 0.0236` | `0.1589 / 0.1442 / 0.4801 / 0.918 / 0.0225` |
