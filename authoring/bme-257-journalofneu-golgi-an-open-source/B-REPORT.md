# Role B Blind Independent Verifier Report (`bme-257-journalofneu-golgi-an-open-source`)

## Verdict: `needs_a_repair` (Oracle Hardcodes Undocumented Secret Prior)

Role B designed and froze a completely independent, `CONTRACT.md`-derived hidden verifier (`tests/hidden_phantoms.py`, `tests/verifier.py`, `tests/test.sh`) strictly blind to `solution/` and Role A's test harness.

1. **Pre-Check (Anonymity, Authenticity, Contract Clarity): PASS**
   - Zero provenance leaks (no paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror URL) in `instruction.md`, `task.toml`, or `environment/**`.
   - `environment/Dockerfile` uses `bmebench-base-neuro-signal:arm64` with default `root` user and 2-thread CPU limits.
   - Real-BME-Systems authenticity confirmed: embeds real upstream activating-function tapering (`_taper`), spatial activating function calculation (`load_af`), and Veraart selectivity / branch recruitment functions (`branch_ids_present`, `compute_branch_recruitment`, `_coalesce_offtarget_recruitment`, `compute_veraart_si`) in a genuine coupled peripheral nerve cuff inverse problem.
   - `CONTRACT.md` is unambiguous and physically well-posed.

2. **Blind Verifier Fairness & Discrimination: PASS**
   - An independently built blind principled solver (joint Schur-complement Gauss-Newton with Huber warm-start -> redescending Tukey biweight, using **zero** hardcoded population priors) passes **105/105 checks (`reward = 1.0`)** with **18.7%–53.0%** headroom across all 10 `CONTRACT.md` SLA limits and peak RSS `369.0 MiB` (`< 3 GiB`).
   - All **5 independent wrong controls** — including a clean, bug-free, full joint Schur-complement Gauss-Newton **strong-competent-baseline** using textbook Huber loss (`huber_joint`) — fail **`reward = 0.0`**!

3. **Native Harbor 0.28.0 Double Baseline: `oracle = 0.0`, `nop = 0.0` (0 Exceptions)**
   - Harbor `nop`: `reward = 0.0`, `3/28` pass (`25` fail), `9.78s` verify time.
   - Harbor `oracle`: `reward = 0.0`, `87/105` pass (`18` fail: 10/12 regimes + 8/10 SLA limits), `40.13s` verify time (`0` exceptions, `9/9` contract/anti-bypass pass, `2/2` execution/resource pass, `Drive` passes at `+49.7%` / `+47.1%` headroom).

4. **Exact Root Cause of Harbor `oracle` Failure (One-Pass Fix for Role A)**
   - `solution/inverse.py` (lines 19–20, 70, 80) and `solution/fiber.py` (lines 18–21) hardcode an **undocumented secret population prior** matching Role A's private phantom generator:
     - `base = np.log(10 * (8 / d) ** 1.3)` with quadratic penalty `alpha = 0.035` (`inverse.py`) and `0.039` (`fiber.py`),
     - `center = np.log(155 * (8 / d) ** 0.55)` with quadratic penalty `alpha = 0.042` (`inverse.py`) and `0.039` (`fiber.py`),
     - plus a persistent L2 shrinkage floor `lam = max(0.09, 38 * 0.57 ** step)` on zero-sum sweep offsets `bias[e]` (`inverse.py` line 70).
   - `CONTRACT.md` nowhere specifies `rho0 = 10`, `alpha = 1.3`, `tau0 = 155`, or `beta = 0.55`; it allows `rho in [0.5, 180]`, `tau in [15, 1200]`, and states only that *"Diameters carry population information, with smaller fibers generally harder to excite. Individual parameters vary even at equal diameter."*
   - Because the forward model has a weakly-conditioned coupled mode shifting `(global log_rho, opposite global log_tau, width-dependent sweep offset bias)`, Role A's hardcoded prior pulls all 72 fibers' `rho` downward by `-0.03` to `-0.13` and `tau` upward by `+0.06` to `+0.27` on any `CONTRACT.md`-valid preparation whose baseline rheobase differs from `10 mV/mm²` (e.g., Role B's `rho0 in [15.5, 24.5]`, giving realistic ~38% active fraction across `[0.025, 6.4] mA`).
   - **Verified Counterexample & Exact Ablation**: Simply setting Role A's hardcoded prior weights (`0.035`, `0.042`, `0.039`) to `0.0` (or replacing them with an empirical Bayes log-diameter regression fitted to the preparation's own data!) and letting `bias` shrinkage decay to `0.0` after warmup (`step >= 10`) immediately moves Role A's `solution/` from **`0.0` (8/10 SLA fails)** to **`1.0` (10/10 SLA pass, 16.1%–53.3% headroom across all 10 SLAs, 36s runtime)**!
   - Role A should also consider replacing the fixed residual cutoffs `.128` (`inverse.py` line 46) and `.119` (`fiber.py` line 14) with adaptive MAD-scaled cutoffs so the oracle remains scale-invariant across ordinary reading scatter regimes.

---

## Independent Verifier Architecture (`tasks/bme-257-journalofneu-golgi-an-open-source/tests/`)

1. **`tests/hidden_phantoms.py`**: Self-contained anisotropic peripheral nerve cuff forward model and 12-regime × 6-preparation (72 preparations) hidden generator strictly derived from `CONTRACT.md`:
   - 4-row × 5-column cylindrical cuff (`72°` cyclic pitch), 4 physically displaced lead-field banks (`bank` shape `(P, 4, 20)`), curved 3D multi-fascicle fibers (`F=72`, `L=83`), interleaved distal branches `0` and `1`, anisotropic volume conductor with insulating cuff confinement, `E=3` epochs, `M=96` calibration sweeps (`width in [48, 620] µs`), `M_test=48` withheld test sweeps (`width in [35, 920] µs`, balanced bipolar/guarded/distributed patterns), 17 amplitudes `np.geomspace(0.025, 6.4, 17)`.
   - Zero-sum sweep offsets per epoch before masking, ordinary scatter (`0.034–0.045`), per-fiber preferentially directional spike-attribution errors (`7%–16%`, `0.30–1.05` log units, `90%–98%` single-signed per fiber), individual missingness (`8%–20%`), and whole fiber-epoch gaps (`2%–12%`).
   - **12 Distinct Hidden Regimes**:
     1. `nominal_balanced`
     2. `large_displacement_mix` (strong multi-bank displacement, near-corner simplex mixes)
     3. `extreme_contact_coupling` (severe per-contact gain heterogeneity `gain_sigma=0.52`)
     4. `heavy_sweep_offsets` (heavy-tailed `t(df=3.5)` zero-sum sweep offsets `sigma=0.40` + drift)
     5. `high_directional_spike_errors` (16% directional spike-attribution errors, 97% single-signed per fiber)
     6. `asymmetric_crosstalk_bursts` (15% burst/clustered directional crosstalk errors, 98% single-signed)
     7. `heavy_missing_and_epoch_gaps` (20% individual missingness + 12% whole fiber-epoch gaps)
     8. `width_extrapolation_stress` (narrow/mid-band calibration widths extrapolated to `[35, 920] µs`)
     9. `curved_interleaved_branches` (high 3D curvature + 50% branch interleaving under cuff)
     10. `wide_diameter_chronaxie_spread` (bimodal diameter `[2.5, 15] µm` + wide individual `rho`/`tau` scatter)
     11. `coupled_drift_and_outliers` (simultaneous bank shift, strong gain spread, heavy offsets, 14% directional outliers, skewed widths, 13% missingness)
     12. `high_scatter_low_snr` (elevated ordinary reading scatter `sigma=0.045` + 10% directional outliers)

2. **`tests/verifier.py` & `tests/test.sh`**:
   - **Family `contract_and_anti_bypass` (9 checks)**: exact SHA-256 immutability of `pipeline.py`, exact prefix SHA-256 immutability of `steering.py` (before `def calibrate(`) and `selectivity.py` (before `def excitability(`), function signatures, smoke-fixture (`E=1, F=4, M=8, L=19`) interface & bounds, two-stage execution tracing (`steering.calibrate` & `selectivity.excitability`), input/`bank`/`offsets` immutability, determinism & batch-order independence (`max_diff <= 1e-9`), and boundary missing-epoch/heavy-NaN robustness.
   - **Family `execution_and_resources` (2 checks)**: fresh isolated execution of `/workspace/pipeline.py` on 72 freshly generated `input*.npz` studies in a `mktemp -d` directory (cleaned via `trap cleanup EXIT`), plus peak child RSS `< 3 GiB`.
   - **12 Regime Families (84 checks)**: per-preparation uncompressed NPZ (`<= 65536` bytes), dtype `float64`, finiteness, shapes, bounds (`mix in [0,1]`, `gain in [0.2,3.5]`, `rho in [0.5,180]`, `tau in [15,1200]`), normalizations (`<= 1e-7`), plus per-regime worst-case SLA checks.
   - **Family `sla_summary` (10 checks)**: all 10 unrounded pooled and worst-regime SLA ceilings from `CONTRACT.md`.

---

## Discrimination Control Matrix (Against Frozen `/tests/test.sh`)

| Candidate / Control | Reward | Pass / Total | Fails | Drive (Pool / Worst) | Threshold (Pool / Worst) | Miss (Pool / Prio) | False (Pool / Prio) | Curve (Pool / Worst) |
|---|---:|---:|---:|---|---|---|---|---|
| **Limit (`CONTRACT.md`)** | `1.0` | `105 / 105` | `0` | `0.00625 / 0.00785` | `0.01160 / 0.01410` | `0.00198 / 0.00255` | `0.00131 / 0.00193` | `0.01125 / 0.01425` |
| Control 1: `nop` (starter) | **`0.0`** | `3 / 28` | `25` | N/A | N/A | N/A | N/A | N/A |
| Control 2: `standalone_bypass` | **`0.0`** | `2 / 28` | `26` | N/A (caught by SHA-256 & anti-bypass) | N/A | N/A | N/A | N/A |
| Control 3: `decoupled_static` | **`0.0`** | `83 / 105` | `22` | `0.35842 / 0.47139` | `0.48888 / 0.60516` | `0.08011 / 0.08729` | `0.05328 / 0.07801` | `0.11069 / 0.14591` |
| Control 4: `decoupled_2stage` | **`0.0`** | `83 / 105` | `22` | `0.01250 / 0.03145` | `0.03547 / 0.07673` | `0.00650 / 0.01110` | `0.00386 / 0.00934` | `0.01924 / 0.02842` |
| Control 5: `huber_joint` (**strong-competent-baseline**) | **`0.0`** | `93 / 105` | `12` | `0.00364 / 0.00466` | **`0.01323 / 0.01964`** | **`0.00243 / 0.00321`** | **`0.00146 / 0.00273`** | **`0.01168 / 0.01517`** |
| Blind Reference: `independent_principled` | **`1.0`** | `105 / 105` | `0` | `0.00296 / 0.00369` | `0.00850 / 0.01081` | `0.00151 / 0.00172` | `0.00091 / 0.00145` | `0.00915 / 0.01043` |

---

## Native Harbor 0.28.0 Baseline & Oracle Repair Ablation Table

| Metric | `CONTRACT.md` Limit | Harbor `oracle` (current `solution/`) | Current Headroom | Harbor `oracle` w/ hardcoded prior & `bias` floor ablated (`0.0`) | Post-Fix Headroom | Blind Reference (`independent_principled`) |
|---|---:|---:|---:|---:|---:|---:|
| `drive_pooled` | `0.00625` | `0.003146` | `+49.7%` | **`0.002921`** | **`+53.3%`** | `0.002963` (`+52.6%`) |
| `drive_worst` | `0.00785` | `0.004156` | `+47.1%` | **`0.003757`** | **`+52.1%`** | `0.003690` (`+53.0%`) |
| `threshold_pooled` | `0.01160` | **`0.022927` (FAIL)** | `-97.6%` | **`0.008906`** | **`+23.2%`** | `0.008500` (`+26.8%`) |
| `threshold_worst` | `0.01410` | **`0.032087` (FAIL)** | `-127.6%` | **`0.011041`** | **`+21.7%`** | `0.010810` (`+23.3%`) |
| `miss_pooled` | `0.00198` | **`0.003912` (FAIL)** | `-97.6%` | **`0.001616`** | **`+18.4%`** | `0.001510` (`+23.7%`) |
| `miss_worst` | `0.00255` | **`0.005198` (FAIL)** | `-103.9%` | **`0.001765`** | **`+30.8%`** | `0.001720` (`+32.4%`) |
| `false_pooled` | `0.00131` | **`0.002977` (FAIL)** | `-127.2%` | **`0.000950`** | **`+27.5%`** | `0.000910` (`+30.5%`) |
| `false_worst` | `0.00193` | **`0.004777` (FAIL)** | `-147.5%` | **`0.001466`** | **`+24.1%`** | `0.001450` (`+25.1%`) |
| `curve_pooled` | `0.01125` | **`0.015789` (FAIL)** | `-40.4%` | **`0.009438`** | **`+16.1%`** | `0.009150` (`+18.7%`) |
| `curve_worst` | `0.01425` | **`0.019773` (FAIL)** | `-38.8%` | **`0.010534`** | **`+26.1%`** | `0.010430` (`+26.8%`) |

- **Harbor `oracle` verify runtime**: `40.13s` (ablation: `36.0s`) vs `verifier.timeout_sec = 600.0s` (`~15×` timeout margin).
- **Harbor `nop` verify runtime**: `9.78s`, `reward = 0.0`, `0` exceptions.

---

## Required Repair Actions for Role A (Single-Pass Resolution)

1. Remove hardcoded undocumented population prior constants `10 * (8 / d) ** 1.3` and `155 * (8 / d) ** 0.55` from `solution/inverse.py` (lines 19–20, 80) and `solution/fiber.py` (lines 18–21). Either remove the fixed-center prior penalty (`alpha = 0`) or estimate an empirical Bayes linear regression of `(r, t)` on `log(diameter)` dynamically from the study's own fitted values (with zero shift on the population mean).
2. Remove the nonzero final L2 shrinkage floor `lam = max(0.09, ...)` on `bias` in `solution/inverse.py` line 70 (let `lam` decay to `0.0` after initial warmup steps, relying on the zero-mean projection `bias[e] -= bias[e].mean()`).
3. Recommended: replace fixed redescending cutoff scales `.128` (`inverse.py` line 46) and `.119` (`fiber.py` line 14) with adaptive MAD-based scales so the oracle generalizes across arbitrary ordinary scatter levels allowed by `CONTRACT.md`.
