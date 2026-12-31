# Role B Blind Independent Verifier Report — `bme-263-cmame-a-software-benchmark-for-car`

## 1. Pre-Check: Blind Independence, Anonymity, & Real-BME Authenticity
- **Public Surface Integrity**: Verified all 7 agent-visible files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/smoke.py`, `environment/solid_material.py`, `environment/solid_kinematics_constitutive.py`) match `PUBLIC-HANDOFF.md` SHA-256 hashes byte-for-byte.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs across all public files. Required upstream MIT copyright notice preserved in `tasks/bme-263-cmame-a-software-benchmark-for-car/tests/NOTICE`.
- **Container & Runtime Compliance**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, and runs completely offline on CPU.
- **Real-BME-Systems Authenticity**: Confirmed genuine biomedical solid-mechanics inverse system identification problem extending upstream `solid_material.py` (`activestress_activation.tau_act`, Holzapfel-Ogden hyperelastic myocardium `materiallaw.energy`, `visco_green`, `active_fiber`) and `solid_kinematics_constitutive.py` (`kinematics.F`, `Fdot`, `C`, `Cdot`). `CONTRACT.md` mathematical definitions (Frobenius pairing derivative of `materiallaw.energy` including smooth tension switches and isochoric `dIc_bar/dC`, backward-Euler active tension, laminate thickness averaging, exact parameter bounds, and unrounded scoring rules) are unambiguous and verified to `< 5e-8 kPa` against central finite differences.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Replaced prior tests with a 100% independently designed and authored blind verifier suite (preserving `tests/NOTICE`):
- `tests/test.sh`: Harbor main-container entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, 2-thread CPU caps, resilient fallback writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- `tests/b_physics.py`: Independent reference constitutive evaluator (`forward_stress_ref`), byte-for-byte starter prefix SHA-256 validator (`solid_material.py` 2659 bytes, `solid_kinematics_constitutive.py` 649 bytes), file type/size (`<= 524288` bytes) check, parameter box validator, and exact unrounded `CONTRACT.md` scoring metrics.
- `tests/b_worker.py`: Fresh isolated Python `-I` process per batch copying ONLY `solid_material.py` and `solid_kinematics_constitutive.py` into a clean temporary directory, passing read-only (`flags.writeable = False`) `float64` NumPy arrays, enforcing zero candidate stdout, native `np.ndarray` `float64` returns, wall time `<= 90s`/batch, and peak RSS `< 3.0 GiB`.
- `tests/b_regimes.py`: Fixed-seed (`MASTER_SEED = 20260731`) generator producing **12 adversarial hidden regimes** (`B=160` coupons, `T=200` measured frames, `T2=160` distinct transfer frames, `dt=0.005s`) plus edge-case constitutive & determinism invariants.
- `tests/b_verifier.py`: Orchestrator aggregating **15 mandatory cases across 8 families** (`reward = 1.0` iff 15/15 pass, else `0.0`).

### Hidden Families & Adversarial Regimes (8 Families, 15 Mandatory Cases)
| Family | Cases | Clinical / Physical Stress Tested |
|---|---|---|
| `F01_physiological_thickness` | `R00_nominal_biaxial_shear`, `R01_asymmetric_ply_thickness` | Multi-frequency biaxial+shear loading; strongly skewed ply thickness fractions (`0.35-0.41` / `0.59-0.65`). |
| `F02_heteroscedastic_drift_readout` | `R02_bursty_drift_intensity`, `R03_high_readout_step_drift` | 18x localized drift-volatility bursts (`0.013-0.24 kPa`); elevated white readout (`0.056-0.070 kPa`) + abrupt piecewise drift-volatility shifts. |
| `F03_slips_and_gross_errors` | `R04_frequent_persistent_slips`, `R05_heavy_gross_outliers` | 4-6 unannounced persistent zero shifts/channel (`2.5-14 kPa`); heavy 7% transient gross errors (1- and 2-frame bursts up to `24 kPa`). |
| `F04_missingness_and_outages` | `R06_scattered_packet_loss`, `R07_contiguous_systolic_outages` | 20% independent scattered frame losses fracturing adjacent pairs; 22-32 frame contiguous multi-channel outages biased toward active systole. |
| `F05_pathological_tissue_shifts` | `R08_fibrotic_stiff_hypertrophic`, `R09_compliant_asynchronous_dyssynchrony` | Stiff fibrotic/hypertrophic myocardium (`m in [2.2, 5.9]`, boundary fiber angles); compliant tissue (`m in [0.30, 1.6]`) with severe opposite-sign electrical dyssynchrony (`+-25.5 ms`). |
| `F06_coupled_kinematics_compound` | `R10_shear_dominant_coupled_loading`, `R11_compound_adversarial_stress` | Shear-dominant rapid reversals transferred to orthogonal biaxial loading; compound worst-case full-box spread + bursty drift + 3-5 slips + 4.5% outliers + 12% scattered + contiguous systolic outages + extreme transfer. |
| `F07_contract_constitutive_invariants` | `submission_prefix_and_size`, `stateless_constitutive_and_determinism` | Byte-for-byte kernel prefix preservation, stateless `response()` on corner-box parameters and non-default shapes `(16,45)`, `(1,1)`, `(4,120)` to `<= 1e-6 kPa`, read-only immutability, zero stdout, strict determinism. |
| `F08_pooled_sla_gate` | `pooled_12_regime_limits` | Exact unrounded 12-regime arithmetic mean check across all 6 continuous SLAs from `CONTRACT.md`. |

## 3. Wrong-Control Discrimination Matrix (`authoring/.../b-controls/`)
All four independent wrong controls were executed inside `bmebench-b-bme-263-cmame-a-software-benchmark-for-car:verify` (`--cpus=2`, 2-thread caps) against the frozen hidden verifier:

| Control | Description | Pass / Total | Reward | Pooled `angle` (`<=0.214`) | Pooled `logm` (`<=0.0149`) | Pooled `sig0` (`<=0.900`) | Pooled `shift` (`<=0.157`) | Pooled `visc` (`<=8.04`) | Pooled `trRMS` (`<=0.144`) | Failed Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `01_nop` | Untouched starter workspace | 1 / 15 | **0.0** | 8.792 | 0.6978 | 42.70 | 11.57 | 52.68 | 26.94 | 7/8 (`F01`-`F06`, `F07` inv, `F08`) |
| `02_standalone_bypass` | Rewrites modules ignoring upstream kernel prefixes | 0 / 15 | **0.0** | — | — | — | — | — | — | 8/8 (blocked immediately on prefix check) |
| `03_level_huber_nls` | Exact `response()` + median-centered level Huber IRLS-GN | 2 / 15 | **0.0** | 4.122 | 0.2902 | 15.18 | 4.883 | 70.80 | 2.984 | 7/8 (passes `F07`, fails all 12 regimes & `F08`) |
| `04_strong_competent_baseline` | Exact `response()` + global multi-angle variable projection + Cauchy/Huber first-diff IRLS-LM | 10 / 15 | **0.0** | 0.1563 | 0.01125 | **0.9256** (FAIL) | **0.1788** (FAIL) | 7.652 | **0.1586** (FAIL) | 4/8 (`F02`, `F04`, `F06`, `F08`; fails `R02`, `R03`, `R07`, `R11` + 3 pooled SLAs) |

- **Strong Competent Baseline Failure Analysis**: `04_strong_competent_baseline` implements exact vectorized constitutive physics (`< 1e-13 kPa`), global multi-angle variable projection, and Cauchy-robust first-differencing IRLS-LM (`83.5s` total, `10.1s` max batch), yet decisively fails **`reward = 0.0`** on **4 distinct hidden families** (`F02`, `F04`, `F06`, `F08`), **4 individual regimes** (`R02`, `R03`, `R07`, `R11`), and **3 competing pooled SLAs** (`contractility_kpa -2.8%`, `shift_ms -13.9%`, `transfer_rmse_kpa -10.1%`) because homoscedastic adjacent-pair differencing drops gap-bridging information across missingness and fails to adapt to time-varying drift volatility.

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)
- **Harbor `oracle`**: `reward = 1.0`, `15 / 15` cases passed, `0` Harbor exceptions, verifier runtime **`27.634 s`** (`max_batch = 2.321 s` vs `90 s` limit; `max_peak_rss = 0.1087 GiB` vs `3.0 GiB` limit; `verifier.timeout_sec = 600.0 s` = **21.7×** oracle verify time). Max constitutive error on stateless invariants: `3.13e-13 kPa`; determinism diff: `0.0`.
- **Harbor `nop`**: `reward = 0.0`, `1 / 15` cases passed, `0` Harbor exceptions, verifier runtime `6.538 s`.

### Oracle Pooled SLA Headroom Table
| Metric | Oracle Pooled | Strong Baseline Pooled | `CONTRACT.md` Limit | Oracle Headroom |
|---|---:|---:|---:|---:|
| `angle_deg` (deg) | 0.1149 | 0.1563 | 0.214 | **+46.30%** |
| `log_passive` | 0.007784 | 0.01125 | 0.0149 | **+47.76%** |
| `contractility_kpa` (kPa) | 0.6548 | 0.9256 (FAIL) | 0.900 | **+27.24%** |
| `shift_ms` (ms) | 0.1247 | 0.1788 (FAIL) | 0.157 | **+20.58%** |
| `viscosity_pas` (Pa s) | 5.332 | 7.652 | 8.04 | **+33.68%** |
| `transfer_rmse_kpa` (kPa) | 0.1113 | 0.1586 (FAIL) | 0.144 | **+22.70%** |

### Oracle Per-Regime Summary (All 12 Regimes Pass, Minimum Regime Headroom `>= 18.8%`)
| Regime | `angle` (`<=0.304`) | `logm` (`<=0.02638`) | `sig0` (`<=1.133`) | `shift` (`<=0.227`) | `visc` (`<=9.78`) | `trRMS` (`<=0.174`) | Min Headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R00_nominal_biaxial_shear` | 0.112 | 0.0069 | 0.585 | 0.125 | 5.30 | 0.101 | +42.0% |
| `R01_asymmetric_ply_thickness` | 0.123 | 0.0078 | 0.587 | 0.124 | 4.63 | 0.098 | +43.7% |
| `R02_bursty_drift_intensity` | 0.118 | 0.0073 | 0.714 | 0.116 | 5.08 | 0.118 | +31.9% |
| `R03_high_readout_step_drift` | 0.162 | 0.0101 | 0.857 | 0.152 | 6.54 | 0.141 | +18.8% |
| `R04_frequent_persistent_slips` | 0.133 | 0.0096 | 0.754 | 0.146 | 6.59 | 0.127 | +26.9% |
| `R05_heavy_gross_outliers` | 0.114 | 0.0079 | 0.620 | 0.118 | 5.49 | 0.112 | +35.8% |
| `R06_scattered_packet_loss` | 0.100 | 0.0065 | 0.548 | 0.106 | 4.69 | 0.088 | +49.4% |
| `R07_contiguous_systolic_outages` | 0.105 | 0.0080 | 0.648 | 0.113 | 4.28 | 0.110 | +36.7% |
| `R08_fibrotic_stiff_hypertrophic` | 0.075 | 0.0032 | 0.822 | 0.160 | 6.20 | 0.136 | +22.0% |
| `R09_compliant_asynchronous_dyssynchrony` | 0.106 | 0.0097 | 0.444 | 0.082 | 4.56 | 0.085 | +51.2% |
| `R10_shear_dominant_coupled_loading` | 0.106 | 0.0073 | 0.543 | 0.123 | 5.15 | 0.096 | +44.5% |
| `R11_compound_adversarial_stress` | 0.126 | 0.0091 | 0.735 | 0.132 | 5.46 | 0.123 | +29.4% |

## 5. Verdict
`ready_for_c` — Public surface is leak-free, authentic, and unambiguous; independent hidden verifier passes Harbor `oracle = 1.0` with `>= 20.5%` pooled headroom on binding SLAs and `21.7×` timeout margin; Harbor `nop = 0.0` and all 4 wrong controls (including a clean strong competent baseline) fail `0.0`.
