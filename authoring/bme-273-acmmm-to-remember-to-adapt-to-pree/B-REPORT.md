# Role B Blind Independent Grader Report — `bme-273-acmmm-to-remember-to-adapt-to-pree`

## Verdict: `needs_a_repair`

The distributed task specification (`instruction.md`, `task.toml`, `environment/**`) is **authentic, leak-free, and mathematically sound** — it preserves the real upstream continual test-time adaptation engine (`RppgEstimatorTrainer.continue_tta` with spatial-crop view consistency, Fisher protection/freezing, PSD pseudo-labeling, future-gradient cosine alignment, EMA teacher, and `single_psd_hr`).

However, when evaluated via **native Harbor 0.28.0** against our completely blind, contract-faithful independent hidden verifier (`tasks/bme-273-acmmm-to-remember-to-adapt-to-pree/tests/`), **Role A's `solution/` (`oracle`) scored `0.0` (`14/22` checks passed, `8/22` failed)** due to two concrete defects in `solution/features.py` and `solution/update.py` (fragile noise-only setup retrieval with biased `np.diag(proj)**2` normalization causing false splits on dormant revisits and false merges across distinct setups, plus an overly narrow DCT HR peak window `16:53` = `48–156 bpm` vs the contract's `40–160 bpm`).

We verified in memory on the **exact frozen verifier** that fixing only those two defects in `solution/` yields **`22/22` pass (`reward = 1.0`) in ~16 s with `17.0%–35.6%` headroom on all 10 contract ceilings and `0 / 2,304` guard violations**, while all **6 independent wrong controls** (including strong competent baselines) fail `0.0`.

---

## 1. Blind Pre-Check Audit (Agent-Visible Files Only)

- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/smoke.py`, `environment/trainer.py`, `environment/utils/util.py`, `environment/utils/__init__.py`. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found. All 8 SHA-256 hashes match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Dockerfile & Harbor Compatibility**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1`, and contains no tests/solutions/external downloads.
- **Real-BME-Systems Authenticity**: Verified authentic continual rPPG TTA physics + real upstream `RppgEstimatorTrainer.continue_tta` and `single_psd_hr`. Not a toy or Kaggle puzzle.
- **Contract Consistency**: All mathematical definitions (`sd(z)` divisor 300, `single_psd_hr` 40–179 bpm Hanning DFT floored at `1e-12`, per-regime adjusted Gain `mean(Gain) + 2 * mean(Noise) / sqrt(300) <= 0.073`, per-pair guard `g in [0.2, 1.8]`, non-editable source marker check, 12 regimes × 16 streams × 12 pairs = 2,304 pairs) are self-consistent and unambiguous.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Implemented cleanly from scratch strictly from `CONTRACT.md` (before reading `solution/`):

- `tests/test.sh`: Creates `/logs/verifier`, cleans up temporary files via `trap cleanup EXIT`, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=1`, invokes `verify.py`, and guarantees fallback `results.json` + `reward.txt` (`0.0`) on abnormal exit.
- `tests/worker.py`: Isolated subprocess worker communicating over binary-framed stdin/stdout (`struct`), exposing **only** `(X_cal, student_copy, teacher_copy)` per step to candidate code in `/workspace` (never exposing `/tests` or ground-truth measurement arrays). Enforces `(10, 3)` finite float64 proposal with Frobenius norm `<= 2.0`.
- `tests/verify.py`:
  - Checks exact SHA-256 of non-editable prefix/suffix outside `# BEGIN EDIT` / `# END EDIT` in `/workspace/utils/util.py` and `/workspace/trainer.py` after universal newline conversion.
  - Runs its own **immutable copy** of `RppgEstimatorTrainer.continue_tta` and `single_psd_hr` (immune to monkey-patching).
  - Enforces **determinism & zero cross-stream state leakage** via an `A -> B -> A` probe stream sequence in the same worker process (`max_abs_diff <= 1e-12`).
  - Enforces `<= 3072 MiB` combined parent+worker peak RSS (`VmHWM`).
  - Evaluates all **12 hidden physical regimes** (16 independent streams × 12 pairs = **2,304 pairs**, total **22** mandatory test cases across **11** families) and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/phantom.py`: Deterministic, fixed-seed 12-regime physical phantom suite strictly matching `CONTRACT.md`:
  1. `R01_nominal_persistent` (`persistent_baseline`): Single persistent setup, all 4 sources active, moderate drift.
  2. `R02_dormant_light_return` (`dormant_source_memory`): Initial full excitation, then 1–2 illumination sources dormant (`0.03–0.08×`) in calibration, returning full-strength in measurement.
  3. `R03_dormant_motion_return` (`dormant_source_memory`): Initial full excitation, then 1–2 bursty motion sources dormant in calibration, returning in measurement.
  4. `R04_abrupt_aba_revisit` (`multi_setup_revisit`): `A(0..3) -> B(4..7) -> A(8..11)` with dormant illumination + motion on revisit.
  5. `R05_multi_abc_revisit` (`multi_setup_revisit`): 3-setup revisit cycle `A -> B -> C -> A -> B -> C` with dormant illumination + motion on revisits.
  6. `R06_inband_harmonic_jamming` (`spectral_jamming`): 2 setups (`6+6`), strong narrowband heart-band oscillations (`inband=0.70`) inside `[42, 171]` bpm near true HR.
  7. `R07_high_heteroscedastic_noise` (`heteroscedastic_noise`): Elevated strongly anisotropic channel noise (`noise_scale=0.92`, `noise_aniso=5.2`).
  8. `R08_strong_bursty_motion` (`bursty_motion_artifacts`): High-kurtosis localized motion bursts with signed spatial sensitivities and weak reference coupling.
  9. `R09_chromatic_camera_shift` (`optical_chromatic_shift`): Wide camera RGB ratios (`R: 0.24–0.58`, `B: 0.14–0.42`), heterogeneous perfusion, ABA revisit with dormant light.
  10. `R10_drifting_transfer_patterns` (`nonstationary_drift`): Stronger AR(1) within-setup transfer-pattern drift (`drift_step=0.048`), requiring online adaptation.
  11. `R11_extreme_hr_rapid_drift` (`physiological_boundary_hr`): Bradycardia (`43–56` bpm) and tachycardia (`130–155` bpm) with rapid within-clip HR drift (`±14` bpm) and strong respiratory AM.
  12. `R12_combined_adversarial_stress` (`combined_coupled_stress`): `A -> B -> A -> B` revisits combining dormant sources, in-band jamming, bursty motion, wide color shift, and elevated heteroscedastic noise.

---

## 3. Independent Wrong-Control Discrimination Matrix

All control scripts live privately in `authoring/bme-273-acmmm-to-remember-to-adapt-to-pree/b-controls/` and were executed through the frozen `/tests/test.sh` inside `bmebench-b-bme-273-acmmm-to-remember-to-adapt-to-pree:verify` (`--cpus=2`):

| Control | Description | Reward | Cases Passed | Pooled Gain (≤0.015) | Pooled Light (≤0.093) | Pooled Motion (≤0.066) | Pooled Noise (≤0.305) | Pooled Spec (≤0.0355) | MaxReg Ga (≤0.073) | MaxReg L (≤0.1195) | MaxReg M (≤0.0775) | MaxReg N (≤0.478) | MaxReg S (≤0.0515) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 4/22 | — | — | — | — | — | — | — | — | — | — |
| `ctrl2_standalone_bypass` | Static skin-green head + tampers with `continue_tta` | **0.0** | 6/22 | 0.0012 | **1.8543** | **0.2168** | 0.1878 | **0.5821** | 0.0419 | **1.8920** | **0.2783** | 0.3537 | **0.6575** |
| `ctrl3_decoupled_stateless` | Per-clip pulse-notched GLS + TTA preemption, no memory | **0.0** | 11/22 | **0.0182** | **0.3819** | **0.1880** | 0.2258 | **0.1514** | **0.0774** | **1.4225** | **0.8043** | 0.3712 | **0.4156** |
| `ctrl4_strong_ewma` | Strong competent baseline: heteroscedastic FA + pulse-notched GLS + TTA preemption + single-slot EWMA | **0.0** | 15/22 | 0.0147 | **0.2244** | **0.1248** | 0.2328 | **0.0876** | 0.0709 | **0.7243** | **0.4225** | 0.3748 | **0.2612** |
| `ctrl5_strong_no_preempt` | Multi-setup pulse-notched GLS, ignores `continue_tta` | **0.0** | 20/22 | **0.0168** | 0.0772 | 0.0546 | 0.2392 | 0.0270 | 0.0724 | **0.1589** | 0.0618 | 0.3752 | 0.0471 |
| `ctrl6_strong_unweighted` | Multi-setup pulse-notched + preemption, isotropic noise | **0.0** | 19/22 | **0.0167** | 0.0838 | 0.0550 | 0.2786 | 0.0353 | **0.1111** | **0.2744** | **0.0875** | **0.5290** | **0.0880** |
| `dct_gevd_ewma_only` | Strong competent baseline (DCT-GEVD + FA + notch + preemption, single-slot EWMA) | **0.0** | fail 3P/11R | 0.0103 | **0.2066** | **0.1350** | 0.2383 | **0.0823** | — | >0.1195 (4 reg) | >0.0775 (3 reg) | — | >0.0515 (4 reg) |
| `dct_gevd_unweighted` | Strong competent baseline (DCT-GEVD + multi-setup + notch + preemption, isotropic noise) | **0.0** | fail 0P/3R | 0.0115 | 0.0621 | 0.0513 | 0.2826 | 0.0287 | >0.073 (1 reg) | — | — | >0.478 (1 reg) | >0.0515 (1 reg) |

All **6+ wrong controls** fail `0.0`, including genuinely strong single-slot EWMA and isotropic-noise baselines!

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`) & Repair Proof

Native Harbor 0.28.0 runs:
- **`nop`**: `reward = 0.0`, `0` exceptions, total runtime `17 s` (4/22 pass).
- **`oracle`** (Role A's current `solution/`): `reward = 0.0`, `0` exceptions, total runtime `40 s` (`verify.py` elapsed `25.27 s`, peak RSS `1674.6 MiB <= 3072 MiB`), **`14/22` passed, `8/22` failed**.

### Exact Numeric Comparison: Role A Current Oracle vs Repaired Oracle vs Strong Baseline vs Ceilings

| Axis / Metric | Contract Ceiling | Role A Current Oracle (Harbor) | Repaired Oracle (Frozen Verifier) | Repaired Headroom | Strong EWMA Baseline (`dct_gevd_ewma_only`) |
|---|---:|---:|---:|---:|---:|
| **Pooled Gain** | `0.0150` | **0.01658 (FAIL)** | **0.00973 (PASS)** | **35.1%** | 0.01032 |
| **Pooled Light** | `0.0930` | **0.10464 (FAIL)** | **0.06246 (PASS)** | **32.8%** | **0.20660 (FAIL)** |
| **Pooled Motion** | `0.0660` | **0.06684 (FAIL)** | **0.05061 (PASS)** | **23.3%** | **0.13500 (FAIL)** |
| **Pooled Noise** | `0.3050` | 0.23817 (PASS) | **0.23947 (PASS)** | **21.5%** | 0.23830 |
| **Pooled Spectrum** | `0.0355` | **0.04259 (FAIL)** | **0.02412 (PASS)** | **32.1%** | **0.08230 (FAIL)** |
| **MaxReg Gain_adj** | `0.0730` | **0.10319 (FAIL, R11)** | **0.05787 (PASS, R07)** | **20.7%** | — |
| **MaxReg Light** | `0.1195` | **0.37263 (FAIL, R12)** | **0.07690 (PASS, R12)** | **35.6%** | **FAIL (4 regimes)** |
| **MaxReg Motion** | `0.0775` | **0.15391 (FAIL, R12)** | **0.06430 (PASS, R06)** | **17.0%** | **FAIL (3 regimes)** |
| **MaxReg Noise** | `0.4780` | 0.36973 (PASS, R07) | **0.36973 (PASS, R07)** | **22.7%** | — |
| **MaxReg Spectrum** | `0.0515` | **0.12654 (FAIL, R12)** | **0.03570 (PASS, R07)** | **30.7%** | **FAIL (4 regimes)** |
| **Gain Guard `[0.2, 1.8]`** | `0` violations | **14 violations (R06: 2, R11: 12)** | **0 / 2,304 (PASS)** | **100%** | 0 |

---

## 5. Exact Defects & Reproducible Counterexamples for Role A One-Pass Repair

### Defect 1: `ORACLE_FRAGILE_SETUP_FINGERPRINT` (`solution/features.py`, lines 9–19)
Role A's `solution/features.py` currently computes:
```python
total = x.T @ x / len(x)
vec = np.linalg.eigh(total)[1][:, :-5]
proj = vec @ vec.T
fingerprint = np.log(np.maximum(np.diag(proj @ total @ proj) / np.diag(proj)**2, .01))
```
and matches setups solely via `np.mean(np.abs(item[0] - fingerprint)) <= 0.36`.

This has **two concrete bugs**:
1. **Biased projector normalization (`diag(proj)**2` instead of `diag(proj)`) + fixed rank-5 subtraction -> False Splits on Dormant Revisits**:
   - Since `proj = vec @ vec.T` is idempotent (`proj @ proj = proj`), `E[(proj @ E^T E / T @ proj)_{jj}] = proj_{jj} * sigma_j^2`, NOT `proj_{jj}^2 * sigma_j^2`.
   - Furthermore, when a revisited setup has 1–2 dormant sources (explicitly required by `CONTRACT.md`), `total` has effective rank 3–4 instead of 5; subtracting a fixed 5 eigenvectors shifts `diag(proj)` and pushes `distance(fingerprint) > 0.36`.
   - **Reproducible counterexample**: On `R05_multi_abc_revisit` (seed `741900 + 4*1009`, true `n_setups = 3`), `len(memory['bank'])` splits to `[3, 4, 4, 3, 4, 4, 5, 4, 3, 5, 5, 4, 3, 4, 3, 3]` (9/16 streams falsely split!), e.g. stream 1 step 10 (`n_bank=4`, `L=1.829`), stream 6 step 8 (`n_bank=4`, `L=1.823, M=2.400`). On `R12_combined_adversarial_stress` (true `n_setups = 2`), `len(memory['bank'])` splits to `[3, 4, 4, 2, 4, 3, 3, 4, 3, 3, 2, 4, 3, 2, 4, 2]` (12/16 streams falsely split!), causing `Light = 0.3726 > 0.1195` and `Motion = 0.1539 > 0.0775`.
2. **Noise-only distance without spatial subspace residual -> False Merges Across Distinct Setups**:
   - `CONTRACT.md` does not guarantee that two distinct camera setups have `mean(|log(sigma_A^2) - log(sigma_B^2)|) > 0.36`. When two setups have moderately close noise scales despite completely different `(a, U_L, U_M)`, Role A's oracle merges them into 1 prototype.
   - **Reproducible counterexample**: On `R06_inband_harmonic_jamming` stream 3 (`t = 6..11`), `len(memory['bank']) == 1` (true `n_setups = 2`), collapsing `g` to `0.193, 0.227, 0.171` (2 guard violations!). On `R11_extreme_hr_rapid_drift` streams 2 and 10 (`t = 6..11`), `len(memory['bank']) == 1`, collapsing `g` to `0.054, 0.015, 0.066, 0.063, 0.088, 0.047` (12 guard violations!).

**Exact 1-pass fix for `solution/features.py`**:
- Estimate `sig2` via unbiased iterative whitened Factor Analysis (initializing with `np.diag(proj @ total @ proj) / np.maximum(np.diag(proj), 0.1)` and selecting active rank `k_act = max(1, min(5, int(np.sum(ew > 1.8))))`).
- Store each setup's whitened top-5 spatial subspace `Q_m` (`(30, 5)`) alongside its log-noise fingerprint `fp_m = np.log(sig2)` and match via combined distance:
  `d_fp + 0.55 * max(0.0, mean((xw - (xw @ Q_m) @ Q_m.T)**2) - 0.95) <= 0.38`.

### Defect 2: `ORACLE_NARROW_HR_PEAK_WINDOW` (`solution/update.py`, line 18)
- `peak = np.argmax(energy[16:53]) + 16` searches only DCT-II bins `16..52` (`48–156 bpm` at `Fs=30, N=300`), omitting the `40–48 bpm` and `156–160 bpm` edges specified in `CONTRACT.md`.
- **Exact 1-pass fix for `solution/update.py`**: Widen to `peak = np.argmax(energy[13:55]) + 13` (`39–162 bpm`).

---

## 6. Hygiene & Cleanup Confirmation

- Manual verification image `bmebench-b-bme-273-acmmm-to-remember-to-adapt-to-pree:verify` deleted (`docker rmi -f`).
- Zero orphaned containers running or exited (`docker ps -a`).
- `tasks/bme-273-acmmm-to-remember-to-adapt-to-pree/tests/` contains only clean, frozen verifier files (`test.sh`, `verify.py`, `worker.py`, `phantom.py`), with zero `__pycache__`, zero control scripts, and zero provenance leaks.
- All wrong-control scripts and logs are stored privately under `authoring/bme-273-acmmm-to-remember-to-adapt-to-pree/b-controls/`.
