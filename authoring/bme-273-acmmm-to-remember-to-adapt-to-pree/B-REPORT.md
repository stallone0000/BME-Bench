# Role B Blind Independent Grader Report — `bme-273-acmmm-to-remember-to-adapt-to-pree`

## Verdict: `ready_for_c`

The distributed task (`instruction.md`, `task.toml`, `environment/**`) is **authentic, leak-free, and mathematically sound**, preserving the real upstream continual test-time adaptation engine (`RppgEstimatorTrainer.continue_tta` with 8 cyclic spatial-crop views, Fisher diagonal/off-diagonal protection and freezing, PSD pseudo-labeling, future-gradient cosine alignment, EMA teacher, and `single_psd_hr`).

We independently audited all agent-visible files and the frozen hidden verifier (`tests/test.sh`, `tests/verify.py`, `tests/worker.py`, `tests/phantom.py`), hardened `tests/worker.py` with explicit complex-dtype rejection per `CONTRACT.md`, ran **7** independent wrong controls (all scoring `0.0`), and executed the native **Harbor 0.28.0** double baseline (`oracle` and `nop`):

- **Native Harbor 0.28.0 `oracle`**: **`reward = 1.0`** (`22/22` hidden checks passed, `0` exceptions, `35.706 s` verify time vs `600.0 s` timeout = `16.8×` margin, `1675.41 MiB <= 3072 MiB` peak RSS, **`0 / 2,304`** per-pair gain-guard violations).
- **Fair Oracle Headroom**: All **10** continuous SLA ceilings sit strictly inside the **`15.81%–21.51%`** sweet spot (`>= 15%` and `<= 24%` on every pooled and worst-regime metric).
- **Native Harbor 0.28.0 `nop`**: **`reward = 0.0`** (`4/22` passed, `18/22` failed, `0` exceptions, `4.357 s` verify time).
- **Wrong-Control Discrimination**: All **7** independent wrong controls (`ctrl1_nop`, `ctrl2_standalone_bypass`, `ctrl3_decoupled_stateless`, `ctrl4_strong_ewma`, `ctrl5_strong_no_preempt`, `ctrl6_strong_unweighted`, and `blind_positive_ref` — a full multi-setup FA + pulse-notched GLS + TTA-preemption baseline) **fail `0.0`** across multiple hidden families and axes.

---

## 1. Blind Pre-Check Audit (Agent-Visible Files Only)

- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/smoke.py`, `environment/trainer.py`, `environment/utils/__init__.py`, `environment/utils/util.py`, and all `tests/*` files. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found. All 8 SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Dockerfile & Harbor Compatibility**: `environment/Dockerfile` uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default `root` user, sets `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_THREAD_TIMEOUT=1 OMP_WAIT_POLICY=PASSIVE`, and contains no tests/solutions/external downloads.
- **Real-BME-Systems Authenticity**: Verified authentic continual rPPG TTA physics + real upstream `RppgEstimatorTrainer.continue_tta` and `single_psd_hr`.
- **Contract Consistency**: Verified all 10 ceilings in `CONTRACT.md` (`0.0112`, `0.077`, `0.0635`, `0.295`, `0.0295` pooled; `0.069`, `0.095`, `0.0795`, `0.45`, `0.0442` per-regime) match `tests/phantom.py` exactly, and non-editable prefix/suffix SHA-256 hashes of `environment/utils/util.py` and `environment/trainer.py` match `tests/verify.py` exactly.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Harbor 0.28.0 main-container verifier (`tasks/bme-273-acmmm-to-remember-to-adapt-to-pree/tests/`):

- `tests/test.sh` (`chmod +x`): Creates `/logs/verifier`, cleans temporary files via `trap cleanup EXIT`, pins CPU threads (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=1`), runs `verify.py`, and guarantees valid fallback `results.json` + `reward.txt` (`0.0`) on abnormal exit.
- `tests/worker.py`: Isolated subprocess worker communicating over binary-framed stdin/stdout (`struct`), exposing only `(X_cal, student_copy, teacher_copy)` per step to `/workspace` code (never exposing `/tests` or measurement arrays). Strictly enforces real (non-complex) numeric `(10, 3)` finite float64 proposal with Frobenius norm `<= 2.0`.
- `tests/verify.py`:
  - Verifies exact SHA-256 of non-editable prefix/suffix outside `# BEGIN EDIT` / `# END EDIT` in `/workspace/utils/util.py` and `/workspace/trainer.py` after universal newline conversion.
  - Runs an immutable copy of `RppgEstimatorTrainer.continue_tta` and `single_psd_hr` immune to candidate monkey-patching.
  - Enforces determinism and zero cross-stream state leakage via an `A -> B -> A` probe sequence (`max_abs_diff <= 1e-12`).
  - Enforces `<= 3072 MiB` combined parent+worker peak RSS (`VmHWM`).
  - Evaluates all **12 hidden physical regimes** (16 independent streams × 12 pairs = **2,304 pairs**, **22** mandatory test cases across **11** families) and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/phantom.py`: Deterministic, fixed-seed 12-regime physical phantom suite strictly from `CONTRACT.md`:
  1. `R01_nominal_persistent` (`persistent_baseline`)
  2. `R02_dormant_light_return` (`dormant_source_memory`)
  3. `R03_dormant_motion_return` (`dormant_source_memory`)
  4. `R04_abrupt_aba_revisit` (`multi_setup_revisit`)
  5. `R05_multi_abc_revisit` (`multi_setup_revisit`)
  6. `R06_inband_harmonic_jamming` (`spectral_jamming`)
  7. `R07_high_heteroscedastic_noise` (`heteroscedastic_noise`)
  8. `R08_strong_bursty_motion` (`bursty_motion_artifacts`)
  9. `R09_chromatic_camera_shift` (`optical_chromatic_shift`)
  10. `R10_drifting_transfer_patterns` (`nonstationary_drift`)
  11. `R11_extreme_hr_rapid_drift` (`physiological_boundary_hr`)
  12. `R12_combined_adversarial_stress` (`combined_coupled_stress`)

---

## 3. Independent Wrong-Control Discrimination Matrix

All control scripts live privately in `authoring/bme-273-acmmm-to-remember-to-adapt-to-pree/b-controls/` and were executed through `/tests/test.sh` inside `bmebench-b-bme-273-acmmm-to-remember-to-adapt-to-pree:verify` (`--cpus=2`):

| Control | Description | Reward | Cases Passed | Pooled G (≤0.0112) | Pooled L (≤0.077) | Pooled M (≤0.0635) | Pooled N (≤0.295) | Pooled S (≤0.0295) | MaxReg Ga (≤0.069) | MaxReg L (≤0.095) | MaxReg M (≤0.0795) | MaxReg N (≤0.45) | MaxReg S (≤0.0442) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 4/22 | — | — | — | — | — | — | — | — | — | — |
| `ctrl2_standalone_bypass` | Static skin-green head + tampers with `continue_tta` | **0.0** | 6/22 | 0.0012 | **1.8543** | **0.2168** | 0.1878 | **0.5821** | 0.0419 | **1.8920** | **0.2783** | 0.3537 | **0.6575** |
| `ctrl3_decoupled_stateless` | Per-clip pulse-notched GLS + TTA preemption, no memory | **0.0** | 11/22 | **0.0182** | **0.3819** | **0.1880** | 0.2258 | **0.1514** | **0.0774** | **1.4225** | **0.8043** | 0.3712 | **0.4156** |
| `ctrl4_strong_ewma` | Strong competent baseline: FA + pulse-notched GLS + TTA preemption + single-slot EWMA | **0.0** | 13/22 | **0.0147** | **0.2244** | **0.1248** | 0.2328 | **0.0876** | **0.0709** | **0.7243** | **0.4225** | 0.3748 | **0.2612** |
| `ctrl5_strong_no_preempt` | Multi-setup pulse-notched GLS, ignores `continue_tta` | **0.0** | 18/22 | **0.0168** | **0.0772** | 0.0546 | 0.2392 | 0.0270 | **0.0724** | **0.1589** | 0.0618 | 0.3752 | **0.0471** |
| `ctrl6_strong_unweighted` | Multi-setup pulse-notched + preemption, isotropic noise | **0.0** | 17/22 | **0.0167** | **0.0838** | 0.0550 | 0.2786 | **0.0353** | **0.1111** | **0.2744** | **0.0875** | **0.5290** | **0.0880** |
| `blind_positive_ref` | Strong competent full baseline (multi-setup + FA + notch + preemption, without joint DCT-GEVD scatter calibration) | **0.0** | 19/22 | **0.0151** | 0.0672 | 0.0502 | 0.2388 | 0.0256 | **0.0709** | **0.1533** | 0.0572 | 0.3748 | **0.0461** |

All **7** controls fail `0.0` across `>= 3` mandatory checks and `>= 2` distinct hidden families/axes.

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` vs `nop`) & Headroom Table

- **`oracle`**: `reward = 1.0`, `0` Harbor exceptions, `22/22` passed, total Harbor runtime `1m 23s` (`verify.py` elapsed `35.706 s`, timeout `600.0 s` = `16.8×` verify time, peak RSS `1675.41 MiB <= 3072 MiB`, `0 / 2,304` gain-guard violations).
- **`nop`**: `reward = 0.0`, `0` Harbor exceptions, `4/22` passed, total Harbor runtime `32s` (`verify.py` elapsed `4.357 s`, peak RSS `1626.92 MiB`).

### Oracle Performance & Headroom on All 10 Contract Ceilings

| Axis / Metric | Contract Ceiling | Harbor Oracle Value | Binding Regime | Oracle Headroom | Status |
|---|---:|---:|---|---:|---|
| **Pooled Gain** | `0.0112` | `0.009304` | pooled (12 regimes) | **16.93%** | PASS |
| **Pooled Light** | `0.0770` | `0.061464` | pooled (12 regimes) | **20.18%** | PASS |
| **Pooled Motion** | `0.0635` | `0.050114` | pooled (12 regimes) | **21.08%** | PASS |
| **Pooled Noise** | `0.2950` | `0.239218` | pooled (12 regimes) | **18.91%** | PASS |
| **Pooled Spectrum** | `0.0295` | `0.024018` | pooled (12 regimes) | **18.58%** | PASS |
| **MaxReg Gain_adj** | `0.0690` | `0.058089` | `R07_high_heteroscedastic_noise` | **15.81%** | PASS |
| **MaxReg Light** | `0.0950` | `0.075173` | `R12_combined_adversarial_stress` | **20.87%** | PASS |
| **MaxReg Motion** | `0.0795` | `0.062398` | `R06_inband_harmonic_jamming` | **21.51%** | PASS |
| **MaxReg Noise** | `0.4500` | `0.369523` | `R07_high_heteroscedastic_noise` | **17.88%** | PASS |
| **MaxReg Spectrum** | `0.0442` | `0.035428` | `R07_high_heteroscedastic_noise` | **19.85%** | PASS |
| **Per-Pair Gain Guard `[0.2, 1.8]`** | `0` violations | `0 / 2,304` | all 12 regimes | **100%** | PASS |

### Per-Regime Breakdown (Harbor `oracle`)

| Regime | Gain | Gain_adj (≤0.069) | Light (≤0.095) | Motion (≤0.0795) | Noise (≤0.45) | Spectrum (≤0.0442) | Guard Fails |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R01_nominal_persistent` | 0.00540 | 0.03006 | 0.05324 | 0.04145 | 0.21356 | 0.01944 | 0 |
| `R02_dormant_light_return` | 0.00585 | 0.03163 | 0.04914 | 0.04699 | 0.22327 | 0.02112 | 0 |
| `R03_dormant_motion_return` | 0.00833 | 0.03459 | 0.05528 | 0.04220 | 0.22743 | 0.02107 | 0 |
| `R04_abrupt_aba_revisit` | 0.00858 | 0.03489 | 0.06001 | 0.05095 | 0.22787 | 0.02142 | 0 |
| `R05_multi_abc_revisit` | 0.00902 | 0.03451 | 0.06229 | 0.05044 | 0.22080 | 0.02094 | 0 |
| `R06_inband_harmonic_jamming` | 0.01008 | 0.03612 | 0.07055 | 0.06240 | 0.22546 | 0.02756 | 0 |
| `R07_high_heteroscedastic_noise` | 0.01542 | 0.05809 | 0.06311 | 0.05012 | 0.36952 | 0.03543 | 0 |
| `R08_strong_bursty_motion` | 0.00780 | 0.03329 | 0.05395 | 0.04242 | 0.22071 | 0.02014 | 0 |
| `R09_chromatic_camera_shift` | 0.00884 | 0.03545 | 0.05842 | 0.04862 | 0.23039 | 0.02204 | 0 |
| `R10_drifting_transfer_patterns` | 0.00771 | 0.03327 | 0.07131 | 0.05675 | 0.22136 | 0.02183 | 0 |
| `R11_extreme_hr_rapid_drift` | 0.01330 | 0.03938 | 0.06507 | 0.05671 | 0.22582 | 0.02640 | 0 |
| `R12_combined_adversarial_stress` | 0.01131 | 0.04184 | 0.07517 | 0.05232 | 0.26445 | 0.03085 | 0 |

---

## 5. Post-Verification Oracle Audit & Hygiene Confirmation

- Audited `solution/solve.sh`, `solution/features.py`, and `solution/update.py` after freezing and running the verifier: clean, offline, deterministic iterative whitened factor analysis + multi-setup subspace bank + DCT-II GEVD beamformer with pulse/harmonic notch + drift-adaptive recency weighting + `-0.8 * student` TTA preemption. Zero shortcuts or tampering.
- Temporary Docker verification image `bmebench-b-bme-273-acmmm-to-remember-to-adapt-to-pree:verify` deleted (`docker rmi -f`); zero orphaned containers left behind.
- `tasks/bme-273-acmmm-to-remember-to-adapt-to-pree/tests/` contains only `test.sh`, `verify.py`, `worker.py`, and `phantom.py` (no `__pycache__`, no control scripts, no provenance leaks).
