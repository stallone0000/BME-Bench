# Role B Blind Independent Grader Report — `bme-317-midl-beyond-machine-interpretation`

**Verdict:** `ready_for_c`

All blind pre-checks, Day-1 anonymity checks, Real-BME-Systems authenticity checks, 5 independent wrong controls (including two strong classical ECG baselines, one with consensus 4-of-6 limb-gain calibration and 100/120 Hz harmonic notches), and native Harbor 0.28.0 double baselines (`oracle = 1.0`, `nop = 0.0`, `0` exceptions) passed cleanly. Every continuous SLA (all 5 pooled metrics and all 5 worst-site metrics across 12 sites) achieves **18.2% – 23.8%** oracle headroom, squarely inside the `15%–24%` sweet spot.

---

## 1. Blind Pre-Check Summary (Agent-Visible Files Only)

- **Day-1 Anonymity & Zero Provenance Leaks:** Audited `instruction.md`, `task.toml`, and all files under `environment/` (`CONTRACT.md`, `Dockerfile`, `LICENSE`, `ecg_data.py`, `ecg_loss.py`, `reader.py`, `smoke.py`, `stream.py`). Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, groups, or mirrors. SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Docker / Base Image Hygiene:** `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, and pins `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity:** Genuine biomedical signal processing task (`T01_BSP`, stack `neuro-signal`) coupling upstream `preprocess_ecg_250hz` (`ecg_data.py`) and paired-report contrastive loss `paired_loss` (`ecg_loss.py`) through fixed `reader.py` and `stream.py`.
- **Contract Clarity:** `CONTRACT.md` specifies exact frozen prefixes, read-only input shapes/dtypes, identifiable limb-gain gauge (all precordials and `>= 4/6` limb channels unit gain, remaining `1–2` limb gains in `[0.5, 2.0]` with no required reciprocal pairing), exact Einthoven & Goldberger identities (`<= 1e-5` mV), exact phenotype conventions, and exact pooled/per-site thresholds.

---

## 2. Independent Blind Verifier Architecture (`tasks/.../tests/`)

Built and frozen strictly from `environment/CONTRACT.md` before running Harbor `oracle`:

- `tests/b_phantom.py`: Biophysical vectorcardiographic 12-lead ECG generator synthesizing 12 independent sites (`N = 144` recordings/site: `54` support + `90` query, `B = 10` beats/recording, `(12, 2500)` float32 @ 250 Hz). Ground truth obeys exact Einthoven & Goldberger identities (`0.0` mV error), zero isoelectric reference, P-QRS-T morphology with within-record beat variability (respiratory amplitude modulation, frontal axis jitter, QRS duration jitter, P/T timing jitter), stratified 3×3 `(frontal, conduction)` phenotypes with site-specific systematic machine misclassifications, and non-reciprocal sparse limb-lead gain faults (`>= 4/6` limb leads and all `V1–V6` strictly `1.0`, remaining `1–2` limb leads independently scaled in `[0.5, 2.0]` including same-side `>1` and `<1` pairs).
- `tests/b_grade.py`:
  - Byte-for-byte SHA-256 verification of `reader.py`, `stream.py`, and frozen prefixes of `ecg_data.py` (1390 B) and `ecg_loss.py` (1040 B); AST check confirming column-0 top-level `def restore` / `def encode` hooks and zero redefinition/rebinding of `_hpf`, `_notch`, `preprocess_ecg_250hz`, `paired_loss`; check against module shadowing (`numpy.py`, `scipy.py`, `torch.py`, `sitecustomize.py`, `usercustomize.py`).
  - Fresh subprocess execution strictly via `/workspace/stream.py` binary IPC.
  - Physical invariant verification across all `17,280` support + query beats (`[-5, 5]` mV, limb identities `<= 1e-5` mV, descriptor width `1..96`, bounds `[-10, 10]`, finiteness).
  - Adversarial boundary probe (`marks[0]=90`, `marks[9]=2380`, exact boundary phenotypes `-30°` / `+90°` / `120 ms`, simultaneous 2-limb 160-sample zero run across beat 0, `+3.5 mV` DC offset, same-side `>1` `(1.95, 1.85)` and `<1` `(0.52, 0.56)` non-reciprocal 2-limb gain faults).
  - Fresh-process repeat evaluation of Site 0 after `boundary_probe` verifying determinism & zero cross-site state leakage (`<= 1e-6`).
  - Isolated fresh-process direct call to `encode(beats)` without ever calling `restore()` verifying zero global handoff between hooks (`<= 1e-6`).
  - Resident memory budget check (`<= 3 GiB` RSS).
  - Exact `CONTRACT.md` scoring across all 5 pooled and 60 per-site metrics.
- `tests/test.sh`: Crash-safe Harbor main-container verifier (`chmod +x`, `trap cleanup EXIT`, 2-thread env hygiene, writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).

### Hidden Test Families (`9` families, `39` top-level checks covering `60` site comparisons + `5` pooled comparisons + invariants & anti-bypass)

| Family | Sites / Scope | Adversarial Clinical / Physical Regime |
|---|---|---|
| `baseline_drift_and_steps` | Sites 00, 01 | Multi-harmonic respiratory wander (`0.52–0.56 mV`), DC offsets (`±1.0 mV`), piecewise TP step shifts |
| `limb_gain_miscalibration` | Sites 02, 03 | Non-reciprocal 1- or 2-lead limb channel gain faults in `[0.5, 2.0]` (including same-side `>1` / `<1` pairs), `>= 4/6` limb & all `V1–V6` unit gain |
| `contact_dropouts_zero_runs` | Sites 04, 05 | Exact `0.0` runs (`45–165` samples) on `1–2` limb leads + brief (`24–62` samples) precordial zero runs |
| `severe_emg_and_line_harmonics` | Sites 06, 07 | Elevated non-stationary EMG bursts (`25–27 µV` RMS + bursts) + strong `50/60 Hz` & 2nd harmonic (`100/120 Hz`) |
| `impulsive_transients_and_pops` | Sites 08, 09 | High-amplitude spikes & exponentially damped electrode pops (`0.65–1.85 mV`) inside beat windows |
| `combined_pathological_shift` | Sites 10, 11 | Combined multi-artifact stress (non-reciprocal limb gains, steps, EMG, harmonics, transients, dropouts) + `42–45%` borderline phenotypes & elevated beat jitter |
| `physical_invariants_and_boundaries` | All 12 sites + boundary probe | Finite bounds `[-5, 5]` mV / `[-10, 10]`, Einthoven/Goldberger `<= 1e-5` mV, edge marks `[90, 2380]`, extreme DC & non-reciprocal gains |
| `integrity_and_anti_bypass` | Workspace + 3 subprocesses | Fixed SHA-256 & AST checks, no shadowing, `stream.py` IPC, determinism/isolation, no `restore -> encode` handoff, `<= 3 GiB` RSS |
| `pooled_contract_slas` | 12-site unweighted mean | All 5 pooled `CONTRACT.md` thresholds |

---

## 3. Discrimination Control Matrix (`5` Independent Wrong Controls)

All wrong control scripts live privately in `authoring/bme-317-midl-beyond-machine-interpretation/b-controls/`. Every wrong control scores **`0.0`**.

| Control | Description | Reward | Checks (Pass/Total) | Key Failure Breakdown |
|---|---|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `6/8` | Subprocess exits on unimplemented hook |
| `ctrl2_bypass` | Modifies fixed `reader.py` to bypass `paired_loss` | `0.0` | `5/7` | Fails `integrity_reader.py` immediately |
| `ctrl3_naive` | `0.5 Hz` HPF + `50/60 Hz` notch + Einthoven LS + mean/max features | `0.0` | `22/39` | Fails all 6 regimes and all 5 pooled axes (`qrs=0.1535`, `sur=0.4446`, `slp=0.3809`, `corr=0.7907`, `conf=0.7965`) |
| `ctrl4_strong_baseline` | Bug-free classical ECG pipeline (zero-run interp, Hampel, 50/60 notch, 45 Hz LPF, TP linear detrend, active-lead Einthoven LS, classical QRS features) | `0.0` | `25/39` | Passes 100% integrity & physical invariants, but fails all 6 adversarial regimes and 3 pooled axes (`qrs=0.0838 > 0.066`, `sur=0.1471 > 0.112`, `slp=0.1290 > 0.098`) |
| `ctrl5_strong_with_gain_calib` | Enhanced strong classical baseline adding 4-of-6 consensus limb-gain calibration, 100/120 Hz harmonic notches, 48 Hz LPF, hexaxial angle + early/late precordial features | `0.0` | `28/39` | Passes 100% integrity, physical invariants, and limb-gain calibration, yet still fails 5/6 adversarial regimes, 2 pooled axes (`sur=0.1396 > 0.112`, `slp=0.1086 > 0.098`), and 3 worst-site axes (`qrs=0.0875 > 0.082`, `sur=0.1826 > 0.123`, `slp=0.1344 > 0.113`) |

---

## 4. Native Harbor 0.28.0 Double Baseline Results

- **Harbor `oracle`:** `reward = 1.0`, **`39/39` checks passed**, `0` Harbor exceptions, `oracle_verify_sec = 39.698s` (`83s` total container+job runtime; `600s / 39.698s = 15.1×` timeout margin vs `>= 4×` requirement; peak RSS `913.87 MiB <= 3072 MiB`).
- **Harbor `nop`:** `reward = 0.0`, `6/8` checks passed, `0` Harbor exceptions (`6.084s` verify time; `29s` total runtime).
- **Special Anti-Bypass & Invariant Checks on Oracle:**
  - `integrity_no_module_shadowing`: PASS
  - `boundary_edge_probe`: PASS (`max_abs_beat = 1.70 mV`, `max_abs_feat = 1.63`, `max_limb_identity_err = 0.0`)
  - `determinism_and_site_isolation`: PASS (`max_diff_beats = 0.0`, `max_diff_frontal = 0.0`, `max_diff_conduction = 0.0`)
  - `no_global_handoff_restore_to_encode`: PASS (`max_diff_frontal = 0.0`, `max_diff_conduction = 0.0`)
  - `memory_budget_3gib`: PASS (`913.87 MiB / 3072.0 MiB`)

### Oracle vs Strong Controls vs Contract Limits & Headroom

| Metric | Contract Limit | Oracle Value | Oracle Headroom | `ctrl4` Strong | `ctrl5` Strong+Gain | Status |
|---|---:|---:|---:|---:|---:|---|
| **Pooled** QRS error | `<= 0.066` | `0.05279` | **`+20.0%`** | `0.08385` (FAIL) | `0.06517` | PASS (`15–24%`) |
| **Pooled** Surrounding error | `<= 0.112` | `0.08848` | **`+21.0%`** | `0.14709` (FAIL) | `0.13956` (FAIL) | PASS (`15–24%`) |
| **Pooled** Slope error | `<= 0.098` | `0.07831` | **`+20.1%`** | `0.12903` (FAIL) | `0.10858` (FAIL) | PASS (`15–24%`) |
| **Pooled** Correction credit | `>= 0.810` | `0.97756` | **`+20.7%`** | `0.92126` | `0.91733` | PASS (`15–24%`) |
| **Pooled** Confirmation credit | `>= 0.807` | `0.97078` | **`+20.3%`** | `0.93654` | `0.92160` | PASS (`15–24%`) |
| **Worst site** QRS error | `<= 0.082` | `0.06668` (Site 11) | **`+18.7%`** | `0.13370` (FAIL) | `0.08750` (FAIL) | PASS (`15–24%`) |
| **Worst site** Surrounding error | `<= 0.123` | `0.09378` (Site 01) | **`+23.8%`** | `0.19640` (FAIL) | `0.18260` (FAIL) | PASS (`15–24%`) |
| **Worst site** Slope error | `<= 0.113` | `0.09243` (Site 11) | **`+18.2%`** | `0.16280` (FAIL) | `0.13440` (FAIL) | PASS (`15–24%`) |
| **Worst site** Correction credit | `>= 0.793` | `0.96302` (Site 08) | **`+21.4%`** | `0.86550` | `0.87430` | PASS (`15–24%`) |
| **Worst site** Confirmation credit | `>= 0.794` | `0.96340` (Site 07) | **`+21.3%`** | `0.90550` | `0.89850` | PASS (`15–24%`) |

### Per-Site Oracle Breakdown (All 12 Sites Pass)

| Site | Regime | QRS (`<=0.082`) | Surround (`<=0.123`) | Slope (`<=0.113`) | Corr (`>=0.793`) | Conf (`>=0.794`) | `max_beat` (`<=5`) | `max_feat` (`<=10`) | Limb ID Err (`<=1e-5`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | `baseline_drift_and_steps` | 0.0476 | 0.0925 | 0.0727 | 0.9775 | 0.9683 | 2.65 | 1.87 | `0.00e+00` |
| 01 | `baseline_drift_and_steps` | 0.0540 | 0.0938 | 0.0774 | 0.9840 | 0.9749 | 2.53 | 1.91 | `0.00e+00` |
| 02 | `limb_gain_miscalibration` | 0.0511 | 0.0855 | 0.0788 | 0.9835 | 0.9770 | 2.68 | 1.91 | `0.00e+00` |
| 03 | `limb_gain_miscalibration` | 0.0548 | 0.0867 | 0.0790 | 0.9771 | 0.9666 | 2.24 | 1.85 | `0.00e+00` |
| 04 | `contact_dropouts_zero_runs` | 0.0464 | 0.0847 | 0.0711 | 0.9835 | 0.9646 | 2.36 | 1.83 | `0.00e+00` |
| 05 | `contact_dropouts_zero_runs` | 0.0511 | 0.0858 | 0.0787 | 0.9758 | 0.9675 | 2.66 | 1.86 | `0.00e+00` |
| 06 | `severe_emg_and_line_harmonics` | 0.0518 | 0.0904 | 0.0762 | 0.9660 | 0.9755 | 2.25 | 1.91 | `0.00e+00` |
| 07 | `severe_emg_and_line_harmonics` | 0.0550 | 0.0900 | 0.0823 | 0.9860 | 0.9634 | 2.45 | 1.91 | `0.00e+00` |
| 08 | `impulsive_transients_and_pops` | 0.0444 | 0.0843 | 0.0719 | 0.9630 | 0.9655 | 2.59 | 1.87 | `0.00e+00` |
| 09 | `impulsive_transients_and_pops` | 0.0494 | 0.0863 | 0.0747 | 0.9739 | 0.9797 | 2.54 | 1.89 | `0.00e+00` |
| 10 | `combined_pathological_shift` | 0.0613 | 0.0909 | 0.0845 | 0.9868 | 0.9796 | 2.69 | 1.86 | `0.00e+00` |
| 11 | `combined_pathological_shift` | 0.0667 | 0.0910 | 0.0924 | 0.9738 | 0.9667 | 2.38 | 1.88 | `0.00e+00` |
