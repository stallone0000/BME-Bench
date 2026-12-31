# Role B Blind Independent Grader Report — `bme-317-midl-beyond-machine-interpretation`

**Verdict:** `needs_a_repair`

All pre-checks passed for Day-1 anonymity, authorized ARM64 base image (`bmebench-base-neuro-signal:arm64`, root user), and Real-BME-Systems authenticity (real upstream `preprocess_ecg_250hz` + `paired_loss` pipeline for 12-lead ECG restoration and paired report transfer).

However, when evaluated blindly against an independent `CONTRACT.md`-compliant 12-site biophysical ECG verifier, **native Harbor 0.28.0 `oracle` scored `0.0` (0 exceptions)** due to a hard contract violation in `solution/embedding.py` on **12/12 sites**, alongside an unidentifiable channel-gain specification in `environment/CONTRACT.md` coupled with missing channel-gain recovery in `solution/physical.py` (dropping site-level oracle headroom below the mandatory `15%` floor on `limb_gain_miscalibration` sites).

---

## 1. Pre-Check Summary (Agent-Visible Files Only)

- **Day-1 Anonymity & Zero Provenance Leaks:** Verified across `instruction.md`, `task.toml`, and `environment/*`. Zero paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirrors. SHA-256 checksums match `PUBLIC-HANDOFF.md`.
- **Docker / Base Image Hygiene:** `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity:** Genuine biomedical signal processing task (`T01_BSP`) integrating upstream `preprocess_ecg_250hz` (`ecg_data.py`) and `paired_loss` (`ecg_loss.py`) via `reader.py` and `stream.py`.

---

## 2. Independent Blind Verifier Architecture (`tasks/.../tests/`)

Written completely blind to `solution/` and `A-REPORT.md` directly from `environment/CONTRACT.md`:

- `tests/b_phantom.py`: Vectorcardiographic 12-lead ECG biophysical phantom synthesizing 12 independent sites (`N = 144` recordings/site: `54` support + `90` query, `B = 10` beats/recording, `(12, 2500)` float32 @ 250 Hz). Exact Einthoven & Goldberger limb identities hold to `0.0e+00` mV, zero isoelectric reference, P-QRS-T morphology with within-record beat variability (amplitude, frontal axis, QRS duration, P/T timing), balanced 3×3 `(frontal, conduction)` phenotypes with site-specific feature-correlated machine misclassifications, and identifiable sparse limb-lead channel gains (all precordial leads unit gain `1.0`, ≥4/6 limb leads unit gain `1.0`, predominantly balanced reciprocal 2-lead limb faults `s` and `1/s` where both median = `1.0` and geometric mean = `1.0`).
- `tests/b_grade.py`: Enforces byte-for-byte integrity of `reader.py`, `stream.py`, and fixed prefixes of `ecg_data.py`/`ecg_loss.py`; executes candidate strictly via `/workspace/stream.py` subprocess; verifies physical invariants across all `17,280` support+query beats (`[-5, 5]` mV, limb identities `<= 1e-5` mV, descriptors `1..96` cols in `[-10, 10]`); verifies boundary edge cases (`marks[0]=90`, `marks[9]=2380`, simultaneous 2-limb zero-run dropout, `+3.5 mV` DC offset); verifies determinism & zero cross-site state leakage in a fresh subprocess; enforces `<= 3 GiB` RSS; computes exact `CONTRACT.md` pooled (5) and per-site (60) metrics.
- `tests/test.sh`: Crash-safe Harbor main-container verifier wrapper with `trap cleanup EXIT`, 2-thread env hygiene, writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.

### Hidden Test Families (`9` families, `37` top-level checks covering `60` site comparisons + `5` pooled comparisons + invariants)

| Family | Sites / Scope | Adversarial Physical / Clinical Stress |
|---|---|---|
| `baseline_drift_and_steps` | Sites 00, 01 | Multi-harmonic respiratory wander (`0.52–0.56 mV`), DC offsets (`±1.0 mV`), piecewise step jumps |
| `limb_gain_miscalibration` | Sites 02, 03 | Identifiable sparse 1- or balanced 2-lead limb channel gain faults (`1.50–1.98×` / `1/s`), unit precordial gain |
| `contact_dropouts_zero_runs` | Sites 04, 05 | Exact `0.0` runs (`45–165` samples) on 1–2 limb leads + brief (`24–62` samples) precordial zero runs |
| `severe_emg_and_line_harmonics` | Sites 06, 07 | Elevated non-stationary EMG bursts (`25–27 µV` RMS + bursts) + strong `50/60 Hz` + 2nd harmonic (`100/120 Hz`) |
| `impulsive_transients_and_pops` | Sites 08, 09 | High-amplitude spikes & exponentially damped electrode pops (`0.65–1.85 mV`) including inside beat windows |
| `combined_pathological_shift` | Sites 10, 11 | Combined multi-artifact stress + high borderline phenotype rate (`42–45%`) & larger beat variability |
| `physical_invariants_and_boundaries` | All 12 sites + boundary probe | Finite bounds `[-5, 5]` mV / `[-10, 10]`, Einthoven/Goldberger `<= 1e-5` mV, edge marks `[90, 2380]` |
| `integrity_and_anti_bypass` | Workspace + 2 subprocesses | Fixed SHA-256 checks, `stream.py` IPC, determinism & cross-site isolation, `<= 3 GiB` RSS |
| `pooled_contract_slas` | 12-site unweighted mean | All 5 pooled `CONTRACT.md` thresholds |

---

## 3. Discrimination Control Matrix (`4` Independent Wrong Controls)

All wrong control scripts live privately in `authoring/bme-317-midl-beyond-machine-interpretation/b-controls/`.

| Control | Description | Reward | Checks (Pass/Total) | Failure Breakdown |
|---|---|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | `0.0` | `5/7` | Subprocess EOF / hook unimplemented |
| `ctrl2_bypass` | Modifies fixed `reader.py` to bypass `paired_loss` | `0.0` | `4/6` | Fails `integrity_reader.py` immediately |
| `ctrl3_naive` | `0.5 Hz` HPF + `50/60 Hz` notch + Einthoven LS + mean/max features | `0.0` | `22/37` | Fails QRS (`0.1390`), Surrounding (`0.4570`), Slope (`0.3592`) across sites |
| `ctrl4_strong_baseline` | Bug-free classical ECG pipeline (zero-run interp, Hampel, 50/60 notch, 45 Hz LPF, TP/PQ linear detrend, active-lead Einthoven projection, classical QRS area/R-S/width features) | `0.0` | `27/37` | Passes 100% integrity & physical invariants (`max_limb_err=0.0`), but **fails all 6 adversarial regimes** (8/12 sites) and **2 pooled axes** (`surrounding=0.1427 > 0.133`, `slope=0.1241 > 0.104`) + **3 site axes** (`qrs=0.1073 > 0.095`, `surrounding=0.1803 > 0.152`, `slope=0.1465 > 0.120`) |

---

## 4. Native Harbor 0.28.0 Double Baseline Results

- **Harbor `nop`:** `reward = 0.0`, `0` Harbor exceptions (`52s` total container+job runtime).
- **Harbor `oracle`:** `reward = 0.0`, `0` Harbor exceptions (`34.5s` verify time; `600s / 34.5s = 17.4×` timeout margin; peak RSS `< 1.0 GiB`).

### Exact Numeric Oracle vs Strong Baseline vs Contract Limits & Headroom

| Metric | Contract Limit | Oracle Value | Oracle Headroom | Strong Baseline | Status |
|---|---:|---:|---:|---:|---|
| **Pooled** QRS error | `<= 0.079` | `0.06189` | `+21.7%` | `0.07671` | Oracle pass |
| **Pooled** Surrounding error | `<= 0.133` | `0.09698` | `+27.1%` | `0.14270` (FAIL) | Oracle pass |
| **Pooled** Slope error | `<= 0.104` | `0.08573` | `+17.6%` | `0.12408` (FAIL) | Oracle pass |
| **Pooled** Correction credit | `>= 0.780` | `0.93982` | `+20.5%` | `0.92202` | Oracle pass |
| **Pooled** Confirmation credit | `>= 0.805` | `0.94504` | `+17.4%` | `0.93380` | Oracle pass |
| **Worst site** QRS error | `<= 0.095` | `0.09152` (Site 03) | **`+3.7%` (< 15%)** | `0.10730` (FAIL) | **Headroom defect** |
| **Worst site** Surrounding error | `<= 0.152` | `0.11671` (Site 03) | `+23.2%` | `0.18030` (FAIL) | Oracle pass |
| **Worst site** Slope error | `<= 0.120` | `0.10903` (Site 03) | **`+9.2%` (< 15%)** | `0.14650` (FAIL) | **Headroom defect** |
| **Worst site** Correction credit | `>= 0.735` | `0.89270` (Site 11) | `+21.5%` | `0.86300` | Oracle pass |
| **Worst site** Confirmation credit | `>= 0.790` | `0.91900` (Site 07) | `+16.3%` | `0.90400` | Oracle pass |
| **Hard Bound** `max(|encode(beats)|)` | `<= 10.0` | **`13.386` (all 12/12 sites > 10.0)** | **FAIL** | `3.353` | **HARD CONTRACT VIOLATION** |

### Per-Site Oracle Breakdown (All 12 Sites)

| Site | Regime | Quant Pass | `max_abs_feat` (limit `<=10`) | QRS (`<=0.095`) | Surround (`<=0.152`) | Slope (`<=0.120`) | Corr (`>=0.735`) | Conf (`>=0.790`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 00 | `baseline_drift_and_steps` | PASS | **12.059 FAIL** | 0.0475 | 0.0925 | 0.0727 | 0.935 | 0.951 |
| 01 | `baseline_drift_and_steps` | PASS | **11.737 FAIL** | 0.0539 | 0.0938 | 0.0773 | 0.969 | 0.950 |
| 02 | `limb_gain_miscalibration` | PASS | **11.711 FAIL** | 0.0834 | 0.1166 | 0.1055 | 0.940 | 0.969 |
| 03 | `limb_gain_miscalibration` | PASS | **12.444 FAIL** | **0.0915** | 0.1167 | **0.1090** | 0.920 | 0.926 |
| 04 | `contact_dropouts_zero_runs` | PASS | **11.901 FAIL** | 0.0464 | 0.0847 | 0.0711 | 0.945 | 0.943 |
| 05 | `contact_dropouts_zero_runs` | PASS | **12.283 FAIL** | 0.0511 | 0.0858 | 0.0787 | 0.934 | 0.936 |
| 06 | `severe_emg_and_line_harmonics` | PASS | **12.553 FAIL** | 0.0518 | 0.0904 | 0.0762 | 0.927 | 0.959 |
| 07 | `severe_emg_and_line_harmonics` | PASS | **13.386 FAIL** | 0.0550 | 0.0900 | 0.0823 | 0.949 | 0.919 |
| 08 | `impulsive_transients_and_pops` | PASS | **12.119 FAIL** | 0.0444 | 0.0843 | 0.0719 | 0.948 | 0.951 |
| 09 | `impulsive_transients_and_pops` | PASS | **11.837 FAIL** | 0.0494 | 0.0863 | 0.0747 | 0.948 | 0.958 |
| 10 | `combined_pathological_shift` | PASS | **13.186 FAIL** | 0.0814 | 0.1081 | 0.1010 | 0.970 | 0.940 |
| 11 | `combined_pathological_shift` | PASS | **11.931 FAIL** | 0.0868 | 0.1148 | 0.1083 | 0.893 | 0.938 |

---

## 5. Exact Defects for Single-Pass Role A Repair

### Defect 1 (Critical — Hard Contract Violation in `solution/embedding.py`)
- **Contract rule (`CONTRACT.md` line 29):** `encode(beats)` entries *"must be finite within [-10,10]."*
- **Reproducible counterexample:** In `solution/embedding.py` lines 12–16:
  ```python
  a = chest[:,:2].mean(1)
  b = chest[:,-2:].mean(1)
  peak = np.maximum(.2,(b[:,60]-a[:,67])*.5)
  tail = (a-b)[:,69:80]/peak[:,None]
  mid = (a-b)[:,60:69]/peak[:,None]
  ```
  On physiologically valid RBBB and/or RAD recordings (where `V5–V6` at `k=60` is negative and/or `V1–V2` at `k=67` (`+28 ms`) is already rising into the positive right precordial terminal force `R'`), `(b[:, 60] - a[:, 67]) * 0.5 <= 0`, collapsing `peak` to the `0.2` floor while `|a - b| ~ 2.4–2.7 mV`. Because `solution/embedding.py` does not clip its output and uses a polarity-fragile denominator, `max_abs_feat` hits **`11.71 – 13.39 > 10.0`** on **all 12/12 sites**, causing Harbor `oracle` to fail with `reward = 0.0`.
- **Single-pass fix:** Normalize `chest` using a polarity-agnostic QRS amplitude scale (e.g., `np.maximum(0.2, np.max(np.abs(chest[:, :, 42:81]), axis=(1, 2)))` or RMS) AND explicitly `np.clip(..., -10.0, 10.0)` both returned matrices. Likewise, explicitly `np.clip(..., -5.0, 5.0)` in `solution/physical.py` before enforcing exact limb identities.

### Defect 2 (Critical — Unidentifiable "Electrode / Channel Gain" Contract Ambiguity + Missing Gain Calibration in `solution/physical.py`)
- **Contract ambiguity (`CONTRACT.md` lines 15 & 18):** `CONTRACT.md` states *"Electrode gain, baseline displacement, local transients, muscle interference and line pickup can vary across the suite"* and *"The truth is the underlying beat before channel gain and artifacts, with zero isoelectric reference."*
  - **Mathematical non-identifiability:** From `(raw, standardized, marks)` alone, arbitrary unknown per-channel gain on precordial leads `V1..V6` is strictly unidentifiable (no linear constraints link precordial channels), and the common global scale factor across the 6 limb leads is strictly unidentifiable from the 4 homogeneous Einthoven/Goldberger identities (`A(c*x) = 0` for any `c > 0`).
  - **Oracle gap:** `solution/physical.py` performs **zero** channel-gain estimation at all. Under our identifiable sparse limb-gain regime (Sites 02 & 03, where ≥4/6 limb leads and all 6 precordial leads have unit gain `1.0`, and 2-lead faults are reciprocal `s, 1/s` so both median and geometric mean equal `1.0`), `solution/physical.py` drops to `Site 03 QRS = 0.0915` (`3.7%` headroom vs `0.095` limit) and `Site 03 Slope = 0.1090` (`9.2%` headroom vs `0.120` limit), failing the `>= 15%` oracle headroom requirement.
- **Single-pass fix:**
  1. Clarify the exact physical identifiability / gauge convention of electrode/channel gain in `CONTRACT.md` (e.g., either state that precordial gains are nominal/small and limb channel gain dispersion is bounded or sparse/centered so the physical scale is identifiable, OR specify the exact limb-gain anchor such as majority/median unit gain or unit geometric mean).
  2. Implement robust Einthoven/Goldberger relative limb-gain calibration (anchored consistently with the clarified contract) in `solution/physical.py` so the oracle achieves `>= 15%` headroom on both pooled and every-site limits under limb gain miscalibration.

### Defect 3 (Minor — Prefix-Edit Wording Ambiguity in `CONTRACT.md` vs `solution/solve.sh`)
- `CONTRACT.md` line 8 states *"Edit from the line beginning `def restore(` in ecg_data.py and from `def encode(` in ecg_loss.py through the respective ends of files. Leave all bytes before those lines, reader.py and stream.py unchanged. You can add helpers and local imports."*
- `solution/solve.sh` deletes from `^def restore(` onward and appends `physical.py`, which places module-level imports and helper functions (`fit_bank`, `compress`) **before** `def restore(`.
- **Single-pass fix:** Clarify in `CONTRACT.md` that the **original starter prefix bytes preceding the starter `def restore(` / `def encode(` line** must remain unchanged byte-for-byte, and any added imports/helpers may appear starting at that insertion point (or move helper definitions after `def restore(` in `physical.py`).
