# Role B Blind Independent Verifier Report (`bme-281-medicalimage-spinflowsim-a-blood-f`)

**Verdict:** `needs_a_repair` (Role A oracle fails blind contract-compliant evaluation with Harbor `reward = 0.0` due to two concrete overfits/bugs in `solution/extension.inc`, while an independent clean contract-compliant joint solver passes `54/54` with `reward = 1.0` and `+22.4%` to `+77.4%` headroom on all 12 SLA ceilings, and all 5 wrong controls fail `0.0`.)

---

## 1. Section 0 Pre-Check (Blind Independence & Authenticity)
- **Strict Blindness:** Designed, calibrated, implemented, and froze `tasks/bme-281-medicalimage-spinflowsim-a-blood-f/tests/` (`test.sh`, `verifier.py`, `worker.py`, `workload.py`) strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md`, without inspecting `solution/`, `A-REPORT.md`, or prior `tests/` files until after running all 5 wrong controls and native Harbor `oracle` + `nop`.
- **Day-1 Anonymity & Handoff Integrity:** All 7 SHA-256 digests in `PUBLIC-HANDOFF.md` verified byte-for-byte. Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, or mirror addresses in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Dockerfile & Runtime Hygiene:** `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity:** Genuine microvascular diffusion MRI inverse problem directly extending the upstream modified Hagen-Poiseuille hemodynamic & blood-spin random-walk simulator (`syn.pipenet`, `ComputeResModHagPois`, `ComputeFlow`, `calcMicroPar`, `GetTrajUniformSeed`, `Traj2Signal`, `getGradPGSE`). `CONTRACT.md` has zero contradictions or ambiguities.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)
- **Main-Container Harbor 0.28.0 Execution:** No `tests/Dockerfile`. `tests/test.sh` copies only the minimal unprivileged `worker.py` to a temp dir, restricts `/tests` to `0700` when container-local, runs `verifier.py` as root, and executes candidate code in a persistent `nobody` subprocess communicating over anonymous OS pipes with read-only NumPy inputs (`flags.writeable = False`). No custom Landlock/seccomp rules are applied.
- **15 Hidden Families / 54 Total Checks:**
  - `F00_prefix_and_contract_integrity` (3 checks): exact byte-length (`13895`) and SHA-256 (`1dd58621d36075c54e69fdb10a04b602b449e9c7a6fcbaa100889ac263752500`) verification of `/workspace/syn.py` prefix up to `    # BEGIN EXTENSION\n`; unprivileged readability of `/workspace/syn.py`; single-import worker startup as `nobody`.
  - `F01_encode_bank_and_invariants` (2 checks): full `N=15` diverse 3D microvascular capillary graphs × `K=12` equally spaced inflow knots × `A=84` gradient waveforms (`60` observed multi-direction PGSE + flow-compensated `0<b<=100`, `24` held-out contrasts `R`), verified `<= 1e-7` across all `15,120` entries (cross-checked against unmodified `syn.Traj2Signal`, diff `6.73e-16`), plus adversarial edge-case waveforms (zero gradient, single-sample endpoint impulses at `j=0` and `j=L-1`, alternating bipolar with gaps/trailing zeros, and shifted continuous outlet-wrapping coordinates).
  - `F02_R01_nominal_liver` through `F13_R12_combined_adversarial` (12 regimes × 3 independent acquisitions = 36 checks, invoked in shuffled order):
    1. `R01_nominal_liver` (`sigma=0.0058`, `f in [0.12,0.34]`, `d in [0.65,1.75]`, moderate drift/step/impulse/NaN)
    2. `R02_low_snr_thermal` (`sigma=0.0082`, elevated thermal noise)
    3. `R03_severe_receiver_drift` (`drift_a=0.16`, `drift_c=0.16`, strong zero-mean affine receiver drift)
    4. `R04_heavy_regional_motion` (`step_prob=0.78`, `step_amp=(0.04,0.24)`, `step_w=(22,195)`)
    5. `R05_impulsive_spikes` (`imp_rate=0.045`, bipolar spikes `0.08..0.55`)
    6. `R06_severe_dropouts` (`nan_rate=0.14`, `b0_nan_rate=0.40`)
    7. `R07_hypoperfused_steatosis` (`f in [0.08,0.18]`, `d in [0.45,1.25]`)
    8. `R08_hyperperfused_cirrhosis` (`f in [0.24,0.44]`, `d in [0.35,2.55]`)
    9. `R09_pulsatile_saturation` (`k_mean in [1,10]`, `amp1 in [2.5,4.5]`, saturating at both bank edges)
    10. `R10_multiharmonic_irregular` (strong 2nd harmonic `25–55%`, irregular flow jitter `0.35`)
    11. `R11_interleaved_protocol` (interleaved non-sorted `b` column order, `n_b0=5`, `n_hi=13`)
    12. `R12_combined_adversarial` (`sigma=0.0076`, `drift=0.11`, `step_prob=0.65`, `imp=0.025`, `nan=0.07`, `b0_nan=0.25`)
  - `F14_global_sla_ceilings_and_resources` (13 checks): all 12 unrounded `CONTRACT.md` pooled/peak ceilings plus `VmHWM < 3.0 GiB`.

---

## 3. Discrimination Controls, Solvability Proof, & Harbor Double Baseline

All 5 private wrong controls under `authoring/bme-281-medicalimage-spinflowsim-a-blood-f/b-controls/` failed with `reward = 0.0`, while an independent clean contract-compliant solver (written solely from `CONTRACT.md` in scratch) achieved `reward = 1.0` (`54/54` PASS, `85.9s`, `VmHWM = 0.223 GiB`) with `+22.4%` to `+77.4%` headroom on all 12 ceilings:

| Candidate | Reward | Pass / Total | Time (s) | Failure Mode |
|---|---:|---:|---:|---|
| `ctrl1_nop` (starter workspace) | `0.0` | `3 / 5` | `0.8` | Raises `NotImplementedError` on `encode` |
| `ctrl2_standalone_bypass` | `0.0` | `0 / 1` | `0.5` | Caught immediately by `prefix_sha256_integrity` |
| `ctrl3_decoupled_static` | `0.0` | `42 / 54` | `10.3` | Fails all 12/12 pooled & peak SLA ceilings |
| `ctrl4a_scb_affine` (strong competent baseline: exact `encode`, joint Huber-IRLS `(f,d)`, fixed-net 2-knot ML, zero-mean affine gain) | `0.0` | `42 / 54` | `27.4` | Fails all 12/12 pooled & peak SLA ceilings |
| `ctrl4b_scb_smooth` (strong competent baseline: exact `encode`, joint Huber-IRLS `(f,d)`, fixed-net 2-knot ML, median+SavGol spatial gain) | `0.0` | `42 / 54` | `54.1` | Fails all 12/12 pooled & peak SLA ceilings |
| **Harbor `nop`** | **`0.0`** | `3 / 5` | `22.0` | `0` Harbor exceptions; expected `0.0` |
| **Harbor `oracle` (Role A `solution/extension.inc`)** | **`0.0`** | **`48 / 54`** | **`56.2` verify / `89.0` total** | **0 Harbor exceptions; fails 6/12 SLA ceilings (`f`, `d`, `gain` pooled & peak)** |
| **Independent Clean Contract Solver (solvability proof)** | **`1.0`** | **`54 / 54`** | **`85.9`** | **Passes all 54/54 checks with `>= 22.4%` headroom on every ceiling** |

### Exact Quantitative Comparison Table (Pooled & Peak vs Contract Ceilings)

| Metric | Contract Ceiling | Clean Contract Solver (Headroom) | Role A Oracle (Headroom) | `ctrl4b_scb_smooth` | `ctrl4a_scb_affine` | `ctrl3_decoupled_static` |
|---|---:|---:|---:|---:|---:|---:|
| **f (pooled)** | `0.001075` | `0.000805` (`+25.1%`) | **`0.001786` (`-66.2%` FAIL)** | `0.001974` (FAIL) | `0.002416` (FAIL) | `0.006746` (FAIL) |
| **f (peak)** | `0.001470` | `0.001141` (`+22.4%`) | **`0.010780` (`-633.3%` FAIL)** | `0.003051` (FAIL) | `0.003505` (FAIL) | `0.012017` (FAIL) |
| **d (pooled)** | `0.006050` | `0.004185` (`+30.8%`) | **`0.006668` (`-10.2%` FAIL)** | `0.008586` (FAIL) | `0.009277` (FAIL) | `0.018184` (FAIL) |
| **d (peak)** | `0.008960` | `0.005586` (`+37.7%`) | **`0.028469` (`-217.7%` FAIL)** | `0.019113` (FAIL) | `0.013925` (FAIL) | `0.034376` (FAIL) |
| **U (pooled)** | `0.308000` | `0.160042` (`+48.0%`) | `0.172937` (`+43.9%` PASS) | `0.357814` (FAIL) | `0.776181` (FAIL) | `2.669881` (FAIL) |
| **U (peak)** | `0.562000` | `0.237136` (`+57.8%`) | `0.430053` (`+23.5%` PASS) | `0.590659` (FAIL) | `1.176967` (FAIL) | `3.460477` (FAIL) |
| **ΔC (pooled)** | `0.531000` | `0.401788` (`+24.3%`) | `0.367245` (`+30.8%` PASS) | `0.894661` (FAIL) | `1.987475` (FAIL) | `3.570056` (FAIL) |
| **ΔC (peak)** | `0.850000` | `0.600663` (`+29.3%`) | `0.493550` (`+41.9%` PASS) | `1.369305` (FAIL) | `2.933244` (FAIL) | `4.568330` (FAIL) |
| **R (pooled)** | `0.007170` | `0.003907` (`+45.5%`) | `0.004015` (`+44.0%` PASS) | `0.007987` (FAIL) | `0.015872` (FAIL) | `0.056423` (FAIL) |
| **R (peak)** | `0.010450` | `0.005492` (`+47.4%`) | `0.008390` (`+19.7%` PASS) | `0.012573` (FAIL) | `0.023292` (FAIL) | `0.083541` (FAIL) |
| **gain (pooled)** | `0.002290` | `0.000517` (`+77.4%`) | **`0.002897` (`-26.5%` FAIL)** | `0.003922` (FAIL) | `0.015140` (FAIL) | `0.044099` (FAIL) |
| **gain (peak)** | `0.003160` | `0.000717` (`+77.3%`) | **`0.006372` (`-101.6%` FAIL)** | `0.005482` (FAIL) | `0.026718` (FAIL) | `0.087931` (FAIL) |

---

## 4. Exact Root-Cause Defects in Role A Oracle (`solution/extension.inc`)

Both defects are unambiguous bugs/overfits in `solution/extension.inc` relative to `CONTRACT.md` and can be fixed cleanly in one pass:

### Defect 1: Hardcoded Sub-Contract Clipping of `f` and `d` (`ORACLE_HARDCODED_SUBCONTRACT_CLIPPING`)
- **Location:** `tasks/bme-281-medicalimage-spinflowsim-a-blood-f/solution/extension.inc`, lines 79–80 (`init_tissue`) and lines 150–151 (`invert`):
  ```python
  f = (f+df).clip(.045,.38)
  d = (d+dd).clip(.35,2.5)
  ```
- **Contract Violation:** `CONTRACT.md` specifies `f in [0, 0.5]` and `d in [0.2, 3.0]` and explicitly states *"Expect varying perfusion, diffusion, dropout, noise and motion burdens. No per-case artifact labels or exact statistical priors are supplied."*
- **Reproducible Counterexample:** On `R08_hyperperfused_cirrhosis` (`f ~ U(0.24, 0.44)`, `d ~ U(0.35, 2.55)` — strictly inside `[0, 0.5]` and `[0.2, 3.0]`), the hardcoded upper clip `0.38` truncates valid voxels and causes Role A's oracle to score `f = 0.01078` (7.3× peak ceiling `0.00147`) and `d = 0.02847` (3.2× peak ceiling `0.00896`), whereas clipping to the actual contract bounds `[0.0, 0.5]` and `[0.2, 3.0]` gives `f ~ 0.0008` and `d ~ 0.005`.
- **Fix:** Replace `.clip(.045, .38)` with `.clip(0.0, 0.5)` and `.clip(.35, 2.5)` with `.clip(0.2, 3.0)` (keeping a small floor like `1e-4` only in `target = (...)/np.maximum(f, 1e-4)` to avoid division by zero).

### Defect 2: Biased & Under-Detecting `gain_fit()` under Large Contract-Legal Affine Drift and Regional Step Motion (`ORACLE_GAIN_FIT_DRIFT_AND_STEP_FAILURE`)
- **Location:** `tasks/bme-281-medicalimage-spinflowsim-a-blood-f/solution/extension.inc`, lines 13–65 (`gain_fit`).
- **Four Compounding Bugs Identified:**
  1. **Heavy hardcoded ridge shrinking affine drift:** Line 26 sets `a, b, c = sums(sw)+.04, sums(sw*X), sums(sw*X*X)+.15`. Combined with starting IRLS at `gain = 1` with narrow cutoff `2.8*noise -> 2.25*noise`, large valid affine drifts (`drift_a=0.16, drift_c=0.16` in `R03_severe_receiver_drift`, well inside `gain in [0.45, 1.55]`) are downweighted as outliers and heavily shrunk toward zero. **Reproducible proof:** Even when fed the **exact noiseless ground-truth signal `s_ideal`** on `R03_severe_receiver_drift`, `gain_fit()` produces `MAE = 0.00308` (nearly breaching the peak ceiling `0.00316` before any inversion error!).
  2. **Minimum scan width misses narrower valid motion intervals:** Line 39 scans only `[v//12, v//7, v//5, v//4, 3*v//10]` (`min width = 42` voxels for `V=512`), missing valid narrower intervals (`22..41` voxels in `R04_heavy_regional_motion`).
  3. **Aggressive residual & step amplitude clipping:** Lines 35 & 48 clip `r` to `±5*noise` (`±0.031`) and `step` to `±4*noise` (`±0.025`), while valid regional step offsets reach `0.04..0.24` (`6..40 × noise`).
  4. **Dimensionally inconsistent breakpoint cost:** Line 50 computes `cost = step * (2*r - step*valid)`, where `r` includes a factor of `signal` (line 35) while `step*valid` omits `signal**2`, distorting breakpoint placement on attenuated high-`b` shots and causing `R04_heavy_regional_motion` to score `gain = 0.00637` (2.0× peak ceiling `0.00316`) and leak bias into `f = 0.00142`, and `R12_combined_adversarial` to score `gain = 0.00424` (1.34× peak ceiling).
- **Fix:** Replace the ad-hoc `gain_fit()` with unbiased impulse masking (e.g., 1D local median filter along `x`), exact Schur-complement joint `(a, c, delta)` search over interval widths down to ~14–16 voxels (up to `V//2`), minimal numerical ridge (`<= 1e-9`), and joint 3×3 Huber IRLS with noise scaled by `sigma / signal` before enforcing exact zero-mean over phases on `(a, c)`. (Our independent clean solver using this exact formulation achieved `gain = 0.000517` pooled and `0.000717` peak across all 12 regimes.)

---

## 5. Role A Oracle Per-Regime Breakdown (Harbor Blind Run)

| Regime | `f` | `d` | `U` | `ΔC` | `R` | `gain` |
|---|---:|---:|---:|---:|---:|---:|
| `R01_nominal_liver` | `0.000774` | `0.003927` | `0.1133` | `0.2765` | `0.002797` | `0.001517` |
| `R02_low_snr_thermal` | `0.001134` | `0.005226` | `0.1569` | `0.3738` | `0.003760` | `0.002206` |
| `R03_severe_receiver_drift` | `0.001021` | `0.004735` | `0.1299` | `0.3056` | `0.003200` | `0.002854` |
| `R04_heavy_regional_motion` | `0.001422` | `0.005912` | `0.1542` | `0.3586` | `0.003731` | **`0.006372`** |
| `R05_impulsive_spikes` | `0.000844` | `0.004552` | `0.1329` | `0.3171` | `0.003243` | `0.002765` |
| `R06_severe_dropouts` | `0.000988` | `0.004682` | `0.1333` | `0.3216` | `0.003283` | `0.002543` |
| `R07_hypoperfused_steatosis` | `0.000797` | `0.003309` | `0.2268` | `0.4935` | `0.005303` | `0.002464` |
| `R08_hyperperfused_cirrhosis` | **`0.010780`** | **`0.028469`** | `0.4301` | `0.4708` | `0.008390` | `0.002749` |
| `R09_pulsatile_saturation` | `0.000833` | `0.004358` | `0.1329` | `0.3390` | `0.003318` | `0.002125` |
| `R10_multiharmonic_irregular` | `0.000822` | `0.004637` | `0.1537` | `0.4192` | `0.003646` | `0.002188` |
| `R11_interleaved_protocol` | `0.000922` | `0.004348` | `0.1376` | `0.3363` | `0.003347` | `0.002744` |
| `R12_combined_adversarial` | `0.001098` | `0.005858` | `0.1735` | `0.3950` | `0.004157` | **`0.004235`** |
