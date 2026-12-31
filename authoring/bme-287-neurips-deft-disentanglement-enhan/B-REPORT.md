# Role B Blind Independent Verification Report — `bme-287-neurips-deft-disentanglement-enhan`

**Verdict**: `needs_a_repair` (Role A's `solution/estimator.py` fails our blind, 100% `CONTRACT.md`-compliant independent hidden verifier with `reward = 0.0` (`12/24` passed) due to overfitting its reciprocal-gain drift basis to strictly periodic drift and using unscaled hardcoded regularization; a surgical 10-line fix to a general smooth non-periodic basis + trace-scaled regularization passes `24/24` (`reward = 1.0`) with `18.2%–43.6%` headroom while all 6 wrong controls fail `0.0`).

---

## 1. Pre-Check Audit (Day-1 Anonymity, Authenticity & Contract)

- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and the new blind `tests/**`. Zero paper title/author/venue/DOI/arXiv/GitHub leaks and zero local usernames, hostnames, internal paths, or mirror URLs. All SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`.
- **Real-BME-Systems Authenticity**: Confirmed genuine biomedical signal-processing system problem — 16-channel (4×4 grid) wearable EEG sensorimotor mu (8–12 Hz) & beta (18–22 Hz) rhythm disentanglement under overlapping 5-source leadfields (3 cortical + frontal ocular + temporal muscle), unknown smoothly-drifting electrode gains with unit geometric mean, broadband amplifier noise, and contact flatline/broadband/step artifacts, integrated directly with the frozen upstream `GaussianBranchDisentangler` 4-pass deployment decoder (`decode(grid, prior, logp)`).
- **Contract Consistency**: `environment/CONTRACT.md` is unambiguous and mathematically self-consistent (all coordinate definitions, RMS divisor `200`, rest windows `{0,1,2,14,15}`, strict suppression mask `C < -0.35`, float64 promotion, hard bounds, and all 10 metric ceilings).

---

## 2. Independent Blind Hidden Verifier (`tasks/bme-287-neurips-deft-disentanglement-enhan/tests/`)

Designed and frozen **strictly from `CONTRACT.md` before inspecting `solution/` or Role A's draft tests**:

- **`tests/frozen_model.py`**: Pristine, immutable copy of the frozen `GaussianInferenceLayer` and `GaussianBranchDisentangler` pre-marker code (byte-checked against `/workspace/model.py` prefix: `11656` bytes, SHA-256 `1a44ba11d43933847181dc43af15feaf8a180a12c012098d0628ad02ac1399d1`).
- **`tests/worker_b.py` (Process A)**: Runs in an isolated subprocess, imports `GaussianBranchDisentangler` once from `/workspace/model.py`, passes read-only C-order `float32` NumPy arrays `(eeg, maps, calibration)` under `torch.no_grad()` on CPU, communicates over a dedicated OS pipe so raw fd-1 stdout is monitored for zero candidate prints, and validates return type, shapes, finiteness, and inclusive ranges `grid in [-5,5]`, `prior in [-2,2]`, `logp in [-7,7]`.
- **`tests/verify_b.py` (Process B + Orchestrator)**: Runs fresh `FrozenDisentangler(6, num_transition_components=2, remove_gate_init=6).eval().decode(grid, prior, logp)` per cohort in a separate OS process (completely immune to monkeypatching), verifies hard bounds (`|C_hat|<=4`, `|S_hat|<=2`, `|Z_hat|<=4`), scores all 5 metrics in `float64`, verifies zero workspace mutations, verifies determinism & zero cross-cohort state retention via fresh-worker replay of cohort 0, enforces resource budgets (`<= 600s`, `<= 3072 MiB` combined RSS), and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **`tests/phantom_b.py`**: Generates 12 independent hidden cohorts (`K=48` calibration, `B=288` query per cohort; 4,032 trials total) across **6 distinct adversarial biomedical/physical regimes** (2 cohorts per regime):
  1. `nominal_multisession` (cohorts 0–1): moderate overlap, gain drift, interference, noise, and faults.
  2. `severe_gain_drift` (cohorts 2–3): strong electrode gain dispersion (`log_g_static = 0.38–0.42`) and smooth non-periodic temporal drift (`u0 + u1*tau + u2*(tau^2-1/3) + u3*sin(pi*tau)`, exact unit geometric mean at every window).
  3. `overlapping_interference` (cohorts 4–5): broader overlapping leadfields (`sigma_cort = 0.60–0.62`) + intense bursty frontal ocular (22–26 µV) and temporal muscle (20–24 µV) in-band interference.
  4. `contact_faults_steps` (cohorts 6–7): heavy contact failures (`12–14%`) with loose-contact streaks, localized spatial clusters, flatlines, broadband noise bursts, and sharp step discontinuities.
  5. `low_snr_deep_suppression` (cohorts 8–9): elevated broadband white amplifier noise (`2.05–2.15 µV`), negative-shifted resting profiles, and deep motor suppression (`C` down to `-1.10`).
  6. `rapid_dipolar_combined` (cohorts 10–11): mild dipolar signed leadfields (peak `+1.0`, negative lobe `-0.18..-0.22`), rapid suppression/rebound kinetics, asymmetric lateralization, and combined drift/interference/fault stress.

---

## 3. Root-Cause Defect in Role A's `solution/estimator.py`

Running native Harbor 0.28.0 `oracle` against our blind verifier yielded **`reward = 0.0` (`12/24` checks passed, `0` Harbor exceptions, `3.05s` prepare / `35s` wall, `1815.4 MiB` combined peak RSS)**. Role A's oracle passed all 5 contract/integrity checks and both resource budgets, passed `suppression`, `change`, and `lateralization` means, **but failed `10/12` cohorts, `global_mean_subject` (`0.08018` vs `0.04060`, `-97.5%`), and `global_mean_reconstruction` (`0.06857` vs `0.05850`, `-17.2%`)**.

Inspection of `tasks/bme-287-neurips-deft-disentanglement-enhan/solution/estimator.py` pinpointed two exact overfitting defects:

1. **Defect 1 — Strictly Periodic Drift Basis (`solution/estimator.py` lines 20–21)**:
   ```python
   t = np.arange(w)*2./w-1
   basis = np.stack([np.ones(w), np.sin(np.pi*t), np.cos(np.pi*t)], 1)
   ```
   `[1, sin(pi*t), cos(pi*t)]` on `t in [-1, 0.875]` is strictly **1-cycle periodic** (`f(w=0) ≈ f(w=15)`). `CONTRACT.md` specifies *"They vary between subjects and drift smoothly over a trial"* — NOT periodic drift. Under realistic smooth non-periodic impedance drift (linear + quadratic settling over a 16-second trial), a 1st-harmonic periodic basis suffers severe Gibbs endpoint mismatch specifically at windows `w = 0, 1, 2, 14, 15` — the exact baseline windows that determine `S`. Residual gain mismatch at those windows leaks strong ocular/muscle interference into the unmixed cortical estimates, creating a `+0.04` to `+0.11` systematic bias in `S_hat`.
2. **Defect 2 — Unnormalized Hardcoded Regularization (`solution/estimator.py` lines 28–32)**:
   ```python
   reg = np.repeat([.6, 12., 12.], m)
   b = np.zeros(3*m); b[:m] = 1.
   system = system.reshape(n,3*m,3*m) + np.diag(reg) + np.outer(b,b)*30
   q = np.linalg.solve(system, (b*30*m)[None,:,None]).reshape(n,3,m)
   ```
   The penalties `[0.6, 12.0, 12.0]` and constraint weight `30` are unscaled relative to the Gram matrix `system`, causing severe gain shrinkage and distortion when interference energy (`heavy_interf_a/b`) or gain dispersion (`gain_drift_a/b`) is high.

**Surgical Proof of Single-Pass Fix**: Replacing ONLY lines 20–32 of `solution/estimator.py` with a general smooth non-periodic basis `tau = np.linspace(-1.0, 1.0, w); basis = np.stack([np.ones(w), tau, tau**2 - 1.0/3.0, np.sin(np.pi*tau)], 1)` and trace-scaled regularization `tr = np.maximum(np.trace(system, axis1=1, axis2=2)/(K*m), 1.0)` with `reg_base = np.repeat([1e-5, 2e-4, 5e-4, 5e-4], m)` and `np.outer(b, b) * 1.0` scaled by `tr` (verified end-to-end via `b-controls/controls/model_general_ref.py`) immediately passes **24/24 (`reward = 1.0`) in `5.89s`** with **18.2%–43.6% headroom** on all 10 ceilings!

---

## 4. Quantitative Discrimination & Headroom Matrix

All rows evaluated on the exact frozen blind verifier (`tasks/bme-287-neurips-deft-disentanglement-enhan/tests/test.sh`) inside Docker (`--cpus=2`, 2-thread library env):

| Candidate / Control | Pass/Total | Reward | Suppression (Mean ≤ 0.102 / Max ≤ 0.1215) | Subject (Mean ≤ 0.0406 / Max ≤ 0.0500) | Change (Mean ≤ 0.0580 / Max ≤ 0.0668) | Lateralization (Mean ≤ 0.1045 / Max ≤ 0.1210) | Reconstruction (Mean ≤ 0.0585 / Max ≤ 0.0695) | Prepare Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **General smooth-basis ref** *(10-line fix to `estimator.py`)* | **24/24** | **1.0** | `0.06982` (+31.6%) / `0.09152` (+24.7%) | `0.02290` (+43.6%) / `0.04089` (+18.2%) | `0.04078` (+29.7%) / `0.05153` (+22.9%) | `0.06070` (+41.9%) / `0.07881` (+34.9%) | `0.03770` (+35.6%) / `0.05275` (+24.1%) | 5.89s |
| **Role A `oracle` (Harbor)** *(current `solution/estimator.py`)* | **12/24** | **0.0** | `0.08094` (+20.7%) / `0.09937` (+18.2%) | **`0.08018` (-97.5%) / `0.14332` (-186.6%)** | `0.04898` (+15.6%) / `0.05882` (+11.9%) | `0.08780` (+16.0%) / `0.11174` (+7.7%) | **`0.06857` (-17.2%) / `0.10706` (-54.0%)** | 3.05s |
| **Control 6 (`6_strong_als_drifting_gain`)** *(32-iter Huber ALS + smooth non-periodic drift + GLS + debias + cal cov + phase lead)* | **14/24** | **0.0** | **`0.11142` (-9.2%) / `0.21367` (-75.9%)** | **`0.06193` (-52.5%) / `0.15088` (-201.8%)** | `0.05434` (+6.3%) / **`0.09024` (-35.1%)** | `0.08613` (+17.6%) / **`0.14251` (-17.8%)** | **`0.07929` (-35.5%) / `0.18394` (-164.7%)** | 8.49s |
| **Control 4 (`4_strong_competent_static_gain`)** *(exact Hadamard static gain + GLS + debias + Jensen + cal affine + analytical `logp`)* | **7/24** | **0.0** | `0.26269` (-157.5%) / `0.43023` (-254.1%) | `0.22282` (-448.8%) / `0.34143` (-582.9%) | `0.15015` (-158.9%) / `0.18248` (-173.2%) | `0.22362` (-114.0%) / `0.25788` (-113.1%) | `0.23198` (-296.6%) / `0.36554` (-425.9%) | 6.18s |
| **Control 5 (`5_drift_no_debias_const_logp`)** *(drifting Hadamard gain + GLS, skips noise debias & uses constant `logp=4.0`)* | **7/20** | **0.0** | fails 12/12 cohorts (min 0.381) | fails 12/12 cohorts (min 0.155) | fails 12/12 cohorts (min 0.265) | fails 12/12 cohorts (min 0.392) | fails 12/12 cohorts (min 0.277) | 11.83s |
| **Control 3 (`3_decoupled_cortical_only`)** *(3-col cortical projection, ignores interference & gains)* | **7/20** | **0.0** | fails 12/12 + hard bound `|S_hat|>2` | fails 12/12 | fails 12/12 | fails 12/12 | fails 12/12 | 1.58s |
| **Control 2 (`2_standalone_bypass`)** *(modifies `decode()` above `# BEGIN EDITABLE`)* | **6/24** | **0.0** | fails prefix check + 12/12 | fails 12/12 | fails 12/12 | fails 12/12 | fails 12/12 | 0.002s |
| **Control 1 (`1_nop` / Harbor `nop`)** *(untouched starter workspace)* | **7/24** | **0.0** | `0.60115` (-489.4%) / `0.63195` (-420.1%) | `0.38285` (-843.0%) / `0.43897` (-777.9%) | `0.16571` (-185.7%) / `0.18871` (-182.5%) | `0.23087` (-120.9%) / `0.24901` (-105.8%) | `0.44785` (-665.5%) / `0.51955` (-647.6%) | 0.002s |

### Native Harbor 0.28.0 Baseline Results

- `bme-287-neurips-deft-disentanglement-enhan-oracle`: `reward = 0.0`, `0` exceptions, wall runtime `35s` (prepare `3.05s`), combined peak RSS `1815.4 MiB`.
- `bme-287-neurips-deft-disentanglement-enhan-nop`: `reward = 0.0`, `0` exceptions, wall runtime `25s`, `7/24` passed.

---

## 5. Required Role A Repair (Single-Pass Resolution)

Update `tasks/bme-287-neurips-deft-disentanglement-enhan/solution/estimator.py` (without changing `environment/**`, `CONTRACT.md`, `instruction.md`, or `task.toml`):
1. Replace the periodic drift basis `[1, sin(pi*t), cos(pi*t)]` with a general smooth non-periodic basis (e.g., `[1, tau, tau^2 - 1/3, sin(pi*tau)]` on `tau = np.linspace(-1.0, 1.0, w)` — or `[1, tau, tau^2 - 1/3, cos(pi*tau), sin(pi*tau)]`) capable of representing both periodic and non-periodic smooth electrode impedance drift over `[0, 15]`.
2. Scale the diagonal regularization and sum-constraint weight proportionally to `trace(system) / (K * m)` so the nullspace reciprocal-gain solver remains accurate across arbitrary interference power and gain dispersion scales.
3. Re-verify against both Role A's own tests and Role B's independent verifier via:
   ```bash
   source /data/shared/envs/harbor-bench/bin/activate
   env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
     harbor run -e docker -p /data/shared/benchmarks/bme-bench/tasks/bme-287-neurips-deft-disentanglement-enhan \
     -a oracle --jobs-dir /data/shared/benchmarks/bme-bench/synth/b-verify-jobs --job-name bme-287-neurips-deft-disentanglement-enhan-oracle
   ```
   (Expected result after fix: `reward = 1.0`, `24/24` passed, `~18–44%` headroom across all 10 ceilings.)
