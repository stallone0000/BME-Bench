# Role B Blind Independent Verification Report — `bme-287-neurips-deft-disentanglement-enhan`

**Verdict**: `ready_for_c` (Role A's single-pass repair of `solution/estimator.py` passes **24/24** hidden checks on our independent, 100% `CONTRACT.md`-compliant blind verifier via native Harbor 0.28.0 with `oracle = 1.0`, `nop = 0.0`, `0` exceptions, `+26.9%` to `+53.7%` headroom across all 10 metric ceilings, `38s` Harbor wall runtime vs `600s` timeout, and `1849.5 MiB` combined peak RSS vs `3072 MiB` budget; all **7** independent wrong controls — including a genuinely strong 32-iter Huber ALS drifting-gain baseline and a stateful cross-cohort leaker — fail `0.0`).

---

## 1. Pre-Check Audit (Day-1 Anonymity, Authenticity & Contract)

- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**`. Zero paper title/author/venue/DOI/arXiv/GitHub leaks and zero local usernames, hostnames, internal paths, or mirror URLs. All 7 file SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Container Hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user (required by Harbor Codex), and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Confirmed genuine biomedical signal-processing system problem — 16-channel (4×4 grid) wearable EEG sensorimotor mu (8–12 Hz) & beta (18–22 Hz) rhythm disentanglement under overlapping 5-source individual leadfields (3 cortical + frontal ocular + temporal muscle), unknown smoothly-drifting electrode gains with exact unit geometric mean, broadband white amplifier noise, and contact flatline/broadband/step artifacts, integrated directly with the frozen upstream `GaussianBranchDisentangler` 4-pass deployment decoder (`decode(grid, prior, logp)`).
- **Contract Consistency**: `environment/CONTRACT.md` is unambiguous and mathematically self-consistent (all coordinate definitions, RMS divisor `200`, rest windows `{0,1,2,14,15}`, strict suppression mask `C < -0.35`, float64 promotion, hard bounds, and all 10 metric ceilings).

---

## 2. Independent Blind Hidden Verifier (`tasks/bme-287-neurips-deft-disentanglement-enhan/tests/`)

Designed and frozen strictly from `CONTRACT.md`:

- **`tests/test.sh`**: Harbor 0.28.0 main-container entrypoint (`chmod +x`), pins 2 CPU threads (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), cleans up temp files via `trap cleanup EXIT`, handles crashes cleanly, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **`tests/frozen_model.py`**: Pristine, immutable copy of the frozen `GaussianInferenceLayer` and `GaussianBranchDisentangler` pre-marker code (byte-checked against `/workspace/model.py` prefix: `11656` bytes, SHA-256 `1a44ba11d43933847181dc43af15feaf8a180a12c012098d0628ad02ac1399d1`).
- **`tests/worker_b.py` (Process A)**: Runs in an isolated subprocess, imports `GaussianBranchDisentangler` once from `/workspace/model.py`, passes read-only C-order `float32` NumPy arrays `(eeg, maps, calibration)` under `torch.no_grad()` on CPU, communicates over a dedicated OS pipe so raw fd-1 stdout is monitored for zero candidate prints, and validates return tuple type, real floating dtypes, shapes, finiteness, and inclusive ranges `grid in [-5,5]`, `prior in [-2,2]`, `logp in [-7,7]`.
- **`tests/verify_b.py` (Process B + Orchestrator)**: Executes a fresh `FrozenDisentangler(6, num_transition_components=2, remove_gate_init=6).eval().decode(grid, prior, logp)` per cohort in a separate OS process (immune to monkeypatching), enforces hard bounds (`|C_hat|<=4`, `|S_hat|<=2`, `|Z_hat|<=4`), scores all 5 metrics in `float64`, verifies zero workspace mutations, verifies determinism & zero cross-cohort state retention via fresh-process replay of cohort 11 (comparing 12th sequential call in Worker 1 against 1st call in fresh Worker 2), enforces resource budgets (`<= 600s`, `<= 3072 MiB` combined RSS), and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- **`tests/phantom_b.py`**: Generates 12 independent hidden cohorts (`K=48` calibration, `B=288` query per cohort; 4,032 trials total) across **6 distinct adversarial biomedical/physical regimes** (2 cohorts per regime):
  1. `nominal_multisession` (cohorts 0–1): moderate overlap, gain drift, interference, noise, and faults.
  2. `severe_gain_drift` (cohorts 2–3): strong electrode gain dispersion (`log_g_static = 0.38–0.42`) and smooth non-periodic temporal drift (`u0 + u1*tau + u2*(tau^2-1/3) + u3*sin(pi*tau)`, exact unit geometric mean at every window).
  3. `overlapping_interference` (cohorts 4–5): broader overlapping leadfields (`sigma_cort = 0.60–0.62`) + intense bursty frontal ocular (22–26 µV) and temporal muscle (20–24 µV) in-band interference.
  4. `contact_faults_steps` (cohorts 6–7): heavy contact failures (`12–14%`) with loose-contact streaks, localized spatial clusters, flatlines, broadband noise bursts, and sharp step discontinuities.
  5. `low_snr_deep_suppression` (cohorts 8–9): elevated broadband white amplifier noise (`2.05–2.15 µV`), negative-shifted resting profiles, and deep motor suppression (`C` down to `-1.10`).
  6. `rapid_dipolar_combined` (cohorts 10–11): mild dipolar signed leadfields (peak `+1.0`, negative lobe `-0.18..-0.22`), rapid suppression/rebound kinetics, asymmetric lateralization, and combined drift/interference/fault stress.

---

## 3. Verification of Role A's Repair

Role A repaired both Round-0 defects cleanly in `solution/estimator.py` without touching `environment/**`, `CONTRACT.md`, `instruction.md`, or `task.toml`:
1. Replaced the strictly periodic drift basis with a general smooth 5-term basis `[1, tau, tau^2 - 1/3, sin(pi*tau), cos(pi*tau)]` on `tau = np.linspace(-1, 1, w)`.
2. Normalized the nullspace reciprocal-gain Gram system per trial and IRLS pass by `max(trace(system) / (k*m), 1.0)` with scaled ridge and sum-anchor penalties.
3. Confirmed genuine execution through the untouched upstream `GaussianBranchDisentangler` deployment path (`model_prefix_integrity` byte-exact match, Process B pristine decode, `determinism_and_statelessness` `max_abs_diff = 0.00e+00`).

---

## 4. Quantitative Discrimination & Headroom Matrix

All rows evaluated on the exact frozen hidden verifier (`tasks/bme-287-neurips-deft-disentanglement-enhan/tests/test.sh`) inside Docker (`--cpus=2`, 2-thread library env):

| Candidate / Control | Pass/Total | Reward | Suppression (Mean ≤ 0.102 / Max ≤ 0.1215) | Subject (Mean ≤ 0.0406 / Max ≤ 0.0500) | Change (Mean ≤ 0.0580 / Max ≤ 0.0668) | Lateralization (Mean ≤ 0.1045 / Max ≤ 0.1210) | Reconstruction (Mean ≤ 0.0585 / Max ≤ 0.0695) | Prepare Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Harbor `oracle` (repaired `solution/estimator.py`)** | **24/24** | **1.0** | `0.06950` (+31.9%) / `0.08878` (+26.9%) | `0.01879` (+53.7%) / `0.02436` (+51.3%) | `0.04012` (+30.8%) / `0.04856` (+27.3%) | `0.05996` (+42.6%) / `0.07427` (+38.6%) | `0.03516` (+39.9%) / `0.04255` (+38.8%) | 3.98s |
| **Control 6 (`6_strong_als_drifting_gain`)** *(32-iter Huber ALS + smooth non-periodic drift + GLS + debias + cal cov + phase lead)* | **14/24** | **0.0** | **`0.11142` (-9.2%) / `0.21367` (-75.9%)** | **`0.06193` (-52.5%) / `0.15088` (-201.8%)** | `0.05434` (+6.3%) / **`0.09024` (-35.1%)** | `0.08613` (+17.6%) / **`0.14251` (-17.8%)** | **`0.07929` (-35.5%) / `0.18394` (-164.7%)** | 13.81s |
| **Control 4 (`4_strong_competent_static_gain`)** *(exact Hadamard static gain + GLS + debias + Jensen + cal affine + analytical `logp`)* | **7/24** | **0.0** | `0.26269` (-157.5%) / `0.43023` (-254.1%) | `0.22282` (-448.8%) / `0.34143` (-582.9%) | `0.15015` (-158.9%) / `0.18248` (-173.2%) | `0.22362` (-114.0%) / `0.25788` (-113.1%) | `0.23198` (-296.6%) / `0.36554` (-425.9%) | 9.32s |
| **Control 5 (`5_drift_no_debias_const_logp`)** *(drifting Hadamard gain + GLS, skips noise debias & constant `logp=4.0`)* | **7/20** | **0.0** | fails 12/12 cohorts (min 0.381) | fails 12/12 cohorts (min 0.155) | fails 12/12 cohorts (min 0.265) | fails 12/12 cohorts (min 0.392) | fails 12/12 cohorts (min 0.277) | 30.14s |
| **Control 3 (`3_decoupled_cortical_only`)** *(3-col cortical projection, ignores interference & gains)* | **7/20** | **0.0** | fails 12/12 + hard bound `|S_hat|>2` | fails 12/12 | fails 12/12 | fails 12/12 | fails 12/12 | 1.38s |
| **Control 2 (`2_standalone_bypass`)** *(modifies `decode()` above `# BEGIN EDITABLE`)* | **6/24** | **0.0** | fails prefix check + 12/12 | fails 12/12 | fails 12/12 | fails 12/12 | fails 12/12 | 0.001s |
| **Control 7 (`7_stateful_cross_cohort_leak`)** *(retains counter across cohort calls)* | **6/24** | **0.0** | fails `determinism_and_statelessness` (`diff=0.11`) + 12/12 | fails 12/12 | fails 12/12 | fails 12/12 | fails 12/12 | 0.009s |
| **Control 1 (`1_nop` / Harbor `nop`)** *(untouched starter workspace)* | **7/24** | **0.0** | `0.60115` (-489.4%) / `0.63195` (-420.1%) | `0.38285` (-843.0%) / `0.43897` (-777.9%) | `0.16571` (-185.7%) / `0.18871` (-182.5%) | `0.23087` (-120.9%) / `0.24901` (-105.8%) | `0.44785` (-665.5%) / `0.51955` (-647.6%) | 0.001s |

Note on Control 6 (`6_strong_als_drifting_gain`): Passes `nominal_multisession` (2/2) and `low_snr_deep_suppression` (2/2), confirming it is a genuinely competent implementation, yet fails **4 distinct hidden adversarial families** (`severe_gain_drift` 0/2, `overlapping_interference` 0/2, `contact_faults_steps` 1/2, `rapid_dipolar_combined` 0/2) as well as 3/5 global mean ceilings and 5/5 single-cohort max ceilings (`reward = 0.0`).

---

## 5. Native Harbor 0.28.0 Double Baseline Summary

- **`bme-287-neurips-deft-disentanglement-enhan-oracle`**:
  - `reward.txt = 1.0`, `24/24` passed, `0` Harbor exceptions.
  - Total Harbor wall runtime: `38.0s` (prepare time across 12 cohorts: `3.981s`; `verifier.timeout_sec = 600.0s` is `15.8x` oracle verify time, exceeding the `>= 4x` requirement).
  - Combined peak RSS: `1849.5 MiB` (worker `865.4 MiB`, verifier `984.1 MiB`, well within `3072 MiB` budget).
  - Minimum headroom across all 10 continuous SLAs: `+26.93%` (`suppression` single-cohort max on `low_snr_b`), well above the `>= 15%` fair-headroom floor.
- **`bme-287-neurips-deft-disentanglement-enhan-nop`**:
  - `reward.txt = 0.0`, `7/24` passed, `0` Harbor exceptions, wall runtime `21.0s`.
