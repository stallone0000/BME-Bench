# Role B Blind Independent Verification Report — `bme-154-miccai-physiology-and-anatomy-awar`

**Verdict**: `ready_for_c` (Role A Repair Pass 1 verified)
**Harbor 0.28.0 Native Double Baseline**:
- `oracle`: **`reward = 1.0`** (`23/23` checks passed, `21/21` hidden cases passed across all 7 families, `0` exceptions, `111.95 s` verify / `2m 7s` total job)
- `nop`: **`reward = 0.0`** (`7/23` checks passed, `0/21` hidden cases passed, `0` exceptions, `23.25 s` verify / `39s` total job)
**Wrong Controls Failed**: `4 / 4` (`nop`, `c2_bypass`, `c3_naive`, `c4_strong` all scored `0.0`)
**Timeout Safety Margin**: `verifier.timeout_sec = 900.0 s` = **`8.04×`** oracle verify time (`111.95 s`, well above `>= 4.0×` requirement)

---

## 1. Pre-Check Summary (Strict Blind Audit)
- **Day-1 Anonymity & Zero Provenance Leaks**: Audited `instruction.md`, `task.toml`, `environment/**`, and `tests/**` via recursive case-insensitive `grep` and verified all 38 public file SHA-256 checksums against `PUBLIC-HANDOFF.md` (`38/38` exact match, `0` mismatches, `0` leaks).
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64` and preserves the default root user; `environment/docker-compose.yaml` reserves 1 NVIDIA GPU cleanly. `task.toml` omits `[verifier.environment]` and sets `verifier.timeout_sec = 900.0`.
- **Real-BME-Systems Authenticity**: Confirmed authentic 3D biventricular tetrahedral cardiac digital twin (`EikonalGeometry_withScar`, `EikonalDjikstraTet_withScar`, `MitchellSchaefferAPDdictionary`, `ElectrophysiologyAPDmap`, `PseudoEcgTetFromVM`, `SimulateECG`, and GPU-accelerated coupled differentiable 3D inverse MI inference). Post-verification audit of `solution/solve.sh` confirmed zero test-case hardcoding, zero bypasses, and genuine execution through `/workspace/cardiac_dt` and `/workspace/cli.py`.

---

## 2. Independent Hidden Verifier Architecture (`tests/`)
Frozen blind verifier built strictly from `CONTRACT.md` (with `infer-batch` subprocess timeout aligned to `600 s` inside the `900 s` Harbor verifier timeout):
- `tests/ref_physics.py`: Completely independent Part A forward engine + diffeomorphic patient mesh generator (strictly positive tetrahedral signed volumes `min(svol) > 1e-4`, rotated/re-orthonormalized orthotropic fiber frames, canonical per-mesh `mv_gain_scale`) + confounder injection strictly interior to `CONTRACT.md` Section 4.2.
- `tests/run_verifier.py` + `tests/test.sh`:
  - **Family 1 (`part_a_forward_physics`, 5 hidden cases + in-process `SimulateECG` check)**: Healthy rotated/scaled EP shift, transmural chronic MI hitting 450 ms upper APD clip, subendocardial acute MI hitting 100 ms lower APD clip, bifocal MI with large precordial shift (`elec_dz_cm = -1.90 cm`) + limb-lead invariance / precordial sensitivity check, apical acute extreme EP, and 15-call steady-state latency (`< 80.0 ms`).
  - **Families 2–7 (`part_b_inverse_cohort`, 16 hidden cases = 3 Healthy + 13 MI)** across 6 distinct clinical/physical regimes:
    1. `healthy_controls` (`b01..b03`): Hypertrophic EP shift, dilated large timing/electrode shift, and single-lead V2 burst/saturation corruption.
    2. `transmural_chronic_mi` (`b04..b06`): Anterior (`A4`), inferior (`B2`), lateral (`B1`) transmural chronic scars (`apd_bz_ratio in [1.28, 1.36]`).
    3. `subendocardial_mi` (`b07..b09`): Septal (`A1`), inferolateral (`B3`), apical (`A2`) subendocardial scars (`tm > 0.45`, chronic + acute).
    4. `acute_ischemic_mi` (`b10..b12`): Anterior (`A3`), lateral (`B1`), inferior (`B2`) acute scars (`apd_bz_ratio in [0.58, 0.66]`).
    5. `bifocal_multifoci_mi` (`b13..b14`): Disconnected two-foci scars — anterior+inferior chronic and septal+lateral acute.
    6. `severe_confounder_and_lead_corruption` (`b15..b16`): Simultaneous large `dt_shift_ms = ±11 ms`, `elec_dz_cm = ±1.85 cm`, `SNR = 16 dB`, `0.09 mV` wander, `±5.5%` jitter, AND single-lead burst/saturation directly over the infarct wall (V3 on anterior MI; Lead II on inferolateral MI).
  - **Family 8 (`global_locks_and_systems`)**: Schema validation, 2-case fresh determinism re-run (`b03`, `b15`), independent Role B forward re-simulation self-consistency (`<= 1e-4`), and live RSS/VRAM memory monitoring (`<= 3.0 GiB` total / `<= 2.0 GiB` VRAM).

---

## 3. Discrimination Matrix: Oracle vs. 4 Independent Wrong Controls vs. `CONTRACT.md`

Wrong controls stored privately in `authoring/bme-154-miccai-physiology-and-anatomy-awar/b-controls/`:
1. **Control 1 (`nop`)**: Untouched starter workspace (verified via native Harbor `nop`).
2. **Control 2 (`c2_bypass`)**: Standalone bypass leaving `cardiac_dt/simulation/` unrepaired and outputting raw zero-aligned observed ECG with heuristic anterior scar.
3. **Control 3 (`c3_naive`)**: Repaired Part A forward engine + decoupled static-EP (`NOMINAL_EP_PARAMS`) 7-territory AHA dictionary lookup.
4. **Control 4 (`c4_strong`)**: Full repaired Part A (`17.6 ms` steady) + robust burst/saturation lead rejection + baseline detrending + timing alignment + coupled Powell EP optimization + 17-AHA transmural/subendocardial chronic/acute parametric single-focus refinement.

| Metric | `nop` | `c2_bypass` | `c3_naive` | `c4_strong` | `oracle` (Harbor) | `CONTRACT.md` 5.1 | Oracle Headroom |
|---|---:|---:|---:|---:|---:|---|---|
| **Reward** | **0.0** | **0.0** | **0.0** | **0.0** | **1.0** | `1.0` | **PASS (23/23)** |
| Checks Passed | 7/23 | 7/23 | 12/23 | 13/23 | **23/23** | 23/23 | **100%** |
| Part A `max_lat_mae` (ms) | 10.87 | 10.87 | 1.49e-15 | 1.49e-15 | **5.88e-15** | `< 1e-3` | PASS |
| Part A `max_apd_mae` (ms) | 21.05 | 21.05 | 0.00 | 0.00 | **0.00** | `< 1e-3` | PASS |
| Part A `max_ecg_diff` (mV) | 2.26 | 2.26 | 6.08e-8 | 6.08e-8 | **6.08e-8** | `< 1e-4` | PASS |
| Part A `steady_ms` (ms) | 309.7 | 289.1 | 16.7 | 17.6 | **9.50** | `< 80.0` | **+88.1%** |
| `mean_dice_scar_mi` | 0.000 | 0.043 | 0.507 | 0.559 | **0.8810** | `>= 0.750` | **+17.5%** |
| `mean_dice_bz_mi` | 0.000 | 0.000 | 0.284 | 0.414 | **0.7982** | `>= 0.630` | **+26.7%** |
| `mean_tm_mae_mi` | 0.7200 | 0.6815 | 0.1060 | 0.1553 | **0.0247** | `<= 0.032` | **+23.0%** |
| `mean_ep_comp_err` | 1.083 | 1.083 | 1.083 | 0.522 | **0.1355** | `<= 0.192` | **+29.4%** |
| `mean_fwd_nrmse` | 0.761 | 0.757 | 0.572 | 0.325 | **0.0874** | `<= 0.112` | **+22.0%** |
| `min_dice_scar_mi` | 0.000 | 0.000 | 0.012 | 0.000 | **0.7566** | `>= 0.500` | **+51.3%** |
| `max_tm_mae_mi` | 0.8647 | 0.8647 | 0.3141 | 0.7152 | **0.0780** | `<= 0.105` | **+25.7%** |
| `max_ep_comp_err` | 1.812 | 1.812 | 1.812 | 1.305 | **0.2549** | `<= 0.580` | **+56.1%** |
| `max_fwd_nrmse` | 2.001 | 1.939 | 1.278 | 0.655 | **0.1478** | `<= 0.340` | **+56.5%** |
| `phenotype_acc_mi` | 0.538 | 0.538 | 0.538 | 0.923 | **1.000** | `>= 0.920` | **13/13 (100%)** |
| `total_rv_fp` | 0 | 0 | 0 | 0 | **0** | `== 0` | PASS |
| `max_bz_viol` | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** | `== 0.0` | PASS |
| `max_healthy_burden` | 0.0000 | 0.0000 | 0.1678 | 0.0747 | **0.0000** | `<= 0.010` | PASS |
| `max_self_cons` | 1.00 | 1.53 | 2.07e-8 | 3.61e-8 | **2.47e-8** | `<= 1e-4` | PASS |
| Batch Runtime / Peak Mem | 6.3s / 0.09G | 0.4s / 0.08G | 7.2s / 0.12G | 209.7s / 0.18G | **79.1s / 2.03 GiB** | `<= 3.0 GiB` | **Verify 111.95s (`8.04×` timeout)** |

Every single continuous SLA clears the `>= 15%` fair oracle headroom requirement (`+17.5%` to `+29.4%` across all 5 pooled axes; `+25.7%` to `+56.5%` across all 4 worst-case ceilings; `+88.1%` on Part A latency), while the strong competent baseline (`c4_strong`) fails decisively on 10/23 checks (all 5 pooled axes, 4 worst-case ceilings, and healthy false-alarm burden).

---

## 4. Per-Case Repaired Oracle Verification Results (All 21 Hidden Cases Passed)

| Case ID | Family | Pass | `dice_scar` | `dice_bz` | `tm_mae` | `ep_err` | `fwd_nrmse` | `cv` (pred/gt) | `apd_max` (pred/gt) | `bzr` (pred/gt) | `elec_dz` (pred/gt) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `pa_01..pa_05` (5 cases) | `part_a_forward_physics` | **5/5** | — | — | — | — | — | max `lat_mae=5.88e-15 ms`, `apd_mae=0.00 ms`, `ecg_diff=6.08e-8 mV` | — | — | — |
| `b01_healthy_hypertrophic_ep` | `healthy_controls` | True | 1.000 | 1.000 | N/A | 0.114 | 0.054 | 0.85/0.83 | 366/368 | 1.30/1.30 | +1.36 / +1.20 |
| `b02_healthy_dilated_timing_elec` | `healthy_controls` | True | 1.000 | 1.000 | N/A | 0.081 | 0.042 | 1.17/1.17 | 308/304 | 1.30/1.30 | -2.00 / -1.70 |
| `b03_healthy_v2_burst` | `healthy_controls` | True | 1.000 | 1.000 | N/A | 0.055 | 0.022 | 0.91/0.91 | 350/352 | 1.30/1.30 | +0.85 / +0.80 |
| `b04_anterior_transmural_chronic` | `transmural_chronic_mi` | True | 0.902 | 0.830 | 0.0128 | 0.131 | 0.099 | 0.87/0.88 | 341/348 | 1.31/1.32 | +1.13 / +0.90 |
| `b05_inferior_transmural_chronic` | `transmural_chronic_mi` | True | 0.805 | 0.639 | 0.0479 | 0.097 | 0.134 | 1.11/1.12 | 311/312 | 1.24/1.28 | -1.73 / -1.10 |
| `b06_lateral_transmural_chronic` | `transmural_chronic_mi` | True | 0.927 | 0.733 | 0.0117 | 0.092 | 0.078 | 0.83/0.82 | 365/362 | 1.34/1.36 | +1.79 / +1.40 |
| `b07_septal_subendo_chronic` | `subendocardial_mi` | True | 0.916 | 0.879 | 0.0191 | 0.211 | 0.148 | 0.96/0.94 | 336/338 | 1.35/1.26 | -1.29 / -0.80 |
| `b08_inferolateral_subendo_chronic` | `subendocardial_mi` | True | 0.757 | 0.736 | 0.0780 | 0.165 | 0.062 | 1.06/1.09 | 320/318 | 1.37/1.34 | +1.43 / +1.30 |
| `b09_apical_subendo_acute` | `subendocardial_mi` | True | 0.901 | 0.884 | 0.0105 | 0.148 | 0.104 | 0.90/0.86 | 355/355 | 0.66/0.64 | -0.85 / -1.20 |
| `b10_anterior_transmural_acute` | `acute_ischemic_mi` | True | 0.808 | 0.754 | 0.0292 | 0.255 | 0.120 | 1.19/1.15 | 317/308 | 0.59/0.60 | -0.58 / -1.50 |
| `b11_lateral_transmural_acute` | `acute_ischemic_mi` | True | 0.910 | 0.809 | 0.0371 | 0.137 | 0.099 | 0.83/0.85 | 370/366 | 0.68/0.66 | +1.49 / +1.60 |
| `b12_inferior_transmural_acute` | `acute_ischemic_mi` | True | 0.907 | 0.837 | 0.0111 | 0.111 | 0.063 | 1.06/1.05 | 343/342 | 0.54/0.58 | -0.66 / -0.90 |
| `b13_bifocal_ant_inf_chronic` | `bifocal_multifoci_mi` | True | 0.903 | 0.847 | 0.0282 | 0.084 | 0.097 | 0.90/0.92 | 336/335 | 1.30/1.30 | +0.47 / +0.70 |
| `b14_bifocal_sep_lat_acute` | `bifocal_multifoci_mi` | True | 0.842 | 0.719 | 0.0171 | 0.214 | 0.105 | 1.10/1.10 | 328/322 | 0.72/0.62 | -1.26 / -1.00 |
| `b15_anterior_v3_burst_chronic` | `severe_confounder_and_lead_corruption` | True | 0.962 | 0.923 | 0.0031 | 0.102 | 0.052 | 0.83/0.84 | 359/358 | 1.38/1.33 | -1.85 / -1.85 |
| `b16_inferolateral_ii_burst_acute` | `severe_confounder_and_lead_corruption` | True | 0.914 | 0.788 | 0.0145 | 0.172 | 0.118 | 1.19/1.18 | 308/302 | 0.57/0.63 | +1.79 / +1.85 |

## 5. Determinism & Docker Hygiene Confirmation
- **Bit-Exact Determinism**: Fresh re-runs on `b03_healthy_v2_burst` and `b15_anterior_v3_burst_chronic` yielded `label_mismatch = 0`, `ecg_max_diff = 0.0`, `ep_max_diff = 0.0`.
- **Docker Hygiene**: Temporary verification image `bmebench-b-bme-154-miccai-physiology-and-anatomy-awar:verify` was removed via `docker rmi -f` after completing all wrong-control runs (`--rm` passed to every `docker run`).
