# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-154-miccai-physiology-and-anatomy-awar`

- **Task ID**: `bme-154-miccai-physiology-and-anatomy-awar`
- **Subdomain / Stack**: `T06_CPS` / `physics-robotics` (`bmebench-base-physics-robotics:arm64`, 1× NVIDIA GPU)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Defects**: `0`

---

## 1. Strict 2025–2026 Paper + Official Repository Verification (Iron Law)

| Check | Status | Verified Evidence |
|---|---|---|
| Publication Year `in (2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2026`, MICCAI 2026 (`arXiv:2605.22044`). |
| Full-text `paper.pdf` & `paper.txt` (`>= 14,000` chars) | **PASS** | `paper.pdf` is a valid PDF 1.7 document (11 pages, matching title & 9 authors). `paper.txt` exists with **30,834 bytes** (903 lines). |
| `PROVENANCE.md` Section/Eq ↔ Repo ↔ Task Mapping | **PASS** | Explicitly maps Sec. 2.1 Eq. (1), Sec. 2.2 Eqs. (2)–(3), Sec. 3.1–3.2, and Sec. 2.3 Eqs. (4)–(6) / Table 1 to `S1_infarct_generation/generate_scar_new_noise.py`, `S1_simulation/{propagation_models,geometry_functions,cellular_models,electrophysiology_functions,ecg_functions,simulator_functions,discrepancy_functions,utils}.py`, and `S2_inference/{models/fusion_model.py,utils/loss.py}` and corresponding vendored `cardiac_dt/` modules. |
| `upstream-repo/` Exact `head_sha` & Substantive Integration | **PASS** | `git rev-parse HEAD` = `6b13bf4a93447f736b9e878252469869aa7707f9` (exact match to `seed_spec.json` & `PROVENANCE.md`; 32 `.py` files). Starter `cardiac_dt/simulation/` directly vendors upstream classes (`EikonalDjikstraTet_withScar`, `ElectrophysiologyAPDmap`, `PseudoEcgTetFromVM`, `MitchellSchaefferAPDdictionary`, `EikonalGeometry_withScar`) and preserves real upstream modeling defects and bottlenecks on the critical execution path. Role B proved `standalone-bypass` (`c2_bypass`) scores **`0.0`** (fails 16/23 checks across all 7 families). |

---

## 2. Day-1 Anonymity & Zero Provenance / Local Leak Audit

| Scope | Status | Scan Result |
|---|---|---|
| Agent-visible provenance (`instruction.md`, `task.toml`, `environment/**`) | **PASS** | Zero leaks of paper title, authors, venue (`MICCAI`), arXiv ID (`2605.22044`), DOI, GitHub/GitLab URLs, institutional/hospital names (`NUS`, `NUH`, `DHlab`, `Fudan`, `IMMC`, `Alya`), or upstream CJK comments (`0` URL hits, `0` CJK hits). No task-root `README.md`. |
| Entire task directory (`tasks/bme-154-miccai-physiology-and-anatomy-awar/`) | **PASS** | Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`). |
| `task.toml` hygiene | **PASS** | `author_name = "BME-Bench"`, no `[verifier.environment]`, `verifier.timeout_sec = 900.0`, `agent.timeout_sec = 3600.0`, `gpus = 1`. |

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**: Executes genuine 3D biventricular tetrahedral cardiac digital twin forward electrophysiology (orthotropic Eikonal-Dijkstra propagation over fiber/sheet/normal frames and fast endocardial layers, Reaction-Eikonal Mitchell-Schaeffer ionic ODE dictionary with continuous bilinear interpolation and chronic/acute border-zone APD remodeling, and volumetric tetrahedral dipole pseudo-ECG lead-field projection with precordial vertical displacement) tightly coupled to a 3D anatomy- and physiology-aware inverse myocardial infarction inference engine. Neither a JSONL stdin/stdout toy nor a black-box `model.fit()` wrapper.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, preserves default root user, sets single-threaded BLAS/OMP env vars, and performs zero network calls.
  - `environment/docker-compose.yaml` matches the authorized single-container NVIDIA GPU reservation template.
  - `solution/solve.sh` genuinely repairs Part A modules and implements a bit-deterministic pure-GPU zero-atomicAdd implicit-adjoint differentiable inverse solver in `cardiac_dt/inference/inverse_engine.py`. Verified zero `/tests/` references and zero hidden case hardcoding.
  - Peak combined memory = `2.033 GiB <= 3.0 GiB` (VRAM delta `<= 2.0 GiB`), bit-exact deterministic (`label_mismatch = 0`, `ecg_max_diff = 0.0`, `ep_max_diff = 0.0` across fresh re-runs on `b03` and `b15`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Non-Triviality & No Algorithmic Recipe Leak**: `CONTRACT.md` specifies exact forward physical equations (Part A), data schemas, clinical/confounder operating envelope, and evaluation metrics without leaking any closed-form or algorithmic inverse-solver recipe. The inverse problem is non-convex, multi-modal (single-territory transmural/subendocardial, bifocal, chronic vs. acute, healthy controls under simultaneous timing/electrode/wander/noise/single-lead burst confounders), and cannot be self-fuzzed or solved via KKT certificates.
- **Baseline Discrimination (Role B Controls Verified)**:
  - `nop`: `reward = 0.0` (`7/23` checks passed, `0/21` hidden cases passed).
  - `c2_bypass` (standalone bypass ignoring Part A): `reward = 0.0` (`7/23` checks, fails all 7 families).
  - `c3_naive` (repaired Part A + static-EP 7-territory lookup): `reward = 0.0` (`12/23` checks, fails all 6 Part B regimes).
  - `c4_strong` (repaired Part A + burst/saturation lead rejection + linear baseline detrending + timing alignment + coupled Powell EP optimization + 17-AHA transmural/subendo chronic/acute parametric single-focus refinement): `reward = 0.0` (`13/23` checks, fails **10/23** checks across **all 6** Part B regimes: `mean_dice_scar_mi = 0.559 < 0.750`, `mean_dice_bz_mi = 0.414 < 0.630`, `mean_tm_mae_mi = 0.1553 > 0.032`, `mean_ep_comp_err = 0.522 > 0.192`, `mean_fwd_nrmse = 0.325 > 0.112`, all 4 worst-case ceilings, and `max_healthy_burden = 0.0747 > 0.010`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Audited directly from `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Task Modification Integrity**: Latest mtime in `tasks/bme-154-miccai-physiology-and-anatomy-awar/` (`2026-12-30 10:07:15 CST`) strictly precedes both Harbor runs (`10:07:22` oracle, `10:09:38` nop).
- **Oracle Trial (`bme-154-miccai-physiology-and-an__ZzbZHWs`)**:
  - `verifier/reward.txt` = **`1.0`**, `result.json` `exception_info` = `null`, `reward_valid` = `true`.
  - `verifier/results.json`: **`23/23` checks passed**, **`21/21` hidden cases passed** across all 7 families (`part_a_forward_physics: 5/5`, `healthy_controls: 3/3`, `transmural_chronic_mi: 3/3`, `subendocardial_mi: 3/3`, `acute_ischemic_mi: 3/3`, `bifocal_multifoci_mi: 2/2`, `severe_confounder_and_lead_corruption: 2/2`).
  - Verify runtime: `111.95 s` (`8.04×` safety margin within `900 s` timeout); batch runtime `79.11 s`; peak memory `2.033 GiB`.
- **NOP Trial (`bme-154-miccai-physiology-and-an__fCxV7EK`)**:
  - `verifier/reward.txt` = **`0.0`**, `result.json` `exception_info` = `null`, `reward_valid` = `true`.
  - `verifier/results.json`: `7/23` checks passed, `0/21` hidden cases passed, `total_verify_sec = 23.25 s`.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`)

1. **Part A Precordial Vertical Shift & Forward Exactness (`tests/ref_physics.py` & `tests/run_verifier.py` vs `CONTRACT.md` §3.1–3.4)**:
   - `CONTRACT.md` §3.3 specifies adding `elec_dz_cm` exclusively to precordial `elec[4:10, 2]` while leaving limb electrodes `0..3` untouched. `run_verifier.py` checks `limb_dz_invariance < 1e-9` and `precordial_dz_diff > 1e-3`; oracle achieves `0.0` and `0.314 mV`.
   - `EikonalGeometry_withScar` endocardial thresholds (`0.40`, `0.88`), endpoint-averaged orthotropic edge costs & scar/BZ velocity scaling, actual-APD BZ remodeling clipped to `[100, 450]`, exact 2D bilinear `Vm` interpolation, and factored volumetric dipole projection match `ref_physics.py` line-for-line (`max_lat_mae = 5.88e-15 ms`, `max_apd_mae = 0.0 ms`, `max_ecg_diff = 6.08e-8 mV`, `steady_ms = 9.50 ms` vs `< 80.0 ms` -> **+88.1% headroom**).
2. **Part B Hidden Cohort Operating Envelope (`tests/ref_physics.py` `b01..b16` vs `CONTRACT.md` §4.2)**:
   - Every hidden anatomical deformation, EP parameter, and confounder is strictly interior to `CONTRACT.md` §4.2: anisotropic scale `[0.96, 1.13] ⊂ [0.95, 1.15]`, rotation `[-8°, +9°] ⊂ ±10°`, wall thickness `[0.83, 1.22] ⊂ [0.80, 1.25]`, `cv_scale [0.82, 1.18] ⊂ [0.78, 1.22]`, `apd_max [302, 368] ⊂ [295, 380]`, `apd_min [175, 214] ⊂ [170, 220]`, `g_tm [-0.10, 0.55] ⊂ [-0.15, 0.60]`, `apd_bz_ratio` chronic `[1.26, 1.36] ⊂ [1.20, 1.40]` & acute `[0.58, 0.66] ⊂ [0.55, 0.72]`, `dt_shift_ms [-11, +11] ⊂ [-12, +12]`, `elec_dz_cm [-1.85, +1.85] ⊂ [-2.0, +2.0]`, `jitter <= 5.5% <= 6%`, `wander <= 0.09 <= 0.10 mV`, `SNR >= 16 >= 15 dB`.
3. **Dual-Lock Metric Formulas, Thresholds & Oracle Headroom (`tests/run_verifier.py` vs `CONTRACT.md` §5.1)**:
   - All 16 Dual-Lock thresholds in `THRESHOLDS` match `CONTRACT.md` §5.1 verbatim.
   - Verified oracle headroom on every continuous SLA exceeds the `>= 15%` fairness requirement:
     - `mean_dice_scar_mi`: `0.8810` vs `>= 0.750` (**+17.5%**)
     - `mean_dice_bz_mi`: `0.7982` vs `>= 0.630` (**+26.7%**)
     - `mean_tm_mae_mi`: `0.02465` vs `<= 0.032` (**+23.0%**)
     - `mean_ep_comp_err`: `0.1355` vs `<= 0.192` (**+29.4%**)
     - `mean_fwd_nrmse`: `0.08737` vs `<= 0.112` (**+22.0%**)
     - Worst-case ceilings: `+25.7%` to `+56.5%` headroom; `phenotype_acc_mi = 1.000` (13/13); `total_rv_fp = 0`; `max_bz_viol = 0.0`; `max_healthy_burden = 0.0`; `max_self_cons = 2.47e-8 <= 1e-4`.
