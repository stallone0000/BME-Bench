# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-263-cmame-a-software-benchmark-for-car`

- **Task ID**: `bme-263-cmame-a-software-benchmark-for-car`
- **Theme / Stack**: `T06_CPS` / `physics-robotics` (CPU, `linux/arm64`)
- **Audit Verdict**: **`ready_for_luna`**
- **Quality Score**: **96 / 100** (0 real defects)

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

| Check | Status | Verified Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2025` (CMAME 435, 2025, 117485; DOI `10.1016/j.cma.2024.117485`). |
| `paper.txt` exists (`>= 14,000` chars) | PASS | `authoring/.../paper.txt` exists on disk (**79,135 bytes**), confirmed full text of *"A software benchmark for cardiac elastodynamics"*. |
| `paper.pdf` exists (valid PDF) | PASS | `authoring/.../paper.pdf` exists on disk (PDF 1.7, 7,658,956 bytes, 24 pages via `pdfinfo`, matching Elsevier CMAME 2025 metadata). |
| `PROVENANCE.md` mapping | PASS | Explicitly maps Paper §§2.1–2.3, 3.2–3.5, 4.1, 6.1 (Eqs 1–8, 12–17, 21; Tables 1–5) to exact upstream repo paths and line ranges (`src/ambit_fe/solid/solid_material.py`, `src/ambit_fe/solid/solid_kinematics_constitutive.py`, `src/ambit_fe/solid/solid_variationalform.py`, `tests/test_solid_mat_uniax_hex_2field.py`), all confirmed present on disk. |
| `upstream-repo/` exact `head_sha` | PASS | `git rev-parse HEAD` == `9342988bf46eda750d15b7801605ed500f85a7f9` (exact match to `seed_spec.json` and `PROVENANCE.md`). |
| Substantive source-code integration | PASS | `environment/solid_material.py` and `environment/solid_kinematics_constitutive.py` directly translate the upstream `materiallaw` (Holzapfel–Ogden `fs` branch with soft compression switch, `visco_green`, `active_fiber`), `activestress_activation` (`ua`, backward-Euler `tau_act`), and `kinematics` (`F`, `Fdot`, `C`, `Cdot`) into NumPy on the critical execution path. `tests/b_physics.py` enforces byte-for-byte prefix preservation, and Role B proved `02_standalone_bypass == 0.0` (`0/15` cases). |

---

## 2. Day-1 Anonymity, Provenance Leak & Hygiene Check (PASS)

| Check | Status | Verified Evidence |
|---|---|---|
| Agent-visible provenance leaks | PASS | Full regex scan across `instruction.md`, `task.toml`, and `environment/*` (no task-root `README.md`) found **zero** leaks of paper title, author names, venue (`CMAME`), DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, or upstream solver name (`ambit`). |
| Local PII / infra / mirror leaks | PASS | Full scan across the entire `tasks/bme-263-cmame-a-software-benchmark-for-car/` directory found **zero** occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`). |
| `task.toml` compliance | PASS | `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T06_CPS"`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, and **no** `[verifier.environment]`. |
| Upstream license preservation | PASS | Upstream MIT license and copyright notices properly retained in `tests/NOTICE` (outside agent workspace). |
| Public handoff hash integrity | PASS | All 7 agent-visible files match `PUBLIC-HANDOFF.md` SHA-256 digests byte-for-byte. |

---

## 3. Real-BME-Systems Authenticity & Container Compliance (PASS)

- **Biomedical Engineering Authenticity**: Genuine computational cardiac solid mechanics and nonlinear inverse system identification problem grounded directly in the CMAME 2025 cardiac elastodynamics benchmark and Ambit solid constitutive kernels. Candidates must implement the exact finite-strain anisotropic myocardial constitutive law (two-ply Holzapfel–Ogden hyperelasticity with smooth fiber/sheet tension switches, Green–Lagrange viscoelasticity, and backward-Euler active fiber tension) and solve a challenging 9-parameter nonlinear inverse identification problem from corrupted biaxial + shear stress measurements (unknown channel offsets, heteroscedastic random-walk drift, unannounced persistent zero slips, gross transient spikes, and scattered/contiguous systolic dropouts), then predict noise-free stress transfer under an unseen deformation trajectory. Neither an offline JSONL puzzle nor a generic black-box ML wrapper.
- **Container & Resource Compliance**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, caps BLAS/OMP/MKL/Torch threads to `2`, runs 100% offline deterministically on CPU, and peaks at **`0.1087 GiB` RSS** (well within `<= 3 GiB`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Audit (PASS)

- **Anti-Shortcut**: Non-convex 9-parameter inverse identification against latent physiological parameters and an unseen transfer loading trajectory; cannot be self-fuzzed or solved via KKT self-certification. `CONTRACT.md` specifies the constitutive physics, units, coordinate frames, bounds, qualitative disturbance families, and exact scoring rules without leaking inverse solver recipes.
- **100% Fairness**: Every tested constraint (byte-for-byte prefix preservation, file size `<= 524,288` bytes, read-only input arrays, native `float64` `np.ndarray` outputs, zero stdout, strict determinism, `90s`/batch and `600s` total limits, `< 3 GiB` RAM, `1e-6 kPa` self-consistency, admissible bounds, exact unrounded per-regime and pooled metrics/thresholds) is explicitly stated in `instruction.md` + `environment/CONTRACT.md`.
- **Oracle Headroom**:
  - Pooled SLAs: `+20.58%` (`shift_ms`), `+22.70%` (`transfer_rmse_kpa`), `+27.24%` (`contractility_kpa`), `+33.68%` (`viscosity_pas`), `+46.30%` (`angle_deg`), `+47.76%` (`log_passive`) — all comfortably above the `>= 15%` requirement.
  - Per-regime SLAs: All 12 regimes × 6 metrics pass with minimum single-cell headroom **`+18.81%`** (`R03_high_readout_step_drift` `transfer_rmse_kpa = 0.1413` vs `0.174`).
  - Runtime headroom: `2.321s` max batch vs `90s` limit (**38.8×**); `27.634s` total verify vs `600s` limit (**21.7×**). Zero host-load microbenchmarks.
- **Wrong-Control Discrimination (`authoring/.../b-controls/`)**:
  - `01_nop`: `1/15`, `reward = 0.0` (fails 7/8 families).
  - `02_standalone_bypass`: `0/15`, `reward = 0.0` (fails 8/8 families).
  - `03_level_huber_nls`: `2/15`, `reward = 0.0` (fails 7/8 families; passes `F07`, fails all 12 regimes + `F08`).
  - `04_strong_competent_baseline`: Audited source (`solid_kinematics_constitutive.py`, 195 lines) and receipts — implements exact constitutive physics (`0.0 kPa` consistency error), global multi-angle variable projection initialization, and Cauchy-weighted first-difference IRLS-LM, yet decisively fails **`10/15`, `reward = 0.0`** across **4 hidden families** (`F02`, `F04`, `F06`, `F08`), **4 regimes** (`R02`, `R03`, `R07`, `R11`), and **3 pooled SLAs** (`contractility_kpa = 0.9256 > 0.900`, `shift_ms = 0.1788 > 0.157`, `transfer_rmse_kpa = 0.1586 > 0.144`).
- **Oracle Solution Cleanliness**: Audited `solution/solve.sh`, `solution/material.inc`, and `solution/inverse.inc` in full — zero `/tests/` access, zero cheating, pure vectorized NumPy + `scipy.ndimage.uniform_filter1d` constitutive Jacobian and gap-bridging heteroscedastic robust Gauss–Newton estimator.

---

## 5. Native Harbor 0.28.0 Receipt Verification & Independent Ground-Truth Spot-Checks (PASS)

### Verified Role B Harbor 0.28.0 Receipts (No Redundant Harbor Re-Run Needed)
Both receipts share identical `task_checksum = 9593d9a6adb20087052a2397bf66610e1457d4a63fc1475a7cc2ae9fb215da3b` and timestamps strictly newer than all files in `tasks/bme-263-cmame-a-software-benchmark-for-car/`:
- **Oracle** (`synth/b-verify-jobs/bme-263-cmame-a-software-benchmark-for-car-oracle/bme-263-cmame-a-software-benchma__QSW3Gvt`):
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `verifier_result.rewards.reward == 1.0`, `reward_valid == true`, `exception_info == null`
  - `verifier/results.json`: `15/15` passed across all 8 families, `total_verify_sec = 27.634s`, `max_batch_sec = 2.321s`, `max_peak_rss_gib = 0.1087`, `max_constitutive_err_kpa = 3.13e-13`, `determinism_max_dp = 0.0`, `determinism_max_dy = 0.0`.
- **Nop** (`synth/b-verify-jobs/bme-263-cmame-a-software-benchmark-for-car-nop/bme-263-cmame-a-software-benchma__V2hGbri`):
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `verifier_result.rewards.reward == 0.0`, `reward_valid == true`, `exception_info == null`
  - `verifier/results.json`: `1/15` passed (`submission_prefix_and_size` only), `14/15` failed, `total_verify_sec = 6.538s`.

### Independent Ground-Truth Spot-Checks Against `CONTRACT.md`
1. **Constitutive Stress via Symmetric Frobenius-Pairing Central Finite Differences**: Evaluated `tests/b_physics.py:forward_stress_ref` inside `bmebench-base-physics-robotics:arm64` (`--network=none`) against independent central finite differences (`eps = 1e-7`) of starter `environment/solid_material.py:materiallaw.energy` + `visco_green` + `active_fiber` + `activestress_activation.tau_act` across corner-box and interior parameters. Max discrepancy: **`5.657e-08 kPa`** (exact to FD truncation error), confirming exact fidelity to `CONTRACT.md` (including soft tension switch derivatives, pre-isochoric `dIc_bar/dC`, symmetric Frobenius pairing for `I8`, and right-endpoint backward-Euler activation).
2. **Prefix Preservation Byte Boundaries**: Verified `tests/b_physics.py:PREFIX_SPECS` byte offsets (`solid_material.py`: 2659 bytes ending at `def response(self, p, fraction, dt):`; `solid_kinematics_constitutive.py`: 649 bytes ending at `def identify(self, grad, rate, fraction, dt, observed):`) match starter modules and `CONTRACT.md` verbatim while permitting trailing whitespace/comments after `:`.
3. **Hidden Regime Kinematics & Admissibility Invariants (`R00`, `R07`, `R11`)**: Independently generated batches from `tests/b_regimes.py` and confirmed `det(F) == 1` (`atol=1e-12`), upper-triangular `F` with only `xy` off-diagonal, stretches in `[0.9, 1.12]`, `|F_xy| <= 0.11`, `F_zz > 0`, `|tr(F^{-1} Fdot)| < 1e-12` (thickness rate consistency), `p_true` strictly within inclusive `CONTRACT.md` bounds, and `fraction` in `[0.35, 0.65]`.

---

## 6. Final Decision
**APPROVED — `ready_for_luna` (`score = 96`, 0 defects).**
