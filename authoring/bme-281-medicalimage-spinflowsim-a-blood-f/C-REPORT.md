# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

- **Task ID**: `bme-281-medicalimage-spinflowsim-a-blood-f`
- **Theme / Stack**: `T06_CPS` / `physics-robotics`
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2025` (*Medical Image Analysis*, DOI `10.1016/j.media.2025.103531`).
- **Full-Text Paper Assets on Disk**:
  - `paper.pdf`: Valid 24-page PDF (`14,181,103` bytes, verified via `pdfinfo` and `%PDF-1.4` / `%%EOF` markers).
  - `paper.txt`: Present and complete (`85,376` bytes / `81,958` characters, well above the `14,000`-char floor).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation mapping verified (§2.1 eqs 1–5, §2.2, §§2.3.1–2.3.2 eq 6, §§4.2–4.5 mapped to `code/syn.py`, `examples/calculate_microPars.py`, and `examples/data_for_plots/mri2micro_dictml.py`).
- **Pinned Upstream Repository (`upstream-repo/`)**: Present at exact verified commit `aa65154119202ead0aa054f7188b870a91fb9cbc`.
- **Substantive Source-Code Integration on Critical Path**:
  - `environment/syn.py` integrates upstream `ComputeResModHagPois` (exact modified Hagen-Poiseuille diameter/viscosity resistance formula), `Traj2Signal` (`gammaproton = 267.522187e6`), `getGradPGSE`, `ComputeFlow`, `pipenet.__init__`, `pipenet.calcMicroPar`, and `pipenet.GetTrajUniformSeed`.
  - Byte-exact prefix SHA-256 (`640142981675e209a1e3bd9da200e8b8bcd4b5dfb415ac638feb500a86e087fd`, `13,894` bytes up to `    # BEGIN EXTENSION`) is enforced by `tests/grade.py`.
  - Upstream simulator executes directly during hidden grading to generate all `15 × 12 = 180` 3D capillary spin-transport trajectories (`L=201`, `S=384`, `dt=0.0005 s`), and `ctrl2_standalone_bypass` is immediately rejected (`reward = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Agent-Visible & Task Directory Scan (`tasks/bme-281-medicalimage-spinflowsim-a-blood-f/**`)**:
  - Zero occurrences of paper title, author surnames, publication venue, DOI, medRxiv/arXiv/bioRxiv IDs, or GitHub/GitLab URLs.
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group names (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `environment/LICENSE` retains only the required CC BY-NC-SA 4.0 institutional copyright notice without leaking paper title, personal authors, venue, DOI, or repository URL.
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T06_CPS"`.
  - No `[verifier.environment]` block.
  - `verifier.timeout_sec = 600.0` (**7.54×** oracle verification runtime of `79.53 s`), `cpus = 2`, `memory_mb = 4096`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Physics & Inverse Problem**: Combines modified Hagen-Poiseuille microvascular hemodynamics, nodal flow balance, volume-stratified blood-spin transport with flow-weighted branching and periodic outlet continuation, directional/flow-compensated diffusion MRI gradient phase accumulation, and joint gated vascular/tissue/receiver-artifact inversion. Not an offline JSONL puzzle or generic black-box ML wrapper.
- **Container & Runtime Hygiene (`environment/Dockerfile`)**:
  - Base image: authorized `bmebench-base-physics-robotics:arm64`.
  - Keeps default `root` user (Harbor compatible), while `tests/grade.py` executes candidate code inside an isolated unprivileged `nobody` subprocess (`tests/eval_worker.py`) with `/tests` temporarily `chmod 700` and all input arrays marked read-only (`setflags(write=False)`).
  - Thread caps enforced (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`).
  - 100% offline and deterministic (`determinism max_diff = 0.0 <= 1e-6`), peak RSS `340.83 MiB` (`<< 3072 MiB` budget).

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Anti-Shortcut & Non-Leakage**:
  - `environment/CONTRACT.md` clearly defines the forward physical model, units, axis conventions, admissibility tolerances, and 12 SLA ceilings without leaking closed-form solver recipes (no mention of IRLS, Schur complement profiling, prefix-sum interval detection, or leave-one-out periodic harmonic smoothing).
  - `solution/solve.sh` and `solution/extension.inc` implement pure NumPy/SciPy numerical inference with zero access to `/tests/`, no hardcoded seeds/hidden constants, and no cross-acquisition state.
- **Oracle Headroom & Fairness**:
  - All 12 continuous SLA ceilings exhibit **`+20.3%` to `+43.9%`** oracle headroom (`>= 15%` required; binding `ΔC` axes at `+20.3%` pooled / `+21.3%` peak).
  - Zero flaky host-load microbenchmarks; runtime is strictly bounded by the generous `600 s` timeout.
- **Role B Discrimination Control Matrix (`b-controls/controls_summary.json`)**:
  - `ctrl1_nop`: `0.0` (`2/7` pass).
  - `ctrl2_standalone_bypass`: `0.0` (`0/1` pass, prefix integrity failure).
  - `ctrl3_decoupled_static`: `0.0` (`12/36` pass, fails all 12 regimes and 12/12 ceilings).
  - `ctrl4a_scb_affine_robust` (competent joint robust solver omitting regional motion steps): `0.0` (`12/36` pass, fails all 12 regimes and 12/12 ceilings).
  - `ctrl4b_scb_l2_with_step` (competent joint step+affine solver using L2 without impulse robustness): `0.0` (`12/36` pass, fails all 12 regimes and 12/12 ceilings).
  - `ctrl4c_scb_discrete_knot` (competent joint robust step+affine solver using discrete knots without convex interpolation): `0.0` (`18/36` pass, fails all 12 regimes and 6/12 ceilings on `U`, `ΔC`, `R`).
  - `ctrl0_blind_independent_ref` (Role B's blind independent reference solver): `1.0` (`36/36` pass).

---

## 5. Native Harbor 0.28.0 Receipts Verification

Verified directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle (`bme-281-medicalimage-spinflowsim-a-blood-f-oracle/bme-281-medicalimage-spinflowsim__2C7CPWH`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `reward_valid = true`, `exception_info = null`, `task_checksum = a58d1c4ffb1affbaf5104fdaa22b7a0f86914a59d8db46cfff310bdc711ef3f3`, executed `2026-12-31T09:52:14Z`–`09:53:59Z` (strictly after latest task file timestamp `09:39:53Z`).
  - `verifier/results.json`: `36/36` passed (`0` failed), `elapsed_sec = 79.531 s`, `peak_rss_mb = 340.83 MiB`, `encode_max_abs_err = 4.66e-15`, `max_simplex_err = 0.0`, `max_anatomy_err = 0.0`, `determinism_max_diff = 0.0`.
- **Nop (`bme-281-medicalimage-spinflowsim-a-blood-f-nop/bme-281-medicalimage-spinflowsim__ufiYT7r`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `reward_valid = true`, `exception_info = null`, matching `task_checksum = a58d1c4ffb1affbaf5104fdaa22b7a0f86914a59d8db46cfff310bdc711ef3f3`.
  - `verifier/results.json`: `2/7` passed (`5` failed with `NotImplementedError: project spin trajectories`), `elapsed_sec = 1.771 s`.

---

## 6. Ground-Truth Spot-Check (`tests/` vs. `environment/CONTRACT.md`)

1. **`encode()` & Gradient Endpoint Convention (`tests/hidden_workload.py:reference_encode`, `tests/grade.py` L257–376)**:
   - Uses `gamma = 267.522187e6`, sums over all `L` samples (`0..L-1` inclusive) without weighting/interpolation, and cross-checks directly against `syn_pref.Traj2Signal` to `< 1e-12`. Edge cases (zero gradient, active endpoints `0` and `L-1`, large unwrapped periodic translations, single-spin unit modulus) match `CONTRACT.md` exactly.
2. **Cyclic `ΔC[v,t]` & Property Axis Mapping (`tests/grade.py:compute_acq_metrics` L199–215)**:
   - `props[n, k] = [qin, vm, vs, h]` matches 1-based properties 1–4 in `CONTRACT.md`. `U` indexes `props[:, :, 1]` (property 2), `C` indexes `props[:, :, 3]` (property 4), `R` indexes `spectra[:, :, 60:]` (final 24 unobserved contrasts), and `dC = np.roll(C, -1, axis=1) - C` equals `C[v, (t+1) mod T] - C[v, t]`. Exact match.
3. **Admissibility & Generative Model Fidelity (`tests/grade.py` L441–475, `tests/hidden_workload.py` L526–611)**:
   - Inclusive bounds (`f in [0, 0.5]`, `d in [0.2, 3.0]`, `w in [0, 1]`, `gain in [0.45, 1.55]`), simplex tolerance (`<= 1e-6`), and fixed-anatomy phase invariance (`max_t sum_k w - min_t sum_k w <= 1e-6`) match `CONTRACT.md` verbatim.
   - `generate_acquisition` strictly enforces zero-mean-over-phase affine gain terms (`a0`, `a1`), single contiguous interval motion offsets, `gain in [0.45, 1.55]`, and exact ordering of the 60 observed vascular shots (`0 < b <= 100`).
   - Per-regime peak checks (`all(rm[k] <= CEILINGS_PEAK[k])`) are mathematically equivalent to the `CONTRACT.md` componentwise peak maxima requirement (`max_r rm[k] <= CEILINGS_PEAK[k]`).

---

## 7. Final Verdict

All hard-reject gates, authenticity checks, anonymity scans, ground-truth spot-checks, control discriminations, and native Harbor 0.28.0 receipts pass with zero defects. Approved as **`ready_for_luna`** (score **96/100**).
