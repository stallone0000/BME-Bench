# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-167-physicsinmed-magnet-free-proton-th`

## Verdict: `ready_for_luna` (Score: **96 / 100**, 0 Defects)

---

## 1. Full-Text 2025–2026 Paper & Official Upstream Repository Verification — **PASS**

- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2026` (valid in `{2025, 2026}`), *Physics in Medicine & Biology*, DOI `10.1088/1361-6560/aeb103`.
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-167-physicsinmed-magnet-free-proton-th/paper.pdf`: Valid PDF v1.7, 29 pages (`pdfinfo` verified, 6.08 MB).
  - `authoring/bme-167-physicsinmed-magnet-free-proton-th/paper.txt`: 61,675 characters (`>= 14,000` chars requirement met).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation/figure/table/supplement mapping (`§2.1 Fig 1, Tables 1–2, Supp B.1`; `§§2.2–2.3 Figs 2–3, Table 3, §3.1, Supp A`; `§2.4 Eq 1, Fig 4, Supp B.2`; `§2.4 Eqs 2–6, Tables 4–5, Supp B.3`; `Eqs 7–8, §§3.2, 4.2, Supp C.2`) directly linked to upstream files (`Simulations/phantom.py`, `Simulations/lookup_tables.py`, `Simulations/SimuPT.py`, `TimeCalculation/SVB.py`, `WeightOptimisation/Optimisation.py`, `Configs/doseTopas_170MeV.mha`).
- **Official Upstream Repository (`upstream-repo/`)**:
  - Verified exact git commit `HEAD == ca72f149276d672547b01f92ac36cd3adaf6fa0a` matching `seed_spec.json`.
  - Direct source-code integration confirmed on the critical execution path:
    - `environment/Simulations/SimuPT.py`: ports `Environment.generate_beam` directly from upstream Torch to NumPy (`2 * np.pi * sigma_interp ** 2` Gaussian pencil-beam kernel).
    - `environment/Simulations/lookup_tables.py`: preserves the exact 12-knot `hu_to_rsp` calibration table and loads `beam.dat` (360-row integral depth-dose & width table extracted from `Configs/doseTopas_170MeV.mha`).
    - `environment/TimeCalculation/SVB.py`: retains upstream `Point` and `OrderPoints_SVB` classes.
    - `environment/WeightOptimisation/Optimisation.py`: ports `hard_radiation_criterion` (descending rank D95, V95, Dmax) and retains `otimizing_weights`.
  - Anti-bypass proven: Role B's `standalone_bypass` (re-implementing `beam.dat` loading while skipping `Environment.generate_beam`) fails `upstream_generate_beam_used` and scores `0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — **PASS**

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/**`)**: Case-insensitive regex scan confirmed **0** leaks of paper title, authors, venue, DOI, arXiv/bioRxiv ID, or GitHub/GitLab URLs. Upstream MIT `LICENSE` is properly placed only in non-public `tests/LICENSE`.
- **Entire Task Package (`tasks/bme-167-physicsinmed-magnet-free-proton-th/`)**: Case-insensitive scan confirmed **0** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `version = "1.0"`, `difficulty = "hard"`, `category = "T10_TDST"`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene — **PASS**

- **Authentic Biomedical Engineering Computation**: Couples 4D magnet-free proton pencil-beam physics (HU-to-RSP conversion, fixed entrance wedge vs. mobile liver water-equivalent depth ray integration, centered-difference Jacobian volume factor, 3-point Simpson temporal exposure quadrature over continuous respiratory traces, and Gaussian lateral beam kernel) with robust joint discrete-continuous reservation scheduling and fluence optimization across `S ∈ {5, 6}` respiratory scenarios.
- **Dockerfile & Runtime Budget**:
  - Uses authorized `bmebench-base-physics-robotics:arm64` base image and keeps default root user.
  - Sets deterministic single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`).
  - 100% offline CPU deterministic (`max_diff = 0.000e+00` across fresh worker subprocesses).
  - Peak RSS measured on Harbor oracle: `345.0 MiB` (`<< 3072 MiB` / `3 GiB` ceiling).

---

## 4. Anti-Shortcut, Fairness, Baseline Discrimination & Oracle Audit — **PASS**

- **No Shortcut / No Recipe Leak**: Joint mixed-integer discrete choice (`N=63`, `G*R=35`, `K=2205`) + bounded continuous fluence optimization (`w ∈ [0, 2.5]^N`) across multi-scenario respiratory traps is genuinely non-convex and not self-fuzzable. `CONTRACT.md` specifies physical/interface/acceptance requirements completely without leaking optimization recipes.
- **Fixed Integrity & Prefix Hashes Verified**: Independently hashed all 5 fixed files (`CONTRACT.md`, `Simulations/beam.dat`, `Simulations/lookup_tables.py`, `smoke.py`, `worker.py`) and all 3 editable prefixes (`SVB.py`, `SimuPT.py`, `Optimisation.py`) on disk — 100% match against `tests/run_verifier.py`.
- **Oracle Integrity (`solution/solve.sh` + `*.inc`)**: Cleanly patches only the three `raise NotImplementedError` bodies while keeping prefixes byte-identical; zero access to `/tests/` and no hardcoded case lookup.
- **Fair Oracle Headroom (`>= 15%` across all continuous metrics)**:
  - 12-case means: Cold `0.06445 <= 0.084` (**+23.3%**), Hot `0.04391 <= 0.056` (**+21.6%**), Motion `0.05560 <= 0.073` (**+23.8%**), Distal `3.876 <= 4.98` (**+22.2%**).
  - Worst per-case oracle values also clear every per-case ceiling with 17.0%–22.5% headroom.
- **Competent Baseline Discrimination (verified in `b-controls/apply_control.py` & `b-controls/logs/`)**:
  - `nop`: `0.0` (`3/28`)
  - `standalone_bypass`: `0.0` (`11/28`, fails `upstream_generate_beam_used` + all 12 cases)
  - `decoupled_static`: `0.0` (`7/28`)
  - `strong_relax_round`, `strong_kin_gate_range_joint`, `strong_mean_beam_joint`: `0.0` (`12/28`, `0/12` cases)
  - `blind_ref_joint` (joint discrete coordinate descent + L-BFGS-B): `0.0` (`12/28`, `0/12` cases across all 6 regimes; Cold `0.2048`, Hot `0.0797`, Motion `0.1096`, Distal `5.216`)
  - `strong_10restart_cd_lbfgs` (10-restart Cholesky-NNLS coordinate descent + exact Lp L-BFGS-B polish): `0.0` (`13/28`, `0/12` cases across all 6 regimes; fails Cold `0.1240 > 0.084`, Hot `0.0855 > 0.056`, Motion `0.1008 > 0.073`)

---

## 5. Native Harbor 0.28.0 Receipts Verification — **PASS**

Verified Role B's actual Harbor 0.28.0 artifacts (both completed **after** the latest task file edit at `2026-12-30 11:24:07`):

- **Oracle (`synth/b-verify-jobs/bme-167-physicsinmed-magnet-free-proton-th-oracle`, `11:25:35`)**:
  - `verifier/reward.txt == 1.0`, `result.json` `exception_info: null`.
  - `verifier/results.json`: `28/28` checks passed across all 10 families (`integrity_contract`, `antibypass_invariants`, `physics_edge_audit`, `R1`–`R6`, `ensemble_12case_means`); `elapsed_sec = 57.792s` (`10.4x` under `600s` timeout); `max_rss_mib = 345.0`; max physics discrepancy `<= 1.18e-13 Gy` (`<< 2e-7 Gy` tolerance).
- **Nop (`synth/b-verify-jobs/bme-167-physicsinmed-magnet-free-proton-th-nop`, `11:26:03`)**:
  - `verifier/reward.txt == 0.0`, `result.json` `exception_info: null`.
  - `verifier/results.json`: `3/28` passed (`25` failed), `elapsed_sec = 3.556s`, `max_rss_mib = 177.14`.

---

## 6. Ground-Truth Spot-Check (`tests/` vs `environment/CONTRACT.md`) — **PASS**

1. **Jacobian Volume Factor & Interface Exclusion (`ref_engine.py` L131–137 vs `CONTRACT.md`)**:
   - Because scored sites strictly exclude `z=34` and `z=35` (`1 <= z <= 33` or `36 <= z <= 98`), `z-1, z, z+1` always lie inside the same compartment. Holding the world ray `(X, y)` fixed cancels the fixed-entrance WED contribution for mobile sites and leaves `(W(z+1) - W(z-1)) / 2 = 0.5 * (rsp[ix, iy, z] + rsp[ix, iy, z+1])`. Both `ref_engine.py` and `solution/transport.inc` match this identity to `< 1.2e-13 Gy`.
2. **CT Nearest-Edge Extension vs Unclamped World Transverse X (`ref_engine.py` L173–181 vs `CONTRACT.md`)**:
   - `CONTRACT.md` specifies clamping CT x lookups to `[-40, +40]` mm while keeping the actual world coordinate `X = x + dx` in the transverse Gaussian profile. `ref_engine.py` clamps `u = np.clip((X_q + 40.0)/2.0, 0.0, 40.0)` for `fixed_total` interpolation and uses unclamped `X_q` in `(x0 - X_q)**2`. Tested directly by `edge_wedge_clamp_vol`.
3. **Acceptance Thresholds, D95/V95 & Scaled-Beam Probe (`run_verifier.py` L42–62, L265–282, L429–461, L513–537 vs `CONTRACT.md`)**:
   - Mean ceilings (`0.084 / 0.056 / 0.073 / 4.98`), per-case ceilings (`0.090 / 0.062 / 0.091 / 5.40`), per-scenario bounds (`max_target <= 12.0`, `max_entrance <= 12.0`, `max_distal <= 9.2`, `D95 >= 7.8` at `floor(0.95*M)` descending, `V95 >= 70.0%` at `>= 9.5 Gy`), equality-passes semantics, report comparison against worker's own accumulated dose (`<= 1e-8`), and `2.5x` scaled-beams target mean in `[9, 11]` Gy all match `CONTRACT.md` verbatim.

---

## Final Score Breakdown (96 / 100)
- Paper & Upstream Repo Grounding: 20 / 20
- Real-BME-Systems Authenticity & Container Hygiene: 20 / 20
- Anonymity & Zero Leak Compliance: 15 / 15
- Fairness, Contract Completeness & Ground-Truth Soundness: 20 / 20
- Discrimination Strength & Oracle Headroom: 21 / 25 *(Minor note: `R6_compound_scale_b` takes 11.4s of the 45s per-case limit, well within budget with 4x margin, and all 8 wrong controls fail cleanly across all 6 regimes.)*
