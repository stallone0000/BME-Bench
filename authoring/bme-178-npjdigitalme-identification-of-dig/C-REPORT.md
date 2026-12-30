# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-178-npjdigitalme-identification-of-dig`

**Verdict**: `ready_for_luna`  
**Score**: **96 / 100**  
**Defects**: None (`0`)

---

## 1. Strict 2025–2026 Paper + Official Repo Provenance Gate — PASS

- **Paper metadata** (`seed_spec.json`): *Identification of Digital Twins to Guide Interpretable AI for Diagnosis and Prognosis in Heart Failure*, *npj Digital Medicine* (2025), DOI `10.1038/s41746-025-01501-9`, `pub_year = 2025` (`in (2025, 2026)`).
- **Full-text artifacts on disk**:
  - `paper.txt`: exists (symlink to prefetched text), **49,053 bytes** (`>= 14,000` chars).
  - `paper.pdf`: exists (symlink to prefetched PDF), valid PDF 1.6 (`%PDF-1.6`), 11 pages, 3,336,185 bytes.
- **Provenance mapping** (`PROVENANCE.md`): Maps concrete paper Methods/Figures/Results (pp. 2–4, Figs. 1–2, pp. 9–10, Figs. 3–6, Table 2) to upstream files (`targetVals_HF.m`, `geom_0.m`, `calc_xm_ym.m`, `estiminiParams.m`, `dXdTDAE.m` lines 24–88 & 115–273, Eqs. 1–15, `triSegEquations.m`, `runSim.m`, `optParams.m`, `m_bounds.m`, `HFopt.m`, `evaluateModel.m`), and documents the MIT notice preserved in verifier-only `tests/LICENSE`.
- **Official upstream repository**: `upstream-repo/` exists on disk with verified `git rev-parse HEAD = 505cead6887491c584f5d64e4a8270d42e067c03`, matching `seed_spec.json` and `PROVENANCE.md`.
- **Substantive critical-path code integration**: Verified programmatically that `environment/dXdTDAE.m` has **143 / 143 exact line matches** with lines 24–88 and 115–273 of `upstream-repo/dXdTDAE.m` (stripped of comments and blank lines). `emit.py` compiles it into `model.hpp`, `bridge.cpp` links it with `runSim.hpp` into `kernel.so`, and `engine.py` invokes `kernel.so` via ctypes while tracking evaluation counts via `lib.calls()`. Standalone bypass (`control2_bypass`) fails with `reward = 0.0`.

## 2. Day-1 Anonymity & Zero Provenance Leak Check — PASS

- **Agent-visible surface** (`instruction.md`, `task.toml`, `environment/**`): Case-insensitive grep across paper title, authors (`Beard`, `Gu`, `Meyer`, `Jezek`/`Ježek`, `Hummel`, `Najarian`, `Carlson`), venue (`npj`, `Digital Medicine`), DOI (`10.1038`, `s41746`), preprint ID (`medrxiv`, `24317106`), repo URLs (`github`, `gitlab`, `beards-lab`, `triseg-digital-twins`), and institution names (`umich`, `michigan`) returned **0 hits**.
- **Entire task package** (`tasks/bme-178-npjdigitalme-identification-of-dig/**`): Scan for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) returned **0 hits**.
- **License isolation**: MIT copyright notice (`tests/LICENSE`) is stored exclusively in the verifier-only `tests/` directory, outside the agent workspace.
- **`task.toml` compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- **SHA-256 handoff integrity**: All 12 agent-visible files match `PUBLIC-HANDOFF.md` SHA-256 digests verbatim.

## 3. Real-BME-Systems Authenticity Gate — PASS

- **Authentic mechanistic BME computation**: Executes the coupled 15-state index-1 cardiovascular DAE (three-wall TriSeg ventricular mechanics, sarcomere contractile dynamics, exponential pericardial constraint, systemic/pulmonary Windkessel compartments, four switching direction-dependent heart valves, and bi-atrial elastance) compiled to ARM64 C++17 (`kernel.so`).
- **Two-part engineering requirement**:
  1. `runSim.hpp`: coupled nonlinear backward-Euler index-1 DAE step solver (`4` algebraic volume/force-equilibrium equations + `11` differential equations) with physical branch continuity and error signaling.
  2. `evaluateModel.py`: compiled-model inverse parameter identification recovering 11 biophysical log-modifiers from asynchronously clock-shifted/drifted, calibration-mode-corrupted, shared-motion-coupled, paired-boxcar-shifted, impulse- and missing-data-corrupted first-beat recordings to predict a withheld load-shifted second beat.
- **Container & runtime hygiene**: `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins single-threaded BLAS/OpenMP env vars, builds offline via `sh build.sh`, and stays well under the `<= 3 GiB` memory cap (combined peak RSS `101.3 MiB`).

## 4. Anti-Shortcut, Fairness & Discrimination Gate — PASS

- **Non-shortcuttable inverse problem**: Combines nonlinear switching-valve DAE integration with nuisance-parameterized asynchronous multimodal inverse estimation and out-of-sample load-shifted beat-2 prediction. `CONTRACT.md` specifies the discrete DAE equations, measurement model, API, invariants, and all 10 limits clearly without leaking closed-form solver recipes.
- **Solution integrity**: `solution/solve.sh` only copies `runSim.hpp` and `evaluateModel.py` into `/workspace` and runs `sh build.sh`; zero references to `/tests/` or hidden fixtures.
- **Discrimination controls** (verified in `authoring/.../b-controls/result_*.json`):
  - `1_nop`: `reward = 0.0` (11/81 passed, failed 12/12 regimes & 5/5 pooled SLAs).
  - `2_bypass` (standalone Python heuristic, zero `kernel.so` calls in `fit`): `reward = 0.0` (15/81 passed, failed `compiled_model_used_in_fit` + 12/12 regimes & 5/5 pooled SLAs).
  - `3_naive` (valid DAE + `soft_l1` NLS at nominal times): `reward = 0.0` (20/81 passed, failed 12/12 regimes & 5/5 pooled SLAs).
  - `4_strong_baseline` (valid DAE + joint `(z, a, b)` NLS + per-channel ridge/MAP calibration-mode profiling + Cauchy IRLS): `reward = 0.0` (18/81 passed, failed 12/12 regimes & 5/5 pooled SLAs; `pooled z = 0.1106` vs `0.055`, `pooled P = 0.6821` vs `0.347`).
  - `5_strong_gls_noboxcar` (adds cross-channel shared motion profiling): `reward = 0.0` (19/81 passed, failed 12/12 regimes & 5/5 pooled SLAs; `pooled z = 0.0995`, `pooled P = 0.6141`).
- **Oracle headroom**: All 10 continuous SLAs have `>= 15%` headroom (minimum **16.8%** on worst-regime `pressure_mmHg` `0.35047 <= 0.421`; pooled headrooms **22.8%–35.6%**).

## 5. Native Harbor 0.28.0 Receipts Verification — PASS

Verified Role B's native Harbor 0.28.0 artifacts directly on disk (timestamps confirm both `oracle` and `nop` executed after the latest modification to `tasks/bme-178-npjdigitalme-identification-of-dig/`):

| Run | Artifact Directory | `reward.txt` | `exception_info` | Checks Passed | Elapsed | Combined Peak RSS |
|---|---|---:|---|---:|---:|---:|
| **Oracle** | `synth/b-verify-jobs/bme-178-npjdigitalme-identification-of-dig-oracle/bme-178-npjdigitalme-identificat__4dewJhq` | **1.0** | `null` | **81 / 81** (0 fail) | 73.936 s (8.1× timeout margin) | 101.29 MiB |
| **NOP** | `synth/b-verify-jobs/bme-178-npjdigitalme-identification-of-dig-nop/bme-178-npjdigitalme-identificat__hdUrVmw` | **0.0** | `null` | **11 / 81** (70 fail) | 6.870 s | 101.27 MiB |

Key Oracle `verifier/results.json` metrics:
- `max_discrete_residual = 1.997e-09` (`<= 1e-6`), `max_ref_discrepancy = 1.9595e-07` across all 480 cases (`<= 2e-4`), `max_vol_drift = 1.137e-12 mL` (`<= 1e-5 mL`), reversed-order determinism `max_z_diff = 0.000e+00`, `min_calls_delta = 492,480` per `fit()`.

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`) — PASS

Spot-checked 3 critical hidden assertions against `environment/CONTRACT.md`:
1. **Measurement generative model (`tests/cohort.py`)**: Instrument channel grouping `(0..5), (6..7), (8..11)`, clock offsets `U[-2.4, 2.4]`, drifts `U[-0.6, 0.6]` over `2j/23 - 1`, linear interpolation at `coords - 1.0`, per-channel 3-mode loading, shared per-gate motion, paired contiguous zero shifts (`w in 6..10`, `s in 1..23-w`, independent `±U[6, 13]`), and 6-without-replacement indices (2 impulses `±U[9, 19]`, 4 `NaN`) match `CONTRACT.md` verbatim.
2. **Beat-2 evaluation & error limits (`tests/grade.py`)**: Evaluates unweighted componentwise MAE on beat-2 rows `96:192` using verifier's independent replay at `z_hat`; column slices `0:6`, `6:8`, `8:12`, `12:15` and all 10 inclusive `<=` thresholds (`0.055/0.066`, `0.347/0.421`, `1.29/1.60`, `1.678/2.095`, `1.81/2.206`) match `CONTRACT.md` verbatim.
3. **DAE residual, positivity, failure handling & worker isolation (`tests/grade.py`, `tests/worker.py`)**: Discrete backward-Euler residual check (`<= 1e-6`) is consistent with and weaker than what is needed for 192-step volume conservation (`<= 1e-5 mL`) and flow replay (`<= 2e-4`). Unprivileged `nobody` workers with `RLIMIT_FSIZE=64 MiB`, `chmod 0700 /tests` during candidate execution, pre-import capture of `engine.lib.calls`, and NaN/unphysical `ValueError` checks enforce every contract rule cleanly and fairly.

---

## Final Decision

All mandatory authenticity, provenance, anonymity, fairness, discrimination, and native Harbor 0.28.0 receipt checks passed with zero defects. Approved as **`ready_for_luna`** (`score = 96`).
