# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-262-iros-smat-staged-multi-agent-train` (Round 1)

- **Task ID**: `bme-262-iros-smat-staged-multi-agent-train`
- **Theme / Stack**: `T09_BRB` / `physics-robotics` (CPU-only, `linux/arm64`)
- **Round**: 1
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **97 / 100**
- **Defects**: **0**

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

- **Seed & Publication Year**: `seed_spec.json` confirms `pub_year = 2026` (`IROS 2026`, *SMAT: Staged Multi-Agent Training for Co-Adaptive Exoskeleton Control*, arXiv:2603.07618v2).
- **Full-Text Paper & PDF on Disk**:
  - `authoring/bme-262-iros-smat-staged-multi-agent-train/paper.txt` resolves cleanly to **43,725 bytes** (`>= 14,000` chars).
  - `authoring/bme-262-iros-smat-staged-multi-agent-train/paper.pdf` resolves cleanly to a valid **PDF v1.7** document (8 pages, 762,359 bytes, verified via `file` and `pdfinfo`).
- **Official Repository & Exact Commit**:
  - `authoring/bme-262-iros-smat-staged-multi-agent-train/upstream-repo/` resolves cleanly with `git rev-parse HEAD == b147cf20c1e3541a7786a5aa0304e125c213575e`, matching `seed_spec.json` and `PROVENANCE.md` (`https://github.com/fitz-yuan/smat-exo`).
  - Verified presence on disk of all mapped upstream files (`hardware/exo_policy.py`, `checkpoints/stage4_coadaptation/model.zip`, `rl_train/reference_data/segmented.npz`, `rl_train/train/policies/rl_agent_exo.py`, `rl_train/envs/myoassist_leg_base.py`, `rl_train/envs/myoassist_leg_imitation_exo.py`, `rl_train/run_train.py`, `models/26muscle_3D/myoLeg26_hipexo.xml`).
- **PROVENANCE.md Mapping & Substantive Critical-Path Integration**:
  - `PROVENANCE.md` maps concrete Paper Sections/Algorithms/Equations (`II.A/Fig. 1`, `II.B/Alg. 1/Tables I–II`, `Eqs. 1, 2a–e`, `Eqs. 3–6/III.A/Fig. 5`, `II.C–E/III.B–C/IV/Eq. 7/Tables III–IV`) to upstream files and clearly delineates Round 1 benchmark extensions.
  - `environment/exo_policy.py` directly adapts upstream `hardware/exo_policy.py` (`ExoPolicy`, 18-dim recurrent bilateral history, `SWAP_INDICES`, mirrored `18->128->64->2` `tanh` MLP).
  - `environment/net.npy` contains the exact 10,818 `<f4` flat weights (`sha256: e9cfe15d...7182e9`, 43,272 payload bytes, no pickle) extracted from `checkpoints/stage4_coadaptation/model.zip`; `environment/hips.txt` matches `rl_train/reference_data/segmented.npz` exactly (`sha256: b6b701ea...c58057`), corroborated by `ground.py` and `checks/r1/ground.log` (`max abs error = 2.98e-7` over 1,000 sequential steps).
  - Role B proved `ctrl2_standalone_bypass` fails `0.0` (8/48 checks passed, 6/6 regimes failed), confirming critical-path dependence on the upstream actor and stride reference.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Agent-Visible & Task-Tree Scan** (`tasks/bme-262-iros-smat-staged-multi-agent-train/**`):
  - Zero occurrences of paper title, authors (`Yifei Yuan`, `Ghaith Androwis`, `Xianlian Zhou`), venue (`IROS`), DOI, arXiv/bioRxiv ID (`2603.07618`), GitHub/GitLab URLs (`fitz-yuan`, `smat-exo`), or upstream project names (`SMAT`, `MyoAssist`, `MyoSuite`, `NeuMove`).
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - `environment/LICENSE` is standard generic Apache 2.0 boilerplate (`[yyyy] [name of copyright owner]`).
  - `environment/net.npy` header verified directly (`{'descr': '<f4', 'fortran_order': False, 'shape': (10818,)}`) with clean binary strings.
  - All 9 public task files match their SHA-256 digests in `PUBLIC-HANDOFF.md` 100%.
- **`task.toml` Compliance**:
  - `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`.
- *Minor non-blocking note*: Line 11 of `environment/exo_policy.py` preserves a generic comment referencing `CustomNetworkHumanExo.EXO_SWAP_INDICES` from the upstream file; it contains no paper title, author, venue, URL, or project name and is non-identifying in an offline container.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Docker & Offline Execution**: `environment/Dockerfile` uses the authorized `bmebench-base-physics-robotics:arm64` base image, retains the default root user, sets `PYTHONDONTWRITEBYTECODE=1`, requires no GPU/Compose file, and executes 100% offline and deterministically on CPU (`max_abs_diff = 0.0` on replay).
- **Resource Footprint**: Combined verifier + worker peak RSS is **`87.75 MiB`** (`<< 3072 MiB` limit); verifier wall time is **`63.596 s`** (`9.43×` headroom vs `600 s` Harbor timeout, well within `560 s` inner budget).
- **Authentic BME Computation**: Executes genuine 50 Hz closed-loop bilateral hip exoskeleton control grounded in the frozen stage-four bilateral actor (`ExoPolicy` + `net.npy` + `hips.txt`) coupled with 2-DOF sagittal hip biomechanical impedance (`I`, `B`, `K`, 13 Nm/rad interlimb spring, filtered human torque opposition), compliant strap deformation with drift & cuff re-seating, disambiguation of wearer posture shifts vs. cuff migration via 4-channel IMU fusion with paired burst artifacts/dropouts, bilateral EMG crosstalk + assistance-induced unloading + effort modulation (`h`), delayed first-order motor actuation, and five competing deployment objectives.

---

## 4. Anti-Shortcut, Fairness & Round-1 Discrimination Audit (PASS)

- **Non-Shortcut & No Recipe Leak**: Coupled closed-loop nonlinear state estimation (16-state gait/posture/migration/compliance coupling + bilateral activation unloading) and delayed predictive control across 5 competing losses; neither a self-fuzzable exact-output puzzle nor a self-certifiable convex KKT problem. `CONTRACT.md` specifies exact physical conventions, uncertainty envelopes, bounds, and scoring without leaking closed-form filter/rollout recipes.
- **Oracle Integrity**: `solution/solve.sh` strictly truncates `exo_policy.py` after `# Compensation extension` and appends `solution/adaptation.py`. `adaptation.py` uses only published contract priors, calibration frames (`k = 0..299`), and causal runtime observations; zero access to `/tests/` or hidden trial parameters.
- **Fairness & Oracle Headroom (`>= 15%` required on pooled continuous metrics)**:
  - `anatomical_error`: `0.007149 <= 0.0096` (**25.53%** headroom; worst trial `0.009082 <= 0.01125`, 19.27%)
  - `actor_fidelity`: `0.089247 <= 0.123` (**27.44%** headroom; worst trial `0.123710 <= 0.143`, 13.49%)
  - `braking_power_reserve`: `0.003874 <= 0.00476` (**18.62%** headroom; worst trial `0.004659 <= 0.00571`, 18.40%)
  - `regularized_assistance_loss`: `0.003751 <= 0.00605` (**37.99%** headroom; worst trial `0.007143 <= 0.00855`, 16.46%)
  - `request_variation`: `0.064303 <= 0.079` (**18.60%** headroom; worst trial `0.076070 <= 0.0915`, 16.86%)
- **Discrimination Against Competent Baselines & Round-0 Winner**:
  - Directly verified all 6 control receipts under `authoring/.../b-controls/r1/logs-*` plus Harbor `nop`:
    - `nop`: `reward = 0.0` (fails immediately on `NotImplementedError`)
    - `ctrl2_standalone_bypass`: `reward = 0.0` (8/48 passed, 6/6 regimes failed)
    - `ctrl3_decoupled_static`: `reward = 0.0` (8/48 passed, 6/6 regimes failed)
    - `ctrl4_strong_competent` (inspected source: full encoder/strap/IMU/EMG SysID + Huber 4-state KF + EMG crosstalk/unloading inversion + rollout): `reward = 0.0` (7/48 passed, 6/6 regimes failed, fails all 5/5 pooled SLAs)
    - `ctrl5_round0_strategy`: `reward = 0.0` (7/48 passed, 6/6 regimes failed)
    - `r0_winner` (archived Round-0 `gpt-6.2-sol` winning solution): `reward = 0.0` (7/48 passed, 6/6 regimes failed)
    - `r0_upgraded_strong` (Round-0 winner upgraded with IMU/EMG fallback): `reward = 0.0` (19/48 passed, 6/6 regimes failed on `anatomical_error = 0.01380 > 0.0096`).

---

## 5. Ground-Truth Spot-Check of Hidden Verifier (`tests/` vs `CONTRACT.md`)

Spot-checked four critical mechanisms in `tests/run_verifier.py` and `tests/plant_sim.py` directly against `environment/CONTRACT.md`:
1. **Stage Resets, Motor Queue Delay (`d+1`) & State Persistence**: `run_verifier.py` resets `u = 0` and `stage_start` strictly at `k in {0, 120, 300}` and updates `u = (1-g)u + g*acc_buf[k-1-d]` (zero before `stage_start`), so a submitted request first enters delivered torque `d+1` ticks later. Body states (`f_filt`, `y_vel`, `b_disp`), strap state (`D_prev`), and EMG filter state (`v_emg`) persist across transitions. Exact match with `CONTRACT.md`.
2. **Coupled Biomechanics, Strap Deformation, IMU & EMG Equations**: `run_verifier.py` evaluates `q = q_u + b_disp`, `w = w_u + y_vel` before updating `f_filt` (`DT/0.18`), simultaneous `y_vel` acceleration (`I`, `24`, `K`, `13` interlimb spring), and `b_disp`; updates strap `D_cur = rho*D_prev + (1-rho)*compliance[k]*T_nm` **at** tick `k` with `(D_cur - D_prev)/0.02` in encoder velocity; computes `x_act = max(0.03, h*(0.35 + 0.65*min(1, |w|/2)) - L*|T|/15)`, `v_emg = 0.52*v_emg + 0.48*x_act`, and cross-coupled `emg`. Exact match with `CONTRACT.md`.
3. **Hard Bounds, Scoring Window & Formulas**: Zero-tolerance state bounds (`1.5`, `10.0`), request bounds (`0.95 + 1e-8`, `0.60 + 1e-7`, `0.40 + 1e-8` from `k=300` with `c[299]=0`), scoring slice `k=315..1299` (985 ticks, `dc` using actual `c[314]`), `r = h * clip(w/2, -1, 1)` (clip before multiplication), all 5 loss definitions, inclusive unrounded ceilings, and post-sqrt pooling across 36 trials match `CONTRACT.md` verbatim.
4. **Probes & Parameter Envelopes**: `validate_trial_envelope` enforces every published range on all 36 trials and probes (`d in {2,3}`, `g in [0.5,0.7]`, `cadence in [0.65,1.32]`, `|posture| <= 0.067`, `|mig| <= 0.055`, `|slip| <= 0.014`, compliance drift `±40%`, re-seating `[0.69,1.31]`, `h in [0.34,1.0]`, zero artifacts/dropouts for `k <= 299`). Phase-shift (`phi0 = 0.12` vs `0.62`, ticks `320..419`, `RMS_q > 0.15`, `RMS_c > 0.25`), causality (`k=0..350` exact equality), glitch+6-tick bilateral blackout, and Trial-0 determinism (`<= 1e-12`) all match `CONTRACT.md`.

---

## 6. Verified Native Harbor 0.28.0 Receipts (Role B)

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle** (`bme-262-iros-smat-staged-multi-agent-train-oracle/bme-262-iros-smat-staged-multi-a__fqjKgEo`):
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **`48/48` passed** (`0` failed) across all 11 families (`integrity` 2/2, `probes` 3/3, `regime_0..5` 36/36, `pooled_slas` 5/5, `determinism` 1/1, `resources` 1/1), `wall_sec = 63.596 s`, `total_rss_mib = 87.75 MiB`.
  - Receipt timestamp (`2026-12-31 15:14:12`) strictly post-dates all task files (latest edit: `tests/plant_sim.py` at `15:12:45`).
- **Nop** (`bme-262-iros-smat-staged-multi-agent-train-nop/bme-262-iros-smat-staged-multi-a__Y25V8DS`):
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: clean `NotImplementedError` from untouched starter `Controller.estimate`, `wall_sec = 0.089 s`.

No redundant Harbor re-run needed; receipts are complete, fresh, and consistent.

---

## 7. Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, Round-1 discrimination, ground-truth spot-check, and Harbor receipt gates passed with **0 defects** and **97/100** quality score. Approved **`ready_for_luna`**.
