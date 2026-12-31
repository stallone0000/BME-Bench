# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-262-iros-smat-staged-multi-agent-train`

- **Task ID**: `bme-262-iros-smat-staged-multi-agent-train`
- **Theme / Stack**: `T09_BRB` / `physics-robotics` (CPU-only, `linux/arm64`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: **0**

---

## 1. Strict 2025–2026 Paper + Official Repo Grounding (PASS)

- **Seed & Publication Year**: `seed_spec.json` confirms `pub_year = 2026` (`IROS 2026`, *SMAT: Staged Multi-Agent Training for Co-Adaptive Exoskeleton Control*, arXiv:2603.07618v2, 3 Nov 2026).
- **Full-Text Paper & PDF on Disk**:
  - `authoring/bme-262-iros-smat-staged-multi-agent-train/paper.txt` resolves cleanly to a 43,725-byte full-text extraction (`>= 14,000` chars).
  - `authoring/bme-262-iros-smat-staged-multi-agent-train/paper.pdf` resolves cleanly to a valid `PDF document, version 1.7` (`%PDF-1.7` header verified).
- **Official Repository & Exact Commit**:
  - `authoring/bme-262-iros-smat-staged-multi-agent-train/upstream-repo/` resolves cleanly with `git rev-parse HEAD == b147cf20c1e3541a7786a5aa0304e125c213575e`, matching `seed_spec.json` and `PROVENANCE.md`.
- **PROVENANCE.md Mapping & Substantive Source Integration**:
  - `PROVENANCE.md` maps concrete Paper Sections/Algorithms/Equations (`II.A/Fig. 1`, `II.B/Alg. 1/Tables I–II`, `Eqs. 1–2e`, `Eqs. 3–6/III.A/Fig. 5`, `II.C–E/III.B–C/IV/Eq. 7/Tables III–IV`) to verified upstream files (`rl_train/train/policies/rl_agent_exo.py`, `rl_train/envs/myoassist_leg_imitation_exo.py`, `rl_train/envs/myoassist_leg_base.py`, `rl_train/reference_data/segmented.npz`, `hardware/exo_policy.py`, `checkpoints/stage4_coadaptation/model.zip`).
  - `environment/exo_policy.py` directly adapts upstream `hardware/exo_policy.py` (`ExoPolicy`, 18-dim recurrent bilateral history, `SWAP_INDICES`, symmetric mirrored `18->128->64->2` `tanh` MLP).
  - `environment/net.npy` contains the exact 10,818 `<f4` weights extracted from `checkpoints/stage4_coadaptation/model.zip` (`sha256: e9cfe15d...7182e9`, pure NumPy array, `allow_pickle=False`).
  - `environment/hips.txt` contains the 100-sample bilateral gait reference stride from `rl_train/reference_data/segmented.npz` (`sha256: b6b701ea...c58057`).
  - `standalone-bypass` fails decisively (`reward = 0.0`, failing `C03_causal_sensitivity_anti_bypass` and all 12 physical trials), proving critical-path integration of the upstream policy and reference stride.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Agent-Visible Provenance Scan** (`instruction.md`, `environment/**`, `task.toml`):
  - Zero occurrences of paper title, authors (`Yifei Yuan`, `Ghaith Androwis`, `Xianlian Zhou`), venue (`IROS`), DOI, arXiv/bioRxiv ID (`2603.07618`), GitHub/GitLab URLs (`fitz-yuan`, `smat-exo`), or upstream project names (`SMAT`, `MyoAssist`, `MyoSuite`, `NeuMove`).
  - `environment/LICENSE` is standard generic Apache 2.0 boilerplate (`[yyyy] [name of copyright owner]`).
  - `environment/net.npy` header inspected directly (`{'descr': '<f4', 'fortran_order': False, 'shape': (10818,)}`, 43,272 payload bytes, no pickled metadata).
- **Local Host / Mirror Leak Scan** (entire `tasks/bme-262-iros-smat-staged-multi-agent-train/`):
  - Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` Compliance**:
  - `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)

- **Docker & Offline Execution**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets `PYTHONDONTWRITEBYTECODE=1`, requires no GPU/Compose file, and executes 100% offline and deterministically on CPU.
- **Resource Footprint**: Peak RSS `40.52 MiB` (`<< 3072 MiB` limit), verifier wall time `15.368 s` (`<< 560 s` budget; `39.0×` headroom vs 600 s Harbor timeout).
- **Authentic BME Computation**: Executes genuine closed-loop 50 Hz sagittal musculoskeletal/exoskeleton control grounded in the deployed stage-four bilateral hip actor (`ExoPolicy` + `net.npy` + `hips.txt`), coupled two-hip biomechanical impedance (`I`, `B`, `K`, 13 Nm/rad interlimb spring, filtered human torque opposition), compliant strap deformation with post-optical drift, encoder scale/offset/slip, paired glitches, multi-tick unilateral/bilateral dropouts, and delayed first-order motor actuation.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)

- **Non-Shortcut & No Recipe Leak**: Problem is a coupled closed-loop nonlinear estimation + delayed predictive control problem across 5 competing objectives; not a self-fuzzable puzzle or self-certifiable convex KKT problem. `CONTRACT.md` specifies physical conventions, uncertainty envelopes, bounds, and exact scoring formulas without leaking closed-form EKF/rollout recipes.
- **Oracle Integrity**: `solution/solve.sh` strictly truncates `exo_policy.py` after `# Compensation extension` and appends `solution/adaptation.py`. `adaptation.py` uses only published contract priors, optical calibration data (`k = 0..299`), and causal runtime observations; never touches `/tests/` or hidden parameters.
- **Fairness & Oracle Headroom (`>= 15%` required)**:
  - All 5 pooled continuous SLAs have **+21.64% to +30.65%** headroom (`anatomical_error` +30.65%, `actor_fidelity` +21.89%, `braking_power_reserve` +27.46%, `regularized_assistance_loss` +25.06%, `request_variation` +21.64%).
  - Worst-trial headroom across all 12 trials is **+18.80% to +31.53%**.
- **Discrimination Against Competent Baselines**:
  - Verified Role B's 4 independent wrong-control logs in `authoring/.../b-controls/`:
    - `nop`: `reward = 0.0` (4/25)
    - `ctrl2_standalone_bypass`: `reward = 0.0` (8/25; fails `C03` anti-bypass + all 12 trials + 4/5 pooled SLAs)
    - `ctrl3_decoupled_static`: `reward = 0.0` (9/25; fails all 12 trials + 4/5 pooled SLAs)
    - `ctrl4_strong_competent`: Inspected `ctrl4_strong_competent.py` (bug-free optical joint OLS + grid/LS strap fit + 3-state kinematic KF with Mahalanobis/Huber glitch gating & `NaN` coasting + shadow `ExoPolicy` `d+1` lookahead + regularized motor inverse with saturation/braking shaping & exact bound projection; passes 8/8 structural/safety checks with 0 bound violations), yet fails `reward = 0.0` across all 6/6 physical regimes (0/12 trials) and all 5/5 pooled SLAs.

---

## 5. Ground-Truth Spot-Check of Hidden Verifier (`tests/verify.py` vs `CONTRACT.md`)

Spot-checked four critical mechanisms in `tests/verify.py` directly against `environment/CONTRACT.md`:
1. **Centered 6-Harmonic Gait Basis & Velocity**: `GaitBasis.eval_with_deriv` computes `a = 2 Re(H[1:7])`, `b = -2 Im(H[1:7])` from `rfft(hips)/100` and `w_unloaded = damp * f + amp * df * dtheta_dt`, matching both `CONTRACT.md` and `solution/adaptation.py` exactly.
2. **Stage Resets, Motor Queue Delay (`d+1`), Strap & Plant Causality**: Queue and `u` reset strictly at `k in {0, 120, 300}`; `u[k] = (1-g)u[k-1] + g*req[k-1-d]` so a request first enters `u` at `k+d+1`; strap deformation updates at tick `k` with no stage-transition reset; `tau_f` advances first with `0.02/0.18`, symplectic Euler updates `dw` then `dq`, and torque at `k` affects anatomical state at `k+1`. All match `CONTRACT.md` verbatim.
3. **Bounds, Tolerances & Scoring Formulas**: Hard per-tick bounds (`1.5`, `10.0`, `0.95 ± 1e-8`, `0.60 ± 1e-7`, `0.40 ± 1e-8` from `k=300` with `c[299]=0`), scoring window `k = 315..1299` (985 ticks, `c_prev` starting at `c[314]`), exact pointwise definitions for all 5 metrics, inclusive unrounded ceilings, and post-sqrt pooling across 12 trials match `CONTRACT.md` to the bit.
4. **Hidden Parameter Envelopes**: All 12 trials in `make_12_trial_specs()` and the `C03`/`C07` probes stay strictly inside the published `CONTRACT.md` envelopes (`limit in {10,15}`, `d in {2,3}`, `g in [0.50,0.68]`, `cadence in [0.65,1.32]`, `amp in [0.70,1.05]`, `beta in [0.18,0.46]`, `|slip| <= 0.014`, `|comp_drift| <= 40%`, `sigma_q <= 0.006`, `sigma_w <= 0.19`, `glitch <= 0.05 rad / 1.60 rad/s`).

---

## 6. Verified Native Harbor 0.28.0 Receipts (Role B)

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle** (`bme-262-iros-smat-staged-multi-agent-train-oracle/bme-262-iros-smat-staged-multi-a__8PUPRPy`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `exception_info: null`, `n_errors: 0`, `verifier_result: {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: `25/25` passed (`0` failed), `wall_sec = 15.368s`, `peak_rss_mib = 40.52 MiB`
  - File timestamp (`1798697483`) strictly post-dates `tests/verify.py` (`1798697461`) and `solution/adaptation.py` (`1798696088`).
- **Nop** (`bme-262-iros-smat-staged-multi-agent-train-nop/bme-262-iros-smat-staged-multi-a__fS8WQZq`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `exception_info: null`, `n_errors: 0`, `verifier_result: {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: `4/25` passed (`21` failed), `wall_sec = 0.145s`, `peak_rss_mib = 38.37 MiB`.

No redundant Harbor re-run needed; receipts are complete, fresh, and consistent.

---

## 7. Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, discrimination, and Harbor receipt gates passed with **0 defects** and **96/100** quality score. Approved **`ready_for_luna`**.
