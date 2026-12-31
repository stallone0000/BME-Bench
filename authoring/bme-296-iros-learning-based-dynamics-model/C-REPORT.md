# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-296-iros-learning-based-dynamics-model`

**Verdict**: `ready_for_luna` | **Score**: **96 / 100** | **Defects**: **0**

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding Audit (PASS)
- **Publication Metadata (`seed_spec.json`)**: `pub_year = 2026`, IROS 2026 (`DOI: 10.1109/iros61738.2026.11777255`, arXiv `2604.25691`), subdomain `T09_BRB`, stack `physics-robotics`.
- **On-Disk Full-Text & PDF**:
  - `authoring/bme-296-iros-learning-based-dynamics-model/paper.txt`: exists on disk, **43,419 bytes** (`>= 14,000` chars).
  - `authoring/bme-296-iros-learning-based-dynamics-model/paper.pdf`: exists on disk, valid 8-page PDF 1.7 matching exact title and author list.
- **Official Upstream Repository**:
  - `authoring/bme-296-iros-learning-based-dynamics-model/upstream-repo/`: exists on disk, verified `git rev-parse HEAD` = `36b5d4b38d5d9c5cb42306939da6098c527b0f60` (exact match to `seed_spec.json` and `PROVENANCE.md`).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation-to-file mapping across Sections III.A–B, IV, and V.A–C (Eqs. 1–11, Figs. 1–7, Tables I–II) mapped to `models/policy.py`, `models/dynamics.py`, `models/networks/rnn.py`, `models/networks/rnn_cell.py`, `train/trainer.py`, `data/description.txt`, and `config/models_config.yaml`.
- **Substantive Critical-Path Integration**:
  - `environment/models/rnn_cell.py`: verbatim `NormedGruCell` extracted from upstream `models/networks/rnn_cell.py`.
  - `environment/models/plant.py`: `Drive(NormedGruCell)` implements the 3-band factory GRU memory dynamics alongside 3-section piecewise-constant-curvature kinematics (`pose(q)`) and tendon routing (`routing()`).
  - `environment/models/dynamics.py`: `Dynamics.forward` / `recur_forward` retains the upstream residual recurrent dynamics architecture calling `self.drive.advance` and `self._dynamics`.
  - `environment/models/policy.py`: `Policy.constrain_control` preserves the upstream trio-mean removal + joint max-norm scaling (`min(1, 10 / (max + 1e-5))`), and `Policy.forward` / `recur_forward` integrates cumulative command increments from `Planner`.
  - `environment/models/session.py`: enforces end-to-end execution through `Dynamics`, `Drive`, and `Policy`; `tests/run_verifier.py` enforces exact SHA-256 on all 6 protected files, byte-identical `# EDIT BELOW` prefixes on `dynamics.py` & `policy.py`, no extra files in `models/`, and zero runtime monkey-patching (`standalone_bypass` verified `0.0`).

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- Exhaustive case-insensitive regex grep across all of `tasks/bme-296-iros-learning-based-dynamics-model/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed **0 matches** for:
  - paper title, authors (`Ziqing Zou`, `Ke Qiu`, `Fei Wang`, `Haojian Lu`, `Rong Xiong`, `Yue Wang`), venue (`IROS`), DOI (`10.1109`, `11777255`), arXiv/bioRxiv IDs (`2604.25691`), GitHub/GitLab URLs (`ziqingzou`, `continuumcontrol`);
  - local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T09_BRB"`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, and contains **no** `[verifier.environment]`.

## 3. Real-BME-Systems Authenticity & Container Hygiene Audit (PASS)
- **Authentic Biomedical Engineering Computation**: Genuine surgical tendon-driven continuum robot dynamics modeling and receding-horizon preview control across 3 serial constant-curvature sections (9 tendons in 3 antagonistic trios), noisy optical section bend markers (`0.0015 mm` Gaussian), cross-section tendon routing coupling, 2nd-order coupled inertia/stiffness/damping, 3-band hysteretic/viscoelastic factory GRU memory, payload-dependent droop/compliance/inertia, nonlinear cubic strain stiffening, and hard mechanical/clinical safety envelopes (tendon travel, motor rate, trio force balance, slew rate, and 100 mm tool-tip clearance). Not a stdin/stdout JSONL puzzle and not a black-box `model.fit()` wrapper.
- **Container & Resource Hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user (required by Harbor), sets 2-thread CPU caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), and runs 100% offline deterministically on CPU (`needs_gpu = false`).
  - Verified peak RSS = **`1408.73 MiB`** (`< 3072 MiB` / 3 GiB limit), verify runtime = **`36.543 s`** (`15.6×` margin under `570 s` watchdog / `16.4×` under `600 s` Harbor timeout).

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit (PASS)
- **No Shortcut / No Recipe Leak**: `CONTRACT.md` specifies exact frames, units, clocks, shapes, noise model, session protocol, error formulas, and thresholds without leaking any closed-form identification or optimization recipe ("There is no supplied law for the actual bend response"). Not self-fuzzable and not a self-certifiable convex KKT problem.
- **100% Fairness & Headroom**: Every graded assertion in `tests/run_verifier.py` maps directly to `instruction.md` and `environment/CONTRACT.md`. All 10 continuous RMS SLAs (5 pooled + 5 max-over-12-regimes) have **18.22%–40.10%** oracle headroom (`>= 15%`), tool clearance max has **18.65%** headroom, peak slew has **35.95%** headroom, and hard motor travel/rate envelope bounds have **12.06% / 13.46%** headroom. Zero flaky host-load microbenchmarks.
- **Clean Oracle Solution (`solution/solve.sh`)**: Replaces only the `# EDIT BELOW` tails of `models/dynamics.py` and `models/policy.py` with `transmission.py` (30 lines: spatial projection + load-scheduled features + ridge solve) and `planner.py` (70 lines: Cholesky-whitened 45-step L-BFGS shooting through `self.dynamics` with clearance risk polish). Zero access to `/tests/` or cheating.
- **Discrimination Controls (`authoring/.../b-controls/`)**: Independently verified all 5 wrong controls fail `0.0`:
  1. `nop`: `0.0` (`46/99`, 15 failed families)
  2. `standalone_bypass`: `0.0` (`8/9`, failed `workspace_integrity_and_anti_bypass` on `no_extra_model_files`)
  3. `decoupled_static`: `0.0` (`45/99`, 15 failed families)
  4. `strong_competent_baseline` (Role B: SG-denoised 59-feature 2nd-order ridge + 30-step Adam shooting): `0.0` (`46/99`, 15 failed families)
  5. `role_a_strong_baseline` (143-feature load-scheduled ARX + 36-iter Cholesky-whitened 45-step L-BFGS): `0.0` (`89/99`, 5 failed families including 4 regimes: R03, R04, R08, R12)

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)
Inspected actual Harbor 0.28.0 output artifacts in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (timestamps `10:42Z–10:43Z` post-date all task files; both trials share identical `task_checksum = e8edffedfb0dd1fa1938240b2791d9c7224648ce0a68e1c96ca4698b787e4deb`):
- **Oracle** (`bme-296-iros-learning-based-dynamics-model-oracle/bme-296-iros-learning-based-dyna__ieXjEcY`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `reward_valid: true`, `verifier_result.rewards.reward: 1.0`, `exception_info: null`
  - `verifier/results.json`: `99/99` passed (`0` failed) across all 18 families (6 structural/pooled/safety/probe/resource families + 12 physical regimes); `total_sec = 36.543`, `peak_rss_mib = 1408.73`, `torch_num_threads = 2`.
- **Nop** (`bme-296-iros-learning-based-dynamics-model-nop/bme-296-iros-learning-based-dyna__AoZCHX4`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `reward_valid: true`, `verifier_result.rewards.reward: 0.0`, `exception_info: null`
  - `verifier/results.json`: `46/99` passed (`53` failed across 15 families); `total_sec = 3.294`, `peak_rss_mib = 1091.52`.

## 6. Ground-Truth Spot-Check of Hidden Verifier Assertions vs `CONTRACT.md` (PASS)
1. **Pose Error & Tool Clearance Formula (`tests/bench_sim.py:pose_errors`, `tests/run_verifier.py`)**: `P = ||p1 - p2||_2` (mm), `A = (360/pi) * asin(clamp(||R1 - R2||_F / sqrt(8), max=1.0))` (deg), and `clearance = P + 200 * sin(pi * A / 360) <= 11.0 mm` match `CONTRACT.md` word-for-word.
2. **Prediction Warm-Up Indexing & Causality Probe (`tests/run_verifier.py`)**: Warm-up uses 64 transitions (`warm = obs[:, :, :65, :]`, ending at instant 64), open-loop rollout evaluates instants `65..112` (`48` steps, `q_prd_true[:, :, 65:, :]`). Perturbing commands/loads at `t >= 80` leaves `pq1[:, :, :16, :]` (instants `65..80`, which depend only on intervals `64..79`) invariant within `atol=1e-12`. Exact mathematical alignment.
3. **Control Packet Boundaries, Preview Alignment & Command Change (`tests/run_verifier.py`)**: 4 packets at `ts = 0, 30, 60, 90` supply `ref_poses_all[:, ts:ts+45]` (poses at `ts+1..ts+45`) and `loads_ctl_all[:, ts:ts+45]` (intervals `ts..ts+44`), execute 30 steps on the independent true plant, carry `last_u = u_pkt[:, -1]` into the next packet, and score `du = u_exec - [0, u_exec[:, :-1]]` across all 120 steps (`t=0..119` with `u[-1]=0`) plus per-step `|u| <= 10 + 1e-8`, trio-sum `<= 1e-8`, `|l| <= 3.75`, `|du| <= 3.95`. Protected SHA-256 digests and exact `# EDIT BELOW\n` prefix lengths (`858` and `1912` bytes) verified verbatim against `environment/`.

---
*Note: Role B's prose summary mentioned "17 tracked families" while `results.json` actually tracks 18 families (6 core + 12 regimes); purely editorial in `B-REPORT.md` with zero task defect.*
